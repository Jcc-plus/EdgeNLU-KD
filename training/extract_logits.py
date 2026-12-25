"""Offline extraction of Teacher Top-K log-probabilities + FP32 tail bucket (Train only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from training.encoding import TEACHER_PROMPT_VERSION, encode_sft_example

DEFAULT_TOP_K = 64
DEFAULT_TEMP = 2.0
DEFAULT_SHARD_SIZE = 500
DEFAULT_MASS_TOL = 2e-2


class ExtractionError(RuntimeError):
    """Raised when extraction inputs, admission gate, or verification fails."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp_path.replace(path)


def _load_train_rows(path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ExtractionError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ExtractionError(f"{path}:{line_number}: expected object")
            rows.append(row)
    if not rows:
        raise ExtractionError("training data is empty")
    non_train = [row.get("sample_id") for row in rows if row.get("split") != "train"]
    if non_train:
        raise ExtractionError(f"logit extraction is Train-only; non-train rows: {non_train[:5]}")
    return rows[:limit] if limit is not None else rows


def extract_teacher_topk_tensors(
    teacher_logits: Any,
    labels: Any,
    *,
    k: int = DEFAULT_TOP_K,
    temp: float = DEFAULT_TEMP,
    valid_vocab_size: int | None = None,
) -> list[tuple[Any, Any, Any, Any]]:
    """Compute per-sample (target_ids int32, topk_ids int32, topk_logp fp16, tail_logp fp32).

    Follows docs/03_technical_design.md §2.2 exactly: log-softmax and tail logsumexp
    are computed in FP32 before casting top-K log-probs to FP16. When
    ``valid_vocab_size`` is set (e.g. 151936 for Qwen2.5-7B -> 0.5B distillation),
    unused teacher padding rows beyond that prefix are sliced off BEFORE softmax
    so they never enter ``topk_ids`` or leak mass into ``tail_logp``.
    """

    import torch
    import torch.nn.functional as F

    if k < 1:
        raise ExtractionError(f"k must be positive, got {k}")
    if temp <= 0.0:
        raise ExtractionError(f"temp must be positive, got {temp}")
    raw_vocab_size = int(teacher_logits.size(-1))
    effective_vocab_size = raw_vocab_size if valid_vocab_size is None else int(valid_vocab_size)
    if effective_vocab_size <= 0 or effective_vocab_size > raw_vocab_size:
        raise ExtractionError(
            f"valid_vocab_size={effective_vocab_size} out of bounds for raw={raw_vocab_size}"
        )
    if k >= effective_vocab_size:
        raise ExtractionError(
            f"k={k} must be strictly less than valid_vocab_size={effective_vocab_size}"
        )

    with torch.no_grad():
        shift_logits = teacher_logits[:, :-1, :effective_vocab_size].float()
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100

        outputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for index in range(shift_logits.size(0)):
            mask_i = valid_mask[index]
            target_i = shift_labels[index][mask_i]
            if (target_i >= effective_vocab_size).any():
                raise ExtractionError(
                    f"target token ID exceeds valid_vocab_size={effective_vocab_size}"
                )
            sample_logits = shift_logits[index][mask_i] / float(temp)
            log_probs = F.log_softmax(sample_logits, dim=-1)
            topk_logp, topk_ids = torch.topk(log_probs, k=k, dim=-1)
            tail_mask = torch.ones_like(log_probs, dtype=torch.bool)
            tail_mask.scatter_(dim=-1, index=topk_ids, value=False)
            tail_logits = log_probs.masked_fill(~tail_mask, float("-inf"))
            tail_logp = torch.logsumexp(tail_logits, dim=-1, keepdim=True)
            outputs.append(
                (
                    target_i.to(torch.int32).cpu(),
                    topk_ids.to(torch.int32).cpu(),
                    topk_logp.to(torch.float16).cpu(),
                    tail_logp.to(torch.float32).cpu(),
                )
            )
    return outputs


def _check_admission_gate(
    admission_report_path: Path | None,
    *,
    allow_unadmitted_smoke: bool,
    limit: int | None,
) -> tuple[bool, str | None]:
    if allow_unadmitted_smoke:
        if limit is None or limit <= 0:
            raise ExtractionError("--allow-unadmitted-smoke requires a positive --limit")
        return True, None
    if admission_report_path is None or not admission_report_path.is_file():
        raise ExtractionError(
            "teacher admission report is required before extracting logits "
            "(pass --admission-report, or --allow-unadmitted-smoke with --limit for smoke tests)"
        )
    report = json.loads(admission_report_path.read_text(encoding="utf-8"))
    if report.get("admitted") is not True:
        raise ExtractionError(
            f"teacher admission gate failed in {admission_report_path}; refusing to extract logits"
        )
    return False, _sha256_file(admission_report_path)


def _save_shard_atomic(
    path: Path,
    *,
    sample_ids: list[str],
    target_chunks: list[np.ndarray],
    topk_id_chunks: list[np.ndarray],
    topk_logp_chunks: list[np.ndarray],
    tail_logp_chunks: list[np.ndarray],
) -> tuple[int, int]:
    lengths = np.asarray([chunk.shape[0] for chunk in target_chunks], dtype=np.int32)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths, dtype=np.int64)

    target_ids = np.concatenate(target_chunks, axis=0).astype(np.int32, copy=False)
    topk_ids = np.concatenate(topk_id_chunks, axis=0).astype(np.int32, copy=False)
    topk_logp = np.concatenate(topk_logp_chunks, axis=0).astype(np.float16, copy=False)
    tail_logp = np.concatenate(tail_logp_chunks, axis=0).astype(np.float32, copy=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        sample_ids=np.asarray(sample_ids, dtype="U"),
        lengths=lengths,
        offsets=offsets,
        target_ids=target_ids,
        topk_ids=topk_ids,
        topk_logp=topk_logp,
        tail_logp=tail_logp,
    )
    tmp_path.replace(path)
    return len(sample_ids), int(target_ids.shape[0])


def verify_cache(
    cache_dir: Path,
    *,
    train_data_path: Path,
    tokenizer: Any | None = None,
    max_length: int = 1024,
    spot_check_samples: int = 16,
    mass_tol: float = DEFAULT_MASS_TOL,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Verify hashes, dtypes, finiteness, bounds, mass conservation, and shuffled alignment."""

    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ExtractionError(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    k = int(manifest["top_k"])
    vocab_size = int(manifest["vocab_size"])

    total_samples = 0
    total_tokens = 0
    seen_ids: set[str] = set()
    max_mass_error = 0.0
    mean_mass_errors: list[float] = []
    min_topk_mass = 1.0
    mean_topk_masses: list[float] = []
    sample_locations: list[tuple[str, int, str]] = []

    for shard_info in manifest["shards"]:
        shard_path = cache_dir / shard_info["filename"]
        if not shard_path.is_file():
            raise ExtractionError(f"missing shard: {shard_path}")
        actual_sha = _sha256_file(shard_path)
        if actual_sha != shard_info["sha256"]:
            raise ExtractionError(f"shard SHA-256 mismatch for {shard_path}")
        with np.load(shard_path, allow_pickle=False) as data:
            sample_ids = [str(item) for item in data["sample_ids"].tolist()]
            lengths = data["lengths"]
            offsets = data["offsets"]
            target_ids = data["target_ids"]
            topk_ids = data["topk_ids"]
            topk_logp = data["topk_logp"]
            tail_logp = data["tail_logp"]

            if len(sample_ids) != len(lengths) or len(offsets) != len(sample_ids) + 1:
                raise ExtractionError(f"offset/length shape mismatch in {shard_path}")
            if int(offsets[0]) != 0 or int(offsets[-1]) != int(target_ids.shape[0]):
                raise ExtractionError(f"invalid offsets bounds in {shard_path}")
            if not np.array_equal(np.diff(offsets), lengths.astype(np.int64)):
                raise ExtractionError(f"offsets do not match lengths in {shard_path}")
            n_tok = int(target_ids.shape[0])
            if target_ids.dtype != np.int32:
                raise ExtractionError(f"target_ids dtype mismatch in {shard_path}")
            if topk_ids.dtype != np.int32 or topk_ids.shape != (n_tok, k):
                raise ExtractionError(f"topk_ids shape/dtype mismatch in {shard_path}")
            if topk_logp.dtype != np.float16 or topk_logp.shape != (n_tok, k):
                raise ExtractionError(f"topk_logp shape/dtype mismatch in {shard_path}")
            if tail_logp.dtype != np.float32 or tail_logp.shape != (n_tok, 1):
                raise ExtractionError(f"tail_logp shape/dtype mismatch in {shard_path}")
            if not np.isfinite(topk_logp).all() or not np.isfinite(tail_logp).all():
                raise ExtractionError(f"non-finite logp values found in {shard_path}")
            if (topk_ids < 0).any() or (topk_ids >= vocab_size).any():
                raise ExtractionError(f"topk_ids out of vocab bounds in {shard_path}")
            if (target_ids < 0).any() or (target_ids >= vocab_size).any():
                raise ExtractionError(f"target_ids out of vocab bounds in {shard_path}")
            # Ensure no duplicate token IDs within any token's top-K list.
            sorted_ids = np.sort(topk_ids, axis=-1)
            if (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any():
                raise ExtractionError(f"duplicate token IDs in topk_ids inside {shard_path}")

            topk_mass = np.exp(topk_logp.astype(np.float64)).sum(axis=-1)
            tail_mass = np.exp(tail_logp[:, 0].astype(np.float64))
            mass_err = np.abs((topk_mass + tail_mass) - 1.0)
            max_mass_error = max(max_mass_error, float(mass_err.max()))
            mean_mass_errors.append(float(mass_err.mean()))
            min_topk_mass = min(min_topk_mass, float(topk_mass.min()))
            mean_topk_masses.append(float(topk_mass.mean()))

            for idx, sample_id in enumerate(sample_ids):
                if sample_id in seen_ids:
                    raise ExtractionError(f"duplicate sample_id across shards: {sample_id}")
                seen_ids.add(sample_id)
                sample_locations.append((shard_info["filename"], idx, sample_id))
            total_samples += len(sample_ids)
            total_tokens += n_tok

    if max_mass_error > mass_tol:
        raise ExtractionError(
            f"probability mass error {max_mass_error:.6g} exceeded tolerance {mass_tol}"
        )

    spot_checked = 0
    if tokenizer is not None and spot_check_samples > 0 and sample_locations:
        rows_by_id = {
            row["sample_id"]: row for row in _load_train_rows(train_data_path, limit=None)
        }
        rng = random.Random(seed)
        chosen = list(sample_locations)
        rng.shuffle(chosen)
        chosen = chosen[: min(spot_check_samples, len(chosen))]
        for filename, idx, sample_id in chosen:
            row = rows_by_id.get(sample_id)
            if row is None:
                raise ExtractionError(f"cached sample_id missing from train_data: {sample_id}")
            full_ids, _, prompt_len = encode_sft_example(tokenizer, row, max_length=max_length)
            expected_target = np.asarray(full_ids[prompt_len:], dtype=np.int32)
            with np.load(cache_dir / filename, allow_pickle=False) as data:
                start = int(data["offsets"][idx])
                end = int(data["offsets"][idx + 1])
                cached_target = data["target_ids"][start:end]
            if not np.array_equal(expected_target, cached_target):
                raise ExtractionError(f"shuffled target_ids mismatch for {sample_id}")
            spot_checked += 1

    return {
        "verified": True,
        "shards_checked": len(manifest["shards"]),
        "total_samples": total_samples,
        "total_tokens": total_tokens,
        "max_mass_error": max_mass_error,
        "mean_mass_error": float(np.mean(mean_mass_errors)) if mean_mass_errors else 0.0,
        "min_topk_mass": min_topk_mass,
        "mean_topk_mass": float(np.mean(mean_topk_masses)) if mean_topk_masses else 0.0,
        "shuffled_spot_checked": spot_checked,
    }


def extract_cache(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    smoke_only, admission_sha256 = _check_admission_gate(
        args.admission_report,
        allow_unadmitted_smoke=args.allow_unadmitted_smoke,
        limit=args.limit,
    )
    if not torch.cuda.is_available():
        raise ExtractionError("CUDA is unavailable")

    rows = _load_train_rows(args.train_data, limit=args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if args.adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, str(args.adapter_path), is_trainable=False)
    else:
        model = base_model
    model.eval()
    raw_vocab_size = int(base_model.config.vocab_size)
    if args.valid_vocab_size is not None:
        effective_vocab_size = int(args.valid_vocab_size)
    else:
        effective_vocab_size = raw_vocab_size
    if effective_vocab_size <= 0 or effective_vocab_size > raw_vocab_size:
        raise ExtractionError(
            f"--valid-vocab-size={effective_vocab_size} out of bounds for teacher={raw_vocab_size}"
        )
    if len(tokenizer) > effective_vocab_size:
        raise ExtractionError(
            f"tokenizer len {len(tokenizer)} exceeds valid_vocab_size={effective_vocab_size}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_entries: list[dict[str, Any]] = []
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    total_tokens = 0
    total_samples = 0

    for shard_idx, shard_start in enumerate(range(0, len(rows), args.shard_size)):
        shard_rows = rows[shard_start : shard_start + args.shard_size]
        filename = f"shard_{shard_idx:04d}.npz"
        shard_path = args.output_dir / filename
        expected_ids = [str(row["sample_id"]) for row in shard_rows]
        if args.resume and shard_path.is_file():
            with np.load(shard_path, allow_pickle=False) as existing:
                if [str(item) for item in existing["sample_ids"].tolist()] == expected_ids:
                    n_s = len(expected_ids)
                    n_t = int(existing["target_ids"].shape[0])
                    shard_entries.append(
                        {
                            "filename": filename,
                            "samples": n_s,
                            "tokens": n_t,
                            "bytes": shard_path.stat().st_size,
                            "sha256": _sha256_file(shard_path),
                        }
                    )
                    total_samples += n_s
                    total_tokens += n_t
                    continue

        s_ids: list[str] = []
        target_chunks: list[np.ndarray] = []
        topk_id_chunks: list[np.ndarray] = []
        topk_logp_chunks: list[np.ndarray] = []
        tail_logp_chunks: list[np.ndarray] = []

        for offset in range(0, len(shard_rows), args.batch_size):
            batch_rows = shard_rows[offset : offset + args.batch_size]
            encoded = [
                encode_sft_example(tokenizer, row, max_length=args.max_length) for row in batch_rows
            ]
            width = max(len(item[0]) for item in encoded)
            bs = len(encoded)
            input_ids = torch.full((bs, width), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((bs, width), dtype=torch.long)
            labels = torch.full((bs, width), -100, dtype=torch.long)
            for idx, (full_ids, row_labels, _) in enumerate(encoded):
                length = len(full_ids)
                input_ids[idx, :length] = torch.tensor(full_ids, dtype=torch.long)
                attention_mask[idx, :length] = 1
                labels[idx, :length] = torch.tensor(row_labels, dtype=torch.long)
            with torch.inference_mode():
                outputs = model(
                    input_ids=input_ids.to("cuda:0"),
                    attention_mask=attention_mask.to("cuda:0"),
                    use_cache=False,
                )
                extracted = extract_teacher_topk_tensors(
                    outputs.logits,
                    labels.to("cuda:0"),
                    k=args.top_k,
                    temp=args.temp,
                    valid_vocab_size=effective_vocab_size,
                )
            for row, (t_ids, tk_ids, tk_lp, tl_lp) in zip(batch_rows, extracted, strict=True):
                s_ids.append(str(row["sample_id"]))
                target_chunks.append(t_ids.numpy())
                topk_id_chunks.append(tk_ids.numpy())
                topk_logp_chunks.append(tk_lp.numpy())
                tail_logp_chunks.append(tl_lp.numpy())

        n_s, n_t = _save_shard_atomic(
            shard_path,
            sample_ids=s_ids,
            target_chunks=target_chunks,
            topk_id_chunks=topk_id_chunks,
            topk_logp_chunks=topk_logp_chunks,
            tail_logp_chunks=tail_logp_chunks,
        )
        total_samples += n_s
        total_tokens += n_t
        shard_entries.append(
            {
                "filename": filename,
                "samples": n_s,
                "tokens": n_t,
                "bytes": shard_path.stat().st_size,
                "sha256": _sha256_file(shard_path),
            }
        )
        print(
            f"SHARD {filename} samples={n_s} tokens={n_t} done={total_samples}/{len(rows)}",
            flush=True,
        )

    elapsed = time.perf_counter() - started
    total_bytes = sum(item["bytes"] for item in shard_entries)
    manifest = {
        "schema_version": 1,
        "smoke_only": smoke_only,
        "prompt_version": TEACHER_PROMPT_VERSION,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed,
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "adapter_config_sha256": (
            _sha256_file(args.adapter_path / "adapter_config.json")
            if args.adapter_path and (args.adapter_path / "adapter_config.json").is_file()
            else None
        ),
        "admission_report": str(args.admission_report) if args.admission_report else None,
        "admission_report_sha256": admission_sha256,
        "train_data": str(args.train_data),
        "train_data_sha256": _sha256_file(args.train_data),
        "max_length": args.max_length,
        "top_k": args.top_k,
        "temperature": args.temp,
        "vocab_size": effective_vocab_size,
        "teacher_raw_vocab_size": raw_vocab_size,
        "shard_size": args.shard_size,
        "total_samples": total_samples,
        "total_tokens": total_tokens,
        "mean_tokens_per_sample": total_tokens / total_samples if total_samples else 0.0,
        "total_bytes": total_bytes,
        "projected_bytes_10k": (
            round(total_bytes * (10_000 / total_samples)) if total_samples else 0
        ),
        "projected_seconds_10k": (
            round(elapsed * (10_000 / total_samples), 1) if total_samples else 0.0
        ),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "shards": shard_entries,
    }
    _write_json(args.output_dir / "manifest.json", manifest)

    verification = verify_cache(
        args.output_dir,
        train_data_path=args.train_data,
        tokenizer=tokenizer,
        max_length=args.max_length,
        spot_check_samples=args.spot_check_samples,
        mass_tol=args.mass_tol,
        seed=args.seed,
    )
    manifest["verification"] = verification
    _write_json(args.output_dir / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--admission-report", type=Path)
    parser.add_argument("--allow-unadmitted-smoke", action="store_true")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMP)
    parser.add_argument(
        "--valid-vocab-size",
        type=int,
        help="Optional shared vocab prefix (e.g. 151936 for Qwen2.5-7B -> 0.5B KD).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--spot-check-samples", type=int, default=16)
    parser.add_argument("--mass-tol", type=float, default=DEFAULT_MASS_TOL)
    parser.add_argument("--seed", type=int, default=20261224)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.verify_only:
            tokenizer = None
            if args.model_path is not None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
            result = verify_cache(
                args.output_dir,
                train_data_path=args.train_data,
                tokenizer=tokenizer,
                max_length=args.max_length,
                spot_check_samples=args.spot_check_samples,
                mass_tol=args.mass_tol,
                seed=args.seed,
            )
        else:
            if args.model_path is None:
                raise ExtractionError("--model-path is required unless --verify-only")
            result = extract_cache(args)
    except (ExtractionError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
