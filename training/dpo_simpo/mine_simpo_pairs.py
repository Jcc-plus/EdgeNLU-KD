"""Mine Train-only error preference pairs for SimPO from a student checkpoint.

Hard scientific rule: refuses Dev/Locked/Test inputs and asserts every row has
``split == "train"``. Never fabricates synthetic rejections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.eval_nlu import GoldSample, score_prediction
from eval.nlu_contract import normalize_output
from training.encoding import (
    TEACHER_PROMPT_VERSION,
    canonical_gold_json,
    render_zero_shot_prompt,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"


class SimPOMiningError(RuntimeError):
    """Raised when Train-only guards or mining inputs fail."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def validate_train_only_path(path: Path) -> None:
    """Reject any filename that looks like Dev, Locked Test, or Test."""

    lowered_name = path.name.lower()
    lowered_full = str(path).lower()
    for token in ("dev", "locked", "test"):
        if token in lowered_name or f"/{token}." in lowered_full or f"\\{token}." in lowered_full:
            raise SimPOMiningError(f"SimPO mining is strictly Train-only; refused path {path}")


def load_train_rows(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    validate_train_only_path(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise SimPOMiningError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise SimPOMiningError(f"{path}:{line_number}: expected object")
            if row.get("split") != "train":
                raise SimPOMiningError(
                    f"non-Train split row at line {line_number}: split={row.get('split')!r}"
                )
            rows.append(row)
    if not rows:
        raise SimPOMiningError("train data is empty")
    return rows[:limit] if limit is not None else rows


def _load_existing_predictions(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    preds: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("sample_id")
            raw_output = row.get("raw_output")
            if isinstance(sample_id, str) and isinstance(raw_output, str):
                preds[sample_id] = raw_output
    return preds


def build_pairs_from_predictions(
    rows: list[dict[str, Any]],
    predictions: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score predictions against gold Train rows and emit exact error pairs."""

    pairs: list[dict[str, Any]] = []
    em_correct = 0
    primary_errors: Counter[str] = Counter()
    all_errors: Counter[str] = Counter()
    subset_errors: Counter[str] = Counter()
    gold_kind_total: Counter[str] = Counter()
    gold_kind_errors: Counter[str] = Counter()
    skipped_identical = 0

    for row in rows:
        sample_id = str(row["sample_id"])
        raw_output = predictions.get(sample_id)
        if raw_output is None:
            raise SimPOMiningError(f"missing prediction for sample_id={sample_id!r}")
        gold_norm = normalize_output(row["gold"])
        gold_kind_total[gold_norm.kind] += 1
        gold_sample = GoldSample(
            sample_id=sample_id,
            group_id=str(row["group_id"]),
            subset=str(row["subset"]),
            gold=gold_norm,
        )
        scored = score_prediction(gold_sample, raw_output)
        if bool(scored.row["em"]):
            em_correct += 1
            continue
        chosen = canonical_gold_json(row["gold"])
        if raw_output == chosen:
            skipped_identical += 1
            continue
        primary_error = str(scored.row["primary_error"] or "unknown")
        error_codes = [str(code) for code in scored.row["error_codes"]]
        primary_errors[primary_error] += 1
        all_errors.update(error_codes)
        subset_errors[str(row["subset"])] += 1
        gold_kind_errors[gold_norm.kind] += 1
        pairs.append(
            {
                "sample_id": sample_id,
                "group_id": str(row["group_id"]),
                "subset": str(row["subset"]),
                "schema_id": str(row.get("schema_id") or "base"),
                "query": str(row["query"]),
                "history": list(row.get("history") or []),
                "gold": row["gold"],
                "gold_kind": gold_norm.kind,
                "chosen": chosen,
                "rejected": raw_output,
                "primary_error": primary_error,
                "error_codes": error_codes,
            }
        )

    stats = {
        "train_rows_scored": len(rows),
        "train_em_correct": em_correct,
        "train_em_percent": 100.0 * em_correct / len(rows) if rows else 0.0,
        "mined_pairs": len(pairs),
        "skipped_identical": skipped_identical,
        "primary_error_counts": dict(primary_errors.most_common()),
        "error_code_counts": dict(all_errors.most_common()),
        "error_counts_by_subset": dict(sorted(subset_errors.items())),
        "gold_kind_total": dict(sorted(gold_kind_total.items())),
        "gold_kind_errors": dict(sorted(gold_kind_errors.items())),
    }
    return pairs, stats


def mine_pairs(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from training.fast_attention import enable_fast_gqa_sdpa

    if not torch.cuda.is_available():
        raise SimPOMiningError("CUDA is unavailable")

    rows = load_train_rows(args.train_data, limit=args.limit)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "train_predictions.jsonl"
    existing = _load_existing_predictions(predictions_path) if args.resume else {}
    if not args.resume and predictions_path.exists():
        predictions_path.unlink()

    pending_rows = [row for row in rows if str(row["sample_id"]) not in existing]
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()

    if pending_rows:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.reset_peak_memory_stats()

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        if args.adapter_path is not None:
            if not (args.adapter_path / "adapter_config.json").is_file():
                raise SimPOMiningError(f"adapter_config.json missing in {args.adapter_path}")
            model = PeftModel.from_pretrained(model, str(args.adapter_path), is_trainable=False)
        model.eval()
        if not args.disable_fast_sdpa:
            enable_fast_gqa_sdpa()

        # Sort pending rows by rendered prompt length to minimize left-padding waste.
        rendered_pairs = [(row, render_zero_shot_prompt(tokenizer, row)) for row in pending_rows]
        rendered_pairs.sort(key=lambda item: len(item[1]))

        processed = 0
        with predictions_path.open("a", encoding="utf-8", newline="\n") as handle:
            for offset in range(0, len(rendered_pairs), args.batch_size):
                batch_items = rendered_pairs[offset : offset + args.batch_size]
                batch_rows = [item[0] for item in batch_items]
                texts = [item[1] for item in batch_items]
                encoded = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
                prompt_width = encoded["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = generated[:, prompt_width:]
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for row, raw_output in zip(batch_rows, decoded, strict=True):
                    sid = str(row["sample_id"])
                    existing[sid] = raw_output
                    handle.write(
                        json.dumps(
                            {
                                "sample_id": sid,
                                "raw_output": raw_output,
                                "prompt_version": TEACHER_PROMPT_VERSION,
                                "model_id": args.model_id,
                            },
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                processed += len(batch_rows)
                if processed % 512 < args.batch_size or processed == len(rendered_pairs):
                    handle.flush()
                    elapsed_so_far = time.perf_counter() - started
                    print(
                        f"PROGRESS {len(rows) - len(pending_rows) + processed}/{len(rows)} "
                        f"elapsed={elapsed_so_far:.1f}s",
                        flush=True,
                    )

    generation_seconds = time.perf_counter() - started
    pairs, stats = build_pairs_from_predictions(rows, existing)
    pairs_path = output_dir / "simpo_pairs.jsonl"
    pairs_path.write_text(
        "".join(json.dumps(pair, ensure_ascii=False, allow_nan=False) + "\n" for pair in pairs),
        encoding="utf-8",
        newline="\n",
    )

    report = {
        "schema_version": 1,
        "stage": "step3b_simpo_mining",
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "model_id": args.model_id,
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "train_data": str(args.train_data),
        "train_data_sha256": _sha256_file(args.train_data),
        "prompt_version": TEACHER_PROMPT_VERSION,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "generation_seconds": generation_seconds,
        "predictions_path": str(predictions_path),
        "predictions_sha256": _sha256_file(predictions_path),
        "pairs_path": str(pairs_path),
        "pairs_sha256": _sha256_file(pairs_path),
        **stats,
    }
    _write_json(output_dir / "mining_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--model-id", default="student_05b_reverse_kl_kd_v1")
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--disable-fast-sdpa", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = mine_pairs(args)
    except (SimPOMiningError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("SIMPO_MINING_REPORT " + json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
