"""Run a frozen-prompt generative baseline on the Dev split only."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.prompting import (
    FEW_SHOT_TRAIN_IDS,
    PROMPT_VERSION,
    load_few_shot_examples,
    render_prompt,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"


class BaselineRunError(RuntimeError):
    """Raised when the baseline input or model configuration is invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise BaselineRunError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise BaselineRunError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    return rows


def _load_dev_rows(path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    rows = _load_jsonl(path)
    if not rows:
        raise BaselineRunError("evaluation data is empty")
    non_dev = [row.get("sample_id") for row in rows if row.get("split") != "dev"]
    if non_dev:
        raise BaselineRunError(
            f"generative baseline is restricted to Dev; found non-dev rows: {non_dev[:5]}"
        )
    return rows[:limit] if limit is not None else rows


def _load_existing_predictions(
    path: Path,
    *,
    expected_model_id: str,
) -> dict[str, str]:
    if not path.is_file():
        return {}
    predictions: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = row.get("sample_id")
        raw_output = row.get("raw_output")
        if not isinstance(sample_id, str) or not isinstance(raw_output, str):
            raise BaselineRunError(f"invalid existing prediction row in {path}")
        if row.get("model_id") != expected_model_id:
            raise BaselineRunError(f"existing prediction model_id mismatch in {path}")
        if row.get("prompt_version") != PROMPT_VERSION:
            raise BaselineRunError(f"existing prediction prompt_version mismatch in {path}")
        predictions[sample_id] = raw_output
    return predictions


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _model_snapshot_hash(model_path: Path) -> str | None:
    snapshot_path = model_path / "modelscope_snapshot.json"
    return _sha256_file(snapshot_path) if snapshot_path.is_file() else None


def run_baseline(
    *,
    model_path: Path,
    model_id: str,
    data_path: Path,
    train_path: Path,
    output_dir: Path,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None,
    resume: bool,
) -> dict[str, Any]:
    if batch_size < 1 or max_new_tokens < 1:
        raise BaselineRunError("batch_size and max_new_tokens must be positive")
    rows = _load_dev_rows(data_path, limit=limit)
    few_shot = load_few_shot_examples(train_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    existing = (
        _load_existing_predictions(predictions_path, expected_model_id=model_id) if resume else {}
    )
    row_ids = {row["sample_id"] for row in rows}
    unknown_existing = set(existing) - row_ids
    if unknown_existing:
        raise BaselineRunError(
            f"existing predictions contain unknown sample IDs: {sorted(unknown_existing)[:5]}"
        )
    if not resume and predictions_path.exists():
        predictions_path.unlink()

    started_utc = datetime.now(UTC).isoformat()
    if not torch.cuda.is_available():
        raise BaselineRunError("CUDA is not available")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise BaselineRunError("tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()

    # Rendering once also lets us report exact prompt-token sizes before generation.
    rendered: dict[str, str] = {}
    prompt_token_counts: list[int] = []
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in existing:
            continue
        prompt = render_prompt(tokenizer, row, few_shot)
        rendered[sample_id] = prompt
        prompt_token_counts.append(len(tokenizer(prompt, add_special_tokens=False).input_ids))

    pending_rows = [row for row in rows if row["sample_id"] not in existing]
    started_batches = time.perf_counter()
    generated_token_counts: list[int] = []
    batch_latencies: list[float] = []
    with predictions_path.open("a", encoding="utf-8", newline="\n") as output_handle:
        for offset in range(0, len(pending_rows), batch_size):
            batch_rows = pending_rows[offset : offset + batch_size]
            texts = [rendered[row["sample_id"]] for row in batch_rows]
            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
            prompt_width = encoded["input_ids"].shape[1]
            torch.cuda.synchronize()
            batch_start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            latency = time.perf_counter() - batch_start
            batch_latencies.append(latency)
            new_tokens = generated[:, prompt_width:]
            generated_token_counts.extend(
                int((tokens != tokenizer.pad_token_id).sum().item()) for tokens in new_tokens
            )
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for row, raw_output in zip(batch_rows, decoded, strict=True):
                record = {
                    "sample_id": row["sample_id"],
                    "raw_output": raw_output,
                    "prompt_version": PROMPT_VERSION,
                    "model_id": model_id,
                }
                output_handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                output_handle.flush()
            completed = min(len(rows), len(existing) + offset + len(batch_rows))
            print(
                f"PROGRESS {completed}/{len(rows)} batch_seconds={latency:.3f}",
                flush=True,
            )
    elapsed = time.perf_counter() - started_batches
    run_config = {
        "schema_version": 1,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "prompt_version": PROMPT_VERSION,
        "few_shot_train_ids": list(FEW_SHOT_TRAIN_IDS),
        "model_id": model_id,
        "model_path": str(model_path),
        "model_snapshot_sha256": _model_snapshot_hash(model_path),
        "data_path": str(data_path),
        "data_sha256": _sha256_file(data_path),
        "train_fewshot_sha256": _sha256_file(train_path),
        "evaluated_rows": len(rows),
        "generated_this_run": len(pending_rows),
        "resumed_rows": len(existing),
        "limit": limit,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    stats = {
        "generated_this_run": len(pending_rows),
        "elapsed_seconds": elapsed,
        "requests_per_second": len(pending_rows) / elapsed if elapsed > 0 else None,
        "prompt_tokens": {
            "min": min(prompt_token_counts, default=None),
            "max": max(prompt_token_counts, default=None),
            "mean": (
                sum(prompt_token_counts) / len(prompt_token_counts) if prompt_token_counts else None
            ),
        },
        "generated_tokens": {
            "min": min(generated_token_counts, default=None),
            "max": max(generated_token_counts, default=None),
            "mean": (
                sum(generated_token_counts) / len(generated_token_counts)
                if generated_token_counts
                else None
            ),
        },
        "batch_latency_seconds": {
            "min": min(batch_latencies, default=None),
            "max": max(batch_latencies, default=None),
            "mean": (sum(batch_latencies) / len(batch_latencies) if batch_latencies else None),
        },
    }
    _write_json(output_dir / "run_config.json", run_config)
    _write_json(output_dir / "generation_stats.json", stats)
    return {"run_config": run_config, "stats": stats}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_baseline(
            model_path=args.model_path,
            model_id=args.model_id,
            data_path=args.data,
            train_path=args.train_data,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            limit=args.limit,
            resume=args.resume,
        )
    except (BaselineRunError, OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result["stats"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
