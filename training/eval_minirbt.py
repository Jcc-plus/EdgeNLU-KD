"""Evaluate a trained MiniRBT-H256 checkpoint on Dev or Locked Test supported subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.eval_nlu import run_evaluation
from training.minirbt_data import extract_supported_examples, load_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MiniRBTEvalError(RuntimeError):
    """Raised when MiniRBT evaluation inputs or guards fail."""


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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def validate_locked_guard(data_path: Path, expected_split: str, allow_locked: bool) -> None:
    """Refuse Locked Test access unless explicitly authorized."""

    is_locked = (
        expected_split == "locked_test"
        or "locked" in str(data_path).lower()
        or data_path.name.lower() == "test.jsonl"
    )
    if is_locked and not allow_locked:
        raise MiniRBTEvalError(
            f"Refusing to evaluate on locked/test split ({data_path}, split={expected_split!r}) "
            "without --allow-locked"
        )


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import BertTokenizerFast

    from training.minirbt_model import MiniRBTNLU, canonical_json, predict_raw

    validate_locked_guard(args.data, args.expected_split, bool(args.allow_locked))
    if not args.checkpoint.is_file():
        raise MiniRBTEvalError(f"checkpoint not found: {args.checkpoint}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise MiniRBTEvalError("CUDA requested but unavailable")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_path, local_files_only=True)
    rows = load_jsonl(args.data)
    records, subset_summary, skipped = extract_supported_examples(
        rows,
        tokenizer,
        max_length=args.max_length,
        expected_split=args.expected_split,
    )
    if not records:
        raise MiniRBTEvalError("supported evaluation subset is empty")

    model = MiniRBTNLU(str(args.model_path), dropout=0.0)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    if predictions_path.exists():
        raise MiniRBTEvalError(f"refusing to overwrite existing predictions: {predictions_path}")

    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    prediction_rows: list[dict[str, Any]] = []
    for record in records:
        intent, raw_output, _, _ = predict_raw(
            model,
            tokenizer,
            record["query"],
            device=device,
            max_length=args.max_length,
        )
        prediction_rows.append(
            {
                "sample_id": record["sample_id"],
                "raw_output": canonical_json(raw_output),
                "predicted_intent": intent,
                "group_id": record["group_id"],
                "subset": record["subset"],
            }
        )
    elapsed = time.perf_counter() - started

    _write_jsonl(predictions_path, prediction_rows)
    support_path = output_dir / "support_ids.txt"
    support_path.write_text(
        "".join(record["sample_id"] + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    _write_json(output_dir / "subset_summary.json", subset_summary)
    _write_json(output_dir / "skipped.json", {"count": len(skipped), "rows": skipped})

    eval_report, per_sample_rows = run_evaluation(
        args.data,
        predictions_path,
        support_ids_path=support_path,
        missing_policy="fail",
    )
    _write_json(output_dir / "eval_report.json", eval_report)
    _write_jsonl(output_dir / "per_sample.jsonl", per_sample_rows)

    overall = eval_report["overall"]
    summary = {
        "schema_version": 1,
        "model_id": args.model_id,
        "baseline": "MiniRBT-H256-intent-bio",
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(args.model_path),
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": _sha256_file(args.checkpoint),
        "data_path": str(args.data),
        "data_sha256": _sha256_file(args.data),
        "expected_split": args.expected_split,
        "device": str(device),
        "max_length": args.max_length,
        "supported_n": len(records),
        "gold_n": int(eval_report["gold_n"]),
        "elapsed_seconds": elapsed,
        "requests_per_second": len(records) / elapsed if elapsed > 0 else None,
        "overall_em_percent": overall["em_percent"],
        "id_intent_accuracy": overall.get("id_intent_accuracy"),
        "slot_micro_f1": overall["slot_micro"]["f1"],
        "json_parse_success_rate": overall["json_parse_success_rate"],
        "schema_valid_rate": overall["schema_valid_rate"],
        "primary_error_counts": overall["primary_error_counts"],
        "predictions_sha256": _sha256_file(predictions_path),
    }
    _write_json(output_dir / "eval_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--expected-split", choices=["dev", "locked_test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="minirbt-h256")
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--allow-locked", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = evaluate_checkpoint(args)
    except (MiniRBTEvalError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("MINIRBT_EVAL_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
