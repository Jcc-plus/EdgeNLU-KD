"""Zero-shot Dev generation + evaluation for Step 3 student checkpoints.

Protocol matches ``training.eval_teacher_admission`` exactly:
- prompt: ``render_zero_shot_prompt`` (prompt_version ``teacher_sft_zero_shot_v1``)
- greedy decoding (``do_sample=False``), ``max_new_tokens=128``, left padding
- scoring via ``eval.eval_nlu.run_evaluation``

Hard safety rule: only rows with ``split == "dev"`` are accepted, and filenames
containing "locked" are refused so Step 3 never touches Locked Test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.eval_nlu import run_evaluation
from training.encoding import TEACHER_PROMPT_VERSION, render_zero_shot_prompt
from training.fast_attention import enable_fast_gqa_sdpa

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"


class StudentEvalError(RuntimeError):
    """Raised when checkpoint paths, Dev restriction, or predictions fail."""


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


def _load_dev_rows(path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    lowered = str(path).lower()
    if "locked" in lowered or path.name.lower() == "test.jsonl":
        raise StudentEvalError(
            f"Step 3 evaluation is forbidden on Locked Test files (got {path}); use dev.jsonl"
        )
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise StudentEvalError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise StudentEvalError(f"{path}:{line_number}: expected object")
            if row.get("split") != "dev":
                raise StudentEvalError(
                    f"non-Dev split row at line {line_number}: split={row.get('split')!r}; "
                    "Step 3 student selection may only evaluate Dev"
                )
            rows.append(row)
    if not rows:
        raise StudentEvalError("evaluation data is empty")
    return rows[:limit] if limit is not None else rows


def generate_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise StudentEvalError("CUDA is unavailable")

    rows = _load_dev_rows(args.dev_data, limit=args.limit)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    if predictions_path.exists():
        predictions_path.unlink()

    started_utc = datetime.now(UTC).isoformat()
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
            raise StudentEvalError(f"adapter_config.json missing in {args.adapter_path}")
        model = PeftModel.from_pretrained(model, str(args.adapter_path), is_trainable=False)
    model.eval()
    # Override shipped generation_config.json (Qwen2.5 ships repetition_penalty=1.1/1.05).
    model.generation_config.do_sample = False
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    if not args.disable_fast_sdpa:
        enable_fast_gqa_sdpa()

    rendered = [render_zero_shot_prompt(tokenizer, row) for row in rows]
    started = time.perf_counter()
    generated_lengths: list[int] = []
    with predictions_path.open("w", encoding="utf-8", newline="\n") as handle:
        for offset in range(0, len(rows), args.batch_size):
            batch_rows = rows[offset : offset + args.batch_size]
            texts = rendered[offset : offset + args.batch_size]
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
                    repetition_penalty=1.0,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = generated[:, prompt_width:]
            generated_lengths.extend(
                int((tokens != tokenizer.pad_token_id).sum().item()) for tokens in new_tokens
            )
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for row, raw_output in zip(batch_rows, decoded, strict=True):
                handle.write(
                    json.dumps(
                        {
                            "sample_id": row["sample_id"],
                            "raw_output": raw_output,
                            "prompt_version": TEACHER_PROMPT_VERSION,
                            "model_id": args.model_id,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
            print(f"PROGRESS {min(len(rows), offset + len(batch_rows))}/{len(rows)}", flush=True)

    generation_seconds = time.perf_counter() - started

    support_path = output_dir / "eval_support_ids.txt"
    support_path.write_text(
        "".join(str(row["sample_id"]) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    eval_report, per_sample_rows = run_evaluation(
        args.dev_data,
        predictions_path,
        support_ids_path=support_path,
        missing_policy="fail",
    )
    _write_json(output_dir / "eval_report.json", eval_report)
    _write_jsonl(output_dir / "per_sample.jsonl", per_sample_rows)

    overall = eval_report["overall"]
    id_subset = eval_report["by_subset"].get("id", {})
    summary = {
        "schema_version": 1,
        "model_id": args.model_id,
        "prompt_version": TEACHER_PROMPT_VERSION,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "started_at_utc": started_utc,
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "dev_data": str(args.dev_data),
        "dev_sha256": _sha256_file(args.dev_data),
        "evaluated_n": int(eval_report["evaluated_n"]),
        "limit": args.limit,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "fast_gqa_sdpa_enabled": not args.disable_fast_sdpa,
        "generation_seconds": generation_seconds,
        "requests_per_second": len(rows) / generation_seconds if generation_seconds > 0 else None,
        "mean_generated_tokens": (
            sum(generated_lengths) / len(generated_lengths) if generated_lengths else 0.0
        ),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "overall_em_percent": overall["em_percent"],
        "id_em_percent": id_subset.get("em_percent"),
        "id_intent_accuracy": id_subset.get("id_intent_accuracy"),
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
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--model-id", default="student-eval")
    parser.add_argument("--dev-data", type=Path, default=DEFAULT_DEV_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--disable-fast-sdpa", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = generate_and_evaluate(args)
    except (StudentEvalError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("STUDENT_EVAL_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
