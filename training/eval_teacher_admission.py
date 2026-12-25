"""Run teacher Dev generation and check Step 2 admission gates against 0.5B baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.compare_runs import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_SEED,
    compare_per_sample,
    load_per_sample,
)
from eval.eval_nlu import run_evaluation
from training.encoding import TEACHER_PROMPT_VERSION, render_zero_shot_prompt

DEFAULT_MIN_ID_EM_GAIN_PP = 5.0
DEFAULT_MAX_P_VALUE = 0.05


class AdmissionError(RuntimeError):
    """Raised when inputs or admission prerequisites are invalid."""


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
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise AdmissionError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise AdmissionError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    if not rows:
        raise AdmissionError("dev data is empty")
    non_dev = [row.get("sample_id") for row in rows if row.get("split") != "dev"]
    if non_dev:
        raise AdmissionError(
            f"teacher admission is restricted to Dev; found non-dev: {non_dev[:5]}"
        )
    return rows[:limit] if limit is not None else rows


def _load_existing_predictions(path: Path, *, expected_model_id: str) -> dict[str, str]:
    if not path.is_file():
        return {}
    predictions: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model_id") != expected_model_id:
            raise AdmissionError(f"existing prediction model_id mismatch in {path}")
        if row.get("prompt_version") != TEACHER_PROMPT_VERSION:
            raise AdmissionError(f"existing prediction prompt_version mismatch in {path}")
        predictions[str(row["sample_id"])] = str(row["raw_output"])
    return predictions


def _generate_dev_predictions(
    *,
    model_path: Path,
    adapter_path: Path,
    model_id: str,
    dev_path: Path,
    output_dir: Path,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None,
    resume: bool,
) -> dict[str, Any]:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise AdmissionError("CUDA is unavailable")
    rows = _load_dev_rows(dev_path, limit=limit)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    existing = (
        _load_existing_predictions(predictions_path, expected_model_id=model_id) if resume else {}
    )
    if not resume and predictions_path.exists():
        predictions_path.unlink()

    started_utc = datetime.now(UTC).isoformat()
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
    model.eval()

    rendered: dict[str, str] = {}
    prompt_lengths: list[int] = []
    pending_rows = [row for row in rows if row["sample_id"] not in existing]
    for row in pending_rows:
        prompt = render_zero_shot_prompt(tokenizer, row)
        rendered[row["sample_id"]] = prompt
        prompt_lengths.append(len(tokenizer(prompt, add_special_tokens=False).input_ids))

    started = time.perf_counter()
    generated_lengths: list[int] = []
    with predictions_path.open("a", encoding="utf-8", newline="\n") as handle:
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
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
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
                            "model_id": model_id,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
                handle.flush()
            done = min(len(rows), len(existing) + offset + len(batch_rows))
            print(f"PROGRESS {done}/{len(rows)}", flush=True)

    elapsed = time.perf_counter() - started
    run_config = {
        "schema_version": 1,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "prompt_version": TEACHER_PROMPT_VERSION,
        "model_id": model_id,
        "model_path": str(model_path),
        "adapter_path": str(adapter_path),
        "adapter_config_sha256": (
            _sha256_file(adapter_path / "adapter_config.json")
            if (adapter_path / "adapter_config.json").is_file()
            else None
        ),
        "dev_data": str(dev_path),
        "dev_sha256": _sha256_file(dev_path),
        "evaluated_rows": len(rows),
        "generated_this_run": len(pending_rows),
        "resumed_rows": len(existing),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    stats = {
        "generated_this_run": len(pending_rows),
        "elapsed_seconds": elapsed,
        "requests_per_second": len(pending_rows) / elapsed if elapsed > 0 else None,
        "prompt_tokens": {
            "min": min(prompt_lengths, default=None),
            "max": max(prompt_lengths, default=None),
            "mean": sum(prompt_lengths) / len(prompt_lengths) if prompt_lengths else None,
        },
        "generated_tokens": {
            "min": min(generated_lengths, default=None),
            "max": max(generated_lengths, default=None),
            "mean": sum(generated_lengths) / len(generated_lengths) if generated_lengths else None,
        },
    }
    _write_json(output_dir / "run_config.json", run_config)
    _write_json(output_dir / "generation_stats.json", stats)
    return {"run_config": run_config, "stats": stats}


def evaluate_admission(
    *,
    dev_path: Path,
    teacher_predictions_path: Path,
    baseline_report_path: Path,
    baseline_per_sample_path: Path,
    output_dir: Path,
    teacher_adapter_path: Path | None = None,
    min_id_em_gain_pp: float = DEFAULT_MIN_ID_EM_GAIN_PP,
    max_p_value: float = DEFAULT_MAX_P_VALUE,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate teacher predictions and compute the 3 frozen Step 2 admission gates."""

    eval_report, per_sample_rows = run_evaluation(
        dev_path,
        teacher_predictions_path,
        missing_policy="fail",
    )
    _write_json(output_dir / "eval_report.json", eval_report)
    _write_jsonl(output_dir / "per_sample.jsonl", per_sample_rows)

    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    teacher_per_sample = load_per_sample(output_dir / "per_sample.jsonl")
    baseline_per_sample = load_per_sample(baseline_per_sample_path)
    paired = compare_per_sample(
        teacher_per_sample,
        baseline_per_sample,
        resamples=resamples,
        seed=seed,
    )

    teacher_id_em_pp = float(eval_report["by_subset"]["id"]["em_percent"])
    baseline_id_em_pp = float(baseline_report["by_subset"]["id"]["em_percent"])
    id_em_gain_pp = teacher_id_em_pp - baseline_id_em_pp

    teacher_overall_em_pp = float(eval_report["overall"]["em_percent"])
    baseline_overall_em_pp = float(baseline_report["overall"]["em_percent"])
    overall_em_gain_pp = teacher_overall_em_pp - baseline_overall_em_pp
    mcnemar_p = float(paired["mcnemar_exact_two_sided_p"])

    gates = {
        "id_em_gain_ge_5pp": {
            "passed": id_em_gain_pp >= min_id_em_gain_pp,
            "teacher_id_em_percent": teacher_id_em_pp,
            "baseline_id_em_percent": baseline_id_em_pp,
            "delta_pp": id_em_gain_pp,
            "threshold_pp": min_id_em_gain_pp,
        },
        "overall_em_higher": {
            "passed": overall_em_gain_pp > 0.0,
            "teacher_overall_em_percent": teacher_overall_em_pp,
            "baseline_overall_em_percent": baseline_overall_em_pp,
            "delta_pp": overall_em_gain_pp,
        },
        "mcnemar_p_lt_005": {
            "passed": mcnemar_p < max_p_value,
            "mcnemar_exact_two_sided_p": mcnemar_p,
            "threshold_p": max_p_value,
            "b_teacher_only_correct": paired["b"],
            "c_baseline_only_correct": paired["c"],
        },
    }
    admitted = all(item["passed"] for item in gates.values())
    admission_report = {
        "schema_version": 1,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "prompt_version": TEACHER_PROMPT_VERSION,
        "dev_data": str(dev_path),
        "dev_sha256": _sha256_file(dev_path),
        "teacher_predictions": str(teacher_predictions_path),
        "teacher_predictions_sha256": _sha256_file(teacher_predictions_path),
        "teacher_adapter_path": str(teacher_adapter_path) if teacher_adapter_path else None,
        "teacher_adapter_config_sha256": (
            _sha256_file(teacher_adapter_path / "adapter_config.json")
            if teacher_adapter_path and (teacher_adapter_path / "adapter_config.json").is_file()
            else None
        ),
        "baseline_report": str(baseline_report_path),
        "baseline_per_sample": str(baseline_per_sample_path),
        "admitted": admitted,
        "gates": gates,
        "paired_comparison": paired,
        "teacher_summary": {
            "overall_em_percent": teacher_overall_em_pp,
            "id_em_percent": teacher_id_em_pp,
            "slot_micro_f1": eval_report["overall"]["slot_micro"]["f1"],
            "json_parse_success_rate": eval_report["overall"]["json_parse_success_rate"],
            "schema_valid_rate": eval_report["overall"]["schema_valid_rate"],
        },
    }
    _write_json(output_dir / "admission_report.json", admission_report)
    return admission_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--model-id", default="Qwen2.5-7B-teacher-lora")
    parser.add_argument("--dev-data", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--baseline-per-sample", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--predictions-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.evaluate_only:
            pred_path = args.predictions_path or (args.output_dir / "predictions.jsonl")
        else:
            if args.model_path is None or args.adapter_path is None:
                raise AdmissionError(
                    "--model-path and --adapter-path are required unless --evaluate-only"
                )
            _generate_dev_predictions(
                model_path=args.model_path,
                adapter_path=args.adapter_path,
                model_id=args.model_id,
                dev_path=args.dev_data,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                limit=args.limit,
                resume=args.resume,
            )
            pred_path = args.output_dir / "predictions.jsonl"

        report = evaluate_admission(
            dev_path=args.dev_data,
            teacher_predictions_path=pred_path,
            baseline_report_path=args.baseline_report,
            baseline_per_sample_path=args.baseline_per_sample,
            output_dir=args.output_dir,
            teacher_adapter_path=args.adapter_path,
            resamples=args.resamples,
            seed=args.seed,
        )
    except (AdmissionError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
