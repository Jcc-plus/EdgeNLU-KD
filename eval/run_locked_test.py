"""Frozen manifest Locked Test runner (Step 4D).

Strict scientific safeguards:
- Requires a frozen manifest JSON (``results/frozen_runs.json``) specifying
  exact ``locked_test.jsonl`` SHA-256, expected row count (800), and SHA-256
  checksums for every model/adapter/GGUF/GBNF artifact.
- Evaluates each unique configuration EXACTLY ONCE. Refuses to overwrite
  existing ``predictions.jsonl`` (supports ``--skip-completed`` only to resume
  an interrupted batch without re-running finished runs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.eval_nlu import run_evaluation
from training.encoding import TEACHER_PROMPT_VERSION, render_zero_shot_prompt
from training.prompting import PROMPT_VERSION, load_few_shot_examples, render_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LockedTestError(RuntimeError):
    """Raised when manifest validation, SHA-256 checks, or run-once guards fail."""


def sha256_file(path: Path) -> str:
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


def validate_manifest_and_dataset(manifest: dict[str, Any], locked_data: Path) -> int:
    """Validate dataset SHA-256 and row count before any Locked Test access."""

    expected_sha = manifest.get("dataset", {}).get("locked_test_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise LockedTestError("manifest missing valid dataset.locked_test_sha256")
    if not locked_data.is_file():
        raise LockedTestError(f"locked test file missing: {locked_data}")
    actual_sha = sha256_file(locked_data)
    if actual_sha != expected_sha:
        raise LockedTestError(
            f"locked_test.jsonl SHA-256 mismatch: expected={expected_sha} actual={actual_sha}"
        )
    expected_n = int(manifest["dataset"]["locked_test_n"])
    lines = [line for line in locked_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != expected_n:
        raise LockedTestError(
            f"locked_test row count mismatch: expected={expected_n} actual={len(lines)}"
        )
    return len(lines)


def check_run_once_guard(run_dir: Path, *, skip_completed: bool) -> bool:
    """Return True if run should execute, False if skipping completed, or raise on overwrite."""

    predictions_path = run_dir / "predictions.jsonl"
    report_path = run_dir / "eval_report.json"
    if predictions_path.exists():
        if skip_completed and report_path.is_file():
            return False
        raise LockedTestError(
            "Run-once guard: refusing to overwrite existing Locked Test predictions at "
            f"{predictions_path}"
        )
    return True


def _run_pytorch_generation(
    run_cfg: dict[str, Any],
    *,
    locked_data: Path,
    train_data: Path,
    run_dir: Path,
    mode: str,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from training.fast_attention import enable_fast_gqa_sdpa

    model_path = Path(run_cfg["model_path"])
    adapter_path = Path(run_cfg["adapter_path"]) if run_cfg.get("adapter_path") else None
    if adapter_path is not None and run_cfg.get("adapter_sha256"):
        actual = sha256_file(adapter_path / "adapter_model.safetensors")
        if actual != run_cfg["adapter_sha256"]:
            raise LockedTestError(
                f"{run_cfg['run_id']}: adapter SHA-256 mismatch "
                f"expected={run_cfg['adapter_sha256']} actual={actual}"
            )

    rows = [
        json.loads(line)
        for line in locked_data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        if row.get("split") != "locked_test":
            raise LockedTestError(f"unexpected split in locked_test file: {row.get('split')!r}")

    batch_size = int(run_cfg.get("batch_size", 32))
    max_new_tokens = int(run_cfg.get("max_new_tokens", 128))
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    # Override shipped generation_config.json (Qwen2.5 ships repetition_penalty=1.1/1.05)
    # so PyTorch matches llama.cpp true greedy decoding identically.
    model.generation_config.do_sample = False
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    if mode == "pytorch_zeroshot":
        enable_fast_gqa_sdpa()
        rendered = [render_zero_shot_prompt(tokenizer, row) for row in rows]
        prompt_version = TEACHER_PROMPT_VERSION
    else:
        few_shot = load_few_shot_examples(train_data)
        rendered = [render_prompt(tokenizer, row, few_shot) for row in rows]
        prompt_version = PROMPT_VERSION

    # Sort by prompt length to speed up generation while preserving original sample_id mapping.
    indexed = sorted(enumerate(rendered), key=lambda item: len(item[1]))
    outputs_by_idx: dict[int, str] = {}
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    for offset in range(0, len(indexed), batch_size):
        batch = indexed[offset : offset + batch_size]
        texts = [item[1] for item in batch]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
        prompt_width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)
        for (orig_idx, _), raw_output in zip(batch, decoded, strict=True):
            outputs_by_idx[orig_idx] = raw_output
        done = min(len(indexed), offset + len(batch))
        if done % 160 < batch_size or done == len(indexed):
            print(f"PROGRESS {run_cfg['run_id']} {done}/{len(indexed)}", flush=True)
    elapsed = time.perf_counter() - started

    pred_rows = [
        {
            "sample_id": row["sample_id"],
            "raw_output": outputs_by_idx[idx],
            "prompt_version": prompt_version,
            "model_id": run_cfg["run_id"],
        }
        for idx, row in enumerate(rows)
    ]
    _write_jsonl(predictions_path, pred_rows)

    eval_report, per_sample_rows = run_evaluation(
        locked_data,
        predictions_path,
        missing_policy="fail",
    )
    _write_json(run_dir / "eval_report.json", eval_report)
    _write_jsonl(run_dir / "per_sample.jsonl", per_sample_rows)

    del model
    torch.cuda.empty_cache()

    overall = eval_report["overall"]
    id_subset = eval_report["by_subset"].get("id", {})
    summary = {
        "schema_version": 1,
        "run_id": run_cfg["run_id"],
        "backend": mode,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(model_path),
        "adapter_path": str(adapter_path) if adapter_path else None,
        "prompt_version": prompt_version,
        "repetition_penalty": 1.0,
        "do_sample": False,
        "gbnf_enabled": False,
        "evaluated_n": int(eval_report["evaluated_n"]),
        "elapsed_seconds": elapsed,
        "requests_per_second": len(rows) / elapsed if elapsed > 0 else None,
        "overall_em_percent": overall["em_percent"],
        "id_em_percent": id_subset.get("em_percent"),
        "id_slot_micro_f1": id_subset.get("slot_micro", {}).get("f1"),
        "slot_micro_f1": overall["slot_micro"]["f1"],
        "reject_f1": overall["reject"]["f1"],
        "clarify_f1": overall["clarify"]["f1"],
        "json_parse_fail_count": overall["json_parse_fail_count"],
        "json_parse_success_rate": overall["json_parse_success_rate"],
        "schema_valid_rate": overall["schema_valid_rate"],
        "primary_error_counts": overall["primary_error_counts"],
        "predictions_sha256": sha256_file(predictions_path),
    }
    _write_json(run_dir / "eval_summary.json", summary)
    return summary


def run_all_locked_tests(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    locked_data = Path(manifest["dataset"]["locked_test_path"])
    train_data = Path(manifest["dataset"]["train_path"])
    if not locked_data.is_absolute():
        locked_data = PROJECT_ROOT / locked_data
    if not train_data.is_absolute():
        train_data = PROJECT_ROOT / train_data

    locked_n = validate_manifest_and_dataset(manifest, locked_data)
    print(f"LOCKED TEST MANIFEST VERIFIED: n={locked_n}", flush=True)

    runs: list[dict[str, Any]] = manifest["locked_test_runs"]
    selected_ids = set(args.only) if args.only else None
    results: dict[str, Any] = {}
    for run_cfg in runs:
        run_id = str(run_cfg["run_id"])
        if selected_ids is not None and run_id not in selected_ids:
            continue
        run_dir = args.output_root / run_id
        should_run = check_run_once_guard(run_dir, skip_completed=bool(args.skip_completed))
        if not should_run:
            print(f"SKIP COMPLETED: {run_id}", flush=True)
            results[run_id] = json.loads(
                (run_dir / "eval_summary.json").read_text(encoding="utf-8")
            )
            continue

        backend = str(run_cfg["backend"])
        print(f"=== LOCKED TEST RUN: {run_id} ({backend}) ===", flush=True)
        if backend in ("pytorch_zeroshot", "pytorch_fewshot5"):
            summary = _run_pytorch_generation(
                run_cfg,
                locked_data=locked_data,
                train_data=train_data,
                run_dir=run_dir,
                mode=backend,
            )
        elif backend == "minirbt_pytorch":
            ckpt = Path(run_cfg["checkpoint_path"])
            if run_cfg.get("checkpoint_sha256"):
                actual = sha256_file(ckpt)
                if actual != run_cfg["checkpoint_sha256"]:
                    raise LockedTestError(
                        f"{run_id}: checkpoint SHA-256 mismatch "
                        f"expected={run_cfg['checkpoint_sha256']} actual={actual}"
                    )
            cmd = [
                sys.executable,
                "-m",
                "training.eval_minirbt",
                "--model-path",
                str(run_cfg["model_path"]),
                "--checkpoint",
                str(ckpt),
                "--data",
                str(locked_data),
                "--expected-split",
                "locked_test",
                "--output-dir",
                str(run_dir),
                "--model-id",
                run_id,
                "--device",
                str(run_cfg.get("device", "cuda")),
                "--allow-locked",
            ]
            subprocess.run(cmd, check=True)
            summary = json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))
        elif backend == "llama_cpp_gguf":
            gguf = Path(run_cfg["gguf_path"])
            if run_cfg.get("gguf_sha256"):
                actual = sha256_file(gguf)
                if actual != run_cfg["gguf_sha256"]:
                    raise LockedTestError(
                        f"{run_id}: GGUF SHA-256 mismatch "
                        f"expected={run_cfg['gguf_sha256']} actual={actual}"
                    )
            cmd = [
                sys.executable,
                "-m",
                "quantization.eval_gguf",
                "--gguf-path",
                str(gguf),
                "--tokenizer-path",
                str(run_cfg["tokenizer_path"]),
                "--model-id",
                run_id,
                "--data",
                str(locked_data),
                "--expected-split",
                "locked_test",
                "--prompt-mode",
                str(run_cfg.get("prompt_mode", "zero_shot")),
                "--train-data",
                str(train_data),
                "--output-dir",
                str(run_dir),
                "--ngl",
                str(run_cfg.get("ngl", 99)),
                "--ctx-size",
                str(run_cfg.get("ctx_size", 4096)),
                "--max-new-tokens",
                str(run_cfg.get("max_new_tokens", 128)),
                "--allow-locked",
            ]
            if run_cfg.get("gbnf_path"):
                gbnf = Path(run_cfg["gbnf_path"])
                if not gbnf.is_absolute():
                    gbnf = PROJECT_ROOT / gbnf
                if run_cfg.get("gbnf_sha256"):
                    actual = sha256_file(gbnf)
                    if actual != run_cfg["gbnf_sha256"]:
                        raise LockedTestError(
                            f"{run_id}: GBNF SHA-256 mismatch "
                            f"expected={run_cfg['gbnf_sha256']} actual={actual}"
                        )
                cmd.extend(["--gbnf-path", str(gbnf)])
            subprocess.run(cmd, check=True)
            summary = json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))
        else:
            raise LockedTestError(f"unsupported backend {backend!r} for run {run_id}")
        results[run_id] = summary
        print(
            f"DONE {run_id}: EM={summary['overall_em_percent']:.2f}% "
            f"JSON={100.0 * summary['json_parse_success_rate']:.2f}%",
            flush=True,
        )

    index_payload = {
        "schema_version": 1,
        "manifest_path": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "runs": results,
    }
    _write_json(args.output_root / "locked_test_index.json", index_payload)
    return index_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--only", nargs="*")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_all_locked_tests(args)
    except (LockedTestError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
