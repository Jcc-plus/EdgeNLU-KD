"""Merge a winning LoRA adapter into standalone HF weights in FP32, save BF16, and verify parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.encoding import render_zero_shot_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dev_subset(path: Path, n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "dev":
                raise ValueError(f"parity check requires Dev split, got {row.get('split')!r}")
            rows.append(row)
            if len(rows) >= n:
                break
    return rows


def _greedy_outputs(model: Any, tokenizer: Any, rows: list[dict[str, Any]]) -> list[str]:
    import torch

    texts = [render_zero_shot_prompt(tokenizer, row) for row in rows]
    encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=128,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)


def merge_and_verify(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (args.adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json missing in {args.adapter_path}")

    started_utc = datetime.now(UTC).isoformat()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Merge strictly in FP32 to avoid BF16 matmul rounding during W + (alpha/r) B @ A.
    print(f"Loading base model in FP32 from {args.model_path} ...", flush=True)
    base_fp32 = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_fp32 = PeftModel.from_pretrained(base_fp32, str(args.adapter_path), is_trainable=False)
    merged_fp32 = peft_fp32.merge_and_unload()
    merged_bf16 = merged_fp32.to(torch.bfloat16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_bf16.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))
    del peft_fp32, merged_fp32, base_fp32, merged_bf16

    parity: dict[str, Any] = {"checked": False}
    if not args.skip_parity and torch.cuda.is_available():
        from training.fast_attention import enable_fast_gqa_sdpa

        enable_fast_gqa_sdpa()
        dev_rows = _load_dev_subset(args.dev_data, args.parity_samples)
        # Unmerged reference
        ref_base = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        ref_model = PeftModel.from_pretrained(ref_base, str(args.adapter_path), is_trainable=False)
        ref_model.eval()
        ref_outputs = _greedy_outputs(ref_model, tokenizer, dev_rows)
        del ref_model, ref_base
        torch.cuda.empty_cache()

        # Reloaded merged model
        m_model = AutoModelForCausalLM.from_pretrained(
            args.output_dir,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        m_model.eval()
        merged_outputs = _greedy_outputs(m_model, tokenizer, dev_rows)
        del m_model
        torch.cuda.empty_cache()

        matches = sum(a == b for a, b in zip(ref_outputs, merged_outputs, strict=True))
        mismatches = [
            {"sample_id": row["sample_id"], "unmerged": a, "merged": b}
            for row, a, b in zip(dev_rows, ref_outputs, merged_outputs, strict=True)
            if a != b
        ]
        parity = {
            "checked": True,
            "samples": len(dev_rows),
            "exact_matches": matches,
            "match_rate": matches / len(dev_rows) if dev_rows else 0.0,
            "mismatches": mismatches,
        }

    saved_files = sorted(
        p
        for p in args.output_dir.iterdir()
        if p.is_file() and p.suffix in (".safetensors", ".json")
    )
    report = {
        "schema_version": 1,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "base_model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path),
        "adapter_model_sha256": _sha256_file(args.adapter_path / "adapter_model.safetensors"),
        "output_dir": str(args.output_dir),
        "merge_dtype": "float32",
        "saved_dtype": "bfloat16",
        "saved_files_sha256": {p.name: _sha256_file(p) for p in saved_files},
        "saved_total_bytes": sum(p.stat().st_size for p in saved_files),
        "parity": parity,
    }
    (args.output_dir / "merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dev-data", type=Path, default=DEFAULT_DEV_DATA)
    parser.add_argument("--parity-samples", type=int, default=16)
    parser.add_argument("--skip-parity", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = merge_and_verify(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("MERGE_REPORT " + json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
