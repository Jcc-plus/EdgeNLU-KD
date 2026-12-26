#!/usr/bin/env python3
"""Prepare pre-tokenized Dev-32, Stress-100, and FP16 embedding table for 24L Ascend NPU eval.

Outputs to ``artifacts/step5/qwen_om_24l/eval_inputs/``:
  - ``dev32_inputs.json``: 32 stratified Dev samples (zero-shot ChatML token IDs +
    archived dev_05b_best_f16 raw output reference).
  - ``stress100_inputs.json``: 100 zero_shot_base stress prompts + 5 schema_switch_probes
    pre-tokenized from ``stress_prompts_ascend.json``.
  - ``token_embd_fp16.npy``: FP16 embedding table extracted directly from 05b_best_f16.gguf.

Strictly refuses any Locked Test path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from deploy_ascend310b.export_qwen25_static_kv_onnx import GGUFReader
from deploy_ascend310b.prepare_llama_stress_prompts import render_qwen25_chatml
from training.encoding import TEACHER_PROMPT_VERSION
from training.prompting import build_prompt_messages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_PATH = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"
DEFAULT_DEV_REF_PREDS = (
    PROJECT_ROOT
    / "artifacts"
    / "step4"
    / "dev_quant"
    / "step4_dev_quant"
    / "dev_05b_best_f16"
    / "predictions.jsonl"
)
DEFAULT_STRESS_PROMPTS = (
    PROJECT_ROOT / "artifacts" / "step5" / "benchmark" / "ascend_cpu" / "stress_prompts_ascend.json"
)
DEFAULT_TOKENIZER = (
    PROJECT_ROOT
    / "artifacts"
    / "step3"
    / "backup"
    / "student_05b_reverse_kl_kd_v1"
    / "final_adapter"
    / "tokenizer.json"
)
DEFAULT_GGUF = PROJECT_ROOT / "artifacts" / "step4" / "deploy" / "05b_best_f16.gguf"
DEFAULT_OUT_DIR = PROJECT_ROOT / "artifacts" / "step5" / "qwen_om_24l" / "eval_inputs"
MAX_PROMPT_TOKENS = 896  # leaves >= 128 tokens for generation inside max_kv_len=1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _assert_not_locked(path: Path) -> None:
    low = str(path).lower()
    if "locked" in low or path.name.lower() == "test.jsonl":
        raise ValueError(f"Refusing to read locked/test path: {path}")


def _pick_stratified_dev32(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically pick 32 Dev rows covering every subset and boundary intent."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        subset = str(row.get("subset") or "unknown")
        gold = row.get("gold")
        if isinstance(gold, dict) and gold.get("intent") in ("reject", "clarify"):
            key = str(gold["intent"])
        else:
            key = subset
        buckets[key].append(row)

    # Sort each bucket deterministically by sample_id.
    for key in buckets:
        buckets[key].sort(key=lambda r: str(r["sample_id"]))

    # Target quotas summing to 32 (capped by bucket availability).
    quotas = [
        ("id", 8),
        ("multi_turn", 6),
        ("asr", 6),
        ("ood", 4),
        ("reject", 4),
        ("clarify", 4),
    ]
    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for key, q in quotas:
        # Handle slight naming variants in edge_nlu_v1 subsets.
        cand = buckets.get(key) or []
        if not cand:
            for bkey, brows in sorted(buckets.items()):
                if key in bkey and bkey not in ("reject", "clarify"):
                    cand = brows
                    break
        for row in cand[:q]:
            sid = str(row["sample_id"])
            if sid not in picked_ids:
                picked.append(row)
                picked_ids.add(sid)

    # Top up to exactly 32 from remaining sorted rows if any bucket had fewer than quota.
    if len(picked) < 32:
        for row in sorted(rows, key=lambda r: str(r["sample_id"])):
            sid = str(row["sample_id"])
            if sid not in picked_ids:
                picked.append(row)
                picked_ids.add(sid)
                if len(picked) == 32:
                    break
    return picked


def _build_dev_bundle(
    rows: list[dict[str, Any]],
    ref_preds: dict[str, str],
    tok: Tokenizer,
    eos_token_ids: list[int],
    dev_path: Path,
    ref_preds_path: Path,
    tokenizer_path: Path,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    subset_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        sid = str(r["sample_id"])
        msgs = build_prompt_messages(r, ())
        prompt = render_qwen25_chatml(msgs)
        ids = [int(x) for x in tok.encode(prompt, add_special_tokens=False).ids]
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"Dev sample {sid} too long: {len(ids)} > {MAX_PROMPT_TOKENS}")
        subset_counts[str(r.get("subset"))] += 1
        items.append(
            {
                "sample_id": sid,
                "subset": r.get("subset"),
                "schema_id": r.get("schema_id") or "base",
                "prompt_version": TEACHER_PROMPT_VERSION,
                "prompt_tokens": len(ids),
                "input_ids": ids,
                "ref_f16_raw_output": ref_preds.get(sid, ""),
                "gold": r["gold"],
            }
        )
    token_counts = [x["prompt_tokens"] for x in items]
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_dev": str(dev_path),
        "source_dev_sha256": _sha256_file(dev_path),
        "source_ref_preds": str(ref_preds_path),
        "source_ref_preds_sha256": _sha256_file(ref_preds_path),
        "tokenizer_sha256": _sha256_file(tokenizer_path),
        "eos_token_ids": eos_token_ids,
        "count": len(items),
        "subset_counts": dict(sorted(subset_counts.items())),
        "min_tokens": min(token_counts),
        "mean_tokens": round(sum(token_counts) / len(token_counts), 2),
        "max_tokens": max(token_counts),
        "samples": items,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-path", type=Path, default=DEFAULT_DEV_PATH)
    ap.add_argument("--dev-ref-preds", type=Path, default=DEFAULT_DEV_REF_PREDS)
    ap.add_argument("--stress-prompts", type=Path, default=DEFAULT_STRESS_PROMPTS)
    ap.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--gguf-path", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--dev-all-only",
        action="store_true",
        help="Write only dev500_inputs.json for all Dev rows without modifying other files",
    )
    args = ap.parse_args()

    _assert_not_locked(args.dev_path)
    _assert_not_locked(args.dev_ref_preds)
    if not args.dev_all_only:
        _assert_not_locked(args.stress_prompts)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(args.tokenizer_path))
    im_end = tok.token_to_id("<|im_end|>")
    endoftext = tok.token_to_id("<|endoftext|>")
    assert im_end is not None and endoftext is not None, (
        f"Missing EOS tokens in tokenizer: im_end={im_end}, endoftext={endoftext}"
    )
    eos_token_ids = [int(im_end), int(endoftext)]

    # 1. Load Dev rows + archived FP16 GGUF reference outputs.
    dev_rows: list[dict[str, Any]] = []
    with args.dev_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") != "dev":
                raise ValueError(f"Non-dev row found: {r.get('sample_id')} split={r.get('split')}")
            dev_rows.append(r)

    ref_preds: dict[str, str] = {}
    with args.dev_ref_preds.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            ref_preds[str(r["sample_id"])] = str(r["raw_output"])

    if args.dev_all_only:
        dev500_out = _build_dev_bundle(
            dev_rows,
            ref_preds,
            tok,
            eos_token_ids,
            args.dev_path,
            args.dev_ref_preds,
            args.tokenizer_path,
        )
        dev500_path = args.out_dir / "dev500_inputs.json"
        dev500_path.write_text(
            json.dumps(dev500_out, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        summary = {
            "path": str(dev500_path),
            "count": dev500_out["count"],
            "subset_counts": dev500_out["subset_counts"],
            "tokens_min_mean_max": [
                dev500_out["min_tokens"],
                dev500_out["mean_tokens"],
                dev500_out["max_tokens"],
            ],
            "eos_token_ids": eos_token_ids,
            "sha256": _sha256_file(dev500_path),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    dev32_rows = _pick_stratified_dev32(dev_rows)
    dev32_out = _build_dev_bundle(
        dev32_rows,
        ref_preds,
        tok,
        eos_token_ids,
        args.dev_path,
        args.dev_ref_preds,
        args.tokenizer_path,
    )
    dev32_items = dev32_out["samples"]
    subset_counts = dev32_out["subset_counts"]
    dev32_path = args.out_dir / "dev32_inputs.json"
    dev32_path.write_text(
        json.dumps(dev32_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # 2. Pre-tokenize stress100 zero_shot_base + 5 schema_switch_probes.
    stress_bundle = json.loads(args.stress_prompts.read_text(encoding="utf-8"))
    zs_items: list[dict[str, Any]] = []
    for entry in stress_bundle["zero_shot_base"]:
        ids = [int(x) for x in tok.encode(entry["prompt"], add_special_tokens=False).ids]
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"Stress {entry['sample_id']} too long: {len(ids)}")
        zs_items.append(
            {
                "sample_id": entry["sample_id"],
                "schema_id": entry["schema_id"],
                "prompt_tokens": len(ids),
                "input_ids": ids,
            }
        )
    sw_items: list[dict[str, Any]] = []
    for entry in stress_bundle["schema_switch_probes"]:
        ids = [int(x) for x in tok.encode(entry["prompt"], add_special_tokens=False).ids]
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"Probe {entry['probe_name']} too long: {len(ids)}")
        sw_items.append(
            {
                "sample_id": entry["sample_id"],
                "probe_name": entry.get("probe_name"),
                "schema_id": entry["schema_id"],
                "expected_prefix_behavior": entry.get("expected_prefix_behavior"),
                "prompt_tokens": len(ids),
                "input_ids": ids,
            }
        )

    stress_out = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_stress_prompts": str(args.stress_prompts),
        "source_stress_prompts_sha256": _sha256_file(args.stress_prompts),
        "tokenizer_sha256": _sha256_file(args.tokenizer_path),
        "eos_token_ids": eos_token_ids,
        "zero_shot_base_count": len(zs_items),
        "min_tokens": min(x["prompt_tokens"] for x in zs_items),
        "max_tokens": max(x["prompt_tokens"] for x in zs_items),
        "mean_tokens": round(sum(x["prompt_tokens"] for x in zs_items) / len(zs_items), 2),
        "zero_shot_base": zs_items,
        "schema_switch_probes": sw_items,
    }
    stress_path = args.out_dir / "stress100_inputs.json"
    stress_path.write_text(
        json.dumps(stress_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # 3. Extract FP16 token_embd table directly from 05b_best_f16.gguf.
    reader = GGUFReader(args.gguf_path)
    emb = reader.read_tensor("token_embd.weight", as_dtype=np.float16)
    emb_path = args.out_dir / "token_embd_fp16.npy"
    np.save(emb_path, emb)

    summary = {
        "eos_token_ids": eos_token_ids,
        "dev32": {
            "path": str(dev32_path),
            "count": len(dev32_items),
            "subset_counts": dict(sorted(subset_counts.items())),
            "tokens_min_max": [dev32_out["min_tokens"], dev32_out["max_tokens"]],
            "sha256": _sha256_file(dev32_path),
        },
        "stress100": {
            "path": str(stress_path),
            "count": len(zs_items),
            "schema_switch_count": len(sw_items),
            "tokens_min_mean_max": [
                stress_out["min_tokens"],
                stress_out["mean_tokens"],
                stress_out["max_tokens"],
            ],
            "sha256": _sha256_file(stress_path),
        },
        "token_embd_fp16": {
            "path": str(emb_path),
            "shape": [int(x) for x in emb.shape],
            "dtype": str(emb.dtype),
            "bytes": emb_path.stat().st_size,
            "sha256": _sha256_file(emb_path),
        },
    }
    (args.out_dir / "eval_inputs_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
