#!/usr/bin/env python3
"""Step 7 chain B: NPU Prefill outputs + original S1 ONNX ORT 3-step greedy Decode."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from kv_decode_common import (
    EXPECTED_OUT_SHAPES,
    MODEL_INPUT_NAMES,
    MODEL_OUTPUT_NAMES,
    audit_pre_step_cache,
    build_decode_inputs,
    compare_tensors,
    finite_check,
    init_kv_cache,
    input_signature,
    kv_write_and_audit,
    logits_topk_stats,
    output_token_from_logits,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_ort(sess: ort.InferenceSession, inputs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float]:
    feed = {name: np.ascontiguousarray(inputs[name]) for name in MODEL_INPUT_NAMES}
    t0 = time.perf_counter()
    vals = sess.run(list(MODEL_OUTPUT_NAMES), feed)
    ms = (time.perf_counter() - t0) * 1000.0
    return {name: val for name, val in zip(MODEL_OUTPUT_NAMES, vals)}, ms


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    base = root / "artifacts" / "step5" / "qwen_om_poc"
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-onnx", type=Path, default=base / "qwen25_05b_l2_static_s1.onnx")
    ap.add_argument("--npu-prefill-npz", type=Path, required=True,
                    help="NPU board cycle prefill_outputs.npz (keys logits/new_k/new_v)")
    ap.add_argument("--ref-s64", type=Path, default=base / "ref_s64.npz")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    npu_prefill = np.load(args.npu_prefill_npz)
    npu_prefill_out = {name: np.ascontiguousarray(npu_prefill[name]) for name in MODEL_OUTPUT_NAMES}
    ref = np.load(args.ref_s64)
    prefill_inputs = {name: np.ascontiguousarray(ref[name]) for name in MODEL_INPUT_NAMES}
    assert int(prefill_inputs["last_idx"][0]) == 63
    assert npu_prefill_out["logits"].shape == EXPECTED_OUT_SHAPES["s64"]["logits"]
    assert npu_prefill_out["new_k"].shape == EXPECTED_OUT_SHAPES["s64"]["new_k"]
    assert npu_prefill_out["new_v"].shape == EXPECTED_OUT_SHAPES["s64"]["new_v"]
    assert all(np.isfinite(npu_prefill_out[n].astype(np.float32)).all() for n in MODEL_OUTPUT_NAMES)

    opts = ort.SessionOptions()
    t0 = time.perf_counter()
    s1 = ort.InferenceSession(str(args.s1_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    t_s1 = (time.perf_counter() - t0) * 1000.0

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "chain": "B: S64 matmulmean NPU Prefill + S1 original ONNX (ONNX Runtime) 3-step greedy Decode",
        "s1_onnx": str(args.s1_onnx),
        "npu_prefill_npz": str(args.npu_prefill_npz),
        "ref_s64": str(args.ref_s64),
        "ort_version": ort.__version__,
        "providers": s1.get_providers(),
        "session_load_ms": {"s1": round(t_s1, 3)},
        "prefill_input_signature": input_signature(prefill_inputs),
        "prefill_input_finite": finite_check(prefill_inputs),
        "npu_prefill_token": int(output_token_from_logits(npu_prefill_out["logits"])),
        "npu_prefill_topk": logits_topk_stats(npu_prefill_out["logits"]),
        "runs": [],
    }

    all_runs_npz: dict[str, np.ndarray] = {}
    expected_tokens = [58292, 144709, 119436, 87531]
    for run in range(args.runs):
        t_cycle = time.perf_counter()
        for name in MODEL_OUTPUT_NAMES:
            all_runs_npz[f"run{run}_prefill_{name}"] = npu_prefill_out[name]
        past_k, past_v = init_kv_cache()
        pre_k_before = past_k.copy()
        pre_v_before = past_v.copy()
        prefill_tok = output_token_from_logits(npu_prefill_out["logits"])
        prefill_audit = kv_write_and_audit(
            past_k, past_v, start=0, new_k=npu_prefill_out["new_k"], new_v=npu_prefill_out["new_v"],
            before_k=pre_k_before, before_v=pre_v_before,
        )
        past_valid_len = 64
        prefill_step = {
            "stage": "prefill",
            "source": "NPU board Prefill output loaded from host NPZ",
            "input_kind": "ref_s64 fixed 64-token prompt",
            "input_last_token": int(prefill_inputs["input_ids"][0, -1]),
            "input_token_count": 64,
            "output_token": int(prefill_tok),
            "topk": logits_topk_stats(npu_prefill_out["logits"]),
            "last_idx": int(prefill_inputs["last_idx"][0]),
            "past_valid_len_before": 0,
            "past_valid_len_after": past_valid_len,
            "position_range": [0, 63],
            "kv_audit": prefill_audit,
            "output_checks": {
                name: {
                    "shape": list(npu_prefill_out[name].shape),
                    "dtype": str(npu_prefill_out[name].dtype),
                    "finite": bool(np.isfinite(npu_prefill_out[name].astype(np.float32)).all()),
                    "expected_shape_match": tuple(npu_prefill_out[name].shape) == EXPECTED_OUT_SHAPES["s64"][name],
                }
                for name in MODEL_OUTPUT_NAMES
            },
        }
        steps = []
        decode1_inputs_snapshot: dict[str, np.ndarray] | None = None
        prev_token = prefill_tok
        decode_outputs_by_step: list[dict[str, np.ndarray]] = []
        for step in range(1, 4):
            position = past_valid_len
            pre_audit = audit_pre_step_cache(past_k, past_v, past_valid_len)
            inputs = build_decode_inputs(past_k, past_v, past_valid_len, prev_token)
            if step == 1:
                decode1_inputs_snapshot = {k: v.copy() for k, v in inputs.items()}
            before_k = past_k.copy()
            before_v = past_v.copy()
            out, exec_ms = run_ort(s1, inputs)
            out_token = output_token_from_logits(out["logits"])
            kv_audit = kv_write_and_audit(
                past_k, past_v, start=past_valid_len,
                new_k=out["new_k"], new_v=out["new_v"],
                before_k=before_k, before_v=before_v,
            )
            past_valid_len += 1
            decode_outputs_by_step.append(out)
            step_rec = {
                "stage": f"decode{step}",
                "input_token": int(prev_token),
                "output_token": int(out_token),
                "position": int(position),
                "past_valid_len_before": int(position),
                "past_valid_len_after": int(past_valid_len),
                "last_idx": 0,
                "topk": logits_topk_stats(out["logits"]),
                "execute_ms": round(exec_ms, 3),
                "pre_step_cache_audit": pre_audit,
                "kv_audit": kv_audit,
                "inputs_finite": finite_check(inputs),
                "input_signature": input_signature(inputs),
                "output_checks": {
                    name: {
                        "shape": list(out[name].shape),
                        "dtype": str(out[name].dtype),
                        "finite": bool(np.isfinite(out[name].astype(np.float32)).all()),
                        "expected_shape_match": tuple(out[name].shape) == EXPECTED_OUT_SHAPES["s1"][name],
                    }
                    for name in MODEL_OUTPUT_NAMES
                },
            }
            steps.append(step_rec)
            for name in MODEL_OUTPUT_NAMES:
                all_runs_npz[f"run{run}_decode{step}_{name}"] = out[name]
            prev_token = out_token

        assert decode1_inputs_snapshot is not None
        neg_inputs = {k: v.copy() for k, v in decode1_inputs_snapshot.items()}
        neg_inputs["past_k"] = np.zeros_like(neg_inputs["past_k"])
        neg_inputs["past_v"] = np.zeros_like(neg_inputs["past_v"])
        neg_out, neg_ms = run_ort(s1, neg_inputs)
        neg_tok = output_token_from_logits(neg_out["logits"])
        normal_d1 = decode_outputs_by_step[0]
        neg_control = {
            "description": "Decode1 input_ids/cos/sin/attention_mask/last_idx unchanged; only NPU prefill past_k/past_v zeroed",
            "input_token": int(decode1_inputs_snapshot["input_ids"][0, 0]),
            "position": 64,
            "last_idx": 0,
            "same_input_ids": bool(np.array_equal(neg_inputs["input_ids"], decode1_inputs_snapshot["input_ids"])),
            "same_cos": bool(np.array_equal(neg_inputs["cos"], decode1_inputs_snapshot["cos"])),
            "same_sin": bool(np.array_equal(neg_inputs["sin"], decode1_inputs_snapshot["sin"])),
            "same_attention_mask": bool(np.array_equal(neg_inputs["attention_mask"], decode1_inputs_snapshot["attention_mask"])),
            "same_last_idx": bool(np.array_equal(neg_inputs["last_idx"], decode1_inputs_snapshot["last_idx"])),
            "zeroed_past_k_all_zero": bool(np.count_nonzero(neg_inputs["past_k"]) == 0),
            "zeroed_past_v_all_zero": bool(np.count_nonzero(neg_inputs["past_v"]) == 0),
            "normal_output_token": int(output_token_from_logits(normal_d1["logits"])),
            "negative_output_token": int(neg_tok),
            "negative_topk": logits_topk_stats(neg_out["logits"]),
            "normal_vs_negative_logits": compare_tensors(normal_d1["logits"], neg_out["logits"], is_logits=True),
            "negative_vs_normal_tokens_differ": int(output_token_from_logits(normal_d1["logits"])) != int(neg_tok),
            "execute_ms": round(neg_ms, 3),
        }
        for name in MODEL_OUTPUT_NAMES:
            all_runs_npz[f"run{run}_negative_{name}"] = neg_out[name]
        all_runs_npz[f"run{run}_final_past_k"] = past_k
        all_runs_npz[f"run{run}_final_past_v"] = past_v
        tokens = [int(prefill_tok)] + [s["output_token"] for s in steps]
        report["runs"].append(
            {
                "run": run,
                "tokens": tokens,
                "expected_tokens": expected_tokens,
                "tokens_match_expected": tokens == expected_tokens,
                "total_ms": round((time.perf_counter() - t_cycle) * 1000.0, 3),
                "prefill": prefill_step,
                "decode_steps": steps,
                "negative_control": neg_control,
                "final_past_valid_len": int(past_valid_len),
                "all_outputs_finite": all(
                    prefill_step["output_checks"][n]["finite"] for n in MODEL_OUTPUT_NAMES
                )
                and all(
                    s["output_checks"][n]["finite"]
                    for s in steps
                    for n in MODEL_OUTPUT_NAMES
                ),
            }
        )

    stability = {}
    for stage in ["prefill", "decode1", "decode2", "decode3", "negative"]:
        for name in MODEL_OUTPUT_NAMES:
            base_arr = all_runs_npz[f"run0_{stage}_{name}"]
            diffs = [
                float(np.abs(base_arr.astype(np.float32) - all_runs_npz[f"run{run}_{stage}_{name}"].astype(np.float32)).max())
                for run in range(1, args.runs)
            ]
            stability[f"{stage}_{name}"] = {
                "max_abs_diff_vs_run0": diffs,
                "all_runs_bit_equal": all(
                    bool(np.array_equal(base_arr, all_runs_npz[f"run{run}_{stage}_{name}"]))
                    for run in range(1, args.runs)
                ),
            }
    report["stability"] = stability
    report["all_runs_tokens_match_expected"] = all(r["tokens_match_expected"] for r in report["runs"])
    (args.output_dir / "local_chain_B_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    np.savez(args.output_dir / "chain_B_outputs.npz", **all_runs_npz)
    print("CHAIN_B_OK", json.dumps({
        "tokens_per_run": [r["tokens"] for r in report["runs"]],
        "all_match_expected": report["all_runs_tokens_match_expected"],
        "negative_tokens": [r["negative_control"]["negative_output_token"] for r in report["runs"]],
        "negative_diff_max": [r["negative_control"]["normal_vs_negative_logits"]["max_abs"] for r in report["runs"]],
        "stability_all_bit_equal": all(v["all_runs_bit_equal"] for v in stability.values()),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())