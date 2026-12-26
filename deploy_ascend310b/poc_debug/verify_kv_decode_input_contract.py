#!/usr/bin/env python3
"""Verify Step 7 attention-mask contract, cross-chain non-KV input signatures, and greedy continuity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kv_decode_common import build_decode_inputs, init_kv_cache, make_attention_mask

BASE = Path(__file__).resolve().parents[2] / "artifacts" / "step5" / "qwen_om_poc" / "kv_decode_validation"


def main() -> int:
    mask_checks = {}
    pk, pv = init_kv_cache()
    for i, (pvl, tok) in enumerate(zip([64, 65, 66], [58292, 144709, 119436]), start=1):
        m = make_attention_mask(1, 1024, pvl)
        inp = build_decode_inputs(pk, pv, pvl, tok)
        mask_checks[f"decode{i}"] = {
            "past_valid_len": pvl, "input_token": tok,
            "mask_shape": list(m.shape), "mask_dtype": str(m.dtype),
            "history_slots_0_to_pvl_minus_1_zero": bool(np.all(m[..., :pvl].astype(np.float32) == 0.0)),
            "current_append_slot_1024_zero": bool(np.all(m[..., 1024].astype(np.float32) == 0.0)),
            "unused_slots_pvl_to_1023_masked_minus10000": bool(np.all(m[..., pvl:1024].astype(np.float32) == -10000.0)),
            "valid_positions_count": int(np.count_nonzero(m.astype(np.float32) == 0.0)),
            "expected_valid_count": pvl + 1,
            "last_idx": int(inp["last_idx"][0]), "input_ids": int(inp["input_ids"][0, 0]),
            "cos_shape": list(inp["cos"].shape), "sin_shape": list(inp["sin"].shape),
            "cos_finite": bool(np.isfinite(inp["cos"].astype(np.float32)).all()),
            "sin_finite": bool(np.isfinite(inp["sin"].astype(np.float32)).all()),
            "past_k_shape": list(inp["past_k"].shape), "past_k_dtype": str(inp["past_k"].dtype),
            "past_k_all_zero_before_write": bool(np.count_nonzero(inp["past_k"]) == 0),
            "past_v_all_zero_before_write": bool(np.count_nonzero(inp["past_v"]) == 0),
        }

    a = json.loads((BASE / "local_chain_A" / "local_chain_A_report.json").read_text())
    b = json.loads((BASE / "local_chain_B" / "local_chain_B_report.json").read_text())
    c = json.loads((BASE / "board_runs" / "board_report.json").read_text())
    sig_c = {s["stage"]: s["input_signature"] for s in c["cycles"][0]["steps"] if s["stage"] in ("decode1", "decode2", "decode3")}
    sig_a = {s["stage"]: s["input_signature"] for s in a["runs"][0]["decode_steps"]}
    sig_b = {s["stage"]: s["input_signature"] for s in b["runs"][0]["decode_steps"]}
    sig_checks = {}
    for st in ["decode1", "decode2", "decode3"]:
        sig_checks[st] = {
            "all_non_kv_hashes_equal_A_C": all(
                sig_a[st][k]["sha256"] == sig_c[st][k]["sha256"] for k in sig_a[st] if k not in ("past_k", "past_v")
            ),
            "all_non_kv_hashes_equal_B_C": all(
                sig_b[st][k]["sha256"] == sig_c[st][k]["sha256"] for k in sig_b[st] if k not in ("past_k", "past_v")
            ),
            "kv_tensors_differing_A_C": [k for k in ("past_k", "past_v") if sig_a[st][k]["sha256"] != sig_c[st][k]["sha256"]],
            "kv_tensors_differing_B_C": [k for k in ("past_k", "past_v") if sig_b[st][k]["sha256"] != sig_c[st][k]["sha256"]],
        }
    c_steps = c["cycles"][0]["steps"]
    continuity = []
    for st in ["decode1", "decode2", "decode3"]:
        s = next(x for x in c_steps if x["stage"] == st)
        continuity.append({
            "stage": st, "input_token": s["input_token"], "output_token": s["output_token"],
            "position": s["position"], "past_valid_len_before": s["past_valid_len_before"],
            "past_valid_len_after": s["past_valid_len_after"], "last_idx": s["last_idx"],
        })
    out = {
        "mask_contract_checks": mask_checks,
        "cross_chain_input_signature_checks": sig_checks,
        "board_C_greedy_continuity": continuity,
        "expected_tokens": [58292, 144709, 119436, 87531],
        "board_C_tokens": [s["output_token"] for s in c_steps[:4]],
        "all_mask_contract_ok": all(
            v["history_slots_0_to_pvl_minus_1_zero"] and v["current_append_slot_1024_zero"]
            and v["unused_slots_pvl_to_1023_masked_minus10000"] and v["last_idx"] == 0
            and v["valid_positions_count"] == v["expected_valid_count"]
            for v in mask_checks.values()
        ),
        "all_non_kv_inputs_equal_A_C": all(v["all_non_kv_hashes_equal_A_C"] for v in sig_checks.values()),
        "all_non_kv_inputs_equal_B_C": all(v["all_non_kv_hashes_equal_B_C"] for v in sig_checks.values()),
    }
    (BASE / "analysis" / "kv_decode_input_contract_checks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("CONTRACT_OK", json.dumps({
        "mask_ok": out["all_mask_contract_ok"],
        "A_C": out["all_non_kv_inputs_equal_A_C"],
        "B_C": out["all_non_kv_inputs_equal_B_C"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())