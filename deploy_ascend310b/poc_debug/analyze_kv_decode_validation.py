#!/usr/bin/env python3
"""Step 7 analysis: compare chains A/B/C, negative controls, board KV audits, memory and timings."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from kv_decode_common import (
    MODEL_OUTPUT_NAMES,
    compare_tensors,
    finite_check,
    input_signature,
)

BASE = Path(__file__).resolve().parents[2] / "artifacts" / "step5" / "qwen_om_poc" / "kv_decode_validation"
STAGES = ["prefill", "decode1", "decode2", "decode3", "negative"]
EXPECTED_TOKENS = [58292, 144709, 119436, 87531]
SNAPSHOT_ORDER = [
    "start_cycle",
    "after_load_s64",
    "after_prefill",
    "after_unload_s64",
    "after_load_s1",
    "after_decode1",
    "after_decode2",
    "after_decode3",
    "after_negative",
    "after_unload_s1",
]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def normalize_topk(topk: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for i, item in enumerate(topk["top5"], start=1):
        out[f"top{i}_token"] = int(item["token"])
        out[f"top{i}_score"] = float(item["score"])
    return out


def load_ab_chain(prefix: str, report_path: Path, npz_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)
    runs = []
    for run_idx, r in enumerate(report["runs"]):
        stages: dict[str, dict[str, Any]] = {}
        # Prefill
        p = r["prefill"]
        stages["prefill"] = {
            "meta": {
                "stage": "prefill",
                "input_token": int(p["input_last_token"]),
                "input_token_count": int(p["input_token_count"]),
                "output_token": int(p["output_token"]),
                "position": "0-63",
                "past_valid_len_before": int(p["past_valid_len_before"]),
                "past_valid_len_after": int(p["past_valid_len_after"]),
                "last_idx": int(p["last_idx"]),
                "topk": p["topk"],
                "execute_ms": p.get("execute_ms"),
                "kv_audit": p.get("kv_audit"),
                "output_checks": p.get("output_checks"),
            },
            "outputs": {name: npz[f"run{run_idx}_prefill_{name}"] for name in MODEL_OUTPUT_NAMES},
        }
        # Decode steps
        for step_idx, s in enumerate(r["decode_steps"], start=1):
            st = f"decode{step_idx}"
            stages[st] = {
                "meta": {
                    "stage": st,
                    "input_token": int(s["input_token"]),
                    "output_token": int(s["output_token"]),
                    "position": int(s["position"]),
                    "past_valid_len_before": int(s["past_valid_len_before"]),
                    "past_valid_len_after": int(s["past_valid_len_after"]),
                    "last_idx": int(s["last_idx"]),
                    "topk": s["topk"],
                    "execute_ms": s.get("execute_ms"),
                    "kv_audit": s.get("kv_audit"),
                    "pre_step_cache_audit": s.get("pre_step_cache_audit"),
                    "input_signature": s.get("input_signature"),
                    "inputs_finite": s.get("inputs_finite"),
                    "output_checks": s.get("output_checks"),
                },
                "outputs": {name: npz[f"run{run_idx}_{st}_{name}"] for name in MODEL_OUTPUT_NAMES},
            }
        n = r["negative_control"]
        stages["negative"] = {
            "meta": {
                "stage": "negative",
                "input_token": int(n["input_token"]),
                "output_token": int(n["negative_output_token"]),
                "normal_output_token": int(n["normal_output_token"]),
                "position": int(n["position"]),
                "last_idx": int(n["last_idx"]),
                "topk": n["negative_topk"],
                "execute_ms": n.get("execute_ms"),
                "negative_meta": {k: n[k] for k in [
                    "same_input_ids", "same_cos", "same_sin", "same_attention_mask",
                    "same_last_idx", "zeroed_past_k_all_zero", "zeroed_past_v_all_zero",
                ]},
                "normal_vs_negative_logits": n.get("normal_vs_negative_logits"),
            },
            "outputs": {name: npz[f"run{run_idx}_negative_{name}"] for name in MODEL_OUTPUT_NAMES},
        }
        runs.append({
            "run": run_idx,
            "stages": stages,
            "tokens": [int(x) for x in r["tokens"]],
            "tokens_match_expected": bool(r["tokens_match_expected"]),
            "final_past_k": npz[f"run{run_idx}_final_past_k"],
            "final_past_v": npz[f"run{run_idx}_final_past_v"],
            "final_past_valid_len": int(r.get("final_past_valid_len", 67)),
            "all_outputs_finite": bool(r.get("all_outputs_finite", True)),
        })
    return {
        "name": prefix,
        "report": report,
        "runs": runs,
    }


def load_board_chain() -> dict[str, Any]:
    bdir = BASE / "board_runs"
    report = json.loads((bdir / "board_report.json").read_text(encoding="utf-8"))
    runs = []
    for cycle_idx, c in enumerate(report["cycles"]):
        cdir = bdir / f"cycle{cycle_idx}"
        stages: dict[str, dict[str, Any]] = {}
        tokens = []
        for s in c["steps"]:
            raw_stage = s["stage"]
            if raw_stage == "prefill":
                st = "prefill"
                outputs = {name: np.load(cdir / "prefill_outputs.npz")[name] for name in MODEL_OUTPUT_NAMES}
                topk = s["topk"]
                tokens.append(int(s["output_token"]))
                meta = {
                    "stage": "prefill",
                    "input_token": int(s["input_last_token"]),
                    "input_token_count": int(s["input_token_count"]),
                    "output_token": int(s["output_token"]),
                    "position": "0-63",
                    "past_valid_len_before": int(s["past_valid_len_before"]),
                    "past_valid_len_after": int(s["past_valid_len_after"]),
                    "last_idx": int(s["last_idx"]),
                    "topk": topk,
                    "execute_ms": s["transfer"].get("execute_ms"),
                    "kv_audit": s.get("kv_audit"),
                    "initial_cache_all_zero": s.get("initial_cache_all_zero"),
                    "inputs_finite": s.get("inputs_finite"),
                    "transfer": s.get("transfer"),
                }
            elif raw_stage.startswith("decode"):
                st = raw_stage
                outputs = {name: np.load(cdir / f"{st}_outputs.npz")[name] for name in MODEL_OUTPUT_NAMES}
                tokens.append(int(s["output_token"]))
                meta = {
                    "stage": st,
                    "input_token": int(s["input_token"]),
                    "output_token": int(s["output_token"]),
                    "position": int(s["position"]),
                    "past_valid_len_before": int(s["past_valid_len_before"]),
                    "past_valid_len_after": int(s["past_valid_len_after"]),
                    "last_idx": int(s["last_idx"]),
                    "topk": s["topk"],
                    "execute_ms": s["transfer"].get("execute_ms"),
                    "kv_audit": s.get("kv_audit"),
                    "pre_step_cache_audit": s.get("pre_step_cache_audit"),
                    "input_signature": s.get("input_signature"),
                    "inputs_finite": s.get("inputs_finite"),
                    "transfer": s.get("transfer"),
                }
            elif raw_stage.startswith("negative"):
                st = "negative"
                outputs = {name: np.load(cdir / "negative_outputs.npz")[name] for name in MODEL_OUTPUT_NAMES}
                meta = {
                    "stage": "negative",
                    "input_token": int(s["input_token"]),
                    "output_token": int(s["negative_output_token"]),
                    "normal_output_token": int(s["normal_decode1_output_token"]),
                    "position": int(s["position"]),
                    "last_idx": int(s["last_idx"]),
                    "topk": s["topk"],
                    "execute_ms": s["transfer"].get("execute_ms"),
                    "negative_meta": {k: s[k] for k in [
                        "same_input_ids", "same_cos", "same_sin", "same_attention_mask",
                        "same_last_idx", "zeroed_past_k_all_zero", "zeroed_past_v_all_zero",
                        "inputs_finite", "outputs_finite",
                    ]},
                    "transfer": s.get("transfer"),
                }
            else:
                continue
            stages[st] = {"meta": meta, "outputs": outputs}
        fkv = np.load(cdir / "final_kv_cache.npz")
        runs.append({
            "run": cycle_idx,
            "stages": stages,
            "tokens": tokens,
            "tokens_match_expected": tokens == EXPECTED_TOKENS,
            "final_past_k": fkv["past_k"],
            "final_past_v": fkv["past_v"],
            "final_past_valid_len": int(fkv["past_valid_len"][0]),
            "final_kv_report": c["final_kv"],
            "all_outputs_finite": all(
                stages[st]["outputs"][name].dtype == np.float16
                and bool(np.isfinite(stages[st]["outputs"][name].astype(np.float32)).all())
                for st in STAGES for name in MODEL_OUTPUT_NAMES
            ),
            "raw_cycle": c,
        })
    return {"name": "C", "report": report, "runs": runs}


def main() -> int:
    outdir = BASE / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    chain_a = load_ab_chain(
        "A",
        BASE / "local_chain_A" / "local_chain_A_report.json",
        BASE / "local_chain_A" / "chain_A_outputs.npz",
    )
    chain_b = load_ab_chain(
        "B",
        BASE / "local_chain_B" / "local_chain_B_report.json",
        BASE / "local_chain_B" / "chain_B_outputs.npz",
    )
    chain_c = load_board_chain()
    chains = {"A": chain_a, "B": chain_b, "C": chain_c}

    # ---------- 1. All-step token/top-k table ----------
    step_rows: list[dict[str, Any]] = []
    for cname, chain in chains.items():
        for run in chain["runs"]:
            for st in STAGES:
                meta = run["stages"][st]["meta"]
                row = {
                    "chain": cname,
                    "run": run["run"],
                    "stage": st,
                    "input_token": meta.get("input_token"),
                    "output_token": meta.get("output_token"),
                    "normal_decode1_output_token": meta.get("normal_output_token", ""),
                    "position": meta.get("position"),
                    "past_valid_len_before": meta.get("past_valid_len_before", ""),
                    "past_valid_len_after": meta.get("past_valid_len_after", ""),
                    "last_idx": meta.get("last_idx"),
                }
                row.update(normalize_topk(meta["topk"]))
                row["top1_top2_margin"] = float(meta["topk"]["top1_top2_margin"])
                step_rows.append(row)
    step_fields = [
        "chain", "run", "stage", "input_token", "output_token", "normal_decode1_output_token",
        "position", "past_valid_len_before", "past_valid_len_after", "last_idx",
        "top1_token", "top1_score", "top2_token", "top2_score", "top3_token", "top3_score",
        "top4_token", "top4_score", "top5_token", "top5_score", "top1_top2_margin",
    ]
    write_csv(outdir / "kv_decode_all_steps.csv", step_rows, step_fields)

    # ---------- 2. Cross-chain tensor comparison ----------
    comp_rows: list[dict[str, Any]] = []
    pairs = [("C", "A"), ("C", "B"), ("B", "A")]
    for actual_name, ref_name in pairs:
        pair_label = f"{actual_name}_vs_{ref_name}"
        for run_idx in range(3):
            arun = chains[actual_name]["runs"][run_idx]
            rrun = chains[ref_name]["runs"][run_idx]
            for st in STAGES:
                for tensor in MODEL_OUTPUT_NAMES:
                    a = arun["stages"][st]["outputs"][tensor]
                    r = rrun["stages"][st]["outputs"][tensor]
                    if tensor == "logits":
                        m = compare_tensors(a, r, is_logits=True)
                        comp_rows.append({
                            "pair": pair_label, "actual_chain": actual_name, "ref_chain": ref_name,
                            "run": run_idx, "stage": st, "tensor": "logits", "scope": "logits",
                            **m,
                        })
                    else:
                        m_all = compare_tensors(a, r)
                        comp_rows.append({
                            "pair": pair_label, "actual_chain": actual_name, "ref_chain": ref_name,
                            "run": run_idx, "stage": st, "tensor": tensor, "scope": "all",
                            **m_all,
                        })
                        for layer in range(a.shape[0]):
                            m_l = compare_tensors(a[layer], r[layer])
                            comp_rows.append({
                                "pair": pair_label, "actual_chain": actual_name, "ref_chain": ref_name,
                                "run": run_idx, "stage": st, "tensor": tensor, "scope": f"layer{layer}",
                                **m_l,
                            })
    comp_fields = [
        "pair", "actual_chain", "ref_chain", "run", "stage", "tensor", "scope",
        "finite_actual", "finite_ref", "max_abs", "mean_abs", "rmse", "cosine", "exact_equal",
        "actual_argmax", "ref_argmax", "argmax_match",
    ]
    write_csv(outdir / "kv_decode_chain_comparison.csv", comp_rows, comp_fields)

    # Aggregate comparisons over 3 runs (and verify repeat variation).
    comp_agg: dict[str, Any] = {}
    for pair_label in [f"{a}_vs_{b}" for a, b in pairs]:
        comp_agg[pair_label] = {}
        for st in STAGES:
            comp_agg[pair_label][st] = {}
            for tensor, scope in [
                ("logits", "logits"),
                ("new_k", "all"), ("new_k", "layer0"), ("new_k", "layer1"),
                ("new_v", "all"), ("new_v", "layer0"), ("new_v", "layer1"),
            ]:
                rows = [r for r in comp_rows if r["pair"] == pair_label and r["stage"] == st
                        and r["tensor"] == tensor and r["scope"] == scope]
                def stat(key: str) -> dict[str, float]:
                    vals = [float(r[key]) for r in rows]
                    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
                d = {
                    "max_abs": stat("max_abs"),
                    "mean_abs": stat("mean_abs"),
                    "rmse": stat("rmse"),
                    "cosine": stat("cosine"),
                }
                if tensor == "logits":
                    d["argmax_all_match"] = all(bool(r["argmax_match"]) for r in rows)
                    d["argmax"] = [int(r["actual_argmax"]) for r in rows]
                comp_agg[pair_label][st][f"{tensor}:{scope}"] = d

    # ---------- 3. Final KV cache comparison ----------
    final_kv_rows: list[dict[str, Any]] = []
    for actual_name, ref_name in pairs:
        for run_idx in range(3):
            for key, arr_key in [("past_k", "final_past_k"), ("past_v", "final_past_v")]:
                a = chains[actual_name]["runs"][run_idx][arr_key][:, :, :67, :]
                r = chains[ref_name]["runs"][run_idx][arr_key][:, :, :67, :]
                m = compare_tensors(a, r)
                final_kv_rows.append({
                    "pair": f"{actual_name}_vs_{ref_name}", "run": run_idx, "cache": key,
                    "valid_len": 67, **m,
                })
    write_csv(
        outdir / "kv_decode_final_cache_comparison.csv",
        final_kv_rows,
        ["pair", "run", "cache", "valid_len", "max_abs", "mean_abs", "rmse", "cosine", "exact_equal"],
    )

    # ---------- 4. Negative controls ----------
    neg_rows: list[dict[str, Any]] = []
    for cname, chain in chains.items():
        for run in chain["runs"]:
            sn = run["stages"]["negative"]["meta"]
            sd = run["stages"]["decode1"]["meta"]
            normal_logits = run["stages"]["decode1"]["outputs"]["logits"]
            neg_logits = run["stages"]["negative"]["outputs"]["logits"]
            m = compare_tensors(neg_logits, normal_logits, is_logits=True)
            if "normal_vs_negative_logits" in sn:
                m = sn["normal_vs_negative_logits"]
            normal_tok = int(sn.get("normal_output_token", sd["output_token"]))
            neg_tok = int(sn["output_token"])
            flags = sn.get("negative_meta", {})
            neg_rows.append({
                "chain": cname,
                "run": run["run"],
                "input_token": int(sn["input_token"]),
                "position": int(sn["position"]),
                "last_idx": int(sn["last_idx"]),
                "normal_decode1_token": normal_tok,
                "zero_kv_token": neg_tok,
                "negative_changes_argmax": bool(normal_tok != neg_tok),
                "logits_max_abs": float(m["max_abs"]),
                "logits_mean_abs": float(m["mean_abs"]),
                "logits_rmse": float(m["rmse"]),
                "logits_cosine": float(m["cosine"]),
                "same_input_ids": flags.get("same_input_ids"),
                "same_cos": flags.get("same_cos"),
                "same_sin": flags.get("same_sin"),
                "same_attention_mask": flags.get("same_attention_mask"),
                "same_last_idx": flags.get("same_last_idx"),
                "zeroed_past_k_all_zero": flags.get("zeroed_past_k_all_zero"),
                "zeroed_past_v_all_zero": flags.get("zeroed_past_v_all_zero"),
                "negative_top1_token": int(sn["topk"]["top5"][0]["token"]),
                "negative_top1_score": float(sn["topk"]["top5"][0]["score"]),
                "negative_top2_token": int(sn["topk"]["top5"][1]["token"]),
                "negative_top2_score": float(sn["topk"]["top5"][1]["score"]),
                "negative_top1_top2_margin": float(sn["topk"]["top1_top2_margin"]),
            })
    write_csv(
        outdir / "kv_decode_negative_controls.csv",
        neg_rows,
        list(neg_rows[0].keys()),
    )

    # ---------- 5. Board KV audit / readback / metadata checks ----------
    audit_rows: list[dict[str, Any]] = []
    readback_rows: list[dict[str, Any]] = []
    board_report = chain_c["report"]
    for cycle_idx, cyc in enumerate(board_report["cycles"]):
        for s in cyc["steps"]:
            st = s["stage"]
            if "kv_audit" in s:
                ka = s["kv_audit"]
                audit_rows.append({
                    "cycle": cycle_idx, "stage": st,
                    "start": ka["start"], "end": ka["end"], "seq_len": ka["seq_len"],
                    "history_prefix_bit_equal": ka["history_prefix_bit_equal"],
                    "written_block_matches_new_k": ka["written_block_matches_new_k"],
                    "written_block_matches_new_v": ka["written_block_matches_new_v"],
                    "unused_region_elements": ka["unused_region_elements"],
                    "unused_region_nonzero_before_k": ka["unused_region_nonzero_before"]["k"],
                    "unused_region_nonzero_before_v": ka["unused_region_nonzero_before"]["v"],
                    "unused_region_nonzero_after_k": ka["unused_region_nonzero_after"]["k"],
                    "unused_region_nonzero_after_v": ka["unused_region_nonzero_after"]["v"],
                    "unused_region_all_zero_after": ka["unused_region_all_zero_after"],
                    "unused_region_bit_equal_before_after": ka["unused_region_bit_equal_before_after"],
                    "cache_finite_after": ka["cache_finite_after"],
                    "kv_update_ms": ka["kv_update_ms"],
                    "valid_k_sha256": ka["valid_region_sha256_after"]["k"],
                    "valid_v_sha256": ka["valid_region_sha256_after"]["v"],
                })
            trans = s.get("transfer")
            if trans:
                readback_rows.append({
                    "cycle": cycle_idx, "stage": st,
                    "input_readback_all_match": trans["input_readback_all_match"],
                    "d2h_readback_all_match": trans["d2h_readback_all_match"],
                    "all_outputs_finite": trans["all_outputs_finite"],
                    "nan_count_total": trans["nan_count_total"],
                    "inf_count_total": trans["inf_count_total"],
                    "all_input_mismatch_bytes": sum(v["mismatch_bytes"] for v in trans["input_readback"].values()),
                    "all_output_d2h_mismatch_bytes": sum(v["mismatch_bytes"] for v in trans["d2h_readback"].values()),
                    "geometry_all_match": all(v["geometry_matches"] for v in trans["output_checks"].values()),
                    "input_capacity_ok": all(
                        v["nbytes"] <= v["capacity_bytes"] for v in trans["input_copy_bytes"].values()
                    ),
                })
    write_csv(outdir / "kv_decode_board_kv_audit.csv", audit_rows, list(audit_rows[0].keys()))
    write_csv(outdir / "kv_decode_board_readback_checks.csv", readback_rows, list(readback_rows[0].keys()))

    # ---------- 6. Board memory snapshots ----------
    mem_rows: list[dict[str, Any]] = []
    for cycle_idx, cyc in enumerate(board_report["cycles"]):
        snaps = cyc["snapshots"]
        start_free = snaps["start_cycle"]["acl_ddr_free_mb"]
        start_used = snaps["start_cycle"]["npu_smi_mem_used_mb"]
        for snap_name in SNAPSHOT_ORDER:
            s = snaps[snap_name]
            mem_rows.append({
                "cycle": cycle_idx,
                "snapshot": snap_name,
                "acl_ddr_free_mb": s["acl_ddr_free_mb"],
                "acl_ddr_total_mb": s["acl_ddr_total_mb"],
                "npu_smi_mem_used_mb": s["npu_smi_mem_used_mb"],
                "delta_free_vs_cycle_start_mb": round(s["acl_ddr_free_mb"] - start_free, 2),
                "delta_used_vs_cycle_start_mb": int(s["npu_smi_mem_used_mb"] - start_used),
                "vm_rss_mb": s["vm_rss_mb"],
                "vm_hwm_mb": s["vm_hwm_mb"],
                "vm_swap_mb": s["vm_swap_mb"],
                "npu_health": s["npu_health"],
                "power_w": s.get("power_w"),
                "temp_c": s.get("temp_c"),
                "aicore_pct": s.get("aicore_pct"),
            })
    write_csv(outdir / "kv_decode_board_memory.csv", mem_rows, list(mem_rows[0].keys()))

    # ---------- 7. Board timing table ----------
    timing_rows: list[dict[str, Any]] = []
    for cycle_idx, cyc in enumerate(board_report["cycles"]):
        tm = cyc["timings_ms"]
        for label, key in [("load_s64", "load_s64"), ("load_s1", "load_s1")]:
            d = tm[key]
            timing_rows.append({
                "cycle": cycle_idx, "category": "model_load", "stage": label,
                "load_file_ms": d.get("load_file_ms"), "load_total_ms": d.get("load_total_ms"),
                "wall_ms": d.get("wall_ms"), "note": "wall_ms includes sha256_file before load; load_total_ms is pure load_from_file + meta/dataset alloc",
            })
        for label, key in [("unload_s64", "unload_s64"), ("unload_s1", "unload_s1")]:
            timing_rows.append({
                "cycle": cycle_idx, "category": "model_unload", "stage": label,
                "unload_ms": tm[key].get("unload_ms"),
            })
        timing_rows.append({
            "cycle": cycle_idx, "category": "prefill_build", "stage": "prefill_inputs",
            "build_inputs_ms": tm.get("build_prefill_ms"),
        })
        for s in cyc["steps"]:
            st = s["stage"]
            trans = s.get("transfer", {})
            timing_rows.append({
                "cycle": cycle_idx, "category": "execute", "stage": st,
                "build_inputs_ms": s.get("build_inputs_ms"),
                "h2d_ms": trans.get("h2d_ms"),
                "execute_ms": trans.get("execute_ms"),
                "d2h_ms": trans.get("d2h_ms"),
                "copy_total_ms": trans.get("copy_total_ms"),
                "h2d_readback_ms": trans.get("h2d_readback_ms"),
                "d2h_readback_ms": trans.get("d2h_readback_ms"),
                "readback_total_ms": trans.get("readback_total_ms"),
                "kv_update_ms": (s.get("kv_audit") or {}).get("kv_update_ms"),
            })
    timing_fields = [
        "cycle", "category", "stage", "load_file_ms", "load_total_ms", "wall_ms", "unload_ms",
        "build_inputs_ms", "h2d_ms", "execute_ms", "d2h_ms", "copy_total_ms", "h2d_readback_ms",
        "d2h_readback_ms", "readback_total_ms", "kv_update_ms", "note",
    ]
    write_csv(outdir / "kv_decode_board_timings.csv", timing_rows, timing_fields)

    # ---------- 8. Comprehensive summary JSON ----------
    def mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else math.nan

    # Stability per chain: bit equality across repeats.
    stability: dict[str, Any] = {}
    for cname, chain in chains.items():
        st_info = {"all_stage_tensors_bit_equal": True, "stage_tensor_diffs": {},
                   "final_past_k_bit_equal": True, "final_past_v_bit_equal": True,
                   "tokens_identical": True}
        base_tokens = chain["runs"][0]["tokens"]
        for run in chain["runs"][1:]:
            if run["tokens"] != base_tokens:
                st_info["tokens_identical"] = False
        for st in STAGES:
            for name in MODEL_OUTPUT_NAMES:
                base = chain["runs"][0]["stages"][st]["outputs"][name]
                eq = all(
                    bool(np.array_equal(base, run["stages"][st]["outputs"][name]))
                    for run in chain["runs"][1:]
                )
                maxd = max(
                    float(np.abs(base.astype(np.float32) - run["stages"][st]["outputs"][name].astype(np.float32)).max())
                    for run in chain["runs"][1:]
                )
                st_info["stage_tensor_diffs"][f"{st}_{name}"] = {
                    "all_runs_bit_equal": eq, "max_abs_diff_vs_run0": maxd,
                }
                if not eq:
                    st_info["all_stage_tensors_bit_equal"] = False
        for run in chain["runs"][1:]:
            if not np.array_equal(chain["runs"][0]["final_past_k"], run["final_past_k"]):
                st_info["final_past_k_bit_equal"] = False
            if not np.array_equal(chain["runs"][0]["final_past_v"], run["final_past_v"]):
                st_info["final_past_v_bit_equal"] = False
        st_info["tokens_per_run"] = [run["tokens"] for run in chain["runs"]]
        st_info["all_tokens_match_expected"] = all(run["tokens_match_expected"] for run in chain["runs"])
        stability[cname] = st_info

    # Timing summaries for board.
    timing_summary: dict[str, Any] = {}
    exec_stages = ["prefill", "decode1", "decode2", "decode3", "negative_control_decode1_zero_kv"]
    for st in exec_stages:
        vals = []
        for cyc in board_report["cycles"]:
            for s in cyc["steps"]:
                if s["stage"] == st:
                    vals.append(float(s["transfer"]["execute_ms"]))
        timing_summary[f"{st}_execute_ms"] = {
            "values": vals, "mean": mean(vals), "min": min(vals), "max": max(vals),
        }
    for name in ["prefill", "decode1", "decode2", "decode3", "negative_control_decode1_zero_kv"]:
        # transfer metrics
        for key in ["h2d_ms", "d2h_ms", "copy_total_ms", "h2d_readback_ms", "d2h_readback_ms", "readback_total_ms"]:
            vals = []
            for cyc in board_report["cycles"]:
                for s in cyc["steps"]:
                    if s["stage"] == name:
                        vals.append(float(s["transfer"][key]))
            timing_summary[f"{name}_{key}"] = {"values": vals, "mean": mean(vals), "min": min(vals), "max": max(vals)}
    for stage_key in ["prefill", "decode1", "decode2", "decode3"]:
        vals = []
        for cyc in board_report["cycles"]:
            for s in cyc["steps"]:
                if s["stage"] == stage_key and "kv_audit" in s:
                    vals.append(float(s["kv_audit"]["kv_update_ms"]))
        timing_summary[f"{stage_key}_kv_update_ms"] = {"values": vals, "mean": mean(vals), "min": min(vals), "max": max(vals)}
    for key in ["load_s64", "load_s1"]:
        timing_summary[f"{key}_load_total_ms"] = {
            "values": [float(c["timings_ms"][key]["load_total_ms"]) for c in board_report["cycles"]],
            "mean": mean([float(c["timings_ms"][key]["load_total_ms"]) for c in board_report["cycles"]]),
        }
        timing_summary[f"{key}_load_file_ms"] = {
            "values": [float(c["timings_ms"][key]["load_file_ms"]) for c in board_report["cycles"]],
            "mean": mean([float(c["timings_ms"][key]["load_file_ms"]) for c in board_report["cycles"]]),
        }
        timing_summary[f"{key}_wall_ms_including_sha256"] = {
            "values": [float(c["timings_ms"][key]["wall_ms"]) for c in board_report["cycles"]],
            "mean": mean([float(c["timings_ms"][key]["wall_ms"]) for c in board_report["cycles"]]),
        }
    for key in ["unload_s64", "unload_s1"]:
        vals = [float(c["timings_ms"][key]["unload_ms"]) for c in board_report["cycles"]]
        timing_summary[f"{key}_ms"] = {"values": vals, "mean": mean(vals), "min": min(vals), "max": max(vals)}
    for c_idx, cyc in enumerate(board_report["cycles"]):
        pre = next(float(s["transfer"]["execute_ms"]) for s in cyc["steps"] if s["stage"] == "prefill")
        decs = [float(s["transfer"]["execute_ms"]) for s in cyc["steps"] if s["stage"].startswith("decode")]
        timing_summary.setdefault("pure_inference_ms_per_cycle", {"values": []})["values"].append(pre + sum(decs))
        switch = (
            float(cyc["timings_ms"]["load_s64"]["load_total_ms"])
            + float(cyc["timings_ms"]["unload_s64"]["unload_ms"])
            + float(cyc["timings_ms"]["load_s1"]["load_total_ms"])
            + float(cyc["timings_ms"]["unload_s1"]["unload_ms"])
        )
        timing_summary.setdefault("model_switch_ms_per_cycle", {"values": []})["values"].append(switch)
    for k in ["pure_inference_ms_per_cycle", "model_switch_ms_per_cycle"]:
        v = timing_summary[k]["values"]
        timing_summary[k].update({"mean": mean(v), "min": min(v), "max": max(v)})

    # Memory summary.
    mem_summary: dict[str, Any] = {"cycles": []}
    for cycle_idx, cyc in enumerate(board_report["cycles"]):
        snaps = cyc["snapshots"]
        start = snaps["start_cycle"]
        mem_summary["cycles"].append({
            "cycle": cycle_idx,
            "start": start,
            "after_load_s64": snaps["after_load_s64"],
            "after_prefill": snaps["after_prefill"],
            "after_unload_s64": snaps["after_unload_s64"],
            "after_load_s1": snaps["after_load_s1"],
            "after_decode1": snaps["after_decode1"],
            "after_decode2": snaps["after_decode2"],
            "after_decode3": snaps["after_decode3"],
            "after_negative": snaps["after_negative"],
            "after_unload_s1": snaps["after_unload_s1"],
            "s64_load_delta_free_mb": round(snaps["after_load_s64"]["acl_ddr_free_mb"] - start["acl_ddr_free_mb"], 2),
            "s64_unload_recovery_free_mb": round(snaps["after_unload_s64"]["acl_ddr_free_mb"] - snaps["after_load_s64"]["acl_ddr_free_mb"], 2),
            "s64_residual_vs_start_free_mb": round(snaps["after_unload_s64"]["acl_ddr_free_mb"] - start["acl_ddr_free_mb"], 2),
            "s1_load_delta_free_mb": round(snaps["after_load_s1"]["acl_ddr_free_mb"] - snaps["after_unload_s64"]["acl_ddr_free_mb"], 2),
            "s1_unload_recovery_free_mb": round(snaps["after_unload_s1"]["acl_ddr_free_mb"] - snaps["after_load_s1"]["acl_ddr_free_mb"], 2),
            "s1_residual_vs_before_load_free_mb": round(snaps["after_unload_s1"]["acl_ddr_free_mb"] - snaps["after_unload_s64"]["acl_ddr_free_mb"], 2),
            "min_free_during_cycle_mb": min(v["acl_ddr_free_mb"] for v in snaps.values()),
            "peak_vm_hwm_mb": max(v["vm_hwm_mb"] for v in snaps.values()),
            "max_vm_swap_mb": max(v["vm_swap_mb"] for v in snaps.values()),
            "all_npu_health_ok": all(v["npu_health"] == "OK" for v in snaps.values()),
        })
    mem_summary["overall_peak_vm_hwm_mb"] = max(c["peak_vm_hwm_mb"] for c in mem_summary["cycles"])
    mem_summary["overall_max_vm_swap_mb"] = max(c["max_vm_swap_mb"] for c in mem_summary["cycles"])
    mem_summary["overall_min_acl_ddr_free_mb"] = min(c["min_free_during_cycle_mb"] for c in mem_summary["cycles"])
    mem_summary["all_npu_health_ok"] = all(c["all_npu_health_ok"] for c in mem_summary["cycles"])

    # Negative summary by chain.
    neg_summary: dict[str, Any] = {}
    for cname in ["A", "B", "C"]:
        rows = [r for r in neg_rows if r["chain"] == cname]
        neg_summary[cname] = {
            "normal_tokens": [int(r["normal_decode1_token"]) for r in rows],
            "zero_kv_tokens": [int(r["zero_kv_token"]) for r in rows],
            "logits_max_abs": [float(r["logits_max_abs"]) for r in rows],
            "logits_mean_abs": [float(r["logits_mean_abs"]) for r in rows],
            "logits_rmse": [float(r["logits_rmse"]) for r in rows],
            "logits_cosine": [float(r["logits_cosine"]) for r in rows],
            "all_same_non_kv_inputs": all(
                all(bool(r[k]) for k in ["same_input_ids", "same_cos", "same_sin", "same_attention_mask", "same_last_idx"])
                and bool(r["zeroed_past_k_all_zero"]) and bool(r["zeroed_past_v_all_zero"])
                for r in rows
            ),
        }

    primary_rows = [r for r in comp_rows if r["pair"] == "C_vs_A" and r["run"] == 0]
    readback_all_ok = all(
        bool(r["input_readback_all_match"]) and bool(r["d2h_readback_all_match"])
        and bool(r["all_outputs_finite"]) and int(r["nan_count_total"]) == 0
        and int(r["inf_count_total"]) == 0 and int(r["all_input_mismatch_bytes"]) == 0
        and int(r["all_output_d2h_mismatch_bytes"]) == 0 and bool(r["geometry_all_match"])
        for r in readback_rows
    )
    kv_audit_all_ok = all(
        bool(r["history_prefix_bit_equal"]) and bool(r["written_block_matches_new_k"])
        and bool(r["written_block_matches_new_v"]) and bool(r["unused_region_all_zero_after"])
        and bool(r["unused_region_bit_equal_before_after"]) and bool(r["cache_finite_after"])
        for r in audit_rows
    )
    summary = {
        "schema_version": 1,
        "chains": {
            "A": "S64 matmulmean ONNX + S1 original ONNX, all ONNX Runtime (CPUExecutionProvider), 3 repeats",
            "B": "S64 matmulmean NPU (board prefill) + S1 original ONNX ORT, 3 repeats",
            "C": "S64 matmulmean NPU + S1 original NPU (board serial load, 3 full cycles)",
        },
        "expected_tokens": EXPECTED_TOKENS,
        "tokens": {
            cname: {
                "per_run": [run["tokens"] for run in chain["runs"]],
                "all_match_expected": all(run["tokens_match_expected"] for run in chain["runs"]),
            }
            for cname, chain in chains.items()
        },
        "stability": stability,
        "negative_controls": neg_summary,
        "board_checks": {
            "all_steps_readback_and_metadata_ok": readback_all_ok,
            "all_kv_audits_ok": kv_audit_all_ok,
            "readback_steps_checked": len(readback_rows),
            "kv_audits_checked": len(audit_rows),
            "cycles": len(board_report["cycles"]),
        },
        "memory": mem_summary,
        "timings_ms": timing_summary,
        "comparison_aggregates": comp_agg,
        "primary_C_vs_A_run0": {
            r["stage"] + ":" + r["tensor"] + ":" + r["scope"]: {
                k: r[k] for k in ["max_abs", "mean_abs", "rmse", "cosine", "exact_equal"] +
                (["actual_argmax", "ref_argmax", "argmax_match"] if r["tensor"] == "logits" else [])
            }
            for r in primary_rows
        },
        "local_chain_reports": {
            "A": {
                "session_load_ms": chain_a["report"].get("session_load_ms"),
                "tokens": [r["tokens"] for r in chain_a["report"]["runs"]],
                "prefill_execute_ms": [r["prefill"].get("execute_ms") for r in chain_a["report"]["runs"]],
                "decode_execute_ms": [[s.get("execute_ms") for s in r["decode_steps"]] for r in chain_a["report"]["runs"]],
                "negative_execute_ms": [r["negative_control"].get("execute_ms") for r in chain_a["report"]["runs"]],
            },
            "B": {
                "session_load_ms": chain_b["report"].get("session_load_ms"),
                "tokens": [r["tokens"] for r in chain_b["report"]["runs"]],
                "decode_execute_ms": [[s.get("execute_ms") for s in r["decode_steps"]] for r in chain_b["report"]["runs"]],
                "negative_execute_ms": [r["negative_control"].get("execute_ms") for r in chain_b["report"]["runs"]],
            },
        },
    }
    (outdir / "kv_decode_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("ANALYSIS_OK", json.dumps({
        "outdir": str(outdir),
        "tokens": {k: v["per_run"] for k, v in summary["tokens"].items()},
        "readback_all_ok": readback_all_ok,
        "kv_audit_all_ok": kv_audit_all_ok,
        "stability_bit_equal": {k: v["all_stage_tensors_bit_equal"] for k, v in stability.items()},
        "peak_hwm_mb": mem_summary["overall_peak_vm_hwm_mb"],
        "max_swap_mb": mem_summary["overall_max_vm_swap_mb"],
        "min_free_mb": mem_summary["overall_min_acl_ddr_free_mb"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())