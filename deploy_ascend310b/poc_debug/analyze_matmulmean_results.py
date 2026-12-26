#!/usr/bin/env python3
"""Analyze Step-6 board precision, per-row alpha, and perturbation regression."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import onnx
    from onnx import numpy_helper
except ModuleNotFoundError:
    fallback = Path(
        r"C:\Users\123\AppData\Local\uv\cache\archive-v0\mXU1Pq4hrE8T2U7m\Lib\site-packages"
    )
    if fallback.exists():
        sys.path.insert(0, str(fallback))
    import numpy as np
    import onnx
    from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc"
FIX = BASE / "matmulmean_fix"
ANALYSIS = FIX / "analysis"
OUT_NAMES = ("logits", "new_k", "new_v")
SELECTED_ROWS = [7, 8, 9, 15, 16, 17, 25, 33, 42, 50, 57, 63]
BOUNDARY_ROWS = [16, 33, 50, 63]


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    d = x - y
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    return {
        "max_abs": float(np.max(np.abs(d))),
        "mean_abs": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "cosine": float(np.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 else 1.0,
        "exact_equal": bool(np.array_equal(np.asarray(a), np.asarray(b))),
    }


def compare_outputs(actual: dict, ref: dict) -> dict:
    out = {}
    for name in OUT_NAMES:
        m = metrics(actual[name], ref[name])
        if name == "logits":
            ra = int(np.argmax(np.asarray(actual[name], dtype=np.float32).reshape(-1)))
            rr = int(np.argmax(np.asarray(ref[name], dtype=np.float32).reshape(-1)))
            m.update({"actual_argmax": ra, "ref_argmax": rr, "argmax_match": ra == rr})
        out[name] = m
    return out


def output_dict_from_npz(path: Path, prefix: str = "ref_") -> dict:
    d = np.load(path)
    out = {}
    for name in OUT_NAMES:
        key = f"{prefix}{name}" if f"{prefix}{name}" in d.files else name
        out[name] = d[key]
    return out


def load_old_analysis() -> dict:
    p = BASE / "perturbation" / "analysis" / "perturbation_analysis.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return {r["case_id"]: r for r in d["rows"]}


def main() -> int:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    new_d = np.load(FIX / "board_runs" / "precision_new" / "new_outputs.npz")
    old_d = np.load(FIX / "board_runs" / "precision_old" / "old_outputs.npz")
    new_npu = {name: new_d[f"run0_{name}"] for name in OUT_NAMES}
    old_npu = {name: old_d[f"run0_{name}"] for name in OUT_NAMES}
    ort_orig = output_dict_from_npz(FIX / "local_validation" / "ort_original_s64.npz")
    ort_mm = output_dict_from_npz(FIX / "local_validation" / "ort_matmulmean_s64.npz")
    new_report = json.loads((FIX / "board_runs" / "precision_new" / "new_report.json").read_text(encoding="utf-8"))
    old_report = json.loads((FIX / "board_runs" / "precision_old" / "old_report.json").read_text(encoding="utf-8"))
    archived_old = json.loads((BASE / "poc_static_s64.json").read_text(encoding="utf-8"))
    archived_old_timing = archived_old["cases"]["s64"]

    # Layer0 V reference and bias.
    ort_inter = np.load(BASE / "main_graph_dump" / "ref_ort_intermediates" / "ort_intermediates_s64.npz")
    v_ref = ort_inter["l0_v_b"].reshape(64, 128).astype(np.float64)
    model = onnx.load(str(BASE / "qwen25_05b_l2_static_s64.onnx"), load_external_data=False)
    bv = numpy_helper.to_array(
        next(i for i in model.graph.initializer if i.name == "l0_bv")
    ).astype(np.float64)
    ref_npz = np.load(BASE / "ref_s64.npz")
    token_ids = ref_npz["input_ids"].reshape(64).astype(int).tolist()

    def alpha_rows(v_npu_full: np.ndarray, ref_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = v_npu_full[0].transpose(1, 0, 2).reshape(64, 128).astype(np.float64)
        a = ((v - bv[None, :]) * (ref_mat - bv[None, :])).sum(axis=1) / ((ref_mat - bv[None, :]) ** 2).sum(axis=1)
        max_abs_per_row = np.max(np.abs(v - ref_mat), axis=1)
        return a, max_abs_per_row

    # Candidate ORT per-row reference also available.
    mm_d = np.load(FIX / "local_validation" / "ort_matmulmean_s64.npz")
    v_ref_mm = mm_d["ref_new_v"][0].transpose(1, 0, 2).reshape(64, 128).astype(np.float64)

    rows = []
    for t in range(64):
        old_alpha, old_max = alpha_rows(old_npu["new_v"], v_ref)
        new_alpha, new_max = alpha_rows(new_npu["new_v"], v_ref)
        new_alpha_mm, new_max_mm = alpha_rows(new_npu["new_v"], v_ref_mm)
        rows.append(
            {
                "token": t,
                "token_id": token_ids[t],
                "old_alpha_vs_ort_original": float(old_alpha[t]),
                "new_alpha_vs_ort_original": float(new_alpha[t]),
                "new_alpha_vs_ort_matmulmean": float(new_alpha_mm[t]),
                "old_L0V_row_max_abs": float(old_max[t]),
                "new_L0V_row_max_abs_vs_ort_original": float(new_max[t]),
                "new_L0V_row_max_abs_vs_ort_matmulmean": float(new_max_mm[t]),
            }
        )
    with (ANALYSIS / "layer0_v_per_row.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    old_alpha_arr = np.array([r["old_alpha_vs_ort_original"] for r in rows])
    new_alpha_arr = np.array([r["new_alpha_vs_ort_original"] for r in rows])
    old_bad_rows = [t for t in range(64) if abs(old_alpha_arr[t] - 1.0) > 0.05]
    new_bad_rows = [t for t in range(64) if abs(new_alpha_arr[t] - 1.0) > 0.05]
    selected = [rows[t] for t in SELECTED_ROWS]

    precision_summary = {
        "schema_version": 1,
        "new_npu_vs_ort_original": compare_outputs(new_npu, ort_orig),
        "new_npu_vs_ort_matmulmean": compare_outputs(new_npu, ort_mm),
        "new_npu_vs_old_npu": compare_outputs(new_npu, old_npu),
        "old_npu_vs_ort_original": compare_outputs(old_npu, ort_orig),
        "ort_matmulmean_vs_ort_original": compare_outputs(ort_mm, ort_orig),
        "board_checks_new": {
            "runs": new_report["runs"],
            "all_input_readback_match": all(r["input_readback_all_match"] for r in new_report["correctness_runs"]),
            "all_outputs_finite": all(
                all(v["finite"] for v in r["output_checks"].values()) for r in new_report["correctness_runs"]
            ),
            "all_output_sizes_match": all(
                all(v["size_matches"] for v in r["output_checks"].values()) for r in new_report["correctness_runs"]
            ),
            "stability": new_report["stability"],
            "output_meta": new_report["output_meta"],
            "input_meta": new_report["input_meta"],
        },
        "layer0_v_alpha": {
            "reference": "ORT l0_v_b (bias l0_bv removed), same method as Step 5",
            "selected_rows": selected,
            "boundary_rows": [rows[t] for t in BOUNDARY_ROWS],
            "old_abs_alpha_dev_max": float(np.max(np.abs(old_alpha_arr - 1.0))),
            "new_abs_alpha_dev_max_vs_ort_original": float(np.max(np.abs(new_alpha_arr - 1.0))),
            "new_abs_alpha_dev_max_vs_ort_matmulmean": float(
                np.max(np.abs(np.array([r["new_alpha_vs_ort_matmulmean"] for r in rows]) - 1.0))
            ),
            "old_rows_with_abs_alpha_dev_gt_0.05": old_bad_rows,
            "old_rows_with_abs_alpha_dev_gt_0.05_count": len(old_bad_rows),
            "new_rows_with_abs_alpha_dev_gt_0.05": new_bad_rows,
            "new_rows_with_abs_alpha_dev_gt_0.05_count": len(new_bad_rows),
            "new_rows_with_abs_alpha_dev_gt_0.01": [
                t for t in range(64) if abs(new_alpha_arr[t] - 1.0) > 0.01
            ],
            "new_abs_alpha_dev_gt_0.01_count": int(np.sum(np.abs(new_alpha_arr - 1.0) > 0.01)),
        },
        "performance": {
            "archived_old_poc_static_s64": archived_old,
            "archived_old_timing": archived_old_timing,
            "remeasured_old": old_report["performance"],
            "new": new_report["performance"],
            "new_om_bytes": new_report["om_bytes"],
            "old_om_bytes": old_report["om_bytes"],
            "om_bytes_delta": new_report["om_bytes"] - old_report["om_bytes"],
            "new_vs_remeasured_old_p50_pct": (
                (new_report["performance"]["execute_ms_p50"] - old_report["performance"]["execute_ms_p50"])
                / old_report["performance"]["execute_ms_p50"] * 100.0
            ),
            "new_vs_remeasured_old_mean_pct": (
                (new_report["performance"]["execute_ms_mean"] - old_report["performance"]["execute_ms_mean"])
                / old_report["performance"]["execute_ms_mean"] * 100.0
            ),
            "new_vs_archived_old_p50_pct": (
                (new_report["performance"]["execute_ms_p50"] - archived_old_timing["execute_ms_p50"])
                / archived_old_timing["execute_ms_p50"] * 100.0
            ),
            "mem_new_report": {
                "before": new_report["mem_before_load"],
                "after": new_report["mem_after_load"],
            },
            "mem_old_report": {
                "before": old_report["mem_before_load"],
                "after": old_report["mem_after_load"],
            },
        },
    }
    (ANALYSIS / "precision_summary.json").write_text(
        json.dumps(precision_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # ---------------- Perturbation regression ----------------
    pert_dir = FIX / "board_runs" / "perturbation_new"
    pert_report = json.loads((pert_dir / "board_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((BASE / "perturbation" / "manifest.json").read_text(encoding="utf-8"))
    old_an = load_old_analysis()
    pert_rows = []
    a_npu = None
    a_ort_mm = None
    a_ort_orig = None
    for c in manifest["cases"]:
        cid = c["case_id"]
        obs = int(c["observe_token"])
        board_out = np.load(pert_dir / f"{cid}_outputs.npz")
        new_o = {name: board_out[f"run0_{name}"] for name in OUT_NAMES}
        ort_mm_o = output_dict_from_npz(FIX / "local_validation" / "perturbation_ort" / "matmulmean" / f"{cid}.npz")
        ort_orig_o = output_dict_from_npz(FIX / "local_validation" / "perturbation_ort" / "original" / f"{cid}.npz")
        if cid == "A_baseline":
            a_npu, a_ort_mm, a_ort_orig = new_o, ort_mm_o, ort_orig_o
        rb = pert_report["cases"][cid]
        comp_mm = compare_outputs(new_o, ort_mm_o)
        comp_orig = compare_outputs(new_o, ort_orig_o)
        # Row-observe causal invariance (use head layout [layer, kv, seq, dim]).
        dv_npu = float(np.abs(new_o["new_v"][0, :, obs, :].astype(np.float32) - a_npu["new_v"][0, :, obs, :].astype(np.float32)).max())
        dk_npu = float(np.abs(new_o["new_k"][0, :, obs, :].astype(np.float32) - a_npu["new_k"][0, :, obs, :].astype(np.float32)).max())
        dv_mm = float(np.abs(ort_mm_o["new_v"][0, :, obs, :].astype(np.float32) - a_ort_mm["new_v"][0, :, obs, :].astype(np.float32)).max())
        dv_orig = float(np.abs(ort_orig_o["new_v"][0, :, obs, :].astype(np.float32) - a_ort_orig["new_v"][0, :, obs, :].astype(np.float32)).max())
        vbit_npu = bool(np.array_equal(new_o["new_v"][0, :, obs, :], a_npu["new_v"][0, :, obs, :]))
        vbit_mm = bool(np.array_equal(ort_mm_o["new_v"][0, :, obs, :], a_ort_mm["new_v"][0, :, obs, :]))
        old_row = old_an[cid]
        # New bias-removed slope at observe row vs per-case ORT matmulmean reference.
        v_new_row = new_o["new_v"][0].transpose(1, 0, 2).reshape(64, 128)[obs].astype(np.float64)
        v_mm_row = ort_mm_o["new_v"][0].transpose(1, 0, 2).reshape(64, 128)[obs].astype(np.float64)
        alpha_new = float(((v_new_row - bv) * (v_mm_row - bv)).sum() / ((v_mm_row - bv) ** 2).sum())
        pert_rows.append(
            {
                "case_id": cid,
                "group": c.get("group", ""),
                "observe_token": obs,
                "tokens_changed": c.get("tokens_changed", ""),
                "npu_input_readback_all_match": bool(rb["input_readback"]["all_match"]),
                "npu_stability_all_runs_bit_equal": all(
                    rb["stability"][n]["all_runs_bit_equal"] for n in OUT_NAMES
                ),
                "npu_finite": all(all(r["finite"].values()) for r in rb["runs"]),
                "npu_vs_ort_matmulmean_logits_max_abs": comp_mm["logits"]["max_abs"],
                "npu_vs_ort_matmulmean_logits_argmax_match": comp_mm["logits"]["argmax_match"],
                "npu_vs_ort_matmulmean_logits_argmax": comp_mm["logits"]["actual_argmax"],
                "npu_vs_ort_original_logits_max_abs": comp_orig["logits"]["max_abs"],
                "npu_vs_ort_original_logits_argmax_match": comp_orig["logits"]["argmax_match"],
                "npu_vs_ort_matmulmean_new_k_max_abs": comp_mm["new_k"]["max_abs"],
                "npu_vs_ort_matmulmean_new_v_max_abs": comp_mm["new_v"]["max_abs"],
                "npu_delta_L0V_row_obs_vs_A_max_abs": dv_npu,
                "npu_delta_L0K_row_obs_vs_A_max_abs": dk_npu,
                "npu_L0V_row_obs_bit_equal_vs_A": vbit_npu,
                "ort_matmulmean_delta_L0V_row_obs_vs_A_max_abs": dv_mm,
                "ort_matmulmean_L0V_row_obs_bit_equal_vs_A": vbit_mm,
                "ort_original_delta_L0V_row_obs_vs_A_max_abs": dv_orig,
                "old_npu_delta_L0V_row_obs_vs_A_max_abs": old_row.get("delta_npu_L0V_row_obs_vs_A"),
                "old_alpha_meas_mean": old_row.get("alpha_meas_mean"),
                "new_alpha_meas_vs_ort_matmulmean": alpha_new,
                "old_alpha_pred_next_row": old_row.get("alpha_pred_next_row"),
            }
        )
    pert_summary = {
        "schema_version": 1,
        "source_report": str(pert_dir / "board_report.json"),
        "all_cases_count": len(pert_rows),
        "all_input_readback_match": all(r["npu_input_readback_all_match"] for r in pert_rows),
        "all_runs_stable": all(r["npu_stability_all_runs_bit_equal"] for r in pert_rows),
        "all_outputs_finite": all(r["npu_finite"] for r in pert_rows),
        "all_argmax_match_vs_ort_matmulmean": all(
            r["npu_vs_ort_matmulmean_logits_argmax_match"] for r in pert_rows
        ),
        "all_argmax_match_vs_ort_original": all(
            r["npu_vs_ort_original_logits_argmax_match"] for r in pert_rows
        ),
        "max_npu_delta_L0V_row_obs_vs_A": max(r["npu_delta_L0V_row_obs_vs_A_max_abs"] for r in pert_rows),
        "max_npu_delta_L0K_row_obs_vs_A": max(r["npu_delta_L0K_row_obs_vs_A_max_abs"] for r in pert_rows),
        "all_npu_L0V_row_obs_bit_equal_vs_A": all(r["npu_L0V_row_obs_bit_equal_vs_A"] for r in pert_rows),
        "max_old_npu_delta_L0V_row_obs_vs_A": max(
            (r["old_npu_delta_L0V_row_obs_vs_A_max_abs"] or 0.0) for r in pert_rows
        ),
        "rows": pert_rows,
    }
    (ANALYSIS / "perturbation_summary.json").write_text(
        json.dumps(pert_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (ANALYSIS / "perturbation_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pert_rows[0].keys()))
        w.writeheader()
        w.writerows(pert_rows)

    print("=== BASE METRICS ===")
    for k in ("new_npu_vs_ort_original", "new_npu_vs_ort_matmulmean", "new_npu_vs_old_npu", "old_npu_vs_ort_original"):
        print(k, json.dumps({n: {kk: vv for kk, vv in m.items() if kk in ("max_abs", "mean_abs", "rmse", "cosine", "actual_argmax", "ref_argmax", "argmax_match")} for n, m in precision_summary[k].items()}, ensure_ascii=False))
    print("=== ALPHA ===")
    print(json.dumps({k: v for k, v in precision_summary["layer0_v_alpha"].items() if k not in ("selected_rows", "boundary_rows")}, ensure_ascii=False))
    print("selected:", json.dumps(selected, ensure_ascii=False))
    print("=== PERF ===")
    print(json.dumps({k: v for k, v in precision_summary["performance"].items() if k not in ("archived_old_poc_static_s64", "archived_old_timing", "remeasured_old", "new")}, ensure_ascii=False))
    print("=== PERT SUMMARY ===")
    print(json.dumps({k: v for k, v in pert_summary.items() if k != "rows"}, ensure_ascii=False))
    print("wrote", ANALYSIS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())