"""Analyze RMSNorm real-data probe outputs on Ascend 310B4.

Compares NPU outputs against NumPy FP32 references and ONNX Runtime outputs for:
  Probe A: full RMSNorm [1,64,896] FP16
  Probe B: denominator RMS [1,64,1] FP32
  Probe C: broadcast Div only [1,64,896] FP16 (real x + marker test)

Writes per-token CSV files, summary.json and prints a concise report table.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc" / "rmsnorm_real_probe"
OUT = BASE / "analysis"

NORMAL = list(range(0, 8)) + list(range(17, 25)) + list(range(34, 42)) + list(range(51, 57))
MISALIGNED = list(range(8, 16)) + list(range(25, 33)) + list(range(42, 50)) + list(range(57, 63))
BOUNDARY = [16, 33, 50, 63]


def region(t: int) -> str:
    if t in BOUNDARY:
        return "boundary"
    if t in MISALIGNED:
        return "misaligned"
    if t in NORMAL:
        return "normal"
    return "other"


def load_run0(npz_path: Path) -> np.ndarray:
    z = np.load(npz_path)
    keys = [k for k in z.files if k.startswith("run0__")]
    assert len(keys) == 1, (npz_path, z.files)
    return z[keys[0]]


def stats(ref: np.ndarray, act: np.ndarray) -> dict[str, float]:
    r = ref.astype(np.float64).ravel()
    a = act.astype(np.float64).ravel()
    d = a - r
    denom = np.linalg.norm(r) * np.linalg.norm(a)
    cos = float(np.dot(r, a) / denom) if denom > 0 else float("nan")
    return {
        "max_abs": float(np.max(np.abs(d))),
        "mean_abs": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "cos": cos,
        "ref_min": float(r.min()),
        "ref_max": float(r.max()),
        "ref_mean": float(r.mean()),
        "ref_std": float(r.std()),
        "act_min": float(a.min()),
        "act_max": float(a.max()),
        "act_mean": float(a.mean()),
        "act_std": float(a.std()),
    }


def fit_alpha(ref_row: np.ndarray, act_row: np.ndarray) -> tuple[float, float]:
    r = ref_row.astype(np.float64)
    a = act_row.astype(np.float64)
    alpha = float(np.dot(r, a) / np.dot(r, r))
    resid = float(np.max(np.abs(a - alpha * r)))
    return alpha, resid


def load_report(name: str) -> dict:
    return json.loads((BASE / "runs" / name / "probe_run_report.json").read_text())


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = np.load(BASE / "probe_data_real.npz")
    x = data["x"].astype(np.float16)              # [1,64,896]
    weight = data["weight"].astype(np.float32)     # [896]
    rms_cpu = data["rms"].astype(np.float32).reshape(64)  # [64]
    out_fp16_ref = data["out_fp16"].astype(np.float16)
    eps = float(np.asarray(data["eps"]).reshape(-1)[0])
    ort = np.load(BASE / "ort_refs" / "ort_refs.npz")

    summary: dict = {
        "regions": {"normal": NORMAL, "misaligned": MISALIGNED, "boundary": BOUNDARY},
        "eps_float32": eps,
        "probes": {},
    }

    # ---------------- Probe A ----------------
    rep_a = load_report("probe_a_rmsnorm_full")
    a_npu = load_run0(BASE / "runs" / "probe_a_rmsnorm_full" / "real_outputs.npz").reshape(64, 896)
    a_ort = ort["a_y"].reshape(64, 896)
    a_np = out_fp16_ref.reshape(64, 896)
    rows_a = []
    for t in range(64):
        ref_row = a_np[t].astype(np.float64)
        act_row = a_npu[t].astype(np.float64)
        st = stats(ref_row, act_row)
        alpha_fit, alpha_resid = fit_alpha(ref_row, act_row)
        pred_alpha = float(rms_cpu[t] / rms_cpu[t + 1]) if t < 63 else float("nan")
        alpha_pred_err = abs(alpha_fit - pred_alpha) if t < 63 else float("nan")
        rows_a.append({
            "token": t,
            "region": region(t),
            "max_abs_err": st["max_abs"],
            "mean_abs_err": st["mean_abs"],
            "rmse": st["rmse"],
            "cos": st["cos"],
            "alpha_fit": alpha_fit,
            "alpha_resid_max": alpha_resid,
            "pred_alpha_next_rms": pred_alpha,
            "alpha_err_vs_next_row_pred": alpha_pred_err,
            "ref_rms": float(rms_cpu[t]),
            "ref_mean": st["ref_mean"],
            "ref_std": st["ref_std"],
            "npu_mean": st["act_mean"],
            "npu_std": st["act_std"],
        })
    write_csv(OUT / "probe_a_rows.csv", rows_a)
    a_rows_np = np.array([[r["max_abs_err"], r["alpha_fit"], r["alpha_err_vs_next_row_pred"]] for r in rows_a])
    st_a_all = stats(a_np, a_npu)
    st_a_ort_diff = float(np.max(np.abs(a_npu.astype(np.float64) - a_ort.astype(np.float64))))
    # sanity: expected ORT vs numpy
    st_a_ort_np = float(np.max(np.abs(a_ort.astype(np.float64) - a_np.astype(np.float64))))
    summary["probes"]["A"] = {
        "metadata": rep_a["output_meta"],
        "input_readback_all_match": all(c["input_readback_all_match"] for c in rep_a["cases"].values()),
        "stability": {k: v["stability"] for k, v in rep_a["cases"].items()},
        "overall": st_a_all,
        "max_abs_diff_vs_ORT": st_a_ort_diff,
        "ORT_vs_numpy_max_abs": st_a_ort_np,
        "n_mismatch_elements_vs_numpy_fp16": int(np.count_nonzero(a_npu != a_np)),
        "n_total_elements": int(a_np.size),
        "mismatch_fraction_vs_numpy_fp16": float(np.mean(a_npu != a_np)),
        "rows_with_nonzero_err_vs_numpy": [int(t) for t in range(64) if not np.array_equal(a_npu[t], a_np[t])],
        "n_mismatch_elements_vs_ORT": int(np.count_nonzero(a_npu != a_ort.astype(np.float16))),
        "max_abs_err_vs_ORT": st_a_ort_diff,
        "rows_with_nonzero_err_vs_ORT": [int(t) for t in range(64) if not np.array_equal(a_npu[t], a_ort[t].astype(np.float16))],
        "normal_max_abs_err_max": float(max(r["max_abs_err"] for r in rows_a if r["region"] == "normal")),
        "misaligned_max_abs_err_min": float(min(r["max_abs_err"] for r in rows_a if r["region"] == "misaligned")),
        "boundary_rows": {str(r["token"]): {
            "max_abs_err": r["max_abs_err"],
            "mean_abs_err": r["mean_abs_err"],
            "alpha_fit": r["alpha_fit"],
            "alpha_resid_max": r["alpha_resid_max"],
            "implied_denominator_rms": float(rms_cpu[r["token"]] / r["alpha_fit"]) if r["alpha_fit"] else float("nan"),
        } for r in rows_a if r["region"] == "boundary"},
        "max_err_element": None,
    }
    # global max error index for A
    d_a = np.abs(a_npu.astype(np.float64) - a_np.astype(np.float64))
    idx = np.unravel_index(int(np.argmax(d_a)), d_a.shape)
    summary["probes"]["A"]["max_err_element"] = {
        "token": int(idx[0]),
        "channel": int(idx[1]),
        "ref": float(a_np[idx]),
        "npu": float(a_npu[idx]),
        "abs_err": float(d_a[idx]),
    }

    # ---------------- Probe B ----------------
    rep_b = load_report("probe_b_rms_denom")
    b_npu = load_run0(BASE / "runs" / "probe_b_rms_denom" / "real_outputs.npz").astype(np.float32).reshape(64)
    b_ort = ort["b_rms"].astype(np.float32).reshape(64)
    rows_b = []
    for t in range(64):
        v = float(b_npu[t])
        diffs = np.abs(v - rms_cpu)
        nearest = int(np.argmin(diffs))
        rows_b.append({
            "token": t,
            "region": region(t),
            "cpu_rms": float(rms_cpu[t]),
            "npu_rms": v,
            "abs_err_vs_this_row": abs(v - float(rms_cpu[t])),
            "rel_err_vs_this_row": abs(v - float(rms_cpu[t])) / float(rms_cpu[t]),
            "abs_err_vs_next_row": abs(v - float(rms_cpu[t + 1])) if t < 63 else float("nan"),
            "rel_err_vs_next_row": abs(v - float(rms_cpu[t + 1])) / float(rms_cpu[t + 1]) if t < 63 else float("nan"),
            "ratio_npu_over_this": v / float(rms_cpu[t]),
            "ratio_npu_over_next": v / float(rms_cpu[t + 1]) if t < 63 else float("nan"),
            "nearest_ref_row": nearest,
            "nearest_ref_rms": float(rms_cpu[nearest]),
            "abs_err_vs_nearest": float(diffs[nearest]),
        })
    write_csv(OUT / "probe_b_rows.csv", rows_b)
    summary["probes"]["B"] = {
        "metadata": rep_b["output_meta"],
        "input_readback_all_match": all(c["input_readback_all_match"] for c in rep_b["cases"].values()),
        "stability": {k: v["stability"] for k, v in rep_b["cases"].items()},
        "max_abs_diff_vs_ORT": float(np.max(np.abs(b_npu - b_ort))),
        "max_abs_err_vs_cpu_rms": float(np.max(np.abs(b_npu - rms_cpu))),
        "mean_abs_err_vs_cpu_rms": float(np.mean(np.abs(b_npu - rms_cpu))),
        "rows_finite": bool(np.isfinite(b_npu).all()),
        "normal_max_abs_err": float(max(abs(b_npu[t] - rms_cpu[t]) for t in NORMAL)),
        "misaligned_max_abs_err_vs_next": float(max(abs(b_npu[t] - rms_cpu[t + 1]) for t in MISALIGNED)),
        "misaligned_max_abs_err_vs_this": float(max(abs(b_npu[t] - rms_cpu[t]) for t in MISALIGNED)),
        "boundary": {str(t): {
            "npu_rms": float(b_npu[t]),
            "cpu_rms_this": float(rms_cpu[t]),
            "ratio_npu_over_this": float(b_npu[t] / rms_cpu[t]),
            "nearest_ref_row": rows_b[t]["nearest_ref_row"],
            "nearest_ref_rms": rows_b[t]["nearest_ref_rms"],
            "abs_err_vs_nearest": rows_b[t]["abs_err_vs_nearest"],
            "implied_alpha_A_over_B": float(rms_cpu[t] / b_npu[t]) if b_npu[t] != 0 else float("nan"),
        } for t in BOUNDARY},
        "nearest_row_mismatches": [
            {"token": r["token"], "region": r["region"], "nearest_ref_row": r["nearest_ref_row"]}
            for r in rows_b if r["nearest_ref_row"] != r["token"]
        ],
        "nearest_mapping_summary": {},
    }
    # compress nearest mapping into blocks
    blocks = []
    for t in range(64):
        nr = rows_b[t]["nearest_ref_row"]
        if not blocks or blocks[-1]["nearest_ref_row"] != nr or blocks[-1]["end"] != t - 1:
            blocks.append({"start": t, "end": t, "nearest_ref_row": nr})
        else:
            blocks[-1]["end"] = t
    summary["probes"]["B"]["nearest_mapping_summary"] = blocks

    # ---------------- Probe C ----------------
    rep_c = load_report("probe_c_broadcast_div")
    c_real_npu = load_run0(BASE / "runs" / "probe_c_broadcast_div" / "real_outputs.npz").reshape(64, 896)
    c_real_ort = ort["c_real_y"].reshape(64, 896)
    c_marker_npu = load_run0(BASE / "runs" / "probe_c_broadcast_div" / "marker_outputs.npz").reshape(64, 896)
    marker = np.load(BASE / "inputs" / "probe_c_marker.npz")
    marker_rms = marker["rms"].astype(np.float32).reshape(64)
    marker_expected = np.load(BASE / "probe_c_marker_expected.npz")["out_fp16"].astype(np.float16).reshape(64, 896)

    rows_c_real = []
    for t in range(64):
        st = stats(c_real_ort[t], c_real_npu[t])
        alpha_fit, alpha_resid = fit_alpha(c_real_ort[t], c_real_npu[t])
        rows_c_real.append({
            "token": t, "region": region(t),
            "max_abs_err": st["max_abs"], "mean_abs_err": st["mean_abs"],
            "rmse": st["rmse"], "cos": st["cos"],
            "alpha_fit": alpha_fit, "alpha_resid_max": alpha_resid,
            "exact_fp16_equal": bool(np.array_equal(c_real_npu[t], c_real_ort[t].astype(np.float16))),
        })
    write_csv(OUT / "probe_c_real_rows.csv", rows_c_real)

    rows_c_marker = []
    w64 = weight.astype(np.float64)
    ww = float(np.dot(w64, w64))
    for t in range(64):
        y = c_marker_npu[t].astype(np.float64)
        # y = w / d  ->  d_hat = sum(w^2)/sum(w*y)
        wy = float(np.dot(w64, y))
        d_hat = ww / wy if wy != 0 else float("nan")
        own_err = float(np.max(np.abs(y - marker_expected[t].astype(np.float64))))
        # candidate matching among input rms rows (and expected w/rms[k])
        cand_errs = []
        for k in range(64):
            pred = w64 / float(marker_rms[k])
            cand_errs.append(float(np.max(np.abs(y - pred))))
        best_k = int(np.argmin(cand_errs))
        # exact fp16 equality with own expected
        exact_own = int(np.sum(c_marker_npu[t] == marker_expected[t]))
        rows_c_marker.append({
            "token": t, "region": region(t),
            "input_rms": float(marker_rms[t]),
            "inferred_divisor_ls": d_hat,
            "inferred_over_input": d_hat / float(marker_rms[t]),
            "max_abs_err_vs_own_expected": own_err,
            "mean_abs_err_vs_own_expected": float(np.mean(np.abs(y - marker_expected[t].astype(np.float64)))),
            "best_match_rms_row": best_k,
            "best_match_rms_value": float(marker_rms[best_k]),
            "best_match_max_abs_err": cand_errs[best_k],
            "exact_equal_channels_own": exact_own,
            "pred_ratio_rms_t_over_t1": float(marker_rms[t] / marker_rms[t + 1]) if t < 63 else float("nan"),
        })
    write_csv(OUT / "probe_c_marker_rows.csv", rows_c_marker)

    summary["probes"]["C"] = {
        "metadata": rep_c["output_meta"],
        "input_readback_all_match": all(c["input_readback_all_match"] for c in rep_c["cases"].values()),
        "stability": {k: v["stability"] for k, v in rep_c["cases"].items()},
        "real": {
            "overall": stats(c_real_ort, c_real_npu),
            "max_abs_diff_vs_ORT": float(np.max(np.abs(c_real_npu.astype(np.float64) - c_real_ort.astype(np.float64)))),
            "all_rows_fp16_exact_equal": bool(all(r["exact_fp16_equal"] for r in rows_c_real)),
            "per_row_max_abs_err_max": float(max(r["max_abs_err"] for r in rows_c_real)),
            "rows_finite": bool(np.isfinite(c_real_npu).all()),
            "n_mismatch_elements_vs_ORT": int(np.count_nonzero(c_real_npu != c_real_ort.astype(np.float16))),
            "n_total_elements": int(c_real_ort.size),
            "mismatch_fraction_vs_ORT": float(np.mean(c_real_npu != c_real_ort.astype(np.float16))),
            "rows_with_nonzero_err_vs_ORT": [int(t) for t in range(64) if not np.array_equal(c_real_npu[t], c_real_ort[t].astype(np.float16))],
            "max_abs_err_of_mismatch_rows": float(max(r["max_abs_err"] for r in rows_c_real)),
        },
        "marker": {
            "overall_own_expected": stats(marker_expected, c_marker_npu),
            "max_abs_err_vs_own_expected": float(max(r["max_abs_err_vs_own_expected"] for r in rows_c_marker)),
            "rows_finite": bool(np.isfinite(c_marker_npu).all()),
            "all_best_match_is_own_row": bool(all(r["best_match_rms_row"] == r["token"] for r in rows_c_marker)),
            "all_elements_bit_equal_own_expected": bool(np.array_equal(c_marker_npu, marker_expected)),
            "n_mismatch_elements_vs_own_expected": int(np.count_nonzero(c_marker_npu != marker_expected)),
            "max_inferred_over_input": float(max(r["inferred_over_input"] for r in rows_c_marker)),
            "min_inferred_over_input": float(min(r["inferred_over_input"] for r in rows_c_marker)),
            "rows_mismatch_best": [
                {"token": r["token"], "input_rms": r["input_rms"], "best_match_row": r["best_match_rms_row"],
                 "inferred_divisor_ls": r["inferred_divisor_ls"], "max_abs_err_vs_own": r["max_abs_err_vs_own_expected"],
                 "best_match_max_abs_err": r["best_match_max_abs_err"]}
                for r in rows_c_marker if r["best_match_rms_row"] != r["token"] or r["max_abs_err_vs_own_expected"] > 1e-3
            ],
        },
    }

    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # console summary
    print("=== PROBE A ===")
    print("overall max_abs=%.8f mean_abs=%.8f rmse=%.8f cos=%.8f" % (
        st_a_all["max_abs"], st_a_all["mean_abs"], st_a_all["rmse"], st_a_all["cos"]))
    print("max|NPU-ORT|=%.8f  max|ORT-numpy|=%.8f" % (st_a_ort_diff, st_a_ort_np))
    print("A normal rows max_abs max=%.8f, misaligned rows max_abs min=%.8f" % (
        summary["probes"]["A"]["normal_max_abs_err_max"], summary["probes"]["A"]["misaligned_max_abs_err_min"]))
    print("A per-token: token region max_abs alpha_fit pred_err")
    for r in rows_a:
        print("A %2d %-10s max_abs=%.7f alpha=%.6f alpha_err=%s resid=%.2e" % (
            r["token"], r["region"], r["max_abs_err"], r["alpha_fit"],
            ("%.3e" % r["alpha_err_vs_next_row_pred"]) if np.isfinite(r["alpha_err_vs_next_row_pred"]) else "nan",
            r["alpha_resid_max"]))
    print("A boundary:", json.dumps(summary["probes"]["A"]["boundary_rows"], indent=2))
    print("A max element:", summary["probes"]["A"]["max_err_element"])

    print("\n=== PROBE B ===")
    print("max|npu-ORT|=%.8f max|npu-cpu|=%.8f mean|npu-cpu|=%.8f" % (
        summary["probes"]["B"]["max_abs_diff_vs_ORT"], summary["probes"]["B"]["max_abs_err_vs_cpu_rms"],
        summary["probes"]["B"]["mean_abs_err_vs_cpu_rms"]))
    print("nearest mapping blocks:", summary["probes"]["B"]["nearest_mapping_summary"])
    print("B per-token boundary:", json.dumps(summary["probes"]["B"]["boundary"], indent=2))
    print("B per-token rows:")
    for r in rows_b:
        print("B %2d %-10s cpu=%.6f npu=%.6f err_this=%.6e ratio=%.5f nearest=%2d err_next=%.3e ratio_next=%.5f" % (
            r["token"], r["region"], r["cpu_rms"], r["npu_rms"], r["abs_err_vs_this_row"],
            r["ratio_npu_over_this"], r["nearest_ref_row"], r["abs_err_vs_next_row"], r["ratio_npu_over_next"]))

    print("\n=== PROBE C ===")
    print("real overall:", json.dumps(summary["probes"]["C"]["real"], indent=2))
    print("marker summary:", json.dumps({k: v for k, v in summary["probes"]["C"]["marker"].items() if k != "rows_mismatch_best"}, indent=2))
    print("marker mismatching rows:", json.dumps(summary["probes"]["C"]["marker"]["rows_mismatch_best"], indent=2))
    print("marker per-token:")
    for r in rows_c_marker:
        print("Cmark %2d %-10s rms=%.2f d_hat=%.5f ratio=%.5f maxerr=%.3e best_row=%2d best_err=%.3e exact=%d" % (
            r["token"], r["region"], r["input_rms"], r["inferred_divisor_ls"], r["inferred_over_input"],
            r["max_abs_err_vs_own_expected"], r["best_match_rms_row"], r["best_match_max_abs_err"],
            r["exact_equal_channels_own"]))


if __name__ == "__main__":
    main()