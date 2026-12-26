"""Analyze single-token perturbation results: measured alpha vs RMS predictions."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\document\文件\简历\EdgeNLU-KD")
sys.path.insert(0, str(ROOT))
from deploy_ascend310b.export_qwen25_static_kv_onnx import GGUFReader  # noqa: E402

BASE = ROOT / "artifacts/step5/qwen_om_poc"
PERT = BASE / "perturbation"
EPS = 1e-6


def main() -> None:
    reader = GGUFReader(ROOT / "artifacts/step4/deploy/05b_best_f16.gguf")
    emb = reader.read_tensor("token_embd.weight", as_dtype=np.float32)
    bv = reader.read_tensor("blk.0.attn_v.bias", as_dtype=np.float32)

    manifest = json.loads((PERT / "manifest.json").read_text(encoding="utf-8"))
    a_case = next(c for c in manifest["cases"] if c["case_id"] == "A_baseline")
    a_obs = a_case["observe_token"]
    a_data = np.load(PERT / "cases/A_baseline.npz")
    a_out = np.load(PERT / "outputs/A_baseline_outputs.npz")

    def npu_v(A: np.ndarray, obs: int) -> np.ndarray:
        return A[0, :, obs, :].astype(np.float64)

    def measure_alpha(v_ort: np.ndarray, v_npu: np.ndarray, bvh: np.ndarray):
        d = v_ort - bvh
        m = v_npu - bvh
        alpha = float(d @ m / (d @ d))
        resid = float(np.abs(m - alpha * d).max())
        cos = float(d @ m / (np.linalg.norm(d) * np.linalg.norm(m)))
        return alpha, resid, cos

    # reference baseline rows for all tokens (for delta reporting)
    base_npu_v_all = a_out["run0_new_v"][0].astype(np.float64)  # [2,64,64]
    base_ort_v_all = a_data["ref_new_v"][0].astype(np.float64)

    rows = []
    for c in manifest["cases"]:
        cid = c["case_id"]
        obs = int(c["observe_token"])
        data = np.load(PERT / "cases" / f"{cid}.npz")
        out = np.load(PERT / "outputs" / f"{cid}_outputs.npz")
        ids = data["input_ids"][0].astype(np.int64)
        id_obs = int(ids[obs])
        id_next = int(ids[obs + 1]) if obs + 1 < 64 else None
        rms_obs = float(np.sqrt(np.mean(emb[id_obs].astype(np.float64) ** 2) + EPS))
        rms_next = float(np.sqrt(np.mean(emb[id_next].astype(np.float64) ** 2) + EPS)) if id_next is not None else None
        pred_next = rms_obs / rms_next if rms_next is not None else None

        v_ort0 = data["ref_new_v"][0, :, obs, :].astype(np.float64)
        v_npu0 = out["run0_new_v"][0, :, obs, :].astype(np.float64)

        alphas_per_head = []
        resid_max = 0.0
        cos_min = 1.0
        for h in range(2):
            bvh = bv[h * 64:(h + 1) * 64].astype(np.float64)
            a, r, cos_v = measure_alpha(v_ort0[h], v_npu0[h], bvh)
            alphas_per_head.append(a)
            resid_max = max(resid_max, r)
            cos_min = min(cos_min, cos_v)
        alpha_meas = float(np.mean(alphas_per_head))
        head_diff = float(abs(alphas_per_head[0] - alphas_per_head[1]))

        # alpha measured separately per run (stability)
        run_alphas = []
        for run in range(3):
            vn = out[f"run{run}_new_v"][0, :, obs, :].astype(np.float64)
            vals = []
            for h in range(2):
                bvh = bv[h * 64:(h + 1) * 64].astype(np.float64)
                vals.append(measure_alpha(v_ort0[h], vn[h], bvh)[0])
            run_alphas.append(vals)

        # deltas vs A at observed row
        delta_npu = float(np.abs(v_npu0 - base_npu_v_all[:, obs, :]).max())
        delta_ort = float(np.abs(v_ort0 - base_ort_v_all[:, obs, :]).max())
        err_vs_ort = float(np.abs(v_npu0 - v_ort0).max())
        l2_rel_vs_ort = float(np.linalg.norm(v_npu0 - v_ort0) / np.linalg.norm(v_ort0))

        # baseline measured alpha at same observed token from A
        v_ort_A = a_data["ref_new_v"][0, :, obs, :].astype(np.float64)
        v_npu_A = a_out["run0_new_v"][0, :, obs, :].astype(np.float64)
        alpha_A = float(np.mean([
            measure_alpha(v_ort_A[h], v_npu_A[h], bv[h * 64:(h + 1) * 64].astype(np.float64))[0]
            for h in range(2)
        ]))

        row = {
            "case_id": cid,
            "group": c["group"],
            "observe_token": obs,
            "observe_token_id": id_obs,
            "tokens_changed": ";".join(f"{x['pos']}:{x['old_token_id']}->{x['new_token_id']}" for x in c["token_ids_changed"]) or "-",
            "row_obs_token_id": id_obs,
            "row_obs_plus1_token_id": id_next,
            "rms_obs": rms_obs,
            "rms_obs_plus1": rms_next,
            "alpha_meas_mean": alpha_meas,
            "alpha_meas_head0": alphas_per_head[0],
            "alpha_meas_head1": alphas_per_head[1],
            "alpha_head_abs_diff": head_diff,
            "alpha_meas_run_min": float(np.min(run_alphas)),
            "alpha_meas_run_max": float(np.max(run_alphas)),
            "alpha_pred_next_row": pred_next,
            "alpha_pred_own_row": 1.0,
            "alpha_meas_baseline_A": alpha_A,
            "abs_err_vs_next_pred": (abs(alpha_meas - pred_next) if pred_next is not None else None),
            "rel_err_vs_next_pred": (abs(alpha_meas - pred_next) / pred_next if pred_next is not None else None),
            "alpha_affine_residual_max": resid_max,
            "alpha_affine_cos_min": cos_min,
            "delta_ort_L0V_row_obs_vs_A": delta_ort,
            "delta_npu_L0V_row_obs_vs_A": delta_npu,
            "npu_vs_ort_L0V_row_obs_max_abs": err_vs_ort,
            "npu_vs_ort_L0V_row_obs_l2_rel": l2_rel_vs_ort,
            "description": c["description"],
        }
        rows.append(row)

    out_dir = PERT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "perturbation_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "perturbation_analysis.json").write_text(
        json.dumps({"rms_eps": EPS, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    hdr = ("case", "obs", "changed", "a_meas", "pred_next", "pred_own", "rel_next%",
           "aL0V_delta_ort", "aL0V_delta_npu", "npu-ort_max", "aff_resid")
    print(" | ".join(hdr))
    for r in rows:
        rel = "" if r["rel_err_vs_next_pred"] is None else f"{100*r['rel_err_vs_next_pred']:.4f}"
        pn = "None" if r["alpha_pred_next_row"] is None else f"{r['alpha_pred_next_row']:.5f}"
        print(f"{r['case_id']} | t={r['observe_token']} | {r['tokens_changed']} | "
              f"a={r['alpha_meas_mean']:.5f} | pred_next={pn} | own=1.0 | rel={rel}% | "
              f"dORT={r['delta_ort_L0V_row_obs_vs_A']:.3g} | dNPU={r['delta_npu_L0V_row_obs_vs_A']:.5g} | "
              f"npu-ort={r['npu_vs_ort_L0V_row_obs_max_abs']:.5g} | resid={r['alpha_affine_residual_max']:.3g}")
    print("\nkey theoretical constants:")
    for tid in (4906, 1564, 4074, 7568):
        rr = float(np.sqrt(np.mean(emb[tid].astype(np.float64) ** 2) + EPS))
        print(f"  RMS(emb[{tid}]) = {rr:.8f}")
    print("  RMS(4906)/RMS(7568) = %.6f" % (float(np.sqrt(np.mean(emb[4906].astype(np.float64)**2)+EPS)) / float(np.sqrt(np.mean(emb[7568].astype(np.float64)**2)+EPS))))
    print("  RMS(4906)/RMS(1564) = %.6f" % (float(np.sqrt(np.mean(emb[4906].astype(np.float64)**2)+EPS)) / float(np.sqrt(np.mean(emb[1564].astype(np.float64)**2)+EPS))))


if __name__ == "__main__":
    main()