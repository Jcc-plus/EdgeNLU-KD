"""Independent recheck of RMSNorm next-row denominator hypothesis for S64."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\document\文件\简历\EdgeNLU-KD")
sys.path.insert(0, str(ROOT))
from deploy_ascend310b.export_qwen25_static_kv_onnx import GGUFReader  # noqa: E402


def main() -> None:
    gguf = ROOT / "artifacts/step4/deploy/05b_best_f16.gguf"
    base = ROOT / "artifacts/step5/qwen_om_poc"
    out_dir = base / "raw_outputs/analysis/perturbation_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(gguf)
    emb = reader.read_tensor("token_embd.weight", as_dtype=np.float32)
    bv = reader.read_tensor("blk.0.attn_v.bias", as_dtype=np.float32)
    eps = np.float32(1e-6)

    ref = np.load(base / "ref_s64.npz")
    npu = np.load(base / "raw_outputs/poc_static_s64_outputs.npz")
    ids = ref["input_ids"][0].astype(np.int64)
    x = emb[ids].astype(np.float64)  # [64,896]
    # ORT runs in fp32 RMSNorm; use same eps as config (1e-6).
    rms = np.sqrt(np.mean(x * x, axis=-1) + float(eps))

    vr = ref["ref_new_v"][0].astype(np.float64)  # [2,64,64]
    va = npu["new_v"][0].astype(np.float64)
    alphas = np.zeros((64, 2))
    for t in range(64):
        for h in range(2):
            b = bv[h * 64:(h + 1) * 64].astype(np.float64)
            d = vr[h, t] - b
            m = va[h, t] - b
            alphas[t, h] = float(d @ m / (d @ d))
    alpha = alphas.mean(axis=1)
    alpha_head_diff = np.abs(alphas[:, 0] - alphas[:, 1])

    # Hypotheses
    pred_next = np.full(64, np.nan)
    pred_next[:63] = rms[:63] / rms[1:64]

    rows = []
    for t in range(64):
        a = alpha[t]
        p = pred_next[t] if t < 63 else float("nan")
        abs_err = abs(a - p) if np.isfinite(p) else float("nan")
        rel_err = abs(a - p) / p if np.isfinite(p) else float("nan")
        rows.append(
            {
                "token": t,
                "token_id": int(ids[t]),
                "rms": float(rms[t]),
                "rms_next": float(rms[t + 1]) if t < 63 else None,
                "alpha_meas_head0": float(alphas[t, 0]),
                "alpha_meas_head1": float(alphas[t, 1]),
                "alpha_meas_mean": float(a),
                "alpha_head_abs_diff": float(alpha_head_diff[t]),
                "alpha_pred_next_row": float(p) if np.isfinite(p) else None,
                "abs_err": float(abs_err) if np.isfinite(abs_err) else None,
                "rel_err": float(rel_err) if np.isfinite(rel_err) else None,
            }
        )

    with (out_dir / "alpha_recheck.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def seg(lo: int, hi: int) -> list[dict]:
        return rows[lo : hi + 1]

    summary = {
        "rms_eps": float(eps),
        "alpha_definition": "measured from Layer0 new_v de-bias: V_npu-bv = alpha*(V_ort-bv); predicted = RMS(emb[t])/RMS(emb[t+1])",
        "segments": {},
        "boundary": {t: rows[t] for t in (16, 33, 50, 63)},
        "all_tokens": rows,
    }
    for name, lo, hi in (
        ("8-15", 8, 15),
        ("25-32", 25, 32),
        ("42-49", 42, 49),
        ("57-62", 57, 62),
    ):
        rr = seg(lo, hi)
        rels = [r["rel_err"] for r in rr if r["rel_err"] is not None]
        abss = [r["abs_err"] for r in rr if r["abs_err"] is not None]
        summary["segments"][name] = {
            "tokens": [lo, hi],
            "summary": [r["token"] for r in rr],
            "max_abs_err": max(abss) if abss else None,
            "max_rel_err": max(rels) if rels else None,
            "mean_rel_err": float(np.mean(rels)) if rels else None,
            "rows": rr,
        }

    (out_dir / "alpha_recheck_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("token |  id  |  rms    | rms_next | alpha_meas | alpha_pred | abs_err   | rel_err")
    for t in range(64):
        r = rows[t]
        if r["alpha_pred_next_row"] is None:
            print(f"{t:5d} | {r['token_id']:4d} | {r['rms']:.5f} | {'--':>8} | {r['alpha_meas_mean']:.5f} | {'--':>9} | {'--':>9} | {'--':>9}")
        else:
            print(
                f"{t:5d} | {r['token_id']:4d} | {r['rms']:.5f} | {r['rms_next']:.5f} | "
                f"{r['alpha_meas_mean']:.5f} | {r['alpha_pred_next_row']:.5f} | {r['abs_err']:.6f} | {100*r['rel_err']:.4f}%"
            )
    print("\n== segment summary ==")
    for name, v in summary["segments"].items():
        print(name, "max_abs_err=%.6g max_rel_err=%.6g%% mean_rel_err=%.6g%%" % (
            v["max_abs_err"], 100 * v["max_rel_err"], 100 * v["mean_rel_err"]))
    print("\n== boundary ==")
    for t in (16, 33, 50, 63):
        r = rows[t]
        print(t, "alpha_meas=%.6f alpha_pred=%s rel=%s" % (
            r["alpha_meas_mean"],
            "None" if r["alpha_pred_next_row"] is None else "%.6f" % r["alpha_pred_next_row"],
            "None" if r["rel_err"] is None else "%.4f%%" % (100 * r["rel_err"]),
        ))
    print("\nhead0/head1 alpha max diff:", float(alpha_head_diff.max()))


if __name__ == "__main__":
    main()