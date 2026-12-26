"""Analyze Ascend 310B4 Qwen2.5 0.5B two-layer .om outputs vs ONNX Runtime reference.

All error statistics are computed in FP32 from the float16 tensors stored in the
NPZ files. Produces a summary JSON per dataset plus a per-token CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

KINDS = ("new_k", "new_v")
LAYERS = (0, 1)


def _cosine(r: np.ndarray, a: np.ndarray) -> float:
    rf = r.astype(np.float64).ravel()
    af = a.astype(np.float64).ravel()
    denom = float(np.linalg.norm(rf) * np.linalg.norm(af))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(rf, af) / denom)


def _basic_stats(r: np.ndarray, a: np.ndarray) -> dict[str, Any]:
    rf = r.astype(np.float32)
    af = a.astype(np.float32)
    diff = af - rf
    adiff = np.abs(diff)
    flat_adiff = adiff.ravel()
    flat_max = int(np.argmax(flat_adiff))
    idx = np.unravel_index(flat_max, adiff.shape)
    return {
        "max_abs_err": float(flat_adiff[flat_max]),
        "mean_abs_err": float(adiff.mean()),
        "rmse": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
        "cosine_similarity": _cosine(rf, af),
        "ref_min": float(rf.min()),
        "ref_max": float(rf.max()),
        "ref_mean": float(rf.mean()),
        "ref_std": float(rf.std()),
        "npu_min": float(af.min()),
        "npu_max": float(af.max()),
        "npu_mean": float(af.mean()),
        "npu_std": float(af.std()),
        "max_err_index": [int(x) for x in idx],
        "ref_at_max_err": float(rf[idx]),
        "npu_at_max_err": float(af[idx]),
        "npu_is_finite": bool(np.isfinite(af).all()),
        "ref_is_finite": bool(np.isfinite(rf).all()),
    }


def _layer_kind_stats(r: np.ndarray, a: np.ndarray) -> dict[str, Any]:
    """r, a: [num_kv_heads, seq_len, head_dim] for one layer and one of K/V."""
    out = _basic_stats(r, a)
    # Per-head stats.
    per_head: dict[str, Any] = {}
    for h in range(r.shape[0]):
        per_head[f"head_{h}"] = _basic_stats(r[h], a[h])
    out["per_head"] = per_head
    # Head-swap / cross-head cosine matrix.
    nh = r.shape[0]
    out["head_cross_cosine"] = [
        [_cosine(r[i], a[j]) for j in range(nh)] for i in range(nh)
    ]
    # Channel shift scan (detect channel misalignment).
    d = r.shape[-1]
    shift_best = None
    for s in range(-(d - 1), d):
        if s >= 0:
            rr = r[..., : d - s]
            aa = a[..., s:]
        else:
            rr = r[..., -s:]
            aa = a[..., : d + s]
        c = _cosine(rr, aa)
        if shift_best is None or c > shift_best[1]:
            shift_best = (s, c)
    out["channel_shift_best"] = {"shift": int(shift_best[0]), "cosine": float(shift_best[1])}
    out["channel_shift_zero_cosine"] = _cosine(r, a)
    # Global least-squares scale a ~= alpha * r.
    r64 = r.astype(np.float64)
    a64 = a.astype(np.float64)
    denom = float(np.sum(r64 * r64))
    alpha = float(np.sum(a64 * r64) / denom) if denom else float("nan")
    out["ls_scale_alpha"] = alpha
    out["mean_ratio"] = float(a64.mean() / r64.mean()) if r64.mean() != 0 else float("nan")
    out["std_ratio"] = float(a64.std() / r64.std()) if r64.std() != 0 else float("nan")
    if np.isfinite(alpha) and alpha != 0:
        out["max_abs_err_after_ls_scale"] = float(np.max(np.abs(a64 - alpha * r64)))
    # Per-channel mean abs error (layout anomalies show up as uneven channels).
    ch_mae = np.abs(a64 - r64).mean(axis=(0, 1))
    out["channel_mae_summary"] = {
        "first_half_mean": float(ch_mae[: d // 2].mean()),
        "second_half_mean": float(ch_mae[d // 2 :].mean()),
        "min": float(ch_mae.min()),
        "max": float(ch_mae.max()),
        "argmax_channel": int(ch_mae.argmax()),
        "argmin_channel": int(ch_mae.argmin()),
    }
    return out


def _token_rows(
    tag: str,
    ref: np.ndarray,
    npu: np.ndarray,
    layer: int,
    kind: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (csv_rows, per_token_summary) for one layer/kind over all heads/tokens."""
    rows: list[dict[str, Any]] = []
    nh, seq_len, d = ref.shape
    for h in range(nh):
        for t in range(seq_len):
            r = ref[h, t].astype(np.float32)
            a = npu[h, t].astype(np.float32)
            diff = a - r
            adiff = np.abs(diff)
            c = int(np.argmax(adiff))
            rows.append(
                {
                    "dataset": tag,
                    "layer": layer,
                    "kind": kind,
                    "head": h,
                    "token": t,
                    "max_abs_err": float(adiff[c]),
                    "mean_abs_err": float(adiff.mean()),
                    "rmse": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
                    "cosine_similarity": _cosine(r, a),
                    "argmax_channel": c,
                    "ref_at_argmax_channel": float(r[c]),
                    "npu_at_argmax_channel": float(a[c]),
                }
            )
    return rows, []


def analyze(tag: str, ref_path: Path, npu_path: Path, out_dir: Path) -> dict[str, Any]:
    ref = np.load(ref_path)
    npu = np.load(npu_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_len = int(ref["ref_new_k"].shape[2])

    summary: dict[str, Any] = {
        "tag": tag,
        "ref_npz": str(ref_path),
        "npu_npz": str(npu_path),
        "seq_len": seq_len,
        "tensors": {
            "ref_logits_shape": list(ref["ref_logits"].shape),
            "ref_logits_dtype": str(ref["ref_logits"].dtype),
            "ref_new_k_shape": list(ref["ref_new_k"].shape),
            "ref_new_v_shape": list(ref["ref_new_v"].shape),
            "npu_shapes": {k: [int(x) for x in npu[k].shape] for k in ("logits", "new_k", "new_v")},
            "npu_dtypes": {k: str(npu[k].dtype) for k in ("logits", "new_k", "new_v")},
        },
        "logits": _basic_stats(ref["ref_logits"], npu["logits"]),
        "layers": {},
        "logits_argmax": {
            "ref": int(np.argmax(ref["ref_logits"].astype(np.float32))),
            "npu": int(np.argmax(npu["logits"].astype(np.float32))),
        },
    }
    summary["logits_argmax"]["match"] = (
        summary["logits_argmax"]["ref"] == summary["logits_argmax"]["npu"]
    )

    all_rows: list[dict[str, Any]] = []
    for layer in LAYERS:
        layer_block: dict[str, Any] = {}
        for kind in KINDS:
            r = ref[f"ref_{kind}"][layer]
            a = npu[kind][layer]
            block = _layer_kind_stats(r, a)
            # Per-token error table for this layer/kind.
            tok_rows: list[dict[str, Any]] = []
            for h in range(r.shape[0]):
                for t in range(r.shape[1]):
                    rh = r[h, t].astype(np.float32)
                    ah = a[h, t].astype(np.float32)
                    diff = ah - rh
                    adiff = np.abs(diff)
                    c = int(np.argmax(adiff))
                    tok_rows.append(
                        {
                            "dataset": tag,
                            "layer": layer,
                            "kind": kind,
                            "head": h,
                            "token": t,
                            "max_abs_err": float(adiff[c]),
                            "mean_abs_err": float(adiff.mean()),
                            "rmse": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
                            "cosine_similarity": _cosine(rh, ah),
                            "argmax_channel": c,
                            "ref_at_argmax_channel": float(rh[c]),
                            "npu_at_argmax_channel": float(ah[c]),
                        }
                    )
            all_rows.extend(tok_rows)
            block["token_summary"] = _token_summary(tok_rows, r.shape[0], seq_len)
            block["token_errors"] = tok_rows
            layer_block[kind] = block
        summary["layers"][f"layer_{layer}"] = layer_block

    # CSV per-token errors.
    csv_path = out_dir / "token_errors.csv"
    fieldnames = [
        "dataset",
        "layer",
        "kind",
        "head",
        "token",
        "max_abs_err",
        "mean_abs_err",
        "rmse",
        "cosine_similarity",
        "argmax_channel",
        "ref_at_argmax_channel",
        "npu_at_argmax_channel",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    summary["token_errors_csv"] = str(csv_path)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _token_summary(rows: list[dict[str, Any]], n_heads: int, seq_len: int) -> dict[str, Any]:
    """Summarize per-token error properties for one (layer, kind)."""
    by_head: dict[str, Any] = {}
    for h in range(n_heads):
        hrows = [r for r in rows if r["head"] == h]
        by_t = np.array([r["max_abs_err"] for r in hrows], dtype=np.float64)
        mean_t = np.array([r["mean_abs_err"] for r in hrows], dtype=np.float64)
        t = np.arange(len(hrows), dtype=np.float64)
        if len(hrows) > 1 and by_t.std() > 0:
            trend_corr = float(np.corrcoef(t, by_t)[0, 1])
        else:
            trend_corr = float("nan")
        jumps = {}
        for k in (8, 16, 32, 48):
            if k < len(hrows) and by_t[k - 1] > 0:
                jumps[f"ratio_{k}_to_{k-1}"] = float(by_t[k] / by_t[k - 1])
            else:
                jumps[f"ratio_{k}_to_{k-1}"] = None
        by_head[f"head_{h}"] = {
            "token0_max_abs_err": float(by_t[0]) if len(by_t) else None,
            "token0_mean_abs_err": float(mean_t[0]) if len(mean_t) else None,
            "token_last_max_abs_err": float(by_t[-1]) if len(by_t) else None,
            "max_abs_err_min": float(by_t.min()) if len(by_t) else None,
            "max_abs_err_max": float(by_t.max()) if len(by_t) else None,
            "max_abs_err_mean": float(by_t.mean()) if len(by_t) else None,
            "trend_corr_token_vs_maxerr": trend_corr,
            "jumps": jumps,
            "per_token_max_abs_err": [float(x) for x in by_t.tolist()],
            "per_token_mean_abs_err": [float(x) for x in mean_t.tolist()],
        }
    return {"heads": by_head}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--ref-npz", type=Path, required=True)
    parser.add_argument("--npu-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    s = analyze(args.tag, args.ref_npz, args.npu_npz, args.out_dir)
    print(json.dumps(s, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())