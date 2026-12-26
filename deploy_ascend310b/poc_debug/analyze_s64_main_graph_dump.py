#!/usr/bin/env python3
"""Step-5 analysis of ACL Dump from the original static S64 two-layer OM.

Decodes S64 Layer-0 RMSNorm dumps (including FRACTAL_NZ -> ND conversion),
compares every observable compiled node against ONNX Runtime intermediate
references, and writes CSV/JSON reports under:
artifacts/step5/qwen_om_poc/main_graph_dump/analysis/
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

try:
    import numpy as np
    import onnx
    from onnx import numpy_helper
except ModuleNotFoundError:
    # Local uv cache is used on the authoring workstation; normal .venv installs
    # do not need this fallback.
    fallback = Path(r"C:\Users\123\AppData\Local\uv\cache\archive-v0\mXU1Pq4hrE8T2U7m\Lib\site-packages")
    if fallback.exists():
        sys.path.insert(0, str(fallback))
    import numpy as np
    import onnx
    from onnx import numpy_helper

import parse_acl_dump as P

BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc"
DUMP_PARENT = BASE / "main_graph_dump" / "dump_s64_layer0"
ORT_NPZ = BASE / "main_graph_dump" / "ref_ort_intermediates" / "ort_intermediates_s64.npz"
OUT_DIR = BASE / "main_graph_dump" / "analysis"
RUN_REPORT = BASE / "main_graph_dump" / "run_s64_dump" / "main_om_dump_run_report.json"
RUN_OUTPUT_NPZ = BASE / "main_graph_dump" / "run_s64_dump" / "poc_static_s64_dump_outputs.npz"
ORIGINAL_ONNX = BASE / "qwen25_05b_l2_static_s64.onnx"

KEY_ROWS = [0, 7, 8, 9, 15, 16, 17, 25, 33, 42, 50, 57, 63]
BOUNDARY_ROWS = [16, 33, 50, 63]


def find_dump_dir() -> Path:
    candidates = list(DUMP_PARENT.glob("*/0/qwen25_05b_l2_static_s64/1/0"))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one S64 dump dir, found: {candidates}")
    return candidates[0]


def collect_files(dump_dir: Path) -> dict[tuple[str, str], Path]:
    files = {}
    for f in sorted(dump_dir.iterdir()):
        if not f.is_file():
            continue
        parts = f.name.split(".")
        if len(parts) < 2:
            continue
        files[(parts[0], parts[1])] = f
    return files


def find_file(files: dict[tuple[str, str], Path], op_type: str, op_name: str) -> Path:
    for (t, n), f in files.items():
        if t == op_type and n == op_name:
            return f
    raise KeyError((op_type, op_name))


def nz_to_nd(raw: np.ndarray, meta: dict) -> np.ndarray:
    """Convert 5-D FRACTAL_NZ [N,C1,H,W,C0] to original ND [N,H*W,C1*C0]."""
    arr = raw.reshape(meta["shape"])
    if meta.get("format") == "FORMAT_FRACTAL_NZ" and len(meta.get("shape", [])) == 5:
        # Verified empirically: raw axes (N, C1, H=4, W=16, C0=16) map to
        # logical ND rows (H*W=64) and channels (C1*C0=896).
        arr = arr.transpose(0, 2, 3, 1, 4)
    return np.ascontiguousarray(arr).reshape(meta["original_shape"])


def get_tensor(files, op_type, op_name, role, idx=0):
    path = find_file(files, op_type, op_name)
    tensors = P.parse_dump_file(path)["tensors"]
    chosen = [t for t in tensors if t["role"] == role][idx]
    arr = P.decode_tensor(chosen)
    if chosen.get("format") == "FORMAT_FRACTAL_NZ" and len(chosen.get("shape", [])) == 5:
        arr = nz_to_nd(arr, chosen)
    return arr, chosen


def metrics(npu: np.ndarray, ref: np.ndarray) -> dict:
    a = np.asarray(npu, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    d = a - b
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    cosine = float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 1.0
    return {
        "max_abs": float(np.max(np.abs(d))),
        "mean_abs": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "cosine": cosine,
    }


def row_metrics(npu: np.ndarray, ref: np.ndarray):
    a = np.asarray(npu, dtype=np.float64).reshape(64, -1)
    b = np.asarray(ref, dtype=np.float64).reshape(64, -1)
    d = a - b
    slopes = (a * b).sum(axis=1) / (b * b).sum(axis=1)
    max_abs = np.max(np.abs(d), axis=1)
    mean_abs = np.mean(np.abs(d), axis=1)
    rmse = np.sqrt(np.mean(d * d, axis=1))
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    cos = (a * b).sum(axis=1) / np.where(norm_a * norm_b > 0, norm_a * norm_b, 1.0)
    return slopes, max_abs, mean_abs, rmse, cos


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_dir = find_dump_dir()
    files = collect_files(dump_dir)
    ort = np.load(ORT_NPZ)

    # ---- Extract dumped tensors ----
    embed_out, meta_embed = get_tensor(files, "TransData", "trans_TransData_32", "input", 0)
    td_out, meta_td_out = get_tensor(files, "TransData", "trans_TransData_32", "output", 0)
    c1_in, _ = get_tensor(files, "Cast", "l0_anorm_c1", "input", 0)
    c1_out, _ = get_tensor(files, "Cast", "l0_anorm_c1", "output", 0)
    sq_in, _ = get_tensor(
        files,
        "Square",
        "l0_anorm_sqn_SquarePartitionedCall_l0_anorm_rm_ReduceMean_48",
        "input",
        0,
    )
    mean_npu, meta_mean = get_tensor(
        files,
        "Square",
        "l0_anorm_sqn_SquarePartitionedCall_l0_anorm_rm_ReduceMean_48",
        "output",
        0,
    )
    add_in0, _ = get_tensor(files, "Add", "l0_anorm_ael0_anorm_sqrt", "input", 0)
    add_eps, _ = get_tensor(files, "Add", "l0_anorm_ael0_anorm_sqrt", "input", 1)
    rms_npu, meta_rms = get_tensor(files, "Add", "l0_anorm_ael0_anorm_sqrt", "output", 0)
    div_in0, _ = get_tensor(files, "RealDiv", "l0_anorm_divn", "input", 0)
    div_in1, _ = get_tensor(files, "RealDiv", "l0_anorm_divn", "input", 1)
    div_npu, meta_div = get_tensor(files, "RealDiv", "l0_anorm_divn", "output", 0)
    mul_in0, _ = get_tensor(files, "Mul", "l0_anorm_muln", "input", 0)
    mul_in1, _ = get_tensor(files, "Mul", "l0_anorm_muln", "input", 1)
    mul_npu, meta_mul = get_tensor(files, "Mul", "l0_anorm_muln", "output", 0)
    c2_in, _ = get_tensor(files, "Cast", "l0_anorm_c2", "input", 0)
    out_npu, meta_out = get_tensor(files, "Cast", "l0_anorm_c2", "output", 0)
    v_in0, meta_v_in0 = get_tensor(
        files,
        "BatchMatMulV2",
        "l0_vmmfunction_graph_0_l0_vmml0_vmmfunction_graph_0_l0_vmm_pass_1",
        "input",
        0,
    )
    v_npu, meta_v_out = get_tensor(
        files,
        "BatchMatMulV2",
        "l0_vmmfunction_graph_0_l0_vmml0_vmmfunction_graph_0_l0_vmm_pass_1",
        "output",
        0,
    )

    # Reshape to scalar-vector / 3-D logical shapes for comparisons.
    mean_npu = mean_npu.reshape(64)
    rms_npu = rms_npu.reshape(64)
    v_npu = v_npu.reshape(1, 64, 128)

    # ---- Consistency checks: is each downstream node faithful to its own input? ----
    add_expected = np.sqrt(
        add_in0.astype(np.float32) + add_eps.astype(np.float32)
    ).reshape(64)
    add_diff = rms_npu - add_expected
    div_input_calc = (div_in0 / div_in1).reshape(div_in0.shape)
    div_diff = div_npu - div_input_calc
    eps_scalar = float(add_eps.reshape(-1)[0])

    # V reference computed from NPU's actual dumped input using ONNX weights.
    m = onnx.load(str(ORIGINAL_ONNX), load_external_data=False)
    inits = {
        i.name: numpy_helper.to_array(i)
        for i in m.graph.initializer
        if i.name in ("l0_wv_t", "l0_bv")
    }
    wv = inits["l0_wv_t"].astype(np.float32)
    bv = inits["l0_bv"].astype(np.float32)
    out_fp16 = out_npu.reshape(64, 896)
    v_from_npu_input = (
        out_fp16.astype(np.float32) @ wv + bv[None, :]
    ).astype(np.float16).reshape(1, 64, 128)

    # Verify V reference weights and dump V output equals the Layer-0 V cache used in the run output.
    probe_weight = np.load(BASE / "rmsnorm_real_probe" / "probe_data_real.npz")[
        "weight"
    ].reshape(896)
    new_v_npu = np.load(RUN_OUTPUT_NPZ)["new_v"]
    v_cache_from_dump = new_v_npu[0].transpose(1, 0, 2).reshape(1, 64, 128)
    v_cache_diff = float(np.max(np.abs(v_cache_from_dump.astype(np.float32) - v_npu.astype(np.float32))))

    consistency = {
        "embed_to_transdata_input_exact_vs_ort": bool(
            np.array_equal(embed_out, ort["embed_out"])
        ),
        "transdata_output_nd_exact_vs_ort": bool(
            np.array_equal(td_out, ort["embed_out"])
        ),
        "cast_c1_input_exact": bool(np.array_equal(c1_in, td_out)),
        "cast_c1_output_exact_vs_ort": bool(
            np.array_equal(c1_out, ort["l0_anorm_xf32"])
        ),
        "square_input_exact_vs_cast_c1": bool(np.array_equal(sq_in, c1_out)),
        "mean_fused_output_shape": list(mean_npu.shape),
        "add_input0_exact_vs_fused_mean_output": bool(
            np.array_equal(add_in0.reshape(64), mean_npu)
        ),
        "add_eps_value": eps_scalar,
        "add_sqrt_output_vs_sqrt(input0+eps)_max_abs": float(
            np.max(np.abs(add_diff))
        ),
        "add_sqrt_output_vs_sqrt(input0+eps)_mean_abs": float(
            np.mean(np.abs(add_diff))
        ),
        "div_input0_exact_vs_cast_c1": bool(np.array_equal(div_in0, c1_out)),
        "div_input1_exact_vs_fused_rms": bool(
            np.array_equal(div_in1.reshape(64), rms_npu)
        ),
        "div_output_vs_input0/input1_max_abs": float(np.max(np.abs(div_diff))),
        "div_output_vs_input0/input1_mean_abs": float(np.mean(np.abs(div_diff))),
        "mul_input0_exact_vs_div": bool(np.array_equal(mul_in0, div_npu)),
        "mul_input1_exact_vs_weight": bool(
            np.array_equal(mul_in1.reshape(896), probe_weight)
        ),
        "mul_output_exact_vs_div_times_weight": bool(
            np.array_equal(mul_npu, div_npu * mul_in1.reshape(896)[None, None, :])
        ),
        "cast_c2_input_exact_vs_mul": bool(np.array_equal(c2_in, mul_npu)),
        "cast_c2_output_exact_vs_fp16(mul)": bool(
            np.array_equal(out_npu, mul_npu.astype(np.float16))
        ),
        "v_input0_exact_vs_cast_c2": bool(np.array_equal(v_in0, out_npu)),
        "dump_v_output_vs_run_new_v_layer0_max_abs": v_cache_diff,
        "v_output_vs_npu_input_projection": metrics(v_npu, v_from_npu_input),
    }

    # ---- Node-level metrics vs ORT intermediate reference ----
    pairs = [
        (
            "embed_out (TransData input / Gather output)",
            "embed_out",
            "embed_out",
            embed_out,
            ort["embed_out"],
            "FP16 ND; exact match",
        ),
        (
            "l0_anorm_xf32 (Cast c1 output)",
            "l0_anorm_c1 (Cast)",
            "l0_anorm_xf32",
            c1_out,
            ort["l0_anorm_xf32"],
            "FP32 NZ->ND; exact match",
        ),
        (
            "l0_anorm_mean (fused Square+ReduceMean output)",
            "l0_anorm_sqn + l0_anorm_rm (fused)",
            "l0_anorm_mean",
            mean_npu.reshape(1, 64, 1),
            ort["l0_anorm_mean"],
            "first anomalous observable tensor",
        ),
        (
            "l0_anorm_rms (fused Add+Sqrt output)",
            "l0_anorm_ae + l0_anorm_sqrt (fused)",
            "l0_anorm_rms",
            rms_npu.reshape(1, 64, 1),
            ort["l0_anorm_rms"],
            "faithful sqrt(mean_npu+eps)",
        ),
        (
            "l0_anorm_div (RealDiv output)",
            "l0_anorm_divn",
            "l0_anorm_div",
            div_npu,
            ort["l0_anorm_div"],
            "faithful x/input_rms; inherits wrong rms",
        ),
        (
            "l0_anorm_mul (Mul output)",
            "l0_anorm_muln",
            "l0_anorm_mul",
            mul_npu,
            ort["l0_anorm_mul"],
            "unfused in S64; faithful div*weight",
        ),
        (
            "l0_anorm_out (Cast c2 output)",
            "l0_anorm_c2",
            "l0_anorm_out",
            out_npu,
            ort["l0_anorm_out"],
            "unfused in S64; faithful fp16 cast",
        ),
        (
            "l0_v_b (fused V BatchMatMulV2+bias output)",
            "l0_vmm + l0_vb (fused)",
            "l0_v_b",
            v_npu,
            ort["l0_v_b"],
            "inherits RMSNorm error; V op itself faithful to its input",
        ),
    ]
    node_metrics = []
    out_slopes, out_max_abs, out_mean_abs, out_rmse, out_cos = row_metrics(
        out_npu, ort["l0_anorm_out"]
    )
    v_with_bias_slopes, v_max_abs, v_mean_abs, v_rmse, v_cos = row_metrics(
        v_npu, ort["l0_v_b"]
    )
    v_nobias_slopes = (
        (v_npu.reshape(64, 128).astype(np.float64) - bv[None, :])
        * (ort["l0_v_b"].reshape(64, 128).astype(np.float64) - bv[None, :])
    ).sum(axis=1) / ((ort["l0_v_b"].reshape(64, 128).astype(np.float64) - bv[None, :]) ** 2).sum(axis=1)

    for label, orig_name, ort_name, npu_arr, ref_arr, note in pairs:
        npu_arr = npu_arr.reshape(ref_arr.shape)
        met = metrics(npu_arr, ref_arr)
        slopes, _, _, _, _ = row_metrics(npu_arr, ref_arr)
        row = {
            "observable_node": label,
            "original_onnx_node": orig_name,
            "ort_reference_tensor": ort_name,
            "max_abs": met["max_abs"],
            "mean_abs": met["mean_abs"],
            "rmse": met["rmse"],
            "cosine": met["cosine"],
            "rows_slope_identity_within_1e-3": int(np.sum(np.abs(slopes - 1.0) < 1e-3)),
            "slope_min": float(slopes.min()),
            "slope_max": float(slopes.max()),
            "note": note,
        }
        node_metrics.append(row)

    # Save node metrics CSV.
    with (OUT_DIR / "observable_node_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(node_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(node_metrics)

    # ---- Row pattern analysis of mean_square / RMS output ----
    ms_ref = ort["l0_anorm_mean"].reshape(64).astype(np.float64)
    ms_npu64 = mean_npu.astype(np.float64)
    rms_ref = ort["l0_anorm_rms"].reshape(64).astype(np.float64)
    rms_npu64 = rms_npu.astype(np.float64)

    mapping = []
    for t in range(64):
        diffs = np.abs(ms_ref - ms_npu64[t])
        near = int(np.argmin(diffs))
        tol = 1e-5 * max(abs(ms_ref[near]), 1e-12)
        exact = bool(diffs[near] <= tol)
        if exact and near == t:
            cls = "normal"
        elif exact and near == t + 1:
            cls = "next_row"
        elif exact:
            cls = f"row_{near - t:+d}"
        else:
            cls = "boundary_nonmatch"
        mapping.append(
            {
                "token": t,
                "row_class": cls,
                "nearest_ms_ref_row": near,
                "nearest_ms_abs_diff": float(diffs[near]),
                "nearest_ms_rel_diff": float(diffs[near] / max(abs(ms_ref[near]), 1e-12)),
                "ms_ref": float(ms_ref[t]),
                "ms_npu": float(ms_npu64[t]),
                "ms_ratio_npu_over_ref": float(ms_npu64[t] / ms_ref[t]),
                "rms_ref": float(rms_ref[t]),
                "rms_npu": float(rms_npu64[t]),
                "rms_ratio_npu_over_ref": float(rms_npu64[t] / rms_ref[t]),
                "alpha_pred_rms_ref_over_npu": float(rms_ref[t] / rms_npu64[t]),
                "alpha_normout_slope": float(out_slopes[t]),
                "alpha_v_bias_removed_slope": float(v_nobias_slopes[t]),
                "v_slope_with_bias": float(v_with_bias_slopes[t]),
                "out_max_abs": float(out_max_abs[t]),
                "out_mean_abs": float(out_mean_abs[t]),
                "out_rmse": float(out_rmse[t]),
                "out_cosine": float(out_cos[t]),
                "v_max_abs": float(v_max_abs[t]),
                "v_mean_abs": float(v_mean_abs[t]),
                "v_rmse": float(v_rmse[t]),
                "v_cosine": float(v_cos[t]),
            }
        )

    # Compress pattern into blocks.
    blocks = []
    i = 0
    while i < 64:
        j = i
        while j + 1 < 64 and mapping[j + 1]["row_class"] == mapping[i]["row_class"] and (
            mapping[j + 1]["nearest_ms_ref_row"] - mapping[j + 1]["token"]
            == mapping[i]["nearest_ms_ref_row"] - mapping[i]["token"]
        ):
            j += 1
        entry = {
            "start": i,
            "end": j,
            "row_class": mapping[i]["row_class"],
            "delta_to_nearest_ms_ref_row": mapping[i]["nearest_ms_ref_row"] - i,
        }
        if mapping[i]["row_class"] == "boundary_nonmatch":
            entry["tokens"] = list(range(i, j + 1))
        blocks.append(entry)
        i = j + 1

    row_fields = list(mapping[0].keys())
    with (OUT_DIR / "per_row_comparison_s64.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=row_fields)
        writer.writeheader()
        writer.writerows(mapping)

    selected_rows = [mapping[t] for t in KEY_ROWS]
    with (OUT_DIR / "alpha_comparison_selected.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=row_fields)
        writer.writeheader()
        writer.writerows(selected_rows)

    boundary_rows = [mapping[t] for t in BOUNDARY_ROWS]

    # Run report summary (Dump did not remove the original fault).
    run_summary = {}
    if RUN_REPORT.exists():
        rep = json.loads(RUN_REPORT.read_text(encoding="utf-8"))
        readback = rep.get("input_readback", {})
        run_summary = {
            "run_report_path": str(RUN_REPORT),
            "om_sha256": rep.get("om_sha256"),
            "om_bytes": rep.get("om_bytes"),
            "execute_ms": rep.get("execute_ms"),
            "input_readback_mismatch_bytes_total": sum(
                int(v.get("mismatch_bytes", 0)) for v in readback.values()
            ),
        }
        for key in (
            "outputs",
            "comparison",
            "argmax",
            "logits",
            "l0_k",
            "l0_v",
        ):
            if key in rep:
                run_summary[key] = rep[key]

    summary = {
        "dump_dir": str(dump_dir),
        "dump_file_count": len(files),
        "dump_files": sorted(str(p.name) for p in files.values()),
        "eps_in_add_input": eps_scalar,
        "consistency_checks": consistency,
        "observable_node_metrics": node_metrics,
        "row_pattern_blocks": blocks,
        "row_class_counts": {
            "normal": sum(1 for r in mapping if r["row_class"] == "normal"),
            "next_row": sum(1 for r in mapping if r["row_class"] == "next_row"),
            "boundary_nonmatch": sum(
                1 for r in mapping if r["row_class"] == "boundary_nonmatch"
            ),
        },
        "boundary_rows": boundary_rows,
        "selected_rows": selected_rows,
        "run_report_summary": run_summary,
        "unobservable_fused_internal_outputs": [
            "l0_anorm_sq (Square inside fused Square+ReduceMean)",
            "l0_anorm_adde (Add epsilon inside fused Add+Sqrt)",
        ],
        "nz_layout_mapping": "raw[N,C1,H,W,C0]=[1,56,4,16,16] -> transpose(0,2,3,1,4) -> [1,64,896]",
    }
    (OUT_DIR / "s64_dump_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Row pattern blocks:")
    for b in blocks:
        print(" ", b)
    print("Row class counts:", summary["row_class_counts"])
    print("Consistency checks:")
    for k, v in consistency.items():
        print(f"  {k}: {v}")
    print("\nNode metrics:")
    for r in node_metrics:
        print(
            f"  {r['observable_node']}: max_abs={r['max_abs']:.6g} "
            f"mean_abs={r['mean_abs']:.6g} rmse={r['rmse']:.6g} "
            f"cosine={r['cosine']:.9f} slope=[{r['slope_min']:.5f},{r['slope_max']:.5f}]"
        )
    print("\nBoundary rows:")
    for r in boundary_rows:
        print(
            f"  t={r['token']}: ms_npu={r['ms_npu']:.12f} ms_ref={r['ms_ref']:.12f} "
            f"ratio={r['ms_ratio_npu_over_ref']:.6f} nearest_ref={r['nearest_ms_ref_row']} "
            f"rms_npu={r['rms_npu']:.12f} alpha_pred={r['alpha_pred_rms_ref_over_npu']:.6f} "
            f"alpha_out={r['alpha_normout_slope']:.6f} alpha_v_nobias={r['alpha_v_bias_removed_slope']:.6f}"
        )
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()