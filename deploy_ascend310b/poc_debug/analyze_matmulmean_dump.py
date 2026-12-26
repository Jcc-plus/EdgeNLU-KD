#!/usr/bin/env python3
"""Analyze Step-6 targeted ACL Dump for the five MatMul-mean RMSNorms.

For each of the five RMSNorms this script decodes the dumped Square input
(x_fp32), Square output, FP32->FP16 Cast, BatchMatMulV2 (mean + fused eps)
input/output, Sqrt, and RealDiv nodes, computes per-node references from that
node's own actual input, and writes row-level and summary comparisons under
artifacts/step5/qwen_om_poc/matmulmean_fix/analysis/.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

try:
    import numpy as np
except ModuleNotFoundError:
    fallback = Path(r"C:\Users\123\AppData\Local\uv\cache\archive-v0\mXU1Pq4hrE8T2U7m\Lib\site-packages")
    if fallback.exists():
        sys.path.insert(0, str(fallback))
    import numpy as np

import parse_acl_dump as P

BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc"
FIX = BASE / "matmulmean_fix"
DUMP_PARENT = FIX / "main_graph_dump" / "dump_matmulmean_5norms"
OUT_DIR = FIX / "analysis"
MODEL_NAME = "qwen25_05b_l2_static_s64_matmulmean"
SELECTED_ROWS = [7, 8, 9, 15, 16, 17, 25, 33, 42, 50, 57, 63]
BOUNDARY_ROWS = [16, 33, 50, 63]
NORMS = [
    ("l0_anorm", "l0_anorm_sqn/Square", "trans_Cast_2", "l0_anorm_rm", "l0_anorm_sqrt", "l0_anorm_divn"),
    ("l0_fnorm", "l0_fnorm_sqn/Square", "trans_Cast_40", "l0_fnorm_rm", "l0_fnorm_sqrt", "l0_fnorm_divn"),
    ("l1_anorm", "l1_anorm_sqn/Square", "trans_Cast_50", "l1_anorm_rm", "l1_anorm_sqrt", "l1_anorm_divn"),
    ("l1_fnorm", "l1_fnorm_sqn/Square", "trans_Cast_86", "l1_fnorm_rm", "l1_fnorm_sqrt", "l1_fnorm_divn"),
    ("final_norm", "final_norm_sqn/Square", "trans_Cast_96", "final_norm_rm", "final_norm_sqrt", "final_norm_divn"),
]
EPS = np.float32(1e-6)


def find_dump_dir() -> Path:
    cands = list(DUMP_PARENT.glob(f"*/0/{MODEL_NAME}/1/0"))
    if len(cands) != 1:
        raise RuntimeError(f"expected one dump dir under {DUMP_PARENT}, found {cands}")
    return cands[0]


def collect_files(dump_dir: Path) -> dict[tuple[str, str], Path]:
    files = {}
    for f in sorted(dump_dir.iterdir()):
        if not f.is_file():
            continue
        parts = f.name.split(".")
        if len(parts) >= 2:
            files[(parts[0], parts[1])] = f
    return files


def find_file(files, op_type: str, op_name: str) -> Path:
    for (t, n), f in files.items():
        if t == op_type and n == op_name:
            return f
    # dump file name replaces '/' in op_name with '_'
    alt = op_name.replace("/", "_")
    for (t, n), f in files.items():
        if t == op_type and n == alt:
            return f
    raise KeyError((op_type, op_name, sorted(files.keys())))


def tensor_meta_and_array(files, op_type: str, op_name: str, role: str, idx: int = 0):
    info = P.parse_dump_file(find_file(files, op_type, op_name))
    modes = [t for t in info["tensors"] if t["role"] == role]
    t = modes[idx]
    raw = np.frombuffer(t["raw"], dtype=P.DTYPE_MAP[t["data_type"]]).copy()
    return t, raw


def decode_nd(t: dict, raw: np.ndarray) -> np.ndarray:
    """Decode dump tensor to logical ND shape.

    - 5-D FRACTAL_NZ activation [N,C1,H,W,C0]: transpose -> [N,H*W,C1*C0].
    - 5-D FRACTAL_NZ scalar-column output [1,1,4,16,16] (orig [1,64,1]):
      each 16-wide C0 block holds one value followed by 15 pad zeros.
    - NCHW/ND: reshape directly.
    """
    shape = t["shape"]
    orig = t["original_shape"]
    if t["format"] == "FORMAT_FRACTAL_NZ" and len(shape) == 5:
        if shape[1] == 1 and shape[4] == 16 and orig and orig[-1] == 1:
            return raw.reshape(shape)[0, 0, :, :, 0].reshape(orig)
        arr = raw.reshape(shape).transpose(0, 2, 3, 1, 4)
        return np.ascontiguousarray(arr).reshape(orig)
    return raw.reshape(orig if orig else shape)


def get_nd(files, op_type, op_name, role, idx=0):
    t, raw = tensor_meta_and_array(files, op_type, op_name, role, idx)
    return decode_nd(t, raw), t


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
        "exact_equal": bool(np.array_equal(a, b)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_dir = find_dump_dir()
    files = collect_files(dump_dir)
    if len(files) != 25:
        print("WARNING: expected 25 dump files, got", len(files), flush=True)

    ort_path = BASE / "main_graph_dump" / "ref_ort_intermediates" / "ort_intermediates_s64.npz"
    ort = np.load(ort_path) if ort_path.exists() else None

    norm_summaries = []
    row_records = []
    for norm_id, sq_op, cast_op, rm_op, sqrt_op, div_op in NORMS:
        # --- Square node: actual x_fp32 and squared FP32 ---
        x_fp32, x_meta = get_nd(files, "Square", sq_op, "input", 0)
        sq_fp32, sq_meta = get_nd(files, "Square", sq_op, "output", 0)
        x_fp32 = x_fp32.reshape(64, 896).astype(np.float32)
        sq_fp32 = sq_fp32.reshape(64, 896).astype(np.float32)
        sq_expected = x_fp32 * x_fp32
        square_vs_self_mul = metrics(sq_fp32, sq_expected)

        # --- Cast FP32 -> FP16 ---
        cast_in, _ = get_nd(files, "Cast", cast_op, "input", 0)
        sq_fp16, sq_fp16_meta = get_nd(files, "Cast", cast_op, "output", 0)
        cast_in = cast_in.reshape(64, 896).astype(np.float32)
        sq_fp16 = np.asarray(sq_fp16, dtype=np.float16).reshape(64, 896)
        cast_input_exact_vs_square_out = bool(np.array_equal(cast_in, sq_fp32))
        cast_output_exact_vs_astype = bool(np.array_equal(sq_fp16.view(np.uint16), sq_fp32.astype(np.float16).view(np.uint16)))
        sq16_f32 = sq_fp16.astype(np.float32)
        underflow_to_zero = int(np.count_nonzero((sq_fp32 != 0) & (sq16_f32 == 0)))
        fp16_subnormal = int(np.count_nonzero((sq16_f32 != 0) & (np.abs(sq16_f32) < np.float32(2.0 ** -14))))
        sq_fp16_stats = {
            "sq_fp32_nonzero": int(np.count_nonzero(sq_fp32)),
            "sq_fp32_zero": int(np.count_nonzero(sq_fp32 == 0)),
            "sq_fp32_min": float(sq_fp32.min()),
            "sq_fp32_max": float(sq_fp32.max()),
            "sq_fp16_subnormal_count": fp16_subnormal,
            "sq_fp16_underflow_to_zero_count": underflow_to_zero,
            "sq_fp16_zero_count": int(np.count_nonzero(sq16_f32 == 0)),
            "cast_abs_err_max": float(np.max(np.abs(sq16_f32 - sq_fp32))),
            "cast_rel_err_max_nonzero": float(
                np.max(np.abs(sq16_f32[sq_fp32 != 0] - sq_fp32[sq_fp32 != 0]) / np.abs(sq_fp32[sq_fp32 != 0]))
            )
            if np.any(sq_fp32 != 0)
            else 0.0,
        }

        # --- BatchMatMulV2 node (mean + fused eps) ---
        mm_in0_t, mm_in0_raw = tensor_meta_and_array(files, "BatchMatMulV2", rm_op, "input", 0)
        mm_in0 = decode_nd(mm_in0_t, mm_in0_raw).reshape(64, 896).astype(np.float16)
        mm_w_t, mm_w_raw = tensor_meta_and_array(files, "BatchMatMulV2", rm_op, "input", 1)
        w_fp16_all = mm_w_raw.astype(np.float16)
        w_unique = np.unique(w_fp16_all)
        w_nonzero = w_unique[w_unique != 0]
        mm_b_t, mm_b_raw = tensor_meta_and_array(files, "BatchMatMulV2", rm_op, "input", 2)
        bias_fp16 = float(np.frombuffer(mm_b_raw, dtype=np.float16)[0])
        bias_fp32 = float(np.float32(bias_fp16))
        mean_eps_npu, _ = get_nd(files, "BatchMatMulV2", rm_op, "output", 0)
        mean_eps_npu = mean_eps_npu.reshape(64).astype(np.float32)

        # --- Sqrt node ---
        sqrt_in, _ = get_nd(files, "Sqrt", sqrt_op, "input", 0)
        rms_npu, _ = get_nd(files, "Sqrt", sqrt_op, "output", 0)
        sqrt_in = sqrt_in.reshape(64).astype(np.float32)
        rms_npu = rms_npu.reshape(64).astype(np.float32)

        # --- RealDiv node ---
        div_in0, _ = get_nd(files, "RealDiv", div_op, "input", 0)
        div_in1, _ = get_nd(files, "RealDiv", div_op, "input", 1)
        div_out, _ = get_nd(files, "RealDiv", div_op, "output", 0)
        div_in0 = div_in0.reshape(64, 896).astype(np.float32)
        div_in1 = div_in1.reshape(64).astype(np.float32)
        div_out = div_out.reshape(64, 896).astype(np.float32)

        # --- References from the node's own actual input x_fp32 ---
        mean_ref = np.mean(x_fp32 * x_fp32, axis=-1, keepdims=True).astype(np.float32).reshape(64)  # [64]
        rms_ref_own = np.sqrt(mean_ref + EPS).astype(np.float32)  # [64]
        # Remove the actually dumped bias to isolate mean from fused mean+eps.
        mean_npu = (mean_eps_npu - np.float32(bias_fp32)).astype(np.float32)
        mean_eps_ref = (mean_ref + np.float32(bias_fp32)).astype(np.float32)

        # FP16-path expectation: sq_fp16 * fp16(1/896) summed in FP32 + fp16 eps.
        w_scalar_fp32 = float(w_nonzero[0]) if len(w_nonzero) == 1 else float("nan")
        expected_fp16path = (
            sq_fp16.astype(np.float32).sum(axis=-1) * np.float32(w_scalar_fp32) + np.float32(bias_fp32)
        ).astype(np.float32)
        mm_faithful_vs_fp16path = metrics(mean_eps_npu, expected_fp16path)

        # Row-wise comparisons.
        next_ref = np.empty(64, dtype=np.float32)
        next_ref[:-1] = mean_ref[1:]
        next_ref[-1] = np.nan
        own_err = np.abs(mean_npu.astype(np.float64) - mean_ref.astype(np.float64))
        next_err = np.abs(mean_npu.astype(np.float64) - next_ref.astype(np.float64))
        rms_err = np.abs(rms_npu.astype(np.float64) - rms_ref_own.astype(np.float64))
        rms_rel_err = rms_err / np.maximum(np.abs(rms_ref_own.astype(np.float64)), 1e-30)
        div_in1_vs_rms = np.abs(div_in1.astype(np.float64) - rms_npu.astype(np.float64))
        div_row_max_vs_own = np.max(
            np.abs(div_out.astype(np.float64) - (x_fp32 / rms_ref_own[:, None]).astype(np.float64)), axis=1
        )
        # Does Div use own row or next row RMS? Compare row t to both.
        div_ref_own = (x_fp32 / rms_ref_own[:, None]).astype(np.float64)
        div_ref_next = np.empty_like(div_ref_own)
        div_ref_next[:-1] = div_ref_own[1:]
        div_ref_next[-1] = np.nan
        div_own_err = np.max(np.abs(div_out.astype(np.float64) - div_ref_own), axis=1)
        div_next_err = np.max(np.abs(div_out.astype(np.float64) - div_ref_next), axis=1)

        for t in range(64):
            if t == 63:
                closest = "own"
            else:
                closest = "own" if own_err[t] <= next_err[t] else "next"
            div_closest = "own" if (t == 63 or div_own_err[t] <= div_next_err[t]) else "next"
            row_records.append(
                {
                    "norm": norm_id,
                    "token": t,
                    "x_row_rms_fp32": float(np.sqrt(np.mean(x_fp32[t].astype(np.float64) ** 2))),
                    "mean_ref_own": float(mean_ref[t]),
                    "mean_npu": float(mean_npu[t]),
                    "mean_abs_err_vs_own": float(own_err[t]),
                    "mean_rel_err_vs_own": float(own_err[t] / max(abs(float(mean_ref[t])), 1e-30)),
                    "mean_ref_next": float(next_ref[t]) if t < 63 else None,
                    "mean_abs_err_vs_next": float(next_err[t]) if t < 63 else None,
                    "mean_closest_row": closest,
                    "mean_npu_vs_next_exact": bool(t < 63 and mean_npu[t] == mean_ref[t + 1]),
                    "rms_ref_own": float(rms_ref_own[t]),
                    "rms_npu": float(rms_npu[t]),
                    "rms_abs_err": float(rms_err[t]),
                    "rms_rel_err": float(rms_rel_err[t]),
                    "div_in1_rms": float(div_in1[t]),
                    "div_in1_vs_rms_abs": float(div_in1_vs_rms[t]),
                    "div_row_max_abs_vs_own_ref": float(div_row_max_vs_own[t]),
                    "div_closest_row": div_closest,
                }
            )

        own_closest_count = sum(1 for t in range(64) if (t == 63 or own_err[t] <= next_err[t]))
        next_closest_rows = [t for t in range(64) if t < 63 and own_err[t] > next_err[t]]
        div_next_closest_rows = [t for t in range(64) if t < 63 and div_own_err[t] > div_next_err[t]]

        summary = {
            "norm": norm_id,
            "compiled_nodes": {
                "square": sq_op,
                "cast_fp32_to_fp16": cast_op,
                "matmul_mean_plus_eps": rm_op,
                "sqrt": sqrt_op,
                "div": div_op,
            },
            "x_fp32_shape": [int(x) for x in x_meta["original_shape"]],
            "x_fp32_dtype": x_meta["data_type"],
            "x_fp32_format": x_meta["format"],
            "square_vs_x_times_x": square_vs_self_mul,
            "cast_input_exact_vs_square_output": cast_input_exact_vs_square_out,
            "cast_output_exact_vs_astype_fp16": cast_output_exact_vs_astype,
            "sq_fp16_stats": sq_fp16_stats,
            "matmul_node": {
                "op_type": "BatchMatMulV2",
                "input0_dtype": mm_in0_t["data_type"],
                "input0_format": mm_in0_t["format"],
                "input0_exact_vs_cast_output": bool(np.array_equal(mm_in0.view(np.uint16), sq_fp16.view(np.uint16))),
                "weight_dtype": mm_w_t["data_type"],
                "weight_shape": mm_w_t["shape"],
                "weight_original_shape": mm_w_t["original_shape"],
                "weight_unique_nonzero_fp16": [float(x) for x in w_nonzero],
                "weight_nonzero_count": int(np.count_nonzero(w_fp16_all)),
                "weight_zero_padding_count": int(np.count_nonzero(w_fp16_all == 0)),
                "weight_expected_fp16_1_over_896": float(np.float16(1.0 / 896.0)),
                "bias_dtype": mm_b_t["data_type"],
                "bias_shape": mm_b_t["shape"],
                "bias_fp16": bias_fp16,
                "bias_fp32": bias_fp32,
                "bias_expected_fp16_1e_m6": float(np.float16(1e-6)),
                "output_dtype": "DT_FLOAT",
                "output_format": "FORMAT_FRACTAL_NZ",
                "output_original_shape": [1, 64, 1],
                "output_matches_fp16path_expected": mm_faithful_vs_fp16path,
            },
            "mean_vs_own_ref": {
                "mean_ref_definition": "np.mean(x_fp32*x_fp32, axis=-1, keepdims=True) from this node's dumped Square input",
                "npu_definition": "dumped BatchMatMulV2 output minus its dumped FP16 bias",
                "mean_abs_err_max": float(np.max(own_err)),
                "mean_abs_err_mean": float(np.mean(own_err)),
                "mean_rel_err_max": float(np.max(own_err / np.maximum(np.abs(mean_ref.astype(np.float64)), 1e-30))),
                "mean_rel_err_mean": float(np.mean(own_err / np.maximum(np.abs(mean_ref.astype(np.float64)), 1e-30))),
                "rmse": float(np.sqrt(np.mean((mean_npu.astype(np.float64) - mean_ref.astype(np.float64)) ** 2))),
                "cosine": float(
                    np.dot(mean_npu.astype(np.float64), mean_ref.astype(np.float64))
                    / (np.linalg.norm(mean_npu.astype(np.float64)) * np.linalg.norm(mean_ref.astype(np.float64)))
                ),
                "own_closest_rows_count": int(own_closest_count),
                "next_closest_rows": next_closest_rows,
                "rows_exactly_equal_to_next_ref": int(sum(1 for t in range(63) if mean_npu[t] == mean_ref[t + 1])),
            },
            "mean_plus_eps_vs_own_ref_plus_fp16_eps": metrics(mean_eps_npu, mean_eps_ref),
            "sqrt_self_consistency": {
                "sqrt_input_exact_vs_mean_eps_output": bool(np.array_equal(sqrt_in, mean_eps_npu)),
                "sqrt_output_vs_sqrt_of_dumped_input": metrics(rms_npu, np.sqrt(sqrt_in).astype(np.float32)),
            },
            "rms_vs_own_ref": {
                "rms_ref_definition": "sqrt(mean_ref + 1e-6), mean_ref from this node's own dumped x_fp32",
                "abs_err_max": float(np.max(rms_err)),
                "abs_err_mean": float(np.mean(rms_err)),
                "rel_err_max": float(np.max(rms_rel_err)),
                "rel_err_mean": float(np.mean(rms_rel_err)),
            },
            "div_consistency": {
                "div_input0_exact_vs_x_fp32": bool(np.array_equal(div_in0, x_fp32)),
                "div_input1_exact_vs_sqrt_output": bool(np.array_equal(div_in1, rms_npu)),
                "div_input1_vs_rms_abs_max": float(np.max(div_in1_vs_rms)),
                "div_output_vs_div_inputs": metrics(div_out, (div_in0 / div_in1[:, None]).astype(np.float32)),
                "div_row_max_abs_vs_own_rms_ref_max": float(np.max(div_row_max_vs_own)),
                "div_own_closest_rows_count": int(64 - len(div_next_closest_rows)),
                "div_next_closest_rows": div_next_closest_rows,
            },
            "selected_rows": [
                r for r in row_records if r["norm"] == norm_id and r["token"] in SELECTED_ROWS
            ],
            "boundary_rows": [
                r for r in row_records if r["norm"] == norm_id and r["token"] in BOUNDARY_ROWS
            ],
        }
        if norm_id == "l0_anorm" and ort is not None:
            summary["l0_anorm_x_fp32_exact_vs_ort_intermediate"] = bool(
                np.array_equal(x_fp32, ort["l0_anorm_xf32"].reshape(1, 64, 896).astype(np.float32))
            )
        norm_summaries.append(summary)

    with (OUT_DIR / "mean_row_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = list(row_records[0].keys())
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(row_records)

    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            key = f"{prefix}{k}" if prefix else k
            if isinstance(v, dict):
                out.update(flat(v, key + "."))
            elif not isinstance(v, list):
                out[key] = v
        return out

    with (OUT_DIR / "norm_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        rowdicts = [flat(s) for s in norm_summaries]
        allkeys = []
        for d in rowdicts:
            for k in d:
                if k not in allkeys:
                    allkeys.append(k)
        w = csv.DictWriter(fh, fieldnames=allkeys)
        w.writeheader()
        w.writerows(rowdicts)

    report = {
        "schema_version": 1,
        "dump_dir": str(dump_dir),
        "dump_files": len(files),
        "model_name": MODEL_NAME,
        "selected_rows": SELECTED_ROWS,
        "boundary_rows": BOUNDARY_ROWS,
        "norms": norm_summaries,
    }
    (OUT_DIR / "dump_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== FIVE-NORM SUMMARY ===")
    for s in norm_summaries:
        print("---", s["norm"], "---")
        print("square exact:", s["square_vs_x_times_x"]["exact_equal"], "max_abs", s["square_vs_x_times_x"]["max_abs"])
        print("cast exact in/out:", s["cast_input_exact_vs_square_output"], s["cast_output_exact_vs_astype_fp16"], "stats:", json.dumps(s["sq_fp16_stats"], ensure_ascii=False))
        print("matmul weight:", s["matmul_node"]["weight_unique_nonzero_fp16"], "bias_fp32:", s["matmul_node"]["bias_fp32"], "faithful vs fp16path:", json.dumps(s["matmul_node"]["output_matches_fp16path_expected"], ensure_ascii=False))
        print("mean_vs_own:", json.dumps(s["mean_vs_own_ref"], ensure_ascii=False))
        print("rms_vs_own:", json.dumps(s["rms_vs_own_ref"], ensure_ascii=False))
        print("div:", json.dumps(s["div_consistency"], ensure_ascii=False))
        print("boundary:", json.dumps(s["boundary_rows"], ensure_ascii=False))
    print("wrote", OUT_DIR / "dump_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())