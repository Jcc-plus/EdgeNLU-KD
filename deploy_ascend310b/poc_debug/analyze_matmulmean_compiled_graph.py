#!/usr/bin/env python3
"""Compare Step-5 compiled graphs (S1, old S64, Probe A) and Step-6 candidate."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc"
OUT = BASE / "matmulmean_fix" / "analysis"
GRAPHS = {
    "S1": BASE / "main_graph_dump" / "om_json" / "qwen25_05b_l2_static_s1.json",
    "S64_old": BASE / "main_graph_dump" / "om_json" / "qwen25_05b_l2_static_s64.json",
    "ProbeA": BASE / "main_graph_dump" / "om_json" / "probe_a_rmsnorm_full.json",
    "S64_matmulmean": BASE / "matmulmean_fix" / "compiled_graph" / "qwen25_05b_l2_static_s64_matmulmean.json",
}
NORMS = ["l0_anorm", "l0_fnorm", "l1_anorm", "l1_fnorm", "final_norm"]
STAGE_TYPES = ["Data", "Const", "TransData", "Cast", "Square", "BatchMatMulV2", "Add", "Sqrt", "RealDiv", "Mul", "ReduceMean", "GatherV2", "SoftmaxV2"]


def val(v):
    if isinstance(v, list):
        return [val(x) for x in v]
    if isinstance(v, dict):
        for k in ("s", "i", "f", "b"):
            if k in v:
                return v[k]
        if "list" in v:
            return val(v["list"])
    return v


def attrs(op):
    return {a["key"]: val(a["value"]) for a in op.get("attr", [])}


def desc(x):
    return {
        "shape": x.get("shape", {}).get("dim"),
        "dtype": x.get("dtype"),
        "layout": x.get("layout"),
    }


def kernel(op):
    k = attrs(op).get("_kernelname")
    if isinstance(k, dict):
        k = k.get("s")
    return k


def load(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    return d, d["graph"][0]["op"]


def find_name(ops, name):
    for i, op in enumerate(ops):
        if op.get("name") == name:
            return i
    raise KeyError(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loaded = {k: load(p) for k, p in GRAPHS.items()}
    summaries = []
    type_counts_by_graph = {}
    for label, (raw, ops) in loaded.items():
        counts = Counter(op.get("type") for op in ops)
        type_counts_by_graph[label] = dict(counts)
        text = json.dumps(raw)
        fused_nodes = [op for op in ops if attrs(op).get("_is_compiled_fusion_op")]
        summaries.append(
            {
                "graph": label,
                "model_name": raw.get("name"),
                "op_count": len(ops),
                "type_counts": {k: int(counts.get(k, 0)) for k in STAGE_TYPES},
                "other_op_types": {k: int(v) for k, v in counts.items() if k not in STAGE_TYPES},
                "compiled_fusion_op_count": len(fused_nodes),
                "fusion_failed_attr_count": sum(1 for op in ops if "fusion_failed" in attrs(op)),
                "transdata_count": int(counts.get("TransData", 0)),
                "cast_count": int(counts.get("Cast", 0)),
                "batchmatmulv2_count": int(counts.get("BatchMatMulV2", 0)),
                "square_count": int(counts.get("Square", 0)),
                "fused_square_reduce_mean_kernel_count": sum(
                    1 for op in ops if "fused_op_square_reduce_mean" in str(kernel(op))
                ),
                "suspicious_82221dd9_occurrences": int(text.count("82221dd9")),
                "batchmatmulv2_mean_kernel_count": sum(
                    1 for op in ops if str(kernel(op)).startswith("te_batchmatmulv2_102877308e6fd4dc")
                ),
            }
        )

    # All candidate compiled nodes -> CSV
    _, new_ops = loaded["S64_matmulmean"]
    with (OUT / "matmulmean_compiled_nodes.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "index", "name", "type", "kernel", "kernel_short", "pass_name", "fusion_failed",
            "is_compiled_fusion_op", "orig_op_names", "orig_op_types",
            "in0_shape", "in0_dtype", "in0_layout", "in1_shape", "in1_dtype", "in1_layout",
            "out0_shape", "out0_dtype", "out0_layout", "out1_shape", "out1_dtype", "out1_layout",
        ]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, op in enumerate(new_ops):
            a = attrs(op)
            ins = op.get("input_desc", [])
            outs = op.get("output_desc", [])
            def g(lst, idx, key):
                return desc(lst[idx]).get(key) if idx < len(lst) else None
            k = kernel(op)
            w.writerow(
                {
                    "index": i,
                    "name": op.get("name"),
                    "type": op.get("type"),
                    "kernel": k,
                    "kernel_short": str(k).split("_kernel")[0] if k else None,
                    "pass_name": ";".join(a.get("pass_name", [])) if isinstance(a.get("pass_name"), list) else a.get("pass_name"),
                    "fusion_failed": a.get("fusion_failed"),
                    "is_compiled_fusion_op": a.get("_is_compiled_fusion_op"),
                    "orig_op_names": ";".join(a.get("_datadump_original_op_names", [])) if isinstance(a.get("_datadump_original_op_names"), list) else a.get("_datadump_original_op_names"),
                    "orig_op_types": ";".join(a.get("_datadump_original_op_types", [])) if isinstance(a.get("_datadump_original_op_types"), list) else a.get("_datadump_original_op_types"),
                    "in0_shape": g(ins, 0, "shape"), "in0_dtype": g(ins, 0, "dtype"), "in0_layout": g(ins, 0, "layout"),
                    "in1_shape": g(ins, 1, "shape"), "in1_dtype": g(ins, 1, "dtype"), "in1_layout": g(ins, 1, "layout"),
                    "out0_shape": g(outs, 0, "shape"), "out0_dtype": g(outs, 0, "dtype"), "out0_layout": g(outs, 0, "layout"),
                    "out1_shape": g(outs, 1, "shape"), "out1_dtype": g(outs, 1, "dtype"), "out1_layout": g(outs, 1, "layout"),
                }
            )

    # RMSNorm structure old vs new for each of five norms
    _, old_ops = loaded["S64_old"]
    stage_rows = []
    for norm in NORMS:
        old_c1 = find_name(old_ops, f"{norm}_c1")
        new_c1 = find_name(new_ops, f"{norm}_c1")
        # old nodes
        old_mean = next(i for i, op in enumerate(old_ops) if op.get("name", "").startswith(f"{norm}_sqn"))
        old_addsqrt = next(i for i, op in enumerate(old_ops) if op.get("name", "").startswith(f"{norm}_ae"))
        old_div = find_name(old_ops, f"{norm}_divn")
        old_mul = find_name(old_ops, f"{norm}_muln")
        old_c2 = find_name(old_ops, f"{norm}_c2")
        # new nodes
        new_sq = find_name(new_ops, f"{norm}_sqn/Square")
        new_cast = new_sq + 1
        new_rm = find_name(new_ops, f"{norm}_rm")
        new_sqrt = find_name(new_ops, f"{norm}_sqrt")
        new_td = new_sqrt + 1
        new_div = find_name(new_ops, f"{norm}_divn")
        new_mul = find_name(new_ops, f"{norm}_muln")
        new_c2 = find_name(new_ops, f"{norm}_c2")

        def old_input_td(i):
            j = i - 1
            while j >= 0 and old_ops[j].get("type") == "Const":
                j -= 1
            return j if j >= 0 and old_ops[j].get("type") == "TransData" else None

        def new_input_td(i):
            j = i - 1
            while j >= 0 and new_ops[j].get("type") == "Const":
                j -= 1
            return j if j >= 0 and new_ops[j].get("type") == "TransData" else None

        old_td_i = old_input_td(old_c1)
        new_td_i = new_input_td(new_c1)
        stage_pairs = [
            ("input_TransData", old_td_i, new_td_i),
            ("Cast_FP16_to_FP32 (c1)", old_c1, new_c1),
            ("Square_and_ReduceMean_to_mean", old_mean, new_sq),
            ("Cast_FP32_to_FP16 (compiler inserted)", None, new_cast),
            ("Mean_MatMul_plus_eps", None, new_rm),
            ("Add_eps_and_Sqrt / Sqrt", old_addsqrt, new_sqrt),
            ("Post_Sqrt_TransData", None, new_td),
            ("RealDiv", old_div, new_div),
            ("Mul_weight", old_mul, new_mul),
            ("Cast_to_FP16 (c2)", old_c2, new_c2),
        ]
        for stage, oi, ni in stage_pairs:
            oo = old_ops[oi] if oi is not None else None
            no = new_ops[ni] if ni is not None else None
            def fmt_io(op):
                if op is None:
                    return (None, None, None, None, None, None)
                ins = op.get("input_desc", [])
                outs = op.get("output_desc", [])
                return (
                    str(desc(ins[0])) if ins else None,
                    str(desc(ins[1])) if len(ins) > 1 else None,
                    str(desc(outs[0])) if outs else None,
                    op.get("type"),
                    kernel(op),
                    ";".join(attrs(op).get("pass_name", [])) if isinstance(attrs(op).get("pass_name"), list) else attrs(op).get("pass_name"),
                )
            of = fmt_io(oo)
            nf = fmt_io(no)
            stage_rows.append(
                {
                    "norm": norm,
                    "stage": stage,
                    "old_node": oo.get("name") if oo else None,
                    "old_type": of[3],
                    "old_in0": of[0],
                    "old_in1": of[1],
                    "old_out0": of[2],
                    "old_kernel": of[4],
                    "old_pass": of[5],
                    "new_node": no.get("name") if no else None,
                    "new_type": nf[3],
                    "new_in0": nf[0],
                    "new_in1": nf[1],
                    "new_out0": nf[2],
                    "new_kernel": nf[4],
                    "new_pass": nf[5],
                }
            )

    with (OUT / "rmsnorm_structure_old_vs_new.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stage_rows[0].keys()))
        w.writeheader()
        w.writerows(stage_rows)

    # Fusion result pass stats for candidate
    fusion_path = BASE / "matmulmean_fix" / "atc_logs" / "fusion_result_matmulmean.json"
    fusion_json = json.loads(fusion_path.read_text(encoding="utf-8"))
    pass_effects = {}
    if isinstance(fusion_json, list) and fusion_json:
        root_fusion = fusion_json[0]
        for section in ("graph_fusion", "ub_fusion"):
            for name, stats in root_fusion.get(section, {}).items():
                eff = int(stats.get("effect_times", 0))
                match = int(stats.get("match_times", 0))
                pass_effects[f"{section}.{name}"] = {
                    "effect_times": eff,
                    "match_times": match,
                }

    out = {
        "schema_version": 1,
        "graph_summaries": summaries,
        "type_counts_by_graph": type_counts_by_graph,
        "rmsnorm_stage_rows": stage_rows,
        "candidate_fusion_pass_effects": {k: dict(v) for k, v in pass_effects.items()},
    }
    (OUT / "compiled_graph_comparison.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("effective fusion passes:", json.dumps({k: v for k, v in pass_effects.items() if v["effect_times"] > 0}, ensure_ascii=False))
    print("wrote", OUT / "rmsnorm_structure_old_vs_new.csv")
    # Print concise norm structure for l0_anorm
    for r in stage_rows:
        if r["norm"] == "l0_anorm":
            print(r["stage"], "| old:", r["old_type"], r["old_node"], "| new:", r["new_type"], r["new_node"], "| new_in0:", r["new_in0"], "| new_out0:", r["new_out0"], "| new_pass:", r["new_pass"])


if __name__ == "__main__":
    main()