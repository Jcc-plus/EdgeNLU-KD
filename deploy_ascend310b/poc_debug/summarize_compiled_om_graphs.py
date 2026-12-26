#!/usr/bin/env python3
"""Summarize ATC --mode=1 OM JSON dumps for S1, S64 and Probe A.

Reads only existing JSON artifacts produced on the board and writes comparison
CSV/JSON under artifacts/step5/qwen_om_poc/main_graph_dump/analysis/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc" / "main_graph_dump"
JSON_DIR = BASE / "om_json"
OUT_DIR = BASE / "analysis"

MODELS = {
    "probe_a": "probe_a_rmsnorm_full.json",
    "s1": "qwen25_05b_l2_static_s1.json",
    "s64": "qwen25_05b_l2_static_s64.json",
}


def attr_value(v):
    if isinstance(v, dict):
        for key in ("s", "i", "f", "b"):
            if key in v:
                return v[key]
        if "list" in v:
            return attr_value(v["list"])
        if "s" in v:
            return v["s"]
        return v
    if isinstance(v, list):
        return [attr_value(x) for x in v]
    return v


def attr_dict(attrs):
    out = {}
    for entry in attrs or []:
        if isinstance(entry, dict) and "key" in entry:
            out[entry["key"]] = attr_value(entry.get("value"))
    return out


def desc_summary(desc):
    if not desc:
        return {
            "layout": None,
            "dtype": None,
            "shape": None,
            "origin_shape": None,
            "origin_format": None,
            "origin_dtype": None,
        }
    attrs = attr_dict(desc.get("attr"))
    shape = desc.get("shape")
    return {
        "layout": desc.get("layout"),
        "dtype": desc.get("dtype"),
        "shape": shape.get("dim") if isinstance(shape, dict) else shape,
        "origin_shape": attrs.get("origin_shape"),
        "origin_format": attrs.get("origin_format"),
        "origin_dtype": attrs.get("origin_data_type"),
    }


def parse_model(model, filename):
    data = json.loads((JSON_DIR / filename).read_text(encoding="utf-8"))
    ops = data["graph"][0]["op"]
    rows = []
    for node in ops:
        attrs = attr_dict(node.get("attr"))
        ins = node.get("input_desc") or []
        outs = node.get("output_desc") or []
        in0 = desc_summary(ins[0]) if ins else desc_summary(None)
        out0 = desc_summary(outs[0]) if outs else desc_summary(None)
        rows.append(
            {
                "model": model,
                "op_id": node.get("id"),
                "name": node.get("name"),
                "type": node.get("type"),
                "kernel_name": attrs.get("_kernelname"),
                "pass_name": json.dumps(attrs.get("pass_name"), ensure_ascii=False),
                "fusion_scope": attrs.get("fusion_scope"),
                "is_compiled_fusion_op": attrs.get("_is_compiled_fusion_op"),
                "fusion_failed": attrs.get("fusion_failed"),
                "has_fusion_op_slice_info": "_fusion_op_slice_info" in attrs,
                "fusion_op_slice_info": attrs.get("_fusion_op_slice_info"),
                "tvm_blockdim": attrs.get("tvm_blockdim"),
                "op_para_size": attrs.get("op_para_size"),
                "task_ratio": attrs.get("_task_ratio"),
                "input_para_type_list": attrs.get("input_para_type_list"),
                "datadump_original_op_names": json.dumps(
                    attrs.get("_datadump_original_op_names"), ensure_ascii=False
                ),
                "datadump_original_op_types": json.dumps(
                    attrs.get("_datadump_original_op_types"), ensure_ascii=False
                ),
                "in0_layout": in0["layout"],
                "in0_dtype": in0["dtype"],
                "in0_shape": in0["shape"],
                "in0_origin_shape": in0["origin_shape"],
                "out0_layout": out0["layout"],
                "out0_dtype": out0["dtype"],
                "out0_shape": out0["shape"],
                "out0_origin_shape": out0["origin_shape"],
            }
        )
    return ops, rows


def is_layer0_key(name: str) -> bool:
    keys = (
        "embed_gather",
        "trans_TransData_32",
        "trans_TransData_0",
        "l0_anorm",
        "l0_qmm",
        "l0_kmm",
        "l0_vmm",
        "pa_",
    )
    return any(k in (name or "") for k in keys)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summary = {}
    for model, fname in MODELS.items():
        ops, rows = parse_model(model, fname)
        all_rows.extend(rows)
        key_rows = [r for r in rows if is_layer0_key(r["name"] or "")]
        summary[model] = {
            "json_file": str(JSON_DIR / fname),
            "total_ops": len(ops),
            "transdata_ops": sum(1 for n in ops if n.get("type") == "TransData"),
            "compiled_fusion_ops": sum(
                1 for r in rows if r["is_compiled_fusion_op"] is True
            ),
            "layer0_key_nodes": key_rows,
        }

    fieldnames = list(all_rows[0].keys())
    with (OUT_DIR / "compiled_graph_nodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    (OUT_DIR / "compiled_graph_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for model, item in summary.items():
        print(
            f"{model}: total_ops={item['total_ops']} "
            f"TransData={item['transdata_ops']} "
            f"compiled_fusion_ops={item['compiled_fusion_ops']}"
        )
    print(f"wrote {OUT_DIR / 'compiled_graph_nodes.csv'}")
    print(f"wrote {OUT_DIR / 'compiled_graph_summary.json'}")


if __name__ == "__main__":
    main()