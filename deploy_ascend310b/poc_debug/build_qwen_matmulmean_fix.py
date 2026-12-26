#!/usr/bin/env python3
"""Build the Step-6 MatMul-mean RMSNorm repair candidate ONNX.

Reads the pristine static-S64 two-layer Qwen2.5-0.5B ONNX (read-only) and
writes an independent copy where exactly five ReduceMean nodes are replaced by
MatMul with one shared FP32 (896, 1) constant of 1/896.  The original mean
output tensor names are preserved.  No other graph element is changed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
except ModuleNotFoundError:
    fallback = Path(
        r"C:\Users\123\AppData\Local\uv\cache\archive-v0\mXU1Pq4hrE8T2U7m\Lib\site-packages"
    )
    if fallback.exists():
        sys.path.insert(0, str(fallback))
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc"
ORIGINAL_ONNX = BASE / "qwen25_05b_l2_static_s64.onnx"
OUT_DIR = BASE / "matmulmean_fix"
CANDIDATE_ONNX = OUT_DIR / "qwen25_05b_l2_static_s64_matmulmean.onnx"
CONST_NAME = "rms_norm_mean_col_896x1_fp32"
EXPECTED = {
    "l0_anorm_rm": ("l0_anorm_sq", "l0_anorm_mean"),
    "l0_fnorm_rm": ("l0_fnorm_sq", "l0_fnorm_mean"),
    "l1_anorm_rm": ("l1_anorm_sq", "l1_anorm_mean"),
    "l1_fnorm_rm": ("l1_fnorm_sq", "l1_fnorm_mean"),
    "final_norm_rm": ("final_norm_sq", "final_norm_mean"),
}
HIDDEN = 896


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes: dict[str, list[int]] = {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        t = vi.type.tensor_type
        if t.HasField("shape"):
            shapes[vi.name] = [
                int(d.dim_value) if d.HasField("dim_value") else -1 for d in t.shape.dim
            ]
    return shapes


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not ORIGINAL_ONNX.exists():
        raise FileNotFoundError(ORIGINAL_ONNX)
    original_sha = sha256_file(ORIGINAL_ONNX)
    model = onnx.load(str(ORIGINAL_ONNX), load_external_data=False)
    graph = model.graph

    # Validate the five target nodes before editing.
    found = {}
    for idx, node in enumerate(graph.node):
        if node.op_type == "ReduceMean":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            found[node.name] = {
                "index": idx,
                "inputs": list(node.input),
                "outputs": list(node.output),
                "attrs": {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in attrs.items()},
            }
    if set(found) != set(EXPECTED):
        raise RuntimeError(f"unexpected ReduceMean nodes: {sorted(found)}")
    for name, (sq_name, mean_name) in EXPECTED.items():
        item = found[name]
        if item["inputs"] != [sq_name] or item["outputs"] != [mean_name]:
            raise RuntimeError(f"{name}: unexpected IO {item}")
        if item["attrs"].get("axes") != [-1] or int(item["attrs"].get("keepdims", -1)) != 1:
            raise RuntimeError(f"{name}: unexpected ReduceMean attrs {item['attrs']}")

    original_shapes = get_shapes(model)
    for sq_name, mean_name in EXPECTED.values():
        sq_shape = original_shapes.get(sq_name)
        mean_shape = original_shapes.get(mean_name)
        if sq_shape != [1, 64, HIDDEN] or mean_shape != [1, 64, 1]:
            raise RuntimeError(
                f"unexpected shape for {sq_name}/{mean_name}: {sq_shape} -> {mean_shape}"
            )

    if any(init.name == CONST_NAME for init in graph.initializer):
        raise RuntimeError(f"initializer name collision: {CONST_NAME}")
    if any(v.name == CONST_NAME for v in list(graph.input) + list(graph.value_info) + list(graph.output)):
        raise RuntimeError(f"graph tensor name collision: {CONST_NAME}")

    const_value = np.full((HIDDEN, 1), np.float32(1.0) / np.float32(HIDDEN), dtype=np.float32)
    if not np.array_equal(const_value, np.full((HIDDEN, 1), np.float32(1.0 / HIDDEN), dtype=np.float32)):
        raise RuntimeError("constant construction is not deterministic FP32")
    const_init = numpy_helper.from_array(const_value, name=CONST_NAME)
    graph.initializer.append(const_init)

    # Replace nodes in place, preserving order, node name and output tensor name.
    modified = []
    for idx, node in enumerate(graph.node):
        if node.name in EXPECTED:
            sq_name, mean_name = EXPECTED[node.name]
            old_copy = onnx.NodeProto()
            old_copy.CopyFrom(node)
            new_node = helper.make_node(
                "MatMul",
                inputs=[sq_name, CONST_NAME],
                outputs=[mean_name],
                name=node.name,
            )
            graph.node.remove(node)
            graph.node.insert(idx, new_node)
            modified.append(
                {
                    "node_name": node.name,
                    "index": idx,
                    "old_op_type": old_copy.op_type,
                    "new_op_type": "MatMul",
                    "inputs": [sq_name, CONST_NAME],
                    "outputs": [mean_name],
                    "old_attrs": found[node.name]["attrs"],
                }
            )

    if len(modified) != len(EXPECTED):
        raise RuntimeError(f"expected {len(EXPECTED)} replacements, got {len(modified)}")

    # Structural verification before saving.
    remaining_rm = [n.name for n in graph.node if n.op_type == "ReduceMean"]
    if remaining_rm:
        raise RuntimeError(f"ReduceMean still present: {remaining_rm}")
    orig_model = onnx.load(str(ORIGINAL_ONNX), load_external_data=False)
    original_matmul_count = sum(1 for n in orig_model.graph.node if n.op_type == "MatMul")
    matmul_nodes = [n.name for n in graph.node if n.op_type == "MatMul"]
    if len(matmul_nodes) != original_matmul_count + len(EXPECTED):
        raise RuntimeError(
            f"expected {original_matmul_count + len(EXPECTED)} MatMul nodes, got {len(matmul_nodes)}: {matmul_nodes}"
        )

    onnx.checker.check_model(model)
    onnx.checker.check_model(model, full_check=True)
    candidate_shapes = get_shapes(model)
    for _, mean_name in EXPECTED.values():
        if candidate_shapes.get(mean_name) != [1, 64, 1]:
            raise RuntimeError(f"candidate shape mismatch for {mean_name}: {candidate_shapes.get(mean_name)}")

    onnx.save(model, str(CANDIDATE_ONNX))
    candidate_sha = sha256_file(CANDIDATE_ONNX)

    # Reload and verify the saved copy.
    saved = onnx.load(str(CANDIDATE_ONNX), load_external_data=False)
    onnx.checker.check_model(saved)
    saved_const = next(i for i in saved.graph.initializer if i.name == CONST_NAME)
    saved_const_value = numpy_helper.to_array(saved_const)
    if saved_const_value.shape != (HIDDEN, 1) or saved_const_value.dtype != np.float32:
        raise RuntimeError(f"saved constant wrong: {saved_const_value.shape} {saved_const_value.dtype}")
    if not np.array_equal(saved_const_value, const_value):
        raise RuntimeError("saved constant changed after serialization")

    # Compare untouched node sequence and initializers against the original.
    orig_model = onnx.load(str(ORIGINAL_ONNX), load_external_data=False)
    orig_nodes = list(orig_model.graph.node)
    saved_nodes = list(saved.graph.node)
    if len(orig_nodes) != len(saved_nodes):
        raise RuntimeError("node count changed")
    changed_indices = []
    for i, (a, b) in enumerate(zip(orig_nodes, saved_nodes)):
        if a.name in EXPECTED:
            if b.op_type != "MatMul" or list(b.input) != [EXPECTED[a.name][0], CONST_NAME] or list(b.output) != [EXPECTED[a.name][1]]:
                raise RuntimeError(f"candidate node {i} incorrect")
            changed_indices.append(i)
        else:
            if a.SerializeToString() != b.SerializeToString():
                raise RuntimeError(f"non-target node changed at index {i}: {a.name}")
    orig_inits = {i.name: i.SerializeToString() for i in orig_model.graph.initializer}
    saved_inits = {i.name: i.SerializeToString() for i in saved.graph.initializer}
    if set(saved_inits) != set(orig_inits) | {CONST_NAME}:
        raise RuntimeError("initializer set changed beyond the shared constant")
    for name, blob in orig_inits.items():
        if saved_inits[name] != blob:
            raise RuntimeError(f"initializer changed: {name}")
    if list(saved.graph.input) != list(orig_model.graph.input) or list(saved.graph.output) != list(orig_model.graph.output):
        raise RuntimeError("graph IO descriptors changed")
    if saved.opset_import != orig_model.opset_import:
        raise RuntimeError("opset changed")

    manifest = {
        "schema_version": 1,
        "original_onnx": str(ORIGINAL_ONNX),
        "original_onnx_bytes": ORIGINAL_ONNX.stat().st_size,
        "original_onnx_sha256": original_sha,
        "candidate_onnx": str(CANDIDATE_ONNX),
        "candidate_onnx_bytes": CANDIDATE_ONNX.stat().st_size,
        "candidate_onnx_sha256": candidate_sha,
        "opset": [{"domain": o.domain, "version": o.version} for o in saved.opset_import],
        "onnx_node_count": len(saved.graph.node),
        "initializer_count": len(saved.graph.initializer),
        "checker_model_pass": True,
        "checker_full_check_pass": True,
        "shared_constant": {
            "name": CONST_NAME,
            "shape": [HIDDEN, 1],
            "dtype": "float32",
            "value_fill": float(const_value[0, 0]),
            "exact_fp32_hex": float(const_value[0, 0]).hex(),
            "all_entries_equal": bool(np.all(const_value == const_value[0, 0])),
        },
        "replacements": modified,
        "changed_node_indices": changed_indices,
        "all_other_nodes_bit_identical": True,
        "all_other_initializers_bit_identical": True,
        "graph_input_outputs_unchanged": True,
        "matmul_node_names_after": matmul_nodes,
    }
    (OUT_DIR / "candidate_build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())