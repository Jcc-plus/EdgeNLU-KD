"""Rewrite the frozen MiniRBT ONNX graph for TensorRT 7.1 compatibility.

The PyTorch 2.12 exporter emits a complex attention-mask construction using
zero-dimensional Constant nodes, ConstantOfShape, GreaterOrEqual, And, Expand,
and Where. TensorRT 7.1.3 cannot import that subgraph.

For the fixed [1, 192] deployment shape, the same mask can be represented as a
standard broadcast additive mask:

    (1 - Cast_Float(attention_mask)) * -10000

This script also removes the redundant IsNaN/Where softmax fallback, normalizes
zero-dimensional constants (including the scalar CLS Gather index) to shape [1],
removes opset-14 attributes, and emits an opset-11 model. It verifies the
rewritten graph against the original ONNX model on the archived frozen inputs
before writing the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference

EXPAND_OUTPUT = "/encoder/Expand_output_0"
MASK_FLOAT_OUTPUT = "/encoder/trt71_attention_mask_float"
MASK_4D_OUTPUT = "/encoder/trt71_attention_mask_4d"
MASK_INVERTED_OUTPUT = "/encoder/trt71_attention_mask_inverted"
MASK_BIAS_OUTPUT = "/encoder/trt71_attention_bias"
MASK_ONES_NAME = "/encoder/trt71_mask_ones"
MASK_SCALE_NAME = "/encoder/trt71_mask_scale"

FORBIDDEN_OPS = {
    "And",
    "ConstantOfShape",
    "Equal",
    "Expand",
    "GreaterOrEqual",
    "IsNaN",
    "Where",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ancestor_nodes(graph: onnx.GraphProto, output_name: str) -> set[int]:
    producer = {output: index for index, node in enumerate(graph.node) for output in node.output}
    ancestors: set[int] = set()
    pending = [output_name]
    while pending:
        name = pending.pop()
        index = producer.get(name)
        if index is None or index in ancestors:
            continue
        ancestors.add(index)
        pending.extend(graph.node[index].input)
    return ancestors


def _prune_graph(graph: onnx.GraphProto) -> tuple[list[str], list[str]]:
    producer = {output: index for index, node in enumerate(graph.node) for output in node.output}
    reachable: set[int] = set()
    pending = [item.name for item in graph.output]
    while pending:
        name = pending.pop()
        index = producer.get(name)
        if index is None or index in reachable:
            continue
        reachable.add(index)
        pending.extend(graph.node[index].input)

    removed_nodes = sorted(
        node.name for index, node in enumerate(graph.node) if index not in reachable
    )
    retained_nodes = [node for index, node in enumerate(graph.node) if index in reachable]

    used_inputs = {name for node in retained_nodes for name in node.input if name}
    initializer_names = {initializer.name for initializer in graph.initializer}
    removed_initializers = sorted(initializer_names - used_inputs)

    del graph.node[:]
    graph.node.extend(retained_nodes)
    retained_initializers = [
        initializer for initializer in graph.initializer if initializer.name in used_inputs
    ]
    del graph.initializer[:]
    graph.initializer.extend(retained_initializers)
    del graph.value_info[:]
    return removed_nodes, removed_initializers


def _replace_attention_consumers(graph: onnx.GraphProto) -> int:
    mask_where = {
        node.output[0]: node
        for node in graph.node
        if node.op_type == "Where" and node.input and node.input[0] == EXPAND_OUTPUT
    }
    if len(mask_where) != 6:
        raise ValueError(f"expected 6 attention-mask Where nodes, found {len(mask_where)}")

    replaced_layers = 0
    for node in graph.node:
        if node.op_type == "Add" and len(node.input) == 2 and node.input[1] in mask_where:
            node.input[1] = MASK_BIAS_OUTPUT
            replaced_layers += 1
    if replaced_layers != len(mask_where):
        raise ValueError(
            f"replaced {replaced_layers} attention score adds, expected {len(mask_where)}"
        )

    # With an additive -10000 mask and a non-empty valid-token mask, softmax
    # cannot produce NaN. Removing IsNaN/Where avoids another TRT 7.1 edge path.
    replacements: dict[str, str] = {}
    isnan_count = 0
    for node in graph.node:
        if node.op_type != "IsNaN":
            continue
        isnan_count += 1
        softmax_output = node.input[0]
        matching_where = [
            candidate
            for candidate in graph.node
            if candidate.op_type == "Where" and candidate.input[0] == node.output[0]
        ]
        if len(matching_where) != 1:
            raise ValueError(f"expected one IsNaN consumer for {node.name}")
        replacement = matching_where[0]
        if replacement.input[2] != softmax_output:
            raise ValueError(f"unexpected IsNaN fallback wiring at {replacement.name}")
        replacements[replacement.output[0]] = softmax_output
    if isnan_count != replaced_layers:
        raise ValueError(f"found {isnan_count} IsNaN nodes, expected {replaced_layers}")

    for node in graph.node:
        for index, input_name in enumerate(node.input):
            if input_name in replacements:
                node.input[index] = replacements[input_name]
    return replaced_layers


def _append_mask_nodes(graph: onnx.GraphProto) -> None:
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray([1.0], dtype=np.float32), name=MASK_ONES_NAME),
            numpy_helper.from_array(np.asarray([-10000.0], dtype=np.float32), name=MASK_SCALE_NAME),
        ]
    )
    # The rewritten model is emitted directly as opset 11. Unsqueeze therefore
    # uses the opset-11 axes attribute representation.
    mask_nodes = [
        helper.make_node(
            "Cast",
            ["attention_mask"],
            [MASK_FLOAT_OUTPUT],
            name="/encoder/trt71/CastAttentionMask",
            to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Unsqueeze",
            [MASK_FLOAT_OUTPUT],
            [MASK_4D_OUTPUT],
            name="/encoder/trt71/UnsqueezeAttentionMask",
            axes=[1, 2, 3],
        ),
        helper.make_node(
            "Sub",
            [MASK_ONES_NAME, MASK_4D_OUTPUT],
            [MASK_INVERTED_OUTPUT],
            name="/encoder/trt71/InvertAttentionMask",
        ),
        helper.make_node(
            "Mul",
            [MASK_INVERTED_OUTPUT, MASK_SCALE_NAME],
            [MASK_BIAS_OUTPUT],
            name="/encoder/trt71/ScaleAttentionMask",
        ),
    ]
    original_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(mask_nodes)
    graph.node.extend(original_nodes)


def _normalize_nodes_for_opset11(
    graph: onnx.GraphProto,
) -> tuple[list[str], list[dict[str, Any]]]:
    normalized_constants: list[str] = []
    vectorized_indices: set[str] = set()
    for node in graph.node:
        if node.op_type == "Reshape":
            kept = [attribute for attribute in node.attribute if attribute.name != "allowzero"]
            del node.attribute[:]
            node.attribute.extend(kept)
        if node.op_type != "Constant" or len(node.attribute) != 1:
            continue
        attribute = node.attribute[0]
        if attribute.name != "value":
            continue
        tensor = attribute.t
        if len(tensor.dims) == 0:
            del tensor.dims[:]
            tensor.dims.append(1)
            normalized_constants.append(node.name)
            if tensor.data_type != TensorProto.FLOAT:
                vectorized_indices.add(node.output[0])

    scalar_constants = []
    for node in graph.node:
        if node.op_type != "Constant" or len(node.attribute) != 1:
            continue
        tensor = node.attribute[0].t
        if len(tensor.dims) == 0:
            scalar_constants.append(node.name)
    if scalar_constants:
        raise ValueError(f"remaining scalar Constant nodes: {scalar_constants}")

    gather_repairs: list[dict[str, Any]] = []
    rebuilt: list[onnx.NodeProto] = []
    for node in graph.node:
        rebuilt.append(node)
        if node.op_type != "Gather" or node.input[1] not in vectorized_indices:
            continue
        axis = next(
            (attribute.i for attribute in node.attribute if attribute.name == "axis"),
            0,
        )
        original_output = node.output[0]
        vectorized_output = f"{original_output}/trt71_vectorized_index"
        node.output[0] = vectorized_output
        squeeze_name = f"{node.name}/TRT71ScalarIndexSqueeze"
        rebuilt.append(
            helper.make_node(
                "Squeeze",
                [vectorized_output],
                [original_output],
                name=squeeze_name,
                axes=[axis],
            )
        )
        gather_repairs.append(
            {
                "gather_node": node.name,
                "axis": axis,
                "squeeze_node": squeeze_name,
                "output": original_output,
            }
        )
    del graph.node[:]
    graph.node.extend(rebuilt)
    return normalized_constants, gather_repairs


def _rewrite(source: Path, target_opset: int) -> tuple[onnx.ModelProto, dict[str, Any]]:
    model = onnx.load(str(source))
    graph = model.graph
    original_node_names = [node.name for node in graph.node]
    source_opset = model.opset_import[0].version

    mask_subgraph_indices = _ancestor_nodes(graph, EXPAND_OUTPUT)
    removed_mask_nodes = sorted(graph.node[index].name for index in mask_subgraph_indices)
    if len(mask_subgraph_indices) < 20:
        raise ValueError("attention-mask subgraph was not found as expected")
    retained = [node for index, node in enumerate(graph.node) if index not in mask_subgraph_indices]
    del graph.node[:]
    graph.node.extend(retained)

    replaced_layers = _replace_attention_consumers(graph)
    _append_mask_nodes(graph)
    normalized_constants, gather_repairs = _normalize_nodes_for_opset11(graph)
    removed_nodes, removed_initializers = _prune_graph(graph)

    model.producer_name = "EdgeNLU-KD TRT71 compatibility rewrite"
    model.producer_version = "1"
    # Every op and attribute remaining after surgery has the same schema in
    # opset 11. The stock ONNX version converter has no adapter for Constant,
    # so lower the single standard-domain opset import directly and let the
    # strict checker validate every node against the opset-11 schemas.
    model.opset_import[0].version = target_opset
    onnx.checker.check_model(model, full_check=True)
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    del model.graph.value_info[:]
    model.graph.value_info.extend(inferred.graph.value_info)

    output_node_names = {node.name for node in model.graph.node}
    added_nodes = sorted(output_node_names - set(original_node_names))
    forbidden_present = sorted({node.op_type for node in model.graph.node} & FORBIDDEN_OPS)
    if forbidden_present:
        raise ValueError(f"forbidden ops remain after rewrite: {forbidden_present}")

    metadata = {
        "source_opset": source_opset,
        "target_opset": target_opset,
        "removed_mask_subgraph": removed_mask_nodes,
        "replaced_attention_layers": replaced_layers,
        "normalized_scalar_constants": normalized_constants,
        "gather_rank_repairs": gather_repairs,
        "pruned_unused_nodes": removed_nodes,
        "pruned_unused_initializers": removed_initializers,
        "added_nodes": added_nodes,
        "forbidden_ops_absent": sorted(FORBIDDEN_OPS),
    }
    return model, metadata


def _session(model: onnx.ModelProto) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _validation_cases(samples_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(samples_path.read_text(encoding="utf-8"))
    if not raw:
        raise ValueError("ONNX input sample file is empty")

    cases: list[dict[str, Any]] = []
    for sample in raw:
        array_lengths = {
            len(sample[name]) for name in ("input_ids", "attention_mask", "token_type_ids")
        }
        if array_lengths != {192}:
            raise ValueError(f"{sample['sample_id']}: expected three length-192 inputs")
        if sum(sample["attention_mask"]) <= 0:
            raise ValueError(f"{sample['sample_id']}: attention mask has no valid token")
        cases.append(
            {
                "name": sample["sample_id"],
                "input_ids": sample["input_ids"],
                "attention_mask": sample["attention_mask"],
                "token_type_ids": sample["token_type_ids"],
            }
        )

    first = raw[0]
    for name, mask in (
        ("synthetic_all_valid", [1] * 192),
        ("synthetic_first_only", [1] + [0] * 191),
        ("synthetic_last_only", [0] * 191 + [1]),
        ("synthetic_half_valid", [1] * 96 + [0] * 96),
    ):
        cases.append(
            {
                "name": name,
                "input_ids": first["input_ids"],
                "attention_mask": mask,
                "token_type_ids": first["token_type_ids"],
            }
        )
    return cases


def _validate(
    source_session: ort.InferenceSession,
    candidate_session: ort.InferenceSession,
    cases: list[dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    intent_max_diff = 0.0
    slot_max_diff = 0.0
    intent_matches = 0
    slot_matches = 0
    slot_total = 0
    per_case: list[dict[str, Any]] = []

    for case in cases:
        feeds = {
            name: np.asarray([case[name]], dtype=np.int64)
            for name in ("input_ids", "attention_mask", "token_type_ids")
        }
        source_intent, source_slot = source_session.run(None, feeds)
        candidate_intent, candidate_slot = candidate_session.run(None, feeds)
        intent_diff = np.abs(source_intent - candidate_intent)
        slot_diff = np.abs(source_slot - candidate_slot)
        source_intent_argmax = source_intent.argmax(axis=-1)
        candidate_intent_argmax = candidate_intent.argmax(axis=-1)
        source_slot_argmax = source_slot.argmax(axis=-1)
        candidate_slot_argmax = candidate_slot.argmax(axis=-1)

        case_intent_matches = int(np.array_equal(source_intent_argmax, candidate_intent_argmax))
        case_slot_count = int(source_slot_argmax.size)
        intent_matches += case_intent_matches
        slot_matches += int((source_slot_argmax == candidate_slot_argmax).sum())
        slot_total += case_slot_count
        intent_max_diff = max(intent_max_diff, float(intent_diff.max()))
        slot_max_diff = max(slot_max_diff, float(slot_diff.max()))
        per_case.append(
            {
                "name": case["name"],
                "intent_max_abs_diff": float(intent_diff.max()),
                "slot_max_abs_diff": float(slot_diff.max()),
                "intent_argmax_match": bool(case_intent_matches),
                "slot_argmax_matches": int((source_slot_argmax == candidate_slot_argmax).sum()),
                "slot_argmax_total": case_slot_count,
            }
        )

    if intent_max_diff > tolerance or slot_max_diff > tolerance:
        raise ValueError(
            "rewritten model drift exceeded tolerance: "
            f"intent={intent_max_diff}, slot={slot_max_diff}, tolerance={tolerance}"
        )
    if intent_matches != len(cases):
        raise ValueError(f"intent argmax matched {intent_matches}/{len(cases)} cases")
    if slot_matches != slot_total:
        raise ValueError(f"slot argmax matched {slot_matches}/{slot_total} positions")

    return {
        "cases": len(cases),
        "intent_max_abs_diff": intent_max_diff,
        "slot_max_abs_diff": slot_max_diff,
        "intent_argmax_matches": intent_matches,
        "intent_argmax_total": len(cases),
        "slot_argmax_matches": slot_matches,
        "slot_argmax_total": slot_total,
        "max_abs_tolerance": tolerance,
        "per_case": per_case,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--target-opset", type=int, default=11)
    parser.add_argument("--max-abs-tol", type=float, default=1e-4)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = _run_with_io_validation(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


def _run_with_io_validation(args: argparse.Namespace) -> dict[str, Any]:
    if args.target_opset != 11:
        raise ValueError("this compatibility rewrite currently targets opset 11 only")
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    if not args.samples.is_file():
        raise FileNotFoundError(args.samples)

    candidate, rewrite = _rewrite(args.source, args.target_opset)
    source_model = onnx.load(str(args.source))
    source_session = _session(source_model)
    cases = _validation_cases(args.samples)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(f"{args.output.name}.tmp")
    try:
        onnx.save_model(candidate, str(temporary_output), save_as_external_data=False)
        onnx.checker.check_model(str(temporary_output), full_check=True)
        disk_candidate = onnx.load(str(temporary_output))
        candidate_session = _session(disk_candidate)

        actual_inputs = [
            {"name": item.name, "shape": list(item.shape)}
            for item in candidate_session.get_inputs()
        ]
        actual_outputs = [
            {"name": item.name, "shape": list(item.shape)}
            for item in candidate_session.get_outputs()
        ]
        expected_inputs = [
            {"name": "input_ids", "shape": [1, 192]},
            {"name": "attention_mask", "shape": [1, 192]},
            {"name": "token_type_ids", "shape": [1, 192]},
        ]
        expected_outputs = [
            {"name": "intent_logits", "shape": [1, 11]},
            {"name": "slot_logits", "shape": [1, 192, 41]},
        ]
        if actual_inputs != expected_inputs:
            raise ValueError(f"unexpected inputs: {actual_inputs}")
        if actual_outputs != expected_outputs:
            raise ValueError(f"unexpected outputs: {actual_outputs}")

        validation = _validate(source_session, candidate_session, cases, tolerance=args.max_abs_tol)
        temporary_output.replace(args.output)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source": str(args.source),
        "source_sha256": _sha256(args.source),
        "output": str(args.output),
        "output_sha256": _sha256(args.output),
        "output_bytes": args.output.stat().st_size,
        "input_shape_mode": "static",
        "sequence_length": 192,
        "deployment_invariants": [
            "batch size is exactly 1",
            "sequence length is exactly 192",
            "attention_mask contains int64 values in {0, 1}",
            "attention_mask contains at least one valid token (1)",
        ],
        "rewrite": rewrite,
        "op_counts": dict(sorted(Counter(node.op_type for node in candidate.graph.node).items())),
        "node_count": len(candidate.graph.node),
        "io": {"inputs": actual_inputs, "outputs": actual_outputs},
        "validation": validation,
        "board_validation": {
            "status": "not_run",
            "next_step": "build and execute the model with TensorRT 7.1.3 on Jetson",
        },
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
