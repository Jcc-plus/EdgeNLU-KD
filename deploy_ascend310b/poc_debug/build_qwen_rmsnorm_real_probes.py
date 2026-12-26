"""Build real-data minimal RMSNorm probe ONNX models (A/B/B2/C) and ORT references.

Run with Python 3.12 + onnx/onnxruntime/numpy (uv cache PYTHONPATH).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(r"E:\document\文件\简历\EdgeNLU-KD")
sys.path.insert(0, str(ROOT))
from deploy_ascend310b.export_qwen25_static_kv_onnx import GGUFReader, QwenConfig  # noqa: E402

BASE = ROOT / "artifacts/step5/qwen_om_poc"
OUT = BASE / "rmsnorm_real_probe"
ONNX_DIR = OUT / "onnx"
INPUTS_DIR = OUT / "inputs"
ORT_DIR = OUT / "ort_refs"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(model: onnx.ModelProto, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(model)
    onnx.save_model(model, str(path))


def make_probe_a(x_name: str, weight_arr: np.ndarray, eps_arr: np.ndarray) -> onnx.ModelProto:
    """Full original RMSNorm: Cast->Mul->ReduceMean->Add->Sqrt->Div->Mul->Cast."""
    nodes = [
        helper.make_node("Cast", [x_name], ["pa_xf32"], to=TensorProto.FLOAT, name="pa_c1"),
        helper.make_node("Mul", ["pa_xf32", "pa_xf32"], ["pa_sq"], name="pa_sqn"),
        helper.make_node("ReduceMean", ["pa_sq"], ["pa_mean"], axes=[-1], keepdims=1, name="pa_rm"),
        helper.make_node("Add", ["pa_mean", "rms_eps"], ["pa_adde"], name="pa_ae"),
        helper.make_node("Sqrt", ["pa_adde"], ["pa_rms"], name="pa_sqrt"),
        helper.make_node("Div", ["pa_xf32", "pa_rms"], ["pa_div"], name="pa_divn"),
        helper.make_node("Mul", ["pa_div", "attn_norm_weight"], ["pa_mul"], name="pa_muln"),
        helper.make_node("Cast", ["pa_mul"], ["y"], to=TensorProto.FLOAT16, name="pa_c2"),
    ]
    inits = [
        numpy_helper.from_array(weight_arr, name="attn_norm_weight"),
        numpy_helper.from_array(eps_arr, name="rms_eps"),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_a_rmsnorm_full",
        [helper.make_tensor_value_info(x_name, TensorProto.FLOAT16, [1, 64, 896])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 64, 896])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def make_probe_b(x_name: str, eps_arr: np.ndarray) -> onnx.ModelProto:
    """Denominator only: Cast->Mul->ReduceMean->Add->Sqrt -> rms [1,64,1] fp32."""
    nodes = [
        helper.make_node("Cast", [x_name], ["pb_xf32"], to=TensorProto.FLOAT, name="pb_c1"),
        helper.make_node("Mul", ["pb_xf32", "pb_xf32"], ["pb_sq"], name="pb_sqn"),
        helper.make_node("ReduceMean", ["pb_sq"], ["pb_mean"], axes=[-1], keepdims=1, name="pb_rm"),
        helper.make_node("Add", ["pb_mean", "rms_eps"], ["pb_adde"], name="pb_ae"),
        helper.make_node("Sqrt", ["pb_adde"], ["rms"], name="pb_sqrt"),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_b_rms_denom",
        [helper.make_tensor_value_info(x_name, TensorProto.FLOAT16, [1, 64, 896])],
        [helper.make_tensor_value_info("rms", TensorProto.FLOAT, [1, 64, 1])],
        initializer=[numpy_helper.from_array(eps_arr, name="rms_eps")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def make_probe_b2(x_name: str) -> onnx.ModelProto:
    """ReduceMean-only: Cast->Mul->ReduceMean -> mean_square [1,64,1] fp32."""
    nodes = [
        helper.make_node("Cast", [x_name], ["pb2_xf32"], to=TensorProto.FLOAT, name="pb2_c1"),
        helper.make_node("Mul", ["pb2_xf32", "pb2_xf32"], ["pb2_sq"], name="pb2_sqn"),
        helper.make_node("ReduceMean", ["pb2_sq"], ["mean_square"], axes=[-1], keepdims=1, name="pb2_rm"),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_b2_reducemean",
        [helper.make_tensor_value_info(x_name, TensorProto.FLOAT16, [1, 64, 896])],
        [helper.make_tensor_value_info("mean_square", TensorProto.FLOAT, [1, 64, 1])],
        initializer=[],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def make_probe_c(x_name: str, rms_name: str, weight_arr: np.ndarray) -> onnx.ModelProto:
    """Broadcast Div only: Cast->Div(x, rms)->Mul(weight)->Cast."""
    nodes = [
        helper.make_node("Cast", [x_name], ["pc_xf32"], to=TensorProto.FLOAT, name="pc_c1"),
        helper.make_node("Div", ["pc_xf32", rms_name], ["pc_div"], name="pc_divn"),
        helper.make_node("Mul", ["pc_div", "attn_norm_weight"], ["pc_mul"], name="pc_muln"),
        helper.make_node("Cast", ["pc_mul"], ["y"], to=TensorProto.FLOAT16, name="pc_c2"),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_c_broadcast_div",
        [
            helper.make_tensor_value_info(x_name, TensorProto.FLOAT16, [1, 64, 896]),
            helper.make_tensor_value_info(rms_name, TensorProto.FLOAT, [1, 64, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 64, 896])],
        initializer=[numpy_helper.from_array(weight_arr, name="attn_norm_weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    d = np.abs(af - bf)
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rmse": float(np.sqrt(np.mean((af - bf) ** 2))),
        "finite": bool(np.isfinite(a).all()),
        "bit_equal": bool(np.array_equal(a, b)),
    }


def main() -> None:
    for d in (ONNX_DIR, INPUTS_DIR, ORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(ROOT / "artifacts/step4/deploy/05b_best_f16.gguf")
    cfg = QwenConfig.from_gguf(reader)
    eps = np.float32(cfg.rms_eps)  # same float32 constant as main graph c_rms_eps_fp32
    eps_arr = np.array([cfg.rms_eps], dtype=np.float32)

    ref = np.load(BASE / "ref_s64.npz")
    ids = ref["input_ids"].copy()  # [1,64] int32
    emb_w = reader.read_tensor("token_embd.weight", as_dtype=np.float16)
    x = np.ascontiguousarray(emb_w[ids[0]][None, :, :].astype(np.float16))  # [1,64,896]
    weight = np.ascontiguousarray(
        reader.read_tensor("blk.0.attn_norm.weight", as_dtype=np.float32)
    )

    # NumPy FP32 reference exactly matching _rmsnorm_np
    xf = x.astype(np.float32)
    sq = xf * xf
    mean_square = np.mean(sq, axis=-1, keepdims=True, dtype=np.float32)
    add_e = mean_square + eps
    rms = np.sqrt(add_e).astype(np.float32)
    normalized = (xf / rms).astype(np.float32)
    mul = (normalized * weight.astype(np.float32)).astype(np.float32)
    out_np = mul.astype(np.float16)

    np.savez(
        OUT / "probe_data_real.npz",
        x=x,
        weight=weight,
        eps=eps_arr,
        mean_square=mean_square,
        rms=rms,
        normalized=normalized,
        out_fp16=out_np,
        input_ids=ids,
    )
    # Clean board inputs
    np.savez(INPUTS_DIR / "probe_a_real.npz", x=x)
    np.savez(INPUTS_DIR / "probe_b_real.npz", x=x)
    np.savez(INPUTS_DIR / "probe_b2_real.npz", x=x)
    np.savez(INPUTS_DIR / "probe_c_real.npz", x=x, rms=rms)

    # Marker test data for Probe C: x all ones, distinct rms per row
    x_marker = np.ones((1, 64, 896), dtype=np.float16)
    rms_marker = (1.0 + 0.1 * np.arange(64, dtype=np.float32)).reshape(1, 64, 1).astype(np.float32)
    out_marker_np = ((x_marker.astype(np.float32) / rms_marker) * weight.astype(np.float32)).astype(
        np.float16
    )
    np.savez(
        INPUTS_DIR / "probe_c_marker.npz",
        x=x_marker,
        rms=rms_marker,
    )
    np.savez(
        OUT / "probe_c_marker_expected.npz",
        x=x_marker,
        rms=rms_marker,
        weight=weight,
        out_fp16=out_marker_np,
    )

    # Build & validate ONNX
    models = {
        "probe_a_rmsnorm_full": make_probe_a("x", weight, eps_arr),
        "probe_b_rms_denom": make_probe_b("x", eps_arr),
        "probe_b2_reducemean": make_probe_b2("x"),
        "probe_c_broadcast_div": make_probe_c("x", "rms", weight),
    }
    meta: dict[str, Any] = {
        "schema_version": 1,
        "eps_fp32": float(eps),
        "rms_eps_config": float(cfg.rms_eps),
        "input_ids": ids.tolist(),
        "x_stats": {
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "min": float(x.astype(np.float32).min()),
            "max": float(x.astype(np.float32).max()),
            "mean": float(x.astype(np.float32).mean()),
            "std": float(x.astype(np.float32).std()),
        },
        "weight_stats": {
            "shape": list(weight.shape),
            "dtype": str(weight.dtype),
            "min": float(weight.min()),
            "max": float(weight.max()),
            "mean": float(weight.mean()),
            "std": float(weight.std()),
        },
        "numpy_ref_stats": {
            "mean_square_min_max": [float(mean_square.min()), float(mean_square.max())],
            "rms_min_max_mean": [float(rms.min()), float(rms.max()), float(rms.mean())],
            "rms_row0": float(rms[0, 0, 0]),
            "rms_row15": float(rms[0, 15, 0]),
            "rms_row16": float(rms[0, 16, 0]),
            "out_fp16_min_max": [float(out_np.astype(np.float32).min()), float(out_np.astype(np.float32).max())],
        },
        "onnx_models": {},
        "ort_checks": {},
    }
    ort_refs: dict[str, np.ndarray] = {}
    for name, model in models.items():
        path = ONNX_DIR / f"{name}.onnx"
        save_model(model, path)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta["onnx_models"][name] = {
            "file": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "nodes": [n.op_type for n in model.graph.node],
            "inputs": [[i.name, i.type.tensor_type.elem_type, [d.dim_value for d in i.type.tensor_type.shape.dim]] for i in model.graph.input],
            "outputs": [[o.name, o.type.tensor_type.elem_type, [d.dim_value for d in o.type.tensor_type.shape.dim]] for o in model.graph.output],
        }
        if name == "probe_a_rmsnorm_full":
            y = sess.run(["y"], {"x": x})[0]
            meta["ort_checks"][name] = diff(y, out_np)
            ort_refs["a_y"] = y
            print("Probe A ORT vs numpy:", meta["ort_checks"][name])
        elif name == "probe_b_rms_denom":
            y = sess.run(["rms"], {"x": x})[0]
            meta["ort_checks"][name] = diff(y, rms)
            ort_refs["b_rms"] = y
            print("Probe B ORT vs numpy:", meta["ort_checks"][name])
        elif name == "probe_b2_reducemean":
            y = sess.run(["mean_square"], {"x": x})[0]
            meta["ort_checks"][name] = diff(y, mean_square)
            ort_refs["b2_mean_square"] = y
            print("Probe B2 ORT vs numpy:", meta["ort_checks"][name])
        elif name == "probe_c_broadcast_div":
            y = sess.run(["y"], {"x": x, "rms": rms})[0]
            meta["ort_checks"]["probe_c_real"] = diff(y, out_np)
            ort_refs["c_real_y"] = y
            ym = sess.run(["y"], {"x": x_marker, "rms": rms_marker})[0]
            meta["ort_checks"]["probe_c_marker"] = diff(ym, out_marker_np)
            ort_refs["c_marker_y"] = ym
            print("Probe C real ORT vs numpy:", meta["ort_checks"]["probe_c_real"])
            print("Probe C marker ORT vs numpy:", meta["ort_checks"]["probe_c_marker"])

    np.savez(ORT_DIR / "ort_refs.npz", **ort_refs)
    (OUT / "probe_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("x std:", meta["x_stats"]["std"], "rms range:", meta["numpy_ref_stats"]["rms_min_max_mean"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()