"""Export Qwen2.5-0.5B static-KV ONNX graphs directly from FP16 GGUF v3 weights.

Builds an ultra-clean opset-14 graph containing only CANN 7.0.RC1-friendly
primitive operators (no ScatterND, Where, Expand, ConstantOfShape, or IsNaN).
Supports both pure static ``S=1`` export (for fixed Decode testing) and dynamic
``S`` export (for ``atc --dynamic_dims`` single-.om shared-weight Prefill+Decode).

Run locally without touching ``uv.lock``:
    uv run --offline --no-project --python 3.12 \\
        --with onnx --with onnxruntime --with numpy \\
        python -m deploy_ascend310b.export_qwen25_static_kv_onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF_PATH = PROJECT_ROOT / "artifacts" / "step4" / "deploy" / "05b_best_f16.gguf"
DEFAULT_OUT_DIR = PROJECT_ROOT / "artifacts" / "step5" / "qwen_om_poc"

# GGUF ggml_type IDs we support reading directly.
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

GGUF_SCALAR_SIZES = {
    0: (1, "<B"),  # UINT8
    1: (1, "<b"),  # INT8
    2: (2, "<H"),  # UINT16
    3: (2, "<h"),  # INT16
    4: (4, "<I"),  # UINT32
    5: (4, "<i"),  # INT32
    6: (4, "<f"),  # FLOAT32
    7: (1, "<?"),  # BOOL
    10: (8, "<Q"),  # UINT64
    11: (8, "<q"),  # INT64
    12: (8, "<d"),  # FLOAT64
}


@dataclass(frozen=True, slots=True)
class GGUFTensorInfo:
    name: str
    gguf_dims: tuple[int, ...]
    np_shape: tuple[int, ...]
    ggml_type: int
    offset: int


class GGUFReader:
    """Minimal pure-stdlib + NumPy reader for GGUF v3 FP32/FP16 tensors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()

    def _read_str(self, fh: Any) -> str:
        length = struct.unpack("<Q", fh.read(8))[0]
        return fh.read(length).decode("utf-8")

    def _read_value(self, fh: Any, value_type: int) -> Any:
        if value_type in GGUF_SCALAR_SIZES:
            size, fmt = GGUF_SCALAR_SIZES[value_type]
            return struct.unpack(fmt, fh.read(size))[0]
        if value_type == 8:  # STRING
            return self._read_str(fh)
        if value_type == 9:  # ARRAY
            elem_type, count = struct.unpack("<IQ", fh.read(12))
            if elem_type in GGUF_SCALAR_SIZES:
                size, _ = GGUF_SCALAR_SIZES[elem_type]
                fh.seek(size * count, 1)
                return f"<array[{count}]>"
            return [self._read_value(fh, elem_type) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")

    def _parse_header(self) -> None:
        with self.path.open("rb") as fh:
            magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {self.path} (magic={magic!r})")
            if version != 3:
                raise ValueError(f"Unsupported GGUF version: {version}")
            for _ in range(n_kv):
                key = self._read_str(fh)
                vtype = struct.unpack("<I", fh.read(4))[0]
                self.metadata[key] = self._read_value(fh, vtype)
            for _ in range(n_tensors):
                name = self._read_str(fh)
                ndim = struct.unpack("<I", fh.read(4))[0]
                gguf_dims = struct.unpack(f"<{ndim}Q", fh.read(8 * ndim))
                ttype, offset = struct.unpack("<IQ", fh.read(12))
                # GGUF stores dims innermost-first; reverse for C-order NumPy arrays.
                np_shape = tuple(reversed(gguf_dims))
                self.tensors[name] = GGUFTensorInfo(
                    name=name,
                    gguf_dims=gguf_dims,
                    np_shape=np_shape,
                    ggml_type=ttype,
                    offset=offset,
                )
            alignment = int(self.metadata.get("general.alignment", 32))
            pos = fh.tell()
            self.data_offset = ((pos + alignment - 1) // alignment) * alignment

    def read_tensor(self, name: str, *, as_dtype: np.dtype[Any] | None = None) -> np.ndarray:
        info = self.tensors[name]
        if info.ggml_type == GGML_TYPE_F32:
            src_dtype = np.float32
        elif info.ggml_type == GGML_TYPE_F16:
            src_dtype = np.float16
        else:
            raise ValueError(f"Tensor {name} has unsupported ggml_type={info.ggml_type}")
        count = int(np.prod(info.np_shape))
        nbytes = count * np.dtype(src_dtype).itemsize
        with self.path.open("rb") as fh:
            fh.seek(self.data_offset + info.offset)
            raw = fh.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError(f"Short read for {name}: expected {nbytes}, got {len(raw)}")
        arr = np.frombuffer(raw, dtype=src_dtype).reshape(info.np_shape).copy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in tensor {name}")
        if as_dtype is not None and arr.dtype != as_dtype:
            arr = arr.astype(as_dtype)
        return arr


@dataclass(frozen=True, slots=True)
class QwenConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_eps: float
    total_layers: int

    @classmethod
    def from_gguf(cls, reader: GGUFReader) -> QwenConfig:
        md = reader.metadata
        hidden = int(md["qwen2.embedding_length"])
        heads = int(md["qwen2.attention.head_count"])
        kv_heads = int(md["qwen2.attention.head_count_kv"])
        emb_shape = reader.tensors["token_embd.weight"].np_shape
        return cls(
            vocab_size=int(emb_shape[0]),
            hidden_size=hidden,
            intermediate_size=int(md["qwen2.feed_forward_length"]),
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=hidden // heads,
            rope_theta=float(md["qwen2.rope.freq_base"]),
            rms_eps=float(md["qwen2.attention.layer_norm_rms_epsilon"]),
            total_layers=int(md["qwen2.block_count"]),
        )


def compute_rope_cos_sin(
    positions: np.ndarray, head_dim: int, rope_theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return NEOX RoPE cos/sin arrays shaped ``[1, 1, S, head_dim]`` in float16."""
    pos = positions.astype(np.float32)
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb)[None, None, :, :].astype(np.float16)
    sin = np.sin(emb)[None, None, :, :].astype(np.float16)
    return cos, sin


def make_attention_mask(seq_len: int, max_kv_len: int, past_valid_len: int) -> np.ndarray:
    """Build additive FP16 mask ``[1, 1, S, max_kv_len + S]`` (0 valid, -10000 masked)."""
    if not (0 <= past_valid_len <= max_kv_len):
        raise ValueError(f"past_valid_len={past_valid_len} out of [0, {max_kv_len}]")
    mask = np.full((1, 1, seq_len, max_kv_len + seq_len), -10000.0, dtype=np.float16)
    if past_valid_len > 0:
        mask[:, :, :, :past_valid_len] = 0.0
    for r in range(seq_len):
        mask[:, :, r, max_kv_len : max_kv_len + r + 1] = 0.0
    return mask


def _rotate_half_np(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(var + eps)) * w.astype(np.float32)


def _softmax_np(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    shifted = xf - np.max(xf, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def reference_forward_fp32(
    reader: GGUFReader,
    cfg: QwenConfig,
    num_layers: int,
    inputs: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Pure-NumPy FP32 reference forward matching the exported static-KV ONNX graph."""
    emb = reader.read_tensor("token_embd.weight", as_dtype=np.float32)
    if "inputs_embeds" in inputs:
        h = inputs["inputs_embeds"].astype(np.float32)
    else:
        h = emb[inputs["input_ids"]]  # [1, S, H]
    cos = inputs["cos"].astype(np.float32)
    sin = inputs["sin"].astype(np.float32)
    mask = inputs["attention_mask"].astype(np.float32)
    past_k = inputs["past_k"].astype(np.float32)
    past_v = inputs["past_v"].astype(np.float32)
    last_idx = int(inputs["last_idx"][0])
    scale = 1.0 / np.sqrt(float(cfg.head_dim))
    rep = cfg.num_heads // cfg.num_kv_heads
    bsz, seq_len, _ = h.shape

    new_ks: list[np.ndarray] = []
    new_vs: list[np.ndarray] = []
    for i in range(num_layers):
        p = f"blk.{i}"
        norm_w = reader.read_tensor(f"{p}.attn_norm.weight", as_dtype=np.float32)
        hn = _rmsnorm_np(h, norm_w, cfg.rms_eps)

        wq = reader.read_tensor(f"{p}.attn_q.weight", as_dtype=np.float32)
        bq = reader.read_tensor(f"{p}.attn_q.bias", as_dtype=np.float32)
        wk = reader.read_tensor(f"{p}.attn_k.weight", as_dtype=np.float32)
        bk = reader.read_tensor(f"{p}.attn_k.bias", as_dtype=np.float32)
        wv = reader.read_tensor(f"{p}.attn_v.weight", as_dtype=np.float32)
        bv = reader.read_tensor(f"{p}.attn_v.bias", as_dtype=np.float32)
        wo = reader.read_tensor(f"{p}.attn_output.weight", as_dtype=np.float32)

        q = (
            (hn @ wq.T + bq)
            .reshape(bsz, seq_len, cfg.num_heads, cfg.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            (hn @ wk.T + bk)
            .reshape(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            (hn @ wv.T + bv)
            .reshape(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim)
            .transpose(0, 2, 1, 3)
        )

        q_rot = q * cos + _rotate_half_np(q) * sin
        k_rot = k * cos + _rotate_half_np(k) * sin
        new_ks.append(k_rot)
        new_vs.append(v)

        full_k = np.concatenate([past_k[i : i + 1], k_rot], axis=2)
        full_v = np.concatenate([past_v[i : i + 1], v], axis=2)
        k_rep = np.repeat(full_k, rep, axis=1)
        v_rep = np.repeat(full_v, rep, axis=1)

        scores = (q_rot @ k_rep.transpose(0, 1, 3, 2)) * scale + mask
        probs = _softmax_np(scores)
        ctx = (probs @ v_rep).transpose(0, 2, 1, 3).reshape(bsz, seq_len, cfg.hidden_size)
        h = h + ctx @ wo.T

        fnorm_w = reader.read_tensor(f"{p}.ffn_norm.weight", as_dtype=np.float32)
        fn = _rmsnorm_np(h, fnorm_w, cfg.rms_eps)
        w_gate = reader.read_tensor(f"{p}.ffn_gate.weight", as_dtype=np.float32)
        w_up = reader.read_tensor(f"{p}.ffn_up.weight", as_dtype=np.float32)
        w_down = reader.read_tensor(f"{p}.ffn_down.weight", as_dtype=np.float32)
        gate = fn @ w_gate.T
        silu = gate * (1.0 / (1.0 + np.exp(-gate)))
        up = fn @ w_up.T
        h = h + (silu * up) @ w_down.T

    out_norm_w = reader.read_tensor("output_norm.weight", as_dtype=np.float32)
    h_final = _rmsnorm_np(h, out_norm_w, cfg.rms_eps)
    h_last = h_final[:, last_idx, :]  # [1, H]
    logits = h_last @ emb.T  # [1, V]
    return {
        "logits": logits,
        "new_k": np.concatenate(new_ks, axis=0),
        "new_v": np.concatenate(new_vs, axis=0),
    }


def build_onnx_model(
    reader: GGUFReader,
    cfg: QwenConfig,
    *,
    num_layers: int,
    max_kv_len: int,
    seq_len: int,
    rmsnorm_mean_op: str = "scaled_matmul",
    external_embed: bool = False,
) -> Any:
    """Construct opset-14 static-KV ONNX model using only CANN 7-friendly primitive ops."""
    from onnx import TensorProto, helper, numpy_helper

    if not (1 <= num_layers <= cfg.total_layers):
        raise ValueError(f"num_layers={num_layers} out of [1, {cfg.total_layers}]")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0 (0 means dynamic S), got {seq_len}")
    if rmsnorm_mean_op not in ("scaled_matmul", "matmul", "reducemean"):
        raise ValueError(
            "rmsnorm_mean_op must be 'scaled_matmul', 'matmul', or 'reducemean', "
            f"got {rmsnorm_mean_op!r}"
        )

    is_dynamic = seq_len == 0
    s_dim: int | str = "S" if is_dynamic else seq_len
    total_kv_dim: int | str = "KV_TOTAL" if is_dynamic else (max_kv_len + seq_len)
    rep = cfg.num_heads // cfg.num_kv_heads
    half_dim = cfg.head_dim // 2
    scale_val = np.array([1.0 / np.sqrt(float(cfg.head_dim))], dtype=np.float16)
    eps_val = np.array([cfg.rms_eps], dtype=np.float32)
    zero_bias = np.array([0.0], dtype=np.float16)

    nodes: list[Any] = []
    inits: list[Any] = []

    def add_init(name: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(arr, name=name))
        return name

    # Shared constants.
    c_scale = add_init("c_attn_scale_fp16", scale_val)
    c_eps = add_init("c_rms_eps_fp32", eps_val)
    c_zero_bias = add_init("c_lm_head_zero_bias_fp16", zero_bias)
    c_slice_0 = add_init("c_slice_0", np.array([0], dtype=np.int64))
    c_slice_half = add_init("c_slice_half", np.array([half_dim], dtype=np.int64))
    c_slice_full = add_init("c_slice_full", np.array([cfg.head_dim], dtype=np.int64))
    c_axis_3 = add_init("c_axis_3", np.array([3], dtype=np.int64))
    c_axis_2 = add_init("c_axis_2", np.array([2], dtype=np.int64))
    c_q_shape = add_init(
        "c_q_shape", np.array([1, -1, cfg.num_heads, cfg.head_dim], dtype=np.int64)
    )
    c_kv_shape = add_init(
        "c_kv_shape", np.array([1, -1, cfg.num_kv_heads, cfg.head_dim], dtype=np.int64)
    )
    c_kv_rep_shape = add_init(
        "c_kv_rep_shape", np.array([1, cfg.num_heads, -1, cfg.head_dim], dtype=np.int64)
    )
    c_ctx_shape = add_init("c_ctx_shape", np.array([1, -1, cfg.hidden_size], dtype=np.int64))
    c_last_shape = add_init("c_last_shape", np.array([1, cfg.hidden_size], dtype=np.int64))
    c_rms_mean_col: str | None = None
    c_rms_l1_mult: str | None = None
    c_rms_l1_eps: str | None = None
    if rmsnorm_mean_op in ("scaled_matmul", "matmul"):
        mean_col_val = np.full(
            (cfg.hidden_size, 1),
            np.float32(1.0) / np.float32(cfg.hidden_size),
            dtype=np.float32,
        )
        c_rms_mean_col = add_init(f"rms_norm_mean_col_{cfg.hidden_size}x1_fp32", mean_col_val)
    if rmsnorm_mean_op == "scaled_matmul":
        c_rms_l1_mult = add_init("c_rms_l1_mult_fp32", np.array([16.0], dtype=np.float32))
        c_rms_l1_eps = add_init("c_rms_l1_eps_fp32", np.array([1e-4], dtype=np.float32))

    # Single tied embedding tensor reused by Gather and Gemm(transB=1),
    # or only by Gemm(transB=1) when external_embed=True (CPU lookup).
    emb_w = reader.read_tensor("token_embd.weight", as_dtype=np.float16)
    t_emb = add_init("token_embd_weight", emb_w)

    # Inputs.
    first_input = (
        helper.make_tensor_value_info(
            "inputs_embeds", TensorProto.FLOAT16, [1, s_dim, cfg.hidden_size]
        )
        if external_embed
        else helper.make_tensor_value_info("input_ids", TensorProto.INT32, [1, s_dim])
    )
    graph_inputs = [
        first_input,
        helper.make_tensor_value_info("cos", TensorProto.FLOAT16, [1, 1, s_dim, cfg.head_dim]),
        helper.make_tensor_value_info("sin", TensorProto.FLOAT16, [1, 1, s_dim, cfg.head_dim]),
        helper.make_tensor_value_info(
            "attention_mask", TensorProto.FLOAT16, [1, 1, s_dim, total_kv_dim]
        ),
        helper.make_tensor_value_info(
            "past_k", TensorProto.FLOAT16, [num_layers, cfg.num_kv_heads, max_kv_len, cfg.head_dim]
        ),
        helper.make_tensor_value_info(
            "past_v", TensorProto.FLOAT16, [num_layers, cfg.num_kv_heads, max_kv_len, cfg.head_dim]
        ),
        helper.make_tensor_value_info("last_idx", TensorProto.INT32, [1]),
    ]

    def make_rmsnorm(inp: str, w_name: str, prefix: str) -> str:
        x_f32 = f"{prefix}_xf32"
        add_e = f"{prefix}_adde"
        rms = f"{prefix}_rms"
        div = f"{prefix}_div"
        mul = f"{prefix}_mul"
        out = f"{prefix}_out"
        if rmsnorm_mean_op == "scaled_matmul":
            assert c_rms_mean_col is not None
            assert c_rms_l1_mult is not None
            assert c_rms_l1_eps is not None
            abs_x = f"{prefix}_absx"
            mu1 = f"{prefix}_mu1"
            s_mul = f"{prefix}_smul"
            scale = f"{prefix}_scale"
            u = f"{prefix}_u"
            u_sq = f"{prefix}_usq"
            mean_u_sq = f"{prefix}_mean"
            s_sq = f"{prefix}_ssq"
            eps_s = f"{prefix}_epss"
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", [inp], [x_f32], to=TensorProto.FLOAT, name=f"{prefix}_c1"
                    ),
                    helper.make_node("Abs", [x_f32], [abs_x], name=f"{prefix}_abs"),
                    helper.make_node(
                        "MatMul", [abs_x, c_rms_mean_col], [mu1], name=f"{prefix}_l1m"
                    ),
                    helper.make_node("Mul", [mu1, c_rms_l1_mult], [s_mul], name=f"{prefix}_smul"),
                    helper.make_node("Add", [s_mul, c_rms_l1_eps], [scale], name=f"{prefix}_sadd"),
                    helper.make_node("Div", [x_f32, scale], [u], name=f"{prefix}_udiv"),
                    helper.make_node("Mul", [u, u], [u_sq], name=f"{prefix}_sqn"),
                    helper.make_node(
                        "MatMul", [u_sq, c_rms_mean_col], [mean_u_sq], name=f"{prefix}_rm"
                    ),
                    helper.make_node("Mul", [scale, scale], [s_sq], name=f"{prefix}_ssq"),
                    helper.make_node("Div", [c_eps, s_sq], [eps_s], name=f"{prefix}_epss"),
                    helper.make_node("Add", [mean_u_sq, eps_s], [add_e], name=f"{prefix}_ae"),
                    helper.make_node("Sqrt", [add_e], [rms], name=f"{prefix}_sqrt"),
                    helper.make_node("Div", [u, rms], [div], name=f"{prefix}_divn"),
                    helper.make_node("Mul", [div, w_name], [mul], name=f"{prefix}_muln"),
                    helper.make_node(
                        "Cast", [mul], [out], to=TensorProto.FLOAT16, name=f"{prefix}_c2"
                    ),
                ]
            )
            return out
        sq = f"{prefix}_sq"
        mean = f"{prefix}_mean"
        if rmsnorm_mean_op == "matmul":
            assert c_rms_mean_col is not None
            mean_node = helper.make_node(
                "MatMul", [sq, c_rms_mean_col], [mean], name=f"{prefix}_rm"
            )
        else:
            mean_node = helper.make_node(
                "ReduceMean", [sq], [mean], axes=[-1], keepdims=1, name=f"{prefix}_rm"
            )
        nodes.extend(
            [
                helper.make_node("Cast", [inp], [x_f32], to=TensorProto.FLOAT, name=f"{prefix}_c1"),
                helper.make_node("Mul", [x_f32, x_f32], [sq], name=f"{prefix}_sqn"),
                mean_node,
                helper.make_node("Add", [mean, c_eps], [add_e], name=f"{prefix}_ae"),
                helper.make_node("Sqrt", [add_e], [rms], name=f"{prefix}_sqrt"),
                helper.make_node("Div", [x_f32, rms], [div], name=f"{prefix}_divn"),
                helper.make_node("Mul", [div, w_name], [mul], name=f"{prefix}_muln"),
                helper.make_node("Cast", [mul], [out], to=TensorProto.FLOAT16, name=f"{prefix}_c2"),
            ]
        )
        return out

    def make_rope(inp: str, prefix: str) -> str:
        x1 = f"{prefix}_x1"
        x2 = f"{prefix}_x2"
        neg = f"{prefix}_neg"
        rot = f"{prefix}_rot"
        p1 = f"{prefix}_p1"
        p2 = f"{prefix}_p2"
        out = f"{prefix}_out"
        nodes.extend(
            [
                helper.make_node(
                    "Slice",
                    [inp, c_slice_0, c_slice_half, c_axis_3],
                    [x1],
                    name=f"{prefix}_s1",
                ),
                helper.make_node(
                    "Slice",
                    [inp, c_slice_half, c_slice_full, c_axis_3],
                    [x2],
                    name=f"{prefix}_s2",
                ),
                helper.make_node("Neg", [x2], [neg], name=f"{prefix}_negn"),
                helper.make_node("Concat", [neg, x1], [rot], axis=3, name=f"{prefix}_cat"),
                helper.make_node("Mul", [inp, "cos"], [p1], name=f"{prefix}_m1"),
                helper.make_node("Mul", [rot, "sin"], [p2], name=f"{prefix}_m2"),
                helper.make_node("Add", [p1, p2], [out], name=f"{prefix}_add"),
            ]
        )
        return out

    # Embedding lookup (skipped when embedding is looked up on CPU).
    if external_embed:
        h = "inputs_embeds"
    else:
        h = "embed_out"
        nodes.append(
            helper.make_node("Gather", [t_emb, "input_ids"], [h], axis=0, name="embed_gather")
        )

    cur_k_names: list[str] = []
    cur_v_names: list[str] = []

    for i in range(num_layers):
        gp = f"blk.{i}"
        np_pfx = f"l{i}"

        w_anorm = add_init(
            f"{np_pfx}_attn_norm_w",
            reader.read_tensor(f"{gp}.attn_norm.weight", as_dtype=np.float32),
        )
        hn = make_rmsnorm(h, w_anorm, f"{np_pfx}_anorm")

        wq_t = add_init(
            f"{np_pfx}_wq_t",
            np.ascontiguousarray(reader.read_tensor(f"{gp}.attn_q.weight", as_dtype=np.float16).T),
        )
        bq = add_init(f"{np_pfx}_bq", reader.read_tensor(f"{gp}.attn_q.bias", as_dtype=np.float16))
        wk_t = add_init(
            f"{np_pfx}_wk_t",
            np.ascontiguousarray(reader.read_tensor(f"{gp}.attn_k.weight", as_dtype=np.float16).T),
        )
        bk = add_init(f"{np_pfx}_bk", reader.read_tensor(f"{gp}.attn_k.bias", as_dtype=np.float16))
        wv_t = add_init(
            f"{np_pfx}_wv_t",
            np.ascontiguousarray(reader.read_tensor(f"{gp}.attn_v.weight", as_dtype=np.float16).T),
        )
        bv = add_init(f"{np_pfx}_bv", reader.read_tensor(f"{gp}.attn_v.bias", as_dtype=np.float16))
        wo_t = add_init(
            f"{np_pfx}_wo_t",
            np.ascontiguousarray(
                reader.read_tensor(f"{gp}.attn_output.weight", as_dtype=np.float16).T
            ),
        )

        # Q/K/V projections + reshape/transpose.
        q_mm, q_b, q_r, q_t = (
            f"{np_pfx}_q_mm",
            f"{np_pfx}_q_b",
            f"{np_pfx}_q_r",
            f"{np_pfx}_q_t",
        )
        k_mm, k_b, k_r, k_t = (
            f"{np_pfx}_k_mm",
            f"{np_pfx}_k_b",
            f"{np_pfx}_k_r",
            f"{np_pfx}_k_t",
        )
        v_mm, v_b, v_r, v_t = (
            f"{np_pfx}_v_mm",
            f"{np_pfx}_v_b",
            f"{np_pfx}_v_r",
            f"{np_pfx}_v_t",
        )
        nodes.extend(
            [
                helper.make_node("MatMul", [hn, wq_t], [q_mm], name=f"{np_pfx}_qmm"),
                helper.make_node("Add", [q_mm, bq], [q_b], name=f"{np_pfx}_qb"),
                helper.make_node("Reshape", [q_b, c_q_shape], [q_r], name=f"{np_pfx}_qr"),
                helper.make_node("Transpose", [q_r], [q_t], perm=[0, 2, 1, 3], name=f"{np_pfx}_qt"),
                helper.make_node("MatMul", [hn, wk_t], [k_mm], name=f"{np_pfx}_kmm"),
                helper.make_node("Add", [k_mm, bk], [k_b], name=f"{np_pfx}_kb"),
                helper.make_node("Reshape", [k_b, c_kv_shape], [k_r], name=f"{np_pfx}_kr"),
                helper.make_node("Transpose", [k_r], [k_t], perm=[0, 2, 1, 3], name=f"{np_pfx}_kt"),
                helper.make_node("MatMul", [hn, wv_t], [v_mm], name=f"{np_pfx}_vmm"),
                helper.make_node("Add", [v_mm, bv], [v_b], name=f"{np_pfx}_vb"),
                helper.make_node("Reshape", [v_b, c_kv_shape], [v_r], name=f"{np_pfx}_vr"),
                helper.make_node("Transpose", [v_r], [v_t], perm=[0, 2, 1, 3], name=f"{np_pfx}_vt"),
            ]
        )

        q_rot = make_rope(q_t, f"{np_pfx}_qrope")
        k_rot = make_rope(k_t, f"{np_pfx}_krope")
        cur_k_names.append(k_rot)
        cur_v_names.append(v_t)

        # Slice past KV for layer i via Gather -> [1, 2, max_kv_len, 64].
        c_idx = add_init(f"{np_pfx}_idx", np.array([i], dtype=np.int64))
        pk, pv = f"{np_pfx}_pk", f"{np_pfx}_pv"
        fk, fv = f"{np_pfx}_fk", f"{np_pfx}_fv"
        nodes.extend(
            [
                helper.make_node("Gather", ["past_k", c_idx], [pk], axis=0, name=f"{np_pfx}_gpk"),
                helper.make_node("Gather", ["past_v", c_idx], [pv], axis=0, name=f"{np_pfx}_gpv"),
                helper.make_node("Concat", [pk, k_rot], [fk], axis=2, name=f"{np_pfx}_cfk"),
                helper.make_node("Concat", [pv, v_t], [fv], axis=2, name=f"{np_pfx}_cfv"),
            ]
        )

        # GQA repeat x7 without Expand/Tile.
        ku, kc, kr = f"{np_pfx}_ku", f"{np_pfx}_kc", f"{np_pfx}_kr_rep"
        vu, vc, vr = f"{np_pfx}_vu", f"{np_pfx}_vc", f"{np_pfx}_vr_rep"
        nodes.extend(
            [
                helper.make_node("Unsqueeze", [fk, c_axis_2], [ku], name=f"{np_pfx}_ku_n"),
                helper.make_node("Concat", [ku] * rep, [kc], axis=2, name=f"{np_pfx}_kc_n"),
                helper.make_node("Reshape", [kc, c_kv_rep_shape], [kr], name=f"{np_pfx}_kr_n"),
                helper.make_node("Unsqueeze", [fv, c_axis_2], [vu], name=f"{np_pfx}_vu_n"),
                helper.make_node("Concat", [vu] * rep, [vc], axis=2, name=f"{np_pfx}_vc_n"),
                helper.make_node("Reshape", [vc, c_kv_rep_shape], [vr], name=f"{np_pfx}_vr_n"),
            ]
        )

        # Scaled dot-product attention with FP32 Softmax for numerical stability.
        kt = f"{np_pfx}_k_rep_t"
        sc, sc_s, sc_m = f"{np_pfx}_sc", f"{np_pfx}_sc_s", f"{np_pfx}_sc_m"
        sc_f32, pr_f32, pr_f16 = f"{np_pfx}_sc_f32", f"{np_pfx}_pr_f32", f"{np_pfx}_pr_f16"
        ctx, ctx_t, ctx_r, ao, h_mid = (
            f"{np_pfx}_ctx",
            f"{np_pfx}_ctx_t",
            f"{np_pfx}_ctx_r",
            f"{np_pfx}_ao",
            f"{np_pfx}_hmid",
        )
        nodes.extend(
            [
                helper.make_node("Transpose", [kr], [kt], perm=[0, 1, 3, 2], name=f"{np_pfx}_kt_n"),
                helper.make_node("MatMul", [q_rot, kt], [sc], name=f"{np_pfx}_qk"),
                helper.make_node("Mul", [sc, c_scale], [sc_s], name=f"{np_pfx}_scs"),
                helper.make_node("Add", [sc_s, "attention_mask"], [sc_m], name=f"{np_pfx}_scm"),
                helper.make_node(
                    "Cast", [sc_m], [sc_f32], to=TensorProto.FLOAT, name=f"{np_pfx}_sc_c1"
                ),
                helper.make_node("Softmax", [sc_f32], [pr_f32], axis=-1, name=f"{np_pfx}_sm"),
                helper.make_node(
                    "Cast", [pr_f32], [pr_f16], to=TensorProto.FLOAT16, name=f"{np_pfx}_pr_c2"
                ),
                helper.make_node("MatMul", [pr_f16, vr], [ctx], name=f"{np_pfx}_av"),
                helper.make_node(
                    "Transpose", [ctx], [ctx_t], perm=[0, 2, 1, 3], name=f"{np_pfx}_ctxt"
                ),
                helper.make_node("Reshape", [ctx_t, c_ctx_shape], [ctx_r], name=f"{np_pfx}_ctxr"),
                helper.make_node("MatMul", [ctx_r, wo_t], [ao], name=f"{np_pfx}_ao_mm"),
                helper.make_node("Add", [h, ao], [h_mid], name=f"{np_pfx}_res1"),
            ]
        )

        # Post-attention RMSNorm + SwiGLU MLP.
        w_fnorm = add_init(
            f"{np_pfx}_ffn_norm_w",
            reader.read_tensor(f"{gp}.ffn_norm.weight", as_dtype=np.float32),
        )
        fn = make_rmsnorm(h_mid, w_fnorm, f"{np_pfx}_fnorm")
        wg_t = add_init(
            f"{np_pfx}_wg_t",
            np.ascontiguousarray(
                reader.read_tensor(f"{gp}.ffn_gate.weight", as_dtype=np.float16).T
            ),
        )
        wu_t = add_init(
            f"{np_pfx}_wu_t",
            np.ascontiguousarray(reader.read_tensor(f"{gp}.ffn_up.weight", as_dtype=np.float16).T),
        )
        wd_t = add_init(
            f"{np_pfx}_wd_t",
            np.ascontiguousarray(
                reader.read_tensor(f"{gp}.ffn_down.weight", as_dtype=np.float16).T
            ),
        )
        gate, sig, silu, up, prod, down, h_out = (
            f"{np_pfx}_gate",
            f"{np_pfx}_sig",
            f"{np_pfx}_silu",
            f"{np_pfx}_up",
            f"{np_pfx}_prod",
            f"{np_pfx}_down",
            f"{np_pfx}_hout",
        )
        nodes.extend(
            [
                helper.make_node("MatMul", [fn, wg_t], [gate], name=f"{np_pfx}_wg"),
                helper.make_node("Sigmoid", [gate], [sig], name=f"{np_pfx}_sig_n"),
                helper.make_node("Mul", [gate, sig], [silu], name=f"{np_pfx}_silu_n"),
                helper.make_node("MatMul", [fn, wu_t], [up], name=f"{np_pfx}_wu"),
                helper.make_node("Mul", [silu, up], [prod], name=f"{np_pfx}_prod_n"),
                helper.make_node("MatMul", [prod, wd_t], [down], name=f"{np_pfx}_wd"),
                helper.make_node("Add", [h_mid, down], [h_out], name=f"{np_pfx}_res2"),
            ]
        )
        h = h_out

    # Final RMSNorm + last-token tied lm_head (Gemm transB=1 reuses token_embd_weight).
    w_onorm = add_init(
        "output_norm_w", reader.read_tensor("output_norm.weight", as_dtype=np.float32)
    )
    h_final = make_rmsnorm(h, w_onorm, "final_norm")
    nodes.extend(
        [
            helper.make_node("Gather", [h_final, "last_idx"], ["h_last_3d"], axis=1, name="last_g"),
            helper.make_node("Reshape", ["h_last_3d", c_last_shape], ["h_last_2d"], name="last_r"),
            helper.make_node(
                "Gemm",
                ["h_last_2d", t_emb, c_zero_bias],
                ["logits"],
                transB=1,
                name="lm_head_gemm",
            ),
            helper.make_node("Concat", cur_k_names, ["new_k"], axis=0, name="cat_new_k"),
            helper.make_node("Concat", cur_v_names, ["new_v"], axis=0, name="cat_new_v"),
        ]
    )

    graph_outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, cfg.vocab_size]),
        helper.make_tensor_value_info(
            "new_k", TensorProto.FLOAT16, [num_layers, cfg.num_kv_heads, s_dim, cfg.head_dim]
        ),
        helper.make_tensor_value_info(
            "new_v", TensorProto.FLOAT16, [num_layers, cfg.num_kv_heads, s_dim, cfg.head_dim]
        ),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name=f"qwen25_05b_l{num_layers}_{'dyn' if is_dynamic else f's{seq_len}'}",
        inputs=graph_inputs,
        outputs=graph_outputs,
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def _make_sample_inputs(
    cfg: QwenConfig,
    num_layers: int,
    max_kv_len: int,
    seq_len: int,
    past_valid_len: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    input_ids = rng.integers(100, 10000, size=(1, seq_len), dtype=np.int32)
    positions = np.arange(past_valid_len, past_valid_len + seq_len, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    mask = make_attention_mask(seq_len, max_kv_len, past_valid_len)
    past_k = np.zeros((num_layers, cfg.num_kv_heads, max_kv_len, cfg.head_dim), dtype=np.float16)
    past_v = np.zeros((num_layers, cfg.num_kv_heads, max_kv_len, cfg.head_dim), dtype=np.float16)
    if past_valid_len > 0:
        past_k[:, :, :past_valid_len, :] = (
            rng.standard_normal((num_layers, cfg.num_kv_heads, past_valid_len, cfg.head_dim)) * 0.2
        ).astype(np.float16)
        past_v[:, :, :past_valid_len, :] = (
            rng.standard_normal((num_layers, cfg.num_kv_heads, past_valid_len, cfg.head_dim)) * 0.2
        ).astype(np.float16)
    last_idx = np.array([seq_len - 1], dtype=np.int32)
    return {
        "input_ids": input_ids,
        "cos": cos,
        "sin": sin,
        "attention_mask": mask,
        "past_k": past_k,
        "past_v": past_v,
        "last_idx": last_idx,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _compare_outputs(
    ref: dict[str, np.ndarray],
    actual: dict[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("logits", "new_k", "new_v"):
        r = ref[key].astype(np.float32)
        a = actual[key].astype(np.float32)
        diff = np.abs(r - a)
        entry: dict[str, Any] = {
            "finite": bool(np.isfinite(a).all()),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
        }
        if key == "logits":
            r_top = int(np.argmax(r[0]))
            a_top = int(np.argmax(a[0]))
            entry["ref_argmax"] = r_top
            entry["actual_argmax"] = a_top
            entry["argmax_match"] = r_top == a_top
        out[key] = entry
    return out


def export_and_validate(
    *,
    gguf_path: Path,
    out_dir: Path,
    num_layers: int,
    max_kv_len: int,
    modes: list[str],
    rmsnorm_mean_op: str = "scaled_matmul",
    name_suffix: str = "",
    external_embed: bool = False,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(gguf_path)
    cfg = QwenConfig.from_gguf(reader)
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "gguf_path": str(gguf_path),
        "num_layers": num_layers,
        "max_kv_len": max_kv_len,
        "rmsnorm_mean_op": rmsnorm_mean_op,
        "external_embed": external_embed,
        "config": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_heads": cfg.num_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "rope_theta": cfg.rope_theta,
            "rms_eps": cfg.rms_eps,
        },
        "models": {},
        "references": {},
    }

    emb_f16: np.ndarray | None = None
    if external_embed:
        emb_f16 = reader.read_tensor("token_embd.weight", as_dtype=np.float16)
        emb_file = out_dir / "token_embd_fp16.npy"
        np.save(emb_file, emb_f16)
        report["token_embd_fp16"] = {
            "file": emb_file.name,
            "shape": [int(x) for x in emb_f16.shape],
            "dtype": str(emb_f16.dtype),
            "bytes": emb_file.stat().st_size,
            "sha256": _sha256_file(emb_file),
        }

    # Build deterministic FP32 reference test cases.
    ref_cases = {
        "s1": _make_sample_inputs(
            cfg, num_layers, max_kv_len, seq_len=1, past_valid_len=10, seed=7
        ),
        "s64": _make_sample_inputs(
            cfg, num_layers, max_kv_len, seq_len=64, past_valid_len=0, seed=11
        ),
    }
    model_feed_keys = (
        ("inputs_embeds", "cos", "sin", "attention_mask", "past_k", "past_v", "last_idx")
        if external_embed
        else ("input_ids", "cos", "sin", "attention_mask", "past_k", "past_v", "last_idx")
    )
    if external_embed:
        assert emb_f16 is not None
        for inp in ref_cases.values():
            inp["inputs_embeds"] = np.ascontiguousarray(emb_f16[inp["input_ids"]])

    np_refs: dict[str, dict[str, np.ndarray]] = {}
    for name, inp in ref_cases.items():
        feed = {k: inp[k] for k in model_feed_keys}
        np_refs[name] = reference_forward_fp32(reader, cfg, num_layers, feed)

    for mode in modes:
        if mode == "static_s1":
            seq_len = 1
            fname = f"qwen25_05b_l{num_layers}_static_s1{name_suffix}.onnx"
            check_cases = ["s1"]
        elif mode == "static_s64":
            seq_len = 64
            fname = f"qwen25_05b_l{num_layers}_static_s64{name_suffix}.onnx"
            check_cases = ["s64"]
        elif mode == "dyn_s":
            seq_len = 0
            fname = f"qwen25_05b_l{num_layers}_dyn_s{name_suffix}.onnx"
            check_cases = ["s1", "s64"]
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        out_path = out_dir / fname
        model = build_onnx_model(
            reader,
            cfg,
            num_layers=num_layers,
            max_kv_len=max_kv_len,
            seq_len=seq_len,
            rmsnorm_mean_op=rmsnorm_mean_op,
            external_embed=external_embed,
        )
        onnx.save_model(model, str(out_path))
        onnx.checker.check_model(str(out_path))

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        case_results: dict[str, Any] = {}
        for cname in check_cases:
            feed = {k: ref_cases[cname][k] for k in model_feed_keys}
            ort_vals = sess.run(["logits", "new_k", "new_v"], feed)
            ort_dict = {"logits": ort_vals[0], "new_k": ort_vals[1], "new_v": ort_vals[2]}
            case_results[cname] = _compare_outputs(np_refs[cname], ort_dict)
            if not case_results[cname]["logits"]["finite"]:
                raise RuntimeError(f"Non-finite ORT logits for {fname} ({cname})")
            # Save ORT outputs as the reference for Ascend NPU comparison.
            if cname not in report["references"]:
                ref_file = out_dir / f"ref_{cname}.npz"
                np.savez(
                    ref_file,
                    **ref_cases[cname],
                    ref_logits=ort_dict["logits"],
                    ref_new_k=ort_dict["new_k"],
                    ref_new_v=ort_dict["new_v"],
                )
                report["references"][cname] = {
                    "file": ref_file.name,
                    "bytes": ref_file.stat().st_size,
                    "sha256": _sha256_file(ref_file),
                }

        report["models"][mode] = {
            "file": out_path.name,
            "bytes": out_path.stat().st_size,
            "mb": round(out_path.stat().st_size / (1024 * 1024), 2),
            "sha256": _sha256_file(out_path),
            "op_count": len(model.graph.node),
            "ort_vs_numpy_fp32": case_results,
        }
        print(
            json.dumps(
                {
                    "exported": out_path.name,
                    "mb": report["models"][mode]["mb"],
                    "check": case_results,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    rep_path = out_dir / f"export_report_l{num_layers}.json"
    rep_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-path", type=Path, default=DEFAULT_GGUF_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--max-kv-len", type=int, default=1024)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["static_s1", "static_s64", "dyn_s"],
        default=["static_s1", "dyn_s"],
    )
    parser.add_argument(
        "--rmsnorm-mean-op",
        choices=["scaled_matmul", "matmul", "reducemean"],
        default="scaled_matmul",
    )
    parser.add_argument("--name-suffix", default="")
    parser.add_argument(
        "--external-embed",
        action="store_true",
        help="Replace in-graph Gather with inputs_embeds FP16 input (CPU lookup).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    export_and_validate(
        gguf_path=args.gguf_path,
        out_dir=args.out_dir,
        num_layers=args.num_layers,
        max_kv_len=args.max_kv_len,
        modes=args.modes,
        rmsnorm_mean_op=args.rmsnorm_mean_op,
        name_suffix=args.name_suffix,
        external_embed=args.external_embed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
