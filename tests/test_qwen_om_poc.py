from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from deploy_ascend310b.export_qwen25_static_kv_onnx import (
    GGUFReader,
    QwenConfig,
    compute_rope_cos_sin,
    make_attention_mask,
)

ROOT = Path(__file__).parents[1]
GGUF_PATH = ROOT / "artifacts" / "step4" / "deploy" / "05b_best_f16.gguf"


def test_rope_and_attention_mask_helpers() -> None:
    positions = np.arange(10, 14, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(positions, head_dim=64, rope_theta=1_000_000.0)
    assert cos.shape == (1, 1, 4, 64)
    assert sin.shape == (1, 1, 4, 64)
    assert cos.dtype == np.float16
    assert sin.dtype == np.float16
    assert np.isfinite(cos).all() and np.isfinite(sin).all()

    mask = make_attention_mask(seq_len=3, max_kv_len=16, past_valid_len=5)
    assert mask.shape == (1, 1, 3, 19)
    assert mask.dtype == np.float16
    # Past valid positions [0..4] are unmasked; [5..15] are masked.
    assert np.all(mask[0, 0, :, :5] == 0.0)
    assert np.all(mask[0, 0, :, 5:16] == -10000.0)
    # Causal triangle over current positions [16..18].
    assert mask[0, 0, 0, 16] == 0.0 and mask[0, 0, 0, 17] == -10000.0
    assert mask[0, 0, 1, 17] == 0.0 and mask[0, 0, 1, 18] == -10000.0
    assert np.all(mask[0, 0, 2, 16:19] == 0.0)


@pytest.mark.skipif(not GGUF_PATH.is_file(), reason="local FP16 GGUF is Git-ignored")
def test_gguf_reader_qwen25_05b_shapes() -> None:
    reader = GGUFReader(GGUF_PATH)
    cfg = QwenConfig.from_gguf(reader)
    assert cfg.total_layers == 24
    assert cfg.hidden_size == 896
    assert cfg.num_heads == 14
    assert cfg.num_kv_heads == 2
    assert cfg.head_dim == 64
    assert cfg.vocab_size == 151936
    assert cfg.intermediate_size == 4864

    w_q = reader.read_tensor("blk.0.attn_q.weight")
    b_q = reader.read_tensor("blk.0.attn_q.bias")
    w_k = reader.read_tensor("blk.0.attn_k.weight")
    w_down = reader.read_tensor("blk.0.ffn_down.weight")
    assert w_q.shape == (896, 896) and w_q.dtype == np.float16
    assert b_q.shape == (896,) and b_q.dtype == np.float32
    assert w_k.shape == (128, 896) and w_k.dtype == np.float16
    assert w_down.shape == (896, 4864) and w_down.dtype == np.float16


def test_build_dynamic_dims_payload_matches_atc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "acl", types.ModuleType("acl"))
    from deploy_ascend310b.poc_debug.smoke_qwen_om_acl import build_dynamic_dims_payload

    # 必须与 CANN 7.0.RC1 acl.mdl.get_input_dynamic_dims(desc, -1, 2) 实测的 23 维档位一致
    assert build_dynamic_dims_payload(1, 2, 1024) == {
        "dims": [
            1,
            1,
            1,
            1,
            1,
            64,
            1,
            1,
            1,
            64,
            1,
            1,
            1,
            1025,
            2,
            2,
            1024,
            64,
            2,
            2,
            1024,
            64,
            1,
        ],
        "dimCount": 23,
    }
    assert build_dynamic_dims_payload(64, 2, 1024) == {
        "dims": [
            1,
            64,
            1,
            1,
            64,
            64,
            1,
            1,
            64,
            64,
            1,
            1,
            64,
            1088,
            2,
            2,
            1024,
            64,
            2,
            2,
            1024,
            64,
            1,
        ],
        "dimCount": 23,
    }
    with pytest.raises(ValueError, match="seq_len"):
        build_dynamic_dims_payload(0, 2, 1024)


@pytest.mark.skipif(not GGUF_PATH.is_file(), reason="local FP16 GGUF is Git-ignored")
def test_build_onnx_model_matmulmean_dyn_s() -> None:
    pytest.importorskip("onnx")
    from onnx import numpy_helper

    from deploy_ascend310b.export_qwen25_static_kv_onnx import build_onnx_model

    reader = GGUFReader(GGUF_PATH)
    cfg = QwenConfig.from_gguf(reader)
    model = build_onnx_model(
        reader,
        cfg,
        num_layers=2,
        max_kv_len=1024,
        seq_len=0,
        rmsnorm_mean_op="matmul",
    )
    assert [n.name for n in model.graph.node if n.op_type == "ReduceMean"] == []
    mean_init = next(i for i in model.graph.initializer if i.name == "rms_norm_mean_col_896x1_fp32")
    arr = numpy_helper.to_array(mean_init)
    assert arr.shape == (896, 1)
    assert arr.dtype == np.float32
    assert np.all(arr == np.float32(1.0) / np.float32(896))
    input_names = [vi.name for vi in model.graph.input]
    output_names = [vi.name for vi in model.graph.output]
    assert input_names == [
        "input_ids",
        "cos",
        "sin",
        "attention_mask",
        "past_k",
        "past_v",
        "last_idx",
    ]
    assert output_names == ["logits", "new_k", "new_v"]
    input_ids_dims = [
        d.dim_param if d.dim_param else d.dim_value
        for d in model.graph.input[0].type.tensor_type.shape.dim
    ]
    assert input_ids_dims == [1, "S"]


def test_run_kv_decode_dyn_board_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "acl", types.ModuleType("acl"))
    from deploy_ascend310b.poc_debug.run_kv_decode_dyn_board import (
        build_dynamic_dims_payload,
        check_output_buffer_capacity,
    )

    payload_s1 = build_dynamic_dims_payload(1, num_layers=2, max_kv_len=1024)
    payload_s64 = build_dynamic_dims_payload(64, num_layers=2, max_kv_len=1024)
    assert payload_s1["dimCount"] == 23
    assert payload_s1["dims"][1] == 1 and payload_s1["dims"][13] == 1025
    assert payload_s64["dimCount"] == 23
    assert payload_s64["dims"][1] == 64 and payload_s64["dims"][13] == 1088
    assert check_output_buffer_capacity("new_k", (2, 2, 1, 64), 32768) == 512
    assert check_output_buffer_capacity("new_k", (2, 2, 64, 64), 32768) == 32768
    with pytest.raises(RuntimeError, match="exceeds"):
        check_output_buffer_capacity("new_k", (2, 2, 64, 64), 512)


@pytest.mark.skipif(not GGUF_PATH.is_file(), reason="local FP16 GGUF is Git-ignored")
def test_build_onnx_model_external_embed_dyn_s() -> None:
    pytest.importorskip("onnx")

    from deploy_ascend310b.export_qwen25_static_kv_onnx import build_onnx_model

    reader = GGUFReader(GGUF_PATH)
    cfg = QwenConfig.from_gguf(reader)
    model = build_onnx_model(
        reader,
        cfg,
        num_layers=2,
        max_kv_len=1024,
        seq_len=0,
        rmsnorm_mean_op="matmul",
        external_embed=True,
    )
    assert [n.name for n in model.graph.node if n.op_type == "ReduceMean"] == []
    assert [n.name for n in model.graph.node if n.name == "embed_gather"] == []
    assert model.graph.input[0].name == "inputs_embeds"
    dims = [
        d.dim_param if d.dim_param else d.dim_value
        for d in model.graph.input[0].type.tensor_type.shape.dim
    ]
    assert dims == [1, "S", 896]


def test_qwen_om_engine_pure_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "acl", types.ModuleType("acl"))
    from deploy_ascend310b.qwen_om_engine import (
        build_chunked_tail_mask,
        build_extemb_dynamic_dims_payload,
        find_lcp_len,
    )

    p1 = build_extemb_dynamic_dims_payload(1, num_layers=24, max_kv_len=1024, hidden_size=896)
    p64 = build_extemb_dynamic_dims_payload(64, num_layers=24, max_kv_len=1024, hidden_size=896)
    assert p1["dimCount"] == 24 and p64["dimCount"] == 24
    assert p1["dims"][:3] == [1, 1, 896]
    assert p1["dims"][11:15] == [1, 1, 1, 1025]
    assert p1["dims"][15:19] == [24, 2, 1024, 64]
    assert p64["dims"][:3] == [1, 64, 896]
    assert p64["dims"][11:15] == [1, 1, 64, 1088]

    mask = build_chunked_tail_mask(valid_len=3, chunk_len=8, max_kv_len=16, past_valid_len=5)
    assert mask.shape == (1, 1, 8, 24)
    assert mask.dtype == np.float16
    assert np.all(mask[0, 0, :, :5] == 0.0)
    assert np.all(mask[0, 0, :, 5:16] == -10000.0)
    # Valid rows causal
    assert mask[0, 0, 0, 16] == 0.0 and mask[0, 0, 0, 17] == -10000.0
    assert mask[0, 0, 2, 18] == 0.0 and mask[0, 0, 2, 19] == -10000.0
    # ALL padded current keys [16+3 : 16+8] remain masked for every row
    assert np.all(mask[0, 0, :, 19:] == -10000.0)

    assert find_lcp_len([1, 2, 3, 4], [1, 2, 3, 4]) == 3
    assert find_lcp_len([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert find_lcp_len([1], [1, 2]) == 0
    assert find_lcp_len([], [1, 2]) == 0


@pytest.mark.skipif(not GGUF_PATH.is_file(), reason="local FP16 GGUF is Git-ignored")
def test_build_onnx_model_scaled_matmul_dyn_s() -> None:
    onnx = pytest.importorskip("onnx")

    from deploy_ascend310b.export_qwen25_static_kv_onnx import build_onnx_model

    reader = GGUFReader(GGUF_PATH)
    cfg = QwenConfig.from_gguf(reader)
    model = build_onnx_model(
        reader,
        cfg,
        num_layers=2,
        max_kv_len=1024,
        seq_len=0,
        rmsnorm_mean_op="scaled_matmul",
        external_embed=True,
    )
    onnx.checker.check_model(model)
    assert [n.name for n in model.graph.node if n.op_type == "ReduceMean"] == []
    abs_nodes = [n.name for n in model.graph.node if n.op_type == "Abs"]
    assert len(abs_nodes) == 5
