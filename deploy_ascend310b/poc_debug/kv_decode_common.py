#!/usr/bin/env python3
"""Shared KV-cache decode utilities for Step 7 validation (Qwen2.5-0.5B 2-layer)."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

# Exact copies of export_qwen25_static_kv_onnx.compute_rope_cos_sin and
# export_qwen25_static_kv_onnx.make_attention_mask (kept identical; copied so
# the board's Python 3.10 does not need to import the exporter module).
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

NUM_LAYERS = 2
NUM_KV_HEADS = 2
HEAD_DIM = 64
MAX_KV_LEN = 1024
ROPE_THETA = 1000000.0
MODEL_INPUT_NAMES = (
    "input_ids",
    "cos",
    "sin",
    "attention_mask",
    "past_k",
    "past_v",
    "last_idx",
)
MODEL_OUTPUT_NAMES = ("logits", "new_k", "new_v")
EXPECTED_OUT_SHAPES = {
    "s64": {"logits": (1, 151936), "new_k": (2, 2, 64, 64), "new_v": (2, 2, 64, 64)},
    "s1": {"logits": (1, 151936), "new_k": (2, 2, 1, 64), "new_v": (2, 2, 1, 64)},
}


def init_kv_cache() -> tuple[np.ndarray, np.ndarray]:
    past_k = np.zeros((NUM_LAYERS, NUM_KV_HEADS, MAX_KV_LEN, HEAD_DIM), dtype=np.float16)
    past_v = np.zeros((NUM_LAYERS, NUM_KV_HEADS, MAX_KV_LEN, HEAD_DIM), dtype=np.float16)
    return past_k, past_v


def build_decode_inputs(
    past_k: np.ndarray,
    past_v: np.ndarray,
    past_valid_len: int,
    previous_token: int,
) -> dict[str, np.ndarray]:
    """Build one static-S1 decode step. last_idx is fixed to 0 for S=1."""
    positions = np.arange(past_valid_len, past_valid_len + 1, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(positions, HEAD_DIM, ROPE_THETA)
    attention_mask = make_attention_mask(1, MAX_KV_LEN, past_valid_len)
    return {
        "input_ids": np.array([[int(previous_token)]], dtype=np.int32),
        "cos": np.ascontiguousarray(cos),
        "sin": np.ascontiguousarray(sin),
        "attention_mask": np.ascontiguousarray(attention_mask),
        "past_k": np.ascontiguousarray(past_k).copy(),
        "past_v": np.ascontiguousarray(past_v).copy(),
        "last_idx": np.array([0], dtype=np.int32),
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def _bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def _slice_bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return _bits_equal(a, b)


def output_token_from_logits(logits: np.ndarray) -> int:
    return int(np.argmax(logits.astype(np.float32).reshape(-1)))


def logits_topk_stats(logits: np.ndarray, k: int = 5) -> dict[str, Any]:
    flat = logits.astype(np.float32).reshape(-1)
    order = np.argsort(-flat, kind="stable")
    top_k = order[:k]
    top5 = [{"token": int(i), "score": float(flat[i])} for i in top_k]
    top1 = float(flat[order[0]])
    top2 = float(flat[order[1]])
    return {
        "output_token": int(order[0]),
        "top5": top5,
        "top1_score": top1,
        "top2_score": top2,
        "top1_top2_margin": float(top1 - top2),
        "finite": bool(np.isfinite(flat).all()),
    }


def compare_tensors(actual: np.ndarray, ref: np.ndarray, *, is_logits: bool = False) -> dict[str, Any]:
    a = actual.astype(np.float32)
    r = ref.astype(np.float32)
    diff = np.abs(a - r)
    out: dict[str, Any] = {
        "finite_actual": bool(np.isfinite(a).all()),
        "finite_ref": bool(np.isfinite(r).all()),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean((a - r) ** 2))),
        "exact_equal": bool(np.array_equal(actual, ref)),
    }
    denom = float(np.linalg.norm(a.reshape(-1)) * np.linalg.norm(r.reshape(-1)))
    out["cosine"] = float(np.dot(a.reshape(-1), r.reshape(-1)) / denom) if denom > 0 else 1.0
    if is_logits:
        aa = int(np.argmax(a.reshape(-1)))
        rr = int(np.argmax(r.reshape(-1)))
        out["actual_argmax"] = aa
        out["ref_argmax"] = rr
        out["argmax_match"] = bool(aa == rr)
    return out


def per_layer_kv_metrics(actual: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    layers = {}
    for layer in range(int(actual.shape[0])):
        layers[f"layer{layer}"] = compare_tensors(actual[layer], ref[layer])
    out = {
        "all": compare_tensors(actual, ref),
        "layers": layers,
    }
    return out


def kv_write_and_audit(
    past_k: np.ndarray,
    past_v: np.ndarray,
    *,
    start: int,
    new_k: np.ndarray,
    new_v: np.ndarray,
    before_k: np.ndarray | None = None,
    before_v: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write a contiguous K/V block to [start:start+S] and audit all cache regions.

    The audit copies the pre-update cache unless before_* are supplied, writes the
    new block into the cache in-place, then verifies:
      - history prefix [0:start] is bit-identical before/after,
      - written block [start:end] is bit-identical to model new_k/new_v,
      - unused suffix [end:MAX_KV_LEN] remains all-zero and unchanged,
      - full cache is finite.
    """
    if before_k is None:
        before_k = past_k.copy()
    if before_v is None:
        before_v = past_v.copy()
    seq_len = int(new_k.shape[2])
    end = start + seq_len
    if new_v.shape != new_k.shape:
        raise ValueError(f"new_k/new_v shape mismatch: {new_k.shape} vs {new_v.shape}")
    if start < 0 or end > MAX_KV_LEN:
        raise ValueError(f"KV slot out of range: start={start}, end={end}")

    t0 = time.perf_counter()
    past_k[:, :, start:end, :] = new_k.astype(np.float16, copy=False)
    past_v[:, :, start:end, :] = new_v.astype(np.float16, copy=False)
    kv_update_ms = (time.perf_counter() - t0) * 1000.0

    hist_k_before = before_k[:, :, :start, :]
    hist_k_after = past_k[:, :, :start, :]
    hist_v_before = before_v[:, :, :start, :]
    hist_v_after = past_v[:, :, :start, :]
    unused_before_k = before_k[:, :, end:, :]
    unused_after_k = past_k[:, :, end:, :]
    unused_before_v = before_v[:, :, end:, :]
    unused_after_v = past_v[:, :, end:, :]

    def _nonzero(a: np.ndarray) -> int:
        return int(np.count_nonzero(a.astype(np.float32)))

    audit: dict[str, Any] = {
        "start": int(start),
        "end": int(end),
        "seq_len": seq_len,
        "history_len_before": int(start),
        "past_valid_len_after": int(end),
        "history_prefix_bit_equal": bool(
            _slice_bits_equal(hist_k_before, hist_k_after)
            and _slice_bits_equal(hist_v_before, hist_v_after)
        ),
        "history_prefix_nonzero_before": {
            "k": _nonzero(hist_k_before),
            "v": _nonzero(hist_v_before),
        },
        "written_block_matches_new_k": bool(_slice_bits_equal(past_k[:, :, start:end, :], new_k)),
        "written_block_matches_new_v": bool(_slice_bits_equal(past_v[:, :, start:end, :], new_v)),
        "unused_region_elements": int(unused_after_k.size),
        "unused_region_nonzero_before": {
            "k": _nonzero(unused_before_k),
            "v": _nonzero(unused_before_v),
        },
        "unused_region_nonzero_after": {
            "k": _nonzero(unused_after_k),
            "v": _nonzero(unused_after_v),
        },
        "unused_region_all_zero_before": bool(
            _nonzero(unused_before_k) == 0 and _nonzero(unused_before_v) == 0
        ),
        "unused_region_all_zero_after": bool(
            _nonzero(unused_after_k) == 0 and _nonzero(unused_after_v) == 0
        ),
        "unused_region_bit_equal_before_after": bool(
            _slice_bits_equal(unused_before_k, unused_after_k)
            and _slice_bits_equal(unused_before_v, unused_after_v)
        ),
        "cache_finite_after": bool(
            np.isfinite(past_k.astype(np.float32)).all()
            and np.isfinite(past_v.astype(np.float32)).all()
        ),
        "valid_region_sha256_after": {
            "k": array_sha256(past_k[:, :, :end, :]),
            "v": array_sha256(past_v[:, :, :end, :]),
        },
    }
    audit["kv_update_ms"] = round(kv_update_ms, 6)
    return audit


def audit_pre_step_cache(
    past_k: np.ndarray,
    past_v: np.ndarray,
    past_valid_len: int,
) -> dict[str, Any]:
    """Verify cache before a decode step: finite, valid region, unused suffix zeros."""
    unused_k = past_k[:, :, past_valid_len:, :]
    unused_v = past_v[:, :, past_valid_len:, :]
    return {
        "past_valid_len": int(past_valid_len),
        "cache_finite": bool(
            np.isfinite(past_k.astype(np.float32)).all()
            and np.isfinite(past_v.astype(np.float32)).all()
        ),
        "unused_region_nonzero": {
            "k": int(np.count_nonzero(unused_k.astype(np.float32))),
            "v": int(np.count_nonzero(unused_v.astype(np.float32))),
        },
        "unused_region_all_zero": bool(
            np.count_nonzero(unused_k.astype(np.float32)) == 0
            and np.count_nonzero(unused_v.astype(np.float32)) == 0
        ),
        "valid_region_sha256": {
            "k": array_sha256(past_k[:, :, :past_valid_len, :]),
            "v": array_sha256(past_v[:, :, :past_valid_len, :]),
        },
    }


def input_signature(inputs: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    sig = {}
    for name in MODEL_INPUT_NAMES:
        arr = np.ascontiguousarray(inputs[name])
        sig[name] = {
            "shape": [int(x) for x in arr.shape],
            "dtype": str(arr.dtype),
            "sha256": array_sha256(arr),
        }
    return sig


def finite_check(inputs: dict[str, np.ndarray]) -> dict[str, bool]:
    out = {}
    for name in MODEL_INPUT_NAMES:
        arr = inputs[name]
        if name == "input_ids" or name == "last_idx":
            out[name] = True
        else:
            out[name] = bool(np.isfinite(arr.astype(np.float32)).all())
    return out