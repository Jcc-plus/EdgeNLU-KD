#!/usr/bin/env python3
"""Ascend 310B4 pyACL inference engine for Qwen2.5-0.5B dynamic-dims .om (external embed).

Supports:
  - External FP16 embedding table (mmap-backed NumPy array) so ATC does not duplicate
    token_embd_weight across Gather and Gemm(transB=1).
  - Dynamic gears S=1 and S=64 via CANN 7.0.RC1 24-element flattened aclmdlIODims.
  - Chunked prefill for prompts up to max_kv_len with causal tail padding mask
    (only valid KV positions are written to the cache).
  - Optional exact-LCP prefix cache (static KV snapshot reuse, zero recomputation).

Compatible with board Python 3.10 (depends only on acl + numpy; uses timezone.utc).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import acl
import numpy as np

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_DDR_MEM = 0
DYNAMIC_DIMS_INPUT_NAME = "ascend_mbatch_shape_data"
MODEL_INPUT_NAMES = (
    "inputs_embeds",
    "cos",
    "sin",
    "attention_mask",
    "past_k",
    "past_v",
    "last_idx",
)
MODEL_OUTPUT_NAMES = ("logits", "new_k", "new_v")


def _check(ret: Any, op: str) -> None:
    if int(ret) != 0:
        msg = ""
        try:
            msg = str(acl.get_recent_err_msg())
        except Exception:
            pass
        raise RuntimeError(f"{op} failed: ret={ret} {msg}")


def _unpack(res: Any, op: str) -> Any:
    val, ret = res
    _check(ret, op)
    return val


def _maybe_val(val: Any) -> Any:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], int):
        return val[0]
    return val


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_extemb_dynamic_dims_payload(
    seq_len: int,
    num_layers: int = 24,
    max_kv_len: int = 1024,
    hidden_size: int = 896,
    num_kv_heads: int = 2,
    head_dim: int = 64,
) -> dict[str, Any]:
    """Return CANN 7.0.RC1 24-element flattened aclmdlIODims dict for external-embed OM.

    Input order:
      1. inputs_embeds:  [1, S, hidden_size]
      2. cos:            [1, 1, S, head_dim]
      3. sin:            [1, 1, S, head_dim]
      4. attention_mask: [1, 1, S, max_kv_len + S]
      5. past_k:         [num_layers, num_kv_heads, max_kv_len, head_dim]
      6. past_v:         [num_layers, num_kv_heads, max_kv_len, head_dim]
      7. last_idx:       [1]
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    dims = [
        1,
        seq_len,
        hidden_size,
        1,
        1,
        seq_len,
        head_dim,
        1,
        1,
        seq_len,
        head_dim,
        1,
        1,
        seq_len,
        max_kv_len + seq_len,
        num_layers,
        num_kv_heads,
        max_kv_len,
        head_dim,
        num_layers,
        num_kv_heads,
        max_kv_len,
        head_dim,
        1,
    ]
    return {"dims": dims, "dimCount": len(dims)}


def build_rope_table(
    total_len: int, head_dim: int = 64, rope_theta: float = 1_000_000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute NEOX RoPE cos/sin arrays of shape ``[total_len, head_dim]`` in float16."""
    pos = np.arange(0, total_len, dtype=np.float32)
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float16), np.sin(emb).astype(np.float16)


def build_chunked_tail_mask(
    valid_len: int,
    chunk_len: int,
    max_kv_len: int,
    past_valid_len: int,
) -> np.ndarray:
    """Build FP16 additive mask ``[1, 1, chunk_len, max_kv_len + chunk_len]``.

    - Valid past positions ``[0 : past_valid_len]`` are ``0.0``; unused past are ``-10000.0``.
    - For valid current rows ``0 <= r < valid_len``, current keys
      ``[max_kv_len : max_kv_len + r + 1]`` are ``0.0``.
    - ALL padded current key columns ``[max_kv_len + valid_len : max_kv_len + chunk_len]``
      remain ``-10000.0`` so padding never leaks into valid tokens.
    """
    if not (0 <= past_valid_len <= max_kv_len):
        raise ValueError(f"past_valid_len={past_valid_len} out of [0, {max_kv_len}]")
    if not (1 <= valid_len <= chunk_len):
        raise ValueError(f"valid_len={valid_len} out of [1, {chunk_len}]")
    mask = np.full((1, 1, chunk_len, max_kv_len + chunk_len), -10000.0, dtype=np.float16)
    if past_valid_len > 0:
        mask[:, :, :, :past_valid_len] = 0.0
    for r in range(chunk_len):
        hi = min(r + 1, valid_len)
        mask[:, :, r, max_kv_len : max_kv_len + hi] = 0.0
    return mask


def find_lcp_len(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> int:
    """Return longest common prefix length, capped so at least 1 token is always evaluated."""
    cap = max(0, min(len(a), len(b)) - 1)
    i = 0
    while i < cap and a[i] == b[i]:
        i += 1
    return i


def npu_snapshot() -> dict[str, Any]:
    free_b, total_b, ret = acl.rt.get_mem_info(ACL_DDR_MEM)
    _check(ret, "acl.rt.get_mem_info")
    snap: dict[str, Any] = {
        "acl_ddr_free_mb": round(free_b / 1048576.0, 2),
        "acl_ddr_total_mb": round(total_b / 1048576.0, 2),
    }
    proc = subprocess.run(["npu-smi", "info"], check=False, capture_output=True, text=True)
    if proc.returncode == 0:
        m1 = re.search(
            r"\|\s*0\s+310B4\s*\|\s*(\w+)\s*\|\s*([0-9.]+|N/A)\s+([0-9.]+|N/A)",
            proc.stdout,
        )
        m2 = re.search(
            r"\|\s*0\s+0\s*\|\s*([^|]+)\|\s*([0-9.]+)\s+([0-9]+)\s*/\s*([0-9]+)",
            proc.stdout,
        )
        if m1 and m2:
            snap["npu_health"] = m1.group(1)
            snap["power_w"] = None if m1.group(2) == "N/A" else float(m1.group(2))
            snap["temp_c"] = None if m1.group(3) == "N/A" else float(m1.group(3))
            snap["aicore_pct"] = float(m2.group(2))
            snap["npu_smi_mem_used_mb"] = int(m2.group(3))
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        for key, out_key in (
            ("VmRSS", "vm_rss_mb"),
            ("VmHWM", "vm_hwm_mb"),
            ("VmSwap", "vm_swap_mb"),
        ):
            if line.startswith(key + ":"):
                snap[out_key] = round(int(line.split()[1]) / 1024.0, 2)
    return snap


@dataclass
class _CacheEntry:
    token_ids: tuple[int, ...]
    k_prefix: np.ndarray  # [L, KV, T, D] float16
    v_prefix: np.ndarray  # [L, KV, T, D] float16


class PrefixCache:
    """Simple exact-LCP KV snapshot cache for static-KV NPU execution."""

    def __init__(self, max_slots: int = 2) -> None:
        self.max_slots = max(1, int(max_slots))
        self._entries: list[_CacheEntry] = []

    def clear(self) -> None:
        self._entries.clear()

    def lookup(self, token_ids: list[int]) -> tuple[int, _CacheEntry | None]:
        best_lcp = 0
        best_entry: _CacheEntry | None = None
        for entry in self._entries:
            lcp = find_lcp_len(entry.token_ids, token_ids)
            if lcp > best_lcp:
                best_lcp = lcp
                best_entry = entry
        if best_entry is not None:
            # Touch LRU order.
            self._entries.remove(best_entry)
            self._entries.append(best_entry)
        return best_lcp, best_entry

    def store(self, token_ids: list[int], past_k: np.ndarray, past_v: np.ndarray) -> None:
        t_len = len(token_ids)
        entry = _CacheEntry(
            token_ids=tuple(token_ids),
            k_prefix=np.ascontiguousarray(past_k[:, :, :t_len, :]).copy(),
            v_prefix=np.ascontiguousarray(past_v[:, :, :t_len, :]).copy(),
        )
        # Replace exact same sequence if present, otherwise append and evict oldest.
        for i, existing in enumerate(self._entries):
            if existing.token_ids == entry.token_ids:
                self._entries.pop(i)
                break
        self._entries.append(entry)
        while len(self._entries) > self.max_slots:
            self._entries.pop(0)


class QwenOMEngine:
    """Single-OM dynamic-dims (S=1 / S=64) Qwen2.5 inference engine on Ascend 310B4."""

    def __init__(
        self,
        om_path: Path,
        emb_npy_path: Path,
        *,
        num_layers: int = 24,
        max_kv_len: int = 1024,
        hidden_size: int = 896,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        vocab_size: int = 151936,
        rope_theta: float = 1_000_000.0,
    ) -> None:
        self.om_path = om_path
        self.emb_npy_path = emb_npy_path
        self.num_layers = num_layers
        self.max_kv_len = max_kv_len
        self.hidden_size = hidden_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.chunk_len = 64

        self.emb = np.load(str(emb_npy_path), mmap_mode="r")
        if self.emb.shape != (vocab_size, hidden_size) or self.emb.dtype != np.float16:
            raise ValueError(
                f"Unexpected embedding table {self.emb.shape} {self.emb.dtype}; "
                f"expected ({vocab_size}, {hidden_size}) float16"
            )

        self.rope_cos, self.rope_sin = build_rope_table(
            max_kv_len + self.chunk_len, head_dim, rope_theta
        )
        self.past_k = np.zeros((num_layers, num_kv_heads, max_kv_len, head_dim), dtype=np.float16)
        self.past_v = np.zeros((num_layers, num_kv_heads, max_kv_len, head_dim), dtype=np.float16)
        self._logits_buf = np.empty((1, vocab_size), dtype=np.float16)
        self._new_k_s64 = np.empty((num_layers, num_kv_heads, 64, head_dim), dtype=np.float16)
        self._new_v_s64 = np.empty((num_layers, num_kv_heads, 64, head_dim), dtype=np.float16)
        self._new_k_s1 = np.empty((num_layers, num_kv_heads, 1, head_dim), dtype=np.float16)
        self._new_v_s1 = np.empty((num_layers, num_kv_heads, 1, head_dim), dtype=np.float16)

        self._acl_inited = False
        self.model_id: int | None = None
        self.desc: Any = None
        self.in_ds: Any = None
        self.out_ds: Any = None
        self.in_allocs: list[tuple[int, int]] = []
        self.out_allocs: list[tuple[int, int]] = []
        self.in_idx: dict[str, int] = {}
        self.out_idx: dict[str, int] = {}
        self.dyn_idx: int = -1
        self.gear_payloads: dict[int, dict[str, Any]] = {}
        self._current_gear: int | None = None
        self.mem_before_load: dict[str, Any] = {}
        self.mem_after_load: dict[str, Any] = {}
        self.load_file_ms: float = 0.0
        self.load_total_ms: float = 0.0

    def _alloc_dataset(self, sizes: list[int]) -> tuple[Any, list[tuple[int, int]]]:
        ds = acl.mdl.create_dataset()
        allocs: list[tuple[int, int]] = []
        for i, size in enumerate(sizes):
            ptr = _unpack(acl.rt.malloc(int(size), ACL_MEM_MALLOC_HUGE_FIRST), f"malloc[{i}]")
            buf = acl.create_data_buffer(ptr, int(size))
            _unpack(acl.mdl.add_dataset_buffer(ds, buf), f"add_dataset_buffer[{i}]")
            allocs.append((ptr, int(size)))
        return ds, allocs

    def _free_dataset(self, ds: Any, allocs: list[tuple[int, int]]) -> None:
        if ds is not None:
            num = acl.mdl.get_dataset_num_buffers(ds)
            for i in range(num):
                buf = acl.mdl.get_dataset_buffer(ds, i)
                acl.destroy_data_buffer(buf)
            acl.mdl.destroy_dataset(ds)
        for ptr, _ in allocs:
            try:
                acl.rt.free(ptr)
            except Exception:
                pass

    def load(self) -> None:
        _check(acl.init(), "acl.init")
        _check(acl.rt.set_device(0), "acl.rt.set_device")
        self._acl_inited = True
        self.mem_before_load = npu_snapshot()
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        self.model_id = _unpack(acl.mdl.load_from_file(str(self.om_path)), "load_from_file")
        self.load_file_ms = (time.perf_counter() - t0) * 1000.0
        self.desc = acl.mdl.create_desc()
        _check(acl.mdl.get_desc(self.desc, self.model_id), "get_desc")

        n_in = int(_maybe_val(acl.mdl.get_num_inputs(self.desc)))
        n_out = int(_maybe_val(acl.mdl.get_num_outputs(self.desc)))
        in_sizes: list[int] = []
        for i in range(n_in):
            name = str(acl.mdl.get_input_name_by_index(self.desc, i))
            self.in_idx[name] = i
            in_sizes.append(int(_maybe_val(acl.mdl.get_input_size_by_index(self.desc, i))))
        out_sizes: list[int] = []
        for i in range(n_out):
            raw = str(acl.mdl.get_output_name_by_index(self.desc, i))
            out_sizes.append(int(_maybe_val(acl.mdl.get_output_size_by_index(self.desc, i))))
            for target in MODEL_OUTPUT_NAMES:
                if raw == target or raw.endswith(f":{target}") or target in raw:
                    if target not in self.out_idx:
                        self.out_idx[target] = i

        for name in (*MODEL_INPUT_NAMES, DYNAMIC_DIMS_INPUT_NAME):
            if name not in self.in_idx:
                raise RuntimeError(f"Missing input {name!r}; got {list(self.in_idx)}")
        if len(self.out_idx) != len(MODEL_OUTPUT_NAMES):
            raise RuntimeError(f"Failed to map outputs: {self.out_idx}")
        self.dyn_idx = self.in_idx[DYNAMIC_DIMS_INPUT_NAME]

        gear_count = _unpack(
            acl.mdl.get_input_dynamic_gear_count(self.desc, -1), "get_input_dynamic_gear_count"
        )
        gears = _unpack(
            acl.mdl.get_input_dynamic_dims(self.desc, -1, gear_count), "get_input_dynamic_dims"
        )
        registered = [[int(x) for x in g["dims"]] for g in gears]
        for s in (1, self.chunk_len):
            payload = build_extemb_dynamic_dims_payload(
                s,
                num_layers=self.num_layers,
                max_kv_len=self.max_kv_len,
                hidden_size=self.hidden_size,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
            )
            if payload["dims"] not in registered:
                raise RuntimeError(
                    f"Gear S={s} payload {payload['dims']} not in registered gears: {registered}"
                )
            self.gear_payloads[s] = payload

        self.in_ds, self.in_allocs = self._alloc_dataset(in_sizes)
        self.out_ds, self.out_allocs = self._alloc_dataset(out_sizes)
        self.load_total_ms = (time.perf_counter() - t_all) * 1000.0
        self.mem_after_load = npu_snapshot()

    def close(self) -> None:
        self._free_dataset(self.out_ds, self.out_allocs)
        self.out_ds, self.out_allocs = None, []
        self._free_dataset(self.in_ds, self.in_allocs)
        self.in_ds, self.in_allocs = None, []
        if self.desc is not None:
            acl.mdl.destroy_desc(self.desc)
            self.desc = None
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
            self.model_id = None
        if self._acl_inited:
            try:
                acl.rt.reset_device(0)
            except Exception:
                pass
            try:
                acl.finalize()
            except Exception:
                pass
            self._acl_inited = False

    def _set_gear(self, seq_len: int) -> None:
        if self._current_gear == seq_len:
            return
        payload = self.gear_payloads[seq_len]
        _check(
            acl.mdl.set_input_dynamic_dims(self.model_id, self.in_ds, self.dyn_idx, payload),
            f"set_input_dynamic_dims(S={seq_len})",
        )
        self._current_gear = seq_len

    def _upload_one(self, name: str, arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr)
        idx = self.in_idx[name]
        ptr, cap = self.in_allocs[idx]
        if c_arr.nbytes > cap:
            raise RuntimeError(f"input {name}: {c_arr.nbytes} > cap {cap}")
        _check(
            acl.rt.memcpy(ptr, cap, c_arr.ctypes.data, c_arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE),
            f"H2D {name}",
        )

    def _download_into(self, name: str, dest: np.ndarray) -> None:
        idx = self.out_idx[name]
        ptr, cap = self.out_allocs[idx]
        nbytes = int(dest.nbytes)
        if nbytes > cap:
            raise RuntimeError(f"output {name}: {nbytes} > cap {cap}")
        _check(
            acl.rt.memcpy(dest.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
            f"D2H {name}",
        )

    def run_step(
        self,
        *,
        seq_len: int,
        inputs_embeds: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        attention_mask: np.ndarray,
        past_k: np.ndarray,
        past_v: np.ndarray,
        last_idx: int,
        timed_only_execute: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run one forward step at gear S=1 or S=64 and return (logits, new_k, new_v, exec_ms)."""
        self._upload_one("inputs_embeds", inputs_embeds)
        self._upload_one("cos", cos)
        self._upload_one("sin", sin)
        self._upload_one("attention_mask", attention_mask)
        self._upload_one("past_k", past_k)
        self._upload_one("past_v", past_v)
        last_idx_arr = np.array([last_idx], dtype=np.int32)
        self._upload_one("last_idx", last_idx_arr)
        self._set_gear(seq_len)

        t0 = time.perf_counter()
        _check(acl.mdl.execute(self.model_id, self.in_ds, self.out_ds), f"execute S={seq_len}")
        exec_ms = (time.perf_counter() - t0) * 1000.0

        self._download_into("logits", self._logits_buf)
        if seq_len == 1:
            nk, nv = self._new_k_s1, self._new_v_s1
        else:
            nk, nv = self._new_k_s64, self._new_v_s64
        self._download_into("new_k", nk)
        self._download_into("new_v", nv)
        if timed_only_execute:
            return self._logits_buf, nk, nv, exec_ms
        return self._logits_buf, nk, nv, exec_ms

    def prefill_and_decode(
        self,
        input_ids: list[int],
        *,
        max_new_tokens: int = 128,
        eos_token_ids: tuple[int, ...] = (151645, 151643),
        prefix_cache: PrefixCache | None = None,
        store_in_cache: bool = True,
    ) -> dict[str, Any]:
        """Run chunked S=64/S=1 prefill followed by greedy S=1 decode."""
        n_prompt = len(input_ids)
        if n_prompt < 1:
            raise ValueError("input_ids must be non-empty")
        if n_prompt > self.max_kv_len:
            raise ValueError(f"prompt length {n_prompt} exceeds max_kv_len={self.max_kv_len}")

        t_start = time.perf_counter()
        hit = 0
        if prefix_cache is not None:
            hit, entry = prefix_cache.lookup(input_ids)
            if hit > 0 and entry is not None:
                self.past_k[:, :, :hit, :] = entry.k_prefix[:, :, :hit, :]
                self.past_v[:, :, :hit, :] = entry.v_prefix[:, :, :hit, :]
                if hit < self.max_kv_len:
                    self.past_k[:, :, hit:, :] = 0
                    self.past_v[:, :, hit:, :] = 0
            else:
                self.past_k.fill(0)
                self.past_v.fill(0)
        else:
            self.past_k.fill(0)
            self.past_v.fill(0)

        pos = hit
        rem = n_prompt - pos
        prefill_chunks = 0
        logits: np.ndarray | None = None
        while rem > 0:
            prefill_chunks += 1
            if rem == 1:
                tok_id = input_ids[pos]
                emb_slice = self.emb[tok_id : tok_id + 1][None, :, :]  # [1, 1, H]
                cos_s = self.rope_cos[pos : pos + 1][None, None, :, :]
                sin_s = self.rope_sin[pos : pos + 1][None, None, :, :]
                mask_s = build_chunked_tail_mask(1, 1, self.max_kv_len, pos)
                logits, nk, nv, _ = self.run_step(
                    seq_len=1,
                    inputs_embeds=emb_slice,
                    cos=cos_s,
                    sin=sin_s,
                    attention_mask=mask_s,
                    past_k=self.past_k,
                    past_v=self.past_v,
                    last_idx=0,
                )
                self.past_k[:, :, pos : pos + 1, :] = nk
                self.past_v[:, :, pos : pos + 1, :] = nv
                pos += 1
                rem = 0
            else:
                valid = min(rem, self.chunk_len)
                chunk_ids = np.zeros(self.chunk_len, dtype=np.int32)
                chunk_ids[:valid] = input_ids[pos : pos + valid]
                emb_slice = np.asarray(self.emb[chunk_ids], dtype=np.float16)[None, :, :]
                cos_s = self.rope_cos[pos : pos + self.chunk_len][None, None, :, :]
                sin_s = self.rope_sin[pos : pos + self.chunk_len][None, None, :, :]
                mask_s = build_chunked_tail_mask(valid, self.chunk_len, self.max_kv_len, pos)
                logits, nk, nv, _ = self.run_step(
                    seq_len=self.chunk_len,
                    inputs_embeds=emb_slice,
                    cos=cos_s,
                    sin=sin_s,
                    attention_mask=mask_s,
                    past_k=self.past_k,
                    past_v=self.past_v,
                    last_idx=valid - 1,
                )
                self.past_k[:, :, pos : pos + valid, :] = nk[:, :, :valid, :]
                self.past_v[:, :, pos : pos + valid, :] = nv[:, :, :valid, :]
                pos += valid
                rem -= valid

        if prefix_cache is not None and store_in_cache:
            prefix_cache.store(input_ids, self.past_k, self.past_v)

        assert logits is not None
        first_tok = int(np.argmax(logits.astype(np.float32).reshape(-1)))
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        eos_set = set(eos_token_ids)
        output_ids: list[int] = [first_tok]
        next_tok = first_tok
        t_dec_start = time.perf_counter()
        while (
            len(output_ids) < max_new_tokens and next_tok not in eos_set and pos < self.max_kv_len
        ):
            emb_slice = self.emb[next_tok : next_tok + 1][None, :, :]
            cos_s = self.rope_cos[pos : pos + 1][None, None, :, :]
            sin_s = self.rope_sin[pos : pos + 1][None, None, :, :]
            mask_s = build_chunked_tail_mask(1, 1, self.max_kv_len, pos)
            logits, nk, nv, _ = self.run_step(
                seq_len=1,
                inputs_embeds=emb_slice,
                cos=cos_s,
                sin=sin_s,
                attention_mask=mask_s,
                past_k=self.past_k,
                past_v=self.past_v,
                last_idx=0,
            )
            self.past_k[:, :, pos : pos + 1, :] = nk
            self.past_v[:, :, pos : pos + 1, :] = nv
            pos += 1
            next_tok = int(np.argmax(logits.astype(np.float32).reshape(-1)))
            output_ids.append(next_tok)

        decode_ms = (time.perf_counter() - t_dec_start) * 1000.0
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        decode_steps = max(0, len(output_ids) - 1)
        decode_tok_s = (
            (decode_steps * 1000.0 / decode_ms) if (decode_steps > 0 and decode_ms > 0) else 0.0
        )
        return {
            "prompt_tokens": n_prompt,
            "lcp_hit_tokens": hit,
            "prefill_chunks": prefill_chunks,
            "output_ids": output_ids,
            "first_token_id": first_tok,
            "generated_tokens": len(output_ids),
            "decode_steps": decode_steps,
            "hit_eos": next_tok in eos_set,
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
            "decode_tok_s": round(decode_tok_s, 3),
        }
