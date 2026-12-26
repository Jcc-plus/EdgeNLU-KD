#!/usr/bin/env python3
"""Single-.om dynamic-dims KV-cache decode runner on Ascend 310B4.

Loads one ``--dynamic_dims`` OM (gears S=1 and S=64) ONCE with zero unload/reload,
and runs ``--cycles`` (default 3) of:
  set gear S=64 -> Prefill (ref_s64) -> kv_write_and_audit [0:64]
  -> set gear S=1 -> Decode 1 (pos=64), Decode 2 (pos=65), Decode 3 (pos=66)
  -> keep gear S=1 -> Zero-KV negative control for Decode 1.

Compatible with board Python 3.10 (uses timezone.utc, not datetime.UTC).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import acl
import numpy as np

# Ensure sibling kv_decode_common.py is importable whether invoked as a script on board
# or imported as deploy_ascend310b.run_kv_decode_dyn_board locally for unit tests.
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from kv_decode_common import (  # noqa: E402
    EXPECTED_OUT_SHAPES,
    HEAD_DIM,
    MAX_KV_LEN,
    MODEL_INPUT_NAMES,
    MODEL_OUTPUT_NAMES,
    NUM_KV_HEADS,
    NUM_LAYERS,
    audit_pre_step_cache,
    build_decode_inputs,
    finite_check,
    init_kv_cache,
    input_signature,
    kv_write_and_audit,
    logits_topk_stats,
    output_token_from_logits,
)

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_DDR_MEM = 0
DYNAMIC_DIMS_INPUT_NAME = "ascend_mbatch_shape_data"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def check(ret: Any, op: str) -> None:
    if int(ret) != 0:
        msg = ""
        try:
            msg = str(acl.get_recent_err_msg())
        except Exception:
            pass
        raise RuntimeError(f"{op} failed: ret={ret} {msg}")


def unpack(res: Any, op: str) -> Any:
    val, ret = res
    check(ret, op)
    return val


def maybe_val(val: Any) -> Any:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], int):
        return val[0]
    return val


def parse_dtype(val: Any) -> int | None:
    val = maybe_val(val)
    return int(val) if isinstance(val, (int, np.integer)) else None


def parse_dims(val: Any) -> list[int] | None:
    val = maybe_val(val)
    if isinstance(val, dict):
        return [int(x) for x in val.get("dims", [])]
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dynamic_dims_payload(
    seq_len: int,
    num_layers: int = NUM_LAYERS,
    max_kv_len: int = MAX_KV_LEN,
) -> dict[str, Any]:
    """Return CANN 7.0.RC1 verified 23-element flattened aclmdlIODims dict."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    dims = [
        1,
        seq_len,
        1,
        1,
        seq_len,
        HEAD_DIM,
        1,
        1,
        seq_len,
        HEAD_DIM,
        1,
        1,
        seq_len,
        max_kv_len + seq_len,
        num_layers,
        NUM_KV_HEADS,
        max_kv_len,
        HEAD_DIM,
        num_layers,
        NUM_KV_HEADS,
        max_kv_len,
        HEAD_DIM,
        1,
    ]
    return {"dims": dims, "dimCount": len(dims)}


def check_output_buffer_capacity(
    name: str,
    shape: tuple[int, ...],
    capacity_bytes: int,
    itemsize: int = 2,
) -> int:
    """Validate that expected output byte size fits inside max-gear device capacity."""
    nbytes = int(np.prod(shape)) * itemsize
    if nbytes > int(capacity_bytes):
        raise RuntimeError(f"output {name}: nbytes={nbytes} exceeds device cap={capacity_bytes}")
    return nbytes


def npu_snapshot() -> dict[str, Any]:
    free_b, total_b, ret = acl.rt.get_mem_info(ACL_DDR_MEM)
    check(ret, "acl.rt.get_mem_info")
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


def alloc_dataset(sizes: list[int]) -> tuple[Any, list[tuple[int, int]]]:
    ds = acl.mdl.create_dataset()
    allocs: list[tuple[int, int]] = []
    try:
        for i, size in enumerate(sizes):
            ptr = unpack(acl.rt.malloc(int(size), ACL_MEM_MALLOC_HUGE_FIRST), f"malloc[{i}]")
            buf = acl.create_data_buffer(ptr, int(size))
            unpack(acl.mdl.add_dataset_buffer(ds, buf), f"add_dataset_buffer[{i}]")
            allocs.append((ptr, int(size)))
    except Exception:
        free_dataset(ds, allocs)
        raise
    return ds, allocs


def free_dataset(ds: Any, allocs: list[tuple[int, int]]) -> None:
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


def load_dyn_model(om_path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "om_path": str(om_path),
        "om_bytes": om_path.stat().st_size,
        "om_sha256": sha256_file(om_path),
    }
    t_start = time.perf_counter()
    t0 = time.perf_counter()
    model_id = unpack(acl.mdl.load_from_file(str(om_path)), "dyn load_from_file")
    load_file_ms = (time.perf_counter() - t0) * 1000.0
    desc = None
    in_ds = out_ds = None
    in_allocs: list[tuple[int, int]] = []
    out_allocs: list[tuple[int, int]] = []
    try:
        t0 = time.perf_counter()
        desc = acl.mdl.create_desc()
        check(acl.mdl.get_desc(desc, model_id), "dyn get_desc")
        n_in = int(maybe_val(acl.mdl.get_num_inputs(desc)))
        n_out = int(maybe_val(acl.mdl.get_num_outputs(desc)))
        in_metas = []
        in_idx: dict[str, int] = {}
        for i in range(n_in):
            name = str(acl.mdl.get_input_name_by_index(desc, i))
            in_idx[name] = i
            in_metas.append(
                {
                    "index": i,
                    "name": name,
                    "size_bytes": int(maybe_val(acl.mdl.get_input_size_by_index(desc, i))),
                    "acl_dims": parse_dims(acl.mdl.get_input_dims(desc, i)),
                    "acl_data_type": parse_dtype(acl.mdl.get_input_data_type(desc, i)),
                }
            )
        out_metas = []
        out_idx_by_name: dict[str, int] = {}
        for i in range(n_out):
            name = str(acl.mdl.get_output_name_by_index(desc, i))
            out_idx_by_name[name] = i
            out_metas.append(
                {
                    "index": i,
                    "name": name,
                    "size_bytes": int(maybe_val(acl.mdl.get_output_size_by_index(desc, i))),
                    "acl_dims": parse_dims(acl.mdl.get_output_dims(desc, i)),
                    "acl_data_type": parse_dtype(acl.mdl.get_output_data_type(desc, i)),
                }
            )
        out_idx: dict[str, int] = {}
        for target in MODEL_OUTPUT_NAMES:
            for i, im in enumerate(out_metas):
                raw = im["name"]
                if raw == target or raw.endswith(f":{target}") or target in raw:
                    out_idx[target] = i
                    break
        if len(out_idx) != len(MODEL_OUTPUT_NAMES):
            raise RuntimeError(f"cannot map outputs from {out_metas}")
        for target in (*MODEL_INPUT_NAMES, DYNAMIC_DIMS_INPUT_NAME):
            if target not in in_idx:
                raise RuntimeError(f"missing required input {target!r}; have {list(in_idx)}")

        gear_count = unpack(
            acl.mdl.get_input_dynamic_gear_count(desc, -1), "get_input_dynamic_gear_count"
        )
        gears = unpack(
            acl.mdl.get_input_dynamic_dims(desc, -1, gear_count), "get_input_dynamic_dims"
        )
        registered_dims = [[int(x) for x in g["dims"]] for g in gears]

        in_ds, in_allocs = alloc_dataset([m["size_bytes"] for m in in_metas])
        out_ds, out_allocs = alloc_dataset([m["size_bytes"] for m in out_metas])
        meta_alloc_ms = (time.perf_counter() - t0) * 1000.0
        load_total_ms = (time.perf_counter() - t_start) * 1000.0
        meta.update(
            {
                "load_file_ms": round(load_file_ms, 3),
                "meta_dataset_alloc_ms": round(meta_alloc_ms, 3),
                "load_total_ms": round(load_total_ms, 3),
                "input_meta": in_metas,
                "output_meta": out_metas,
                "input_name_to_index": in_idx,
                "output_name_to_index": out_idx,
                "output_name_to_index_by_raw": out_idx_by_name,
                "registered_dynamic_dims": registered_dims,
            }
        )
        return {
            "meta": meta,
            "model_id": model_id,
            "desc": desc,
            "in_ds": in_ds,
            "in_allocs": in_allocs,
            "out_ds": out_ds,
            "out_allocs": out_allocs,
            "in_idx": in_idx,
            "out_idx": out_idx,
            "dyn_idx": in_idx[DYNAMIC_DIMS_INPUT_NAME],
            "registered_dims": registered_dims,
        }
    except Exception:
        free_dataset(out_ds, out_allocs)
        free_dataset(in_ds, in_allocs)
        if desc is not None:
            try:
                acl.mdl.destroy_desc(desc)
            except Exception:
                pass
        try:
            acl.mdl.unload(model_id)
        except Exception:
            pass
        raise


def unload_dyn_model(model: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    free_dataset(model["out_ds"], model["out_allocs"])
    free_dataset(model["in_ds"], model["in_allocs"])
    acl.mdl.destroy_desc(model["desc"])
    acl.mdl.unload(model["model_id"])
    return {"unload_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def set_gear(model: dict[str, Any], seq_len: int) -> float:
    payload = build_dynamic_dims_payload(seq_len, NUM_LAYERS, MAX_KV_LEN)
    if payload["dims"] not in model["registered_dims"]:
        raise RuntimeError(
            f"Dynamic dims {payload['dims']} not in registered gears: {model['registered_dims']}"
        )
    t0 = time.perf_counter()
    check(
        acl.mdl.set_input_dynamic_dims(
            model["model_id"], model["in_ds"], model["dyn_idx"], payload
        ),
        f"set_input_dynamic_dims(S={seq_len})",
    )
    return (time.perf_counter() - t0) * 1000.0


def upload_inputs(model: dict[str, Any], inputs: dict[str, np.ndarray]) -> dict[str, Any]:
    arrays = {name: np.ascontiguousarray(inputs[name]) for name in MODEL_INPUT_NAMES}
    t0 = time.perf_counter()
    copied = {}
    for name in MODEL_INPUT_NAMES:
        arr = arrays[name]
        idx = model["in_idx"][name]
        ptr, cap = model["in_allocs"][idx]
        if arr.nbytes > cap:
            raise RuntimeError(f"input {name}: nbytes={arr.nbytes} > device cap={cap}")
        check(
            acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE),
            f"H2D {name}",
        )
        copied[name] = {"nbytes": int(arr.nbytes), "capacity_bytes": int(cap)}
    h2d_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    readback: dict[str, Any] = {}
    for name in MODEL_INPUT_NAMES:
        arr = arrays[name]
        idx = model["in_idx"][name]
        ptr, cap = model["in_allocs"][idx]
        nbytes = int(arr.nbytes)
        host = np.empty(nbytes, dtype=np.uint8)
        check(
            acl.rt.memcpy(host.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
            f"readback {name}",
        )
        exp = np.frombuffer(arr.tobytes(), dtype=np.uint8)
        mismatch = int(np.count_nonzero(host != exp))
        readback[name] = {
            "nbytes": nbytes,
            "capacity_bytes": int(cap),
            "mismatch_bytes": mismatch,
            "bit_equal": mismatch == 0,
            "shape": [int(x) for x in arr.shape],
            "dtype": str(arr.dtype),
        }
    readback_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "h2d_ms": round(h2d_ms, 3),
        "h2d_readback_ms": round(readback_ms, 3),
        "input_copy_bytes": copied,
        "input_readback": readback,
        "input_readback_all_match": all(v["mismatch_bytes"] == 0 for v in readback.values()),
    }


def download_outputs(
    model: dict[str, Any], mode: str
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    shapes = EXPECTED_OUT_SHAPES[mode]
    t0 = time.perf_counter()
    outs: dict[str, np.ndarray] = {}
    meta_checks: dict[str, Any] = {}
    for name in MODEL_OUTPUT_NAMES:
        idx = model["out_idx"][name]
        ptr, cap = model["out_allocs"][idx]
        shape = shapes[name]
        # Dynamic-dims buffers are allocated for max gear (S=64), so check nbytes <= cap.
        nbytes = check_output_buffer_capacity(name, shape, cap, itemsize=2)
        host = np.empty(shape, dtype=np.float16)
        check(
            acl.rt.memcpy(host.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
            f"D2H {name}",
        )
        outs[name] = host
        f32 = host.astype(np.float32)
        im = model["meta"]["output_meta"][idx]
        meta_checks[name] = {
            "acl_output_index": idx,
            "acl_output_name": im["name"],
            "acl_max_gear_dims": im.get("acl_dims"),
            "acl_size_bytes": int(cap),
            "expected_shape": [int(x) for x in shape],
            "nbytes": nbytes,
            "dtype": str(host.dtype),
            "capacity_fits": int(cap) >= nbytes,
            "finite": bool(np.isfinite(f32).all()),
            "nan_count": int(np.isnan(f32).sum()),
            "inf_count": int(np.isinf(f32).sum()),
        }
    d2h_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    d2h_readback: dict[str, Any] = {}
    for name in MODEL_OUTPUT_NAMES:
        idx = model["out_idx"][name]
        ptr, cap = model["out_allocs"][idx]
        shape = shapes[name]
        nbytes = check_output_buffer_capacity(name, shape, cap, itemsize=2)
        host2 = np.empty(shape, dtype=np.float16)
        check(
            acl.rt.memcpy(host2.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
            f"D2H readback {name}",
        )
        equal = bool(np.array_equal(outs[name], host2))
        d2h_readback[name] = {
            "bit_equal": equal,
            "mismatch_bytes": 0
            if equal
            else int(
                np.count_nonzero(
                    np.frombuffer(outs[name].tobytes(), dtype=np.uint8)
                    != np.frombuffer(host2.tobytes(), dtype=np.uint8)
                )
            ),
        }
    d2h_readback_ms = (time.perf_counter() - t1) * 1000.0
    return outs, {
        "d2h_ms": round(d2h_ms, 3),
        "d2h_readback_ms": round(d2h_readback_ms, 3),
        "d2h_readback": d2h_readback,
        "d2h_readback_all_match": all(v["bit_equal"] for v in d2h_readback.values()),
        "output_checks": meta_checks,
        "all_outputs_finite": all(v["finite"] for v in meta_checks.values()),
        "nan_count_total": sum(v["nan_count"] for v in meta_checks.values()),
        "inf_count_total": sum(v["inf_count"] for v in meta_checks.values()),
    }


def execute_step(
    model: dict[str, Any],
    mode: str,
    seq_len: int,
    inputs: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    upload = upload_inputs(model, inputs)
    set_dims_ms = set_gear(model, seq_len)
    t0 = time.perf_counter()
    check(acl.mdl.execute(model["model_id"], model["in_ds"], model["out_ds"]), f"execute {mode}")
    exec_ms = (time.perf_counter() - t0) * 1000.0
    outs, down = download_outputs(model, mode)
    rec = {
        **upload,
        "set_dims_ms": round(set_dims_ms, 3),
        "execute_ms": round(exec_ms, 3),
        **down,
        "copy_total_ms": round(upload["h2d_ms"] + down["d2h_ms"], 3),
        "readback_total_ms": round(upload["h2d_readback_ms"] + down["d2h_readback_ms"], 3),
    }
    return outs, rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--om-path", type=Path, required=True)
    ap.add_argument("--ref-s64", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cycles", type=int, default=3)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ref = np.load(args.ref_s64)
    prefill_inputs = {name: np.ascontiguousarray(ref[name]) for name in MODEL_INPUT_NAMES}
    assert int(prefill_inputs["last_idx"][0]) == 63, (
        f"unexpected ref_s64 last_idx={prefill_inputs['last_idx']}"
    )
    assert np.count_nonzero(prefill_inputs["past_k"]) == 0
    assert np.count_nonzero(prefill_inputs["past_v"]) == 0

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "description": (
            "Single-.om dynamic-dims (S=64 <-> S=1) continuous KV-cache decode "
            "validation on Ascend 310B4 (loaded ONCE, zero reload)"
        ),
        "om": {
            "path": str(args.om_path),
            "bytes": args.om_path.stat().st_size,
            "sha256": sha256_file(args.om_path),
        },
        "ref_s64": str(args.ref_s64),
        "prefill_input_signature": input_signature(prefill_inputs),
        "prefill_input_finite": finite_check(prefill_inputs),
        "cycles_requested": args.cycles,
        "model_load_count": 1,
        "model_unload_count": 0,
        "snapshots_lifecycle": {},
        "timings_lifecycle_ms": {},
        "cycles": [],
    }

    check(acl.init(), "acl.init")
    check(acl.rt.set_device(0), "acl.rt.set_device")
    model = None
    try:
        report["snapshots_lifecycle"]["before_load"] = npu_snapshot()
        t0 = time.perf_counter()
        model = load_dyn_model(args.om_path)
        report["timings_lifecycle_ms"]["load_dyn"] = {
            **model["meta"],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        report["snapshots_lifecycle"]["after_load"] = npu_snapshot()

        for cycle in range(args.cycles):
            cycle_dir = args.output_dir / f"cycle{cycle}"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            cyc: dict[str, Any] = {
                "cycle": cycle,
                "snapshots": {"start_cycle": npu_snapshot()},
                "steps": [],
            }
            t_cycle_start = time.perf_counter()

            # ---- Prefill (S=64) ----
            prefill_out, prefill_transfer = execute_step(model, "s64", 64, prefill_inputs)
            prefill_token = output_token_from_logits(prefill_out["logits"])
            past_k, past_v = init_kv_cache()
            before_k = past_k.copy()
            before_v = past_v.copy()
            prefill_kv_audit = kv_write_and_audit(
                past_k,
                past_v,
                start=0,
                new_k=prefill_out["new_k"],
                new_v=prefill_out["new_v"],
                before_k=before_k,
                before_v=before_v,
            )
            past_valid_len = 64
            cyc["steps"].append(
                {
                    "stage": "prefill",
                    "seq_len": 64,
                    "input_last_token": int(prefill_inputs["input_ids"][0, -1]),
                    "input_token_count": 64,
                    "input_ids_sha256": report["prefill_input_signature"]["input_ids"]["sha256"],
                    "output_token": int(prefill_token),
                    "topk": logits_topk_stats(prefill_out["logits"]),
                    "last_idx": int(prefill_inputs["last_idx"][0]),
                    "position_range": [0, 63],
                    "past_valid_len_before": 0,
                    "past_valid_len_after": past_valid_len,
                    "inputs_finite": finite_check(prefill_inputs),
                    "initial_cache_all_zero": True,
                    "transfer": prefill_transfer,
                    "kv_audit": prefill_kv_audit,
                }
            )
            np.savez(cycle_dir / "prefill_outputs.npz", **prefill_out)
            cyc["snapshots"]["after_prefill"] = npu_snapshot()

            # ---- 3 greedy decode steps (S=1) ----
            prev_token = prefill_token
            decode1_inputs_snapshot: dict[str, np.ndarray] | None = None
            for step in range(1, 4):
                position = past_valid_len
                pre_audit = audit_pre_step_cache(past_k, past_v, past_valid_len)
                t_build = time.perf_counter()
                inputs = build_decode_inputs(past_k, past_v, past_valid_len, prev_token)
                build_inputs_ms = (time.perf_counter() - t_build) * 1000.0
                if step == 1:
                    decode1_inputs_snapshot = {k: v.copy() for k, v in inputs.items()}
                before_k = past_k.copy()
                before_v = past_v.copy()
                out, trans = execute_step(model, "s1", 1, inputs)
                out_token = output_token_from_logits(out["logits"])
                kv_audit = kv_write_and_audit(
                    past_k,
                    past_v,
                    start=past_valid_len,
                    new_k=out["new_k"],
                    new_v=out["new_v"],
                    before_k=before_k,
                    before_v=before_v,
                )
                past_valid_len += 1
                cyc["steps"].append(
                    {
                        "stage": f"decode{step}",
                        "seq_len": 1,
                        "input_token": int(prev_token),
                        "output_token": int(out_token),
                        "position": int(position),
                        "past_valid_len_before": int(position),
                        "past_valid_len_after": int(past_valid_len),
                        "last_idx": 0,
                        "topk": logits_topk_stats(out["logits"]),
                        "build_inputs_ms": round(build_inputs_ms, 3),
                        "inputs_finite": finite_check(inputs),
                        "input_signature": input_signature(inputs),
                        "pre_step_cache_audit": pre_audit,
                        "transfer": trans,
                        "kv_audit": kv_audit,
                    }
                )
                np.savez(cycle_dir / f"decode{step}_outputs.npz", **out)
                cyc["snapshots"][f"after_decode{step}"] = npu_snapshot()
                prev_token = out_token

            # ---- Zero-KV negative control for Decode 1 (keep gear S=1) ----
            assert decode1_inputs_snapshot is not None
            neg_inputs = {k: v.copy() for k, v in decode1_inputs_snapshot.items()}
            neg_inputs["past_k"] = np.zeros(
                (NUM_LAYERS, NUM_KV_HEADS, MAX_KV_LEN, HEAD_DIM), dtype=np.float16
            )
            neg_inputs["past_v"] = np.zeros(
                (NUM_LAYERS, NUM_KV_HEADS, MAX_KV_LEN, HEAD_DIM), dtype=np.float16
            )
            neg_out, neg_trans = execute_step(model, "s1", 1, neg_inputs)
            neg_token = output_token_from_logits(neg_out["logits"])
            normal_decode1 = np.load(cycle_dir / "decode1_outputs.npz")
            neg_logits_diff = np.abs(
                normal_decode1["logits"].astype(np.float32) - neg_out["logits"].astype(np.float32)
            )
            cyc["steps"].append(
                {
                    "stage": "negative_control_decode1_zero_kv",
                    "seq_len": 1,
                    "input_token": int(decode1_inputs_snapshot["input_ids"][0, 0]),
                    "position": 64,
                    "last_idx": 0,
                    "same_input_ids": bool(
                        np.array_equal(
                            neg_inputs["input_ids"], decode1_inputs_snapshot["input_ids"]
                        )
                    ),
                    "same_cos": bool(
                        np.array_equal(neg_inputs["cos"], decode1_inputs_snapshot["cos"])
                    ),
                    "same_sin": bool(
                        np.array_equal(neg_inputs["sin"], decode1_inputs_snapshot["sin"])
                    ),
                    "same_attention_mask": bool(
                        np.array_equal(
                            neg_inputs["attention_mask"],
                            decode1_inputs_snapshot["attention_mask"],
                        )
                    ),
                    "same_last_idx": bool(
                        np.array_equal(neg_inputs["last_idx"], decode1_inputs_snapshot["last_idx"])
                    ),
                    "zeroed_past_k_all_zero": bool(np.count_nonzero(neg_inputs["past_k"]) == 0),
                    "zeroed_past_v_all_zero": bool(np.count_nonzero(neg_inputs["past_v"]) == 0),
                    "inputs_finite": finite_check(neg_inputs),
                    "negative_output_token": int(neg_token),
                    "normal_decode1_output_token": int(
                        output_token_from_logits(normal_decode1["logits"])
                    ),
                    "normal_vs_negative_logits_max_abs": float(neg_logits_diff.max()),
                    "normal_vs_negative_logits_mean_abs": float(neg_logits_diff.mean()),
                    "topk": logits_topk_stats(neg_out["logits"]),
                    "outputs_finite": bool(np.isfinite(neg_out["logits"].astype(np.float32)).all()),
                    "transfer": neg_trans,
                }
            )
            np.savez(cycle_dir / "negative_outputs.npz", **neg_out)
            cyc["snapshots"]["after_negative"] = npu_snapshot()

            np.savez(
                cycle_dir / "final_kv_cache.npz",
                past_k=past_k,
                past_v=past_v,
                past_valid_len=np.array([past_valid_len], dtype=np.int32),
            )
            cyc["final_kv"] = {
                "past_valid_len": int(past_valid_len),
                "valid_k_sha256": hashlib.sha256(
                    np.ascontiguousarray(past_k[:, :, :past_valid_len, :]).tobytes()
                ).hexdigest(),
                "valid_v_sha256": hashlib.sha256(
                    np.ascontiguousarray(past_v[:, :, :past_valid_len, :]).tobytes()
                ).hexdigest(),
                "final_cache_finite": bool(
                    np.isfinite(past_k.astype(np.float32)).all()
                    and np.isfinite(past_v.astype(np.float32)).all()
                ),
                "unused_region_nonzero_k": int(np.count_nonzero(past_k[:, :, past_valid_len:, :])),
                "unused_region_nonzero_v": int(np.count_nonzero(past_v[:, :, past_valid_len:, :])),
            }
            cyc["cycle_wall_ms"] = round((time.perf_counter() - t_cycle_start) * 1000.0, 3)
            report["cycles"].append(cyc)

            (args.output_dir / "board_report_dyn.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                "CYCLE_DONE "
                + json.dumps(
                    {
                        "cycle": cycle,
                        "tokens": [
                            cyc["steps"][0]["output_token"],
                            cyc["steps"][1]["output_token"],
                            cyc["steps"][2]["output_token"],
                            cyc["steps"][3]["output_token"],
                        ],
                        "negative_token": neg_token,
                        "negative_diff_max": float(neg_logits_diff.max()),
                        "cycle_wall_ms": cyc["cycle_wall_ms"],
                        "snap_after_negative": cyc["snapshots"]["after_negative"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

        unload_info = unload_dyn_model(model)
        model = None
        report["timings_lifecycle_ms"]["unload_dyn"] = unload_info
        report["model_unload_count"] = 1
        report["snapshots_lifecycle"]["after_unload"] = npu_snapshot()
    finally:
        if model is not None:
            try:
                unload_dyn_model(model)
            except Exception:
                pass
        try:
            acl.rt.reset_device(0)
        except Exception:
            pass
        try:
            acl.finalize()
        except Exception:
            pass

    report["completed_at_utc"] = utc_now()
    (args.output_dir / "board_report_dyn.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        "BOARD_DYN_KV_DECODE_OK",
        json.dumps({"cycles": len(report["cycles"]), "output_dir": str(args.output_dir)}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
