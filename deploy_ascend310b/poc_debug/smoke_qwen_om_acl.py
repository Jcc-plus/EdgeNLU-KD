"""Validate and time Qwen2.5 static-KV or dynamic-dims .om models on Ascend 310B4 via pyACL."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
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
    "input_ids",
    "cos",
    "sin",
    "attention_mask",
    "past_k",
    "past_v",
    "last_idx",
)
MODEL_OUTPUT_NAMES = ("logits", "new_k", "new_v")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def _check(ret: int, op: str) -> None:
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


def _npu_snapshot() -> dict[str, Any]:
    free_b, total_b, ret = acl.rt.get_mem_info(ACL_DDR_MEM)
    _check(ret, "acl.rt.get_mem_info")
    snap: dict[str, Any] = {
        "acl_ddr_free_mb": round(free_b / 1048576.0, 2),
        "acl_ddr_total_mb": round(total_b / 1048576.0, 2),
    }
    proc = subprocess.run(["npu-smi", "info"], check=False, capture_output=True, text=True)
    if proc.returncode == 0:
        m1 = re.search(
            r"\|\s*0\s+310B4\s*\|\s*(\w+)\s*\|\s*([0-9.]+|N/A)\s+([0-9.]+|N/A)", proc.stdout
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


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (rank - lo)) + ordered[hi] * (rank - lo)


def build_dynamic_dims_payload(seq_len: int, num_layers: int, max_kv_len: int) -> dict[str, Any]:
    """Return CANN 7.0.RC1 verified 23-element flattened aclmdlIODims dict.

    Order matches all 7 graph inputs:
      1. input_ids:      [1, S]
      2. cos:            [1, 1, S, 64]
      3. sin:            [1, 1, S, 64]
      4. attention_mask: [1, 1, S, max_kv_len + S]
      5. past_k:         [num_layers, 2, max_kv_len, 64]
      6. past_v:         [num_layers, 2, max_kv_len, 64]
      7. last_idx:       [1]
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    dims = [
        1,
        seq_len,
        1,
        1,
        seq_len,
        64,
        1,
        1,
        seq_len,
        64,
        1,
        1,
        seq_len,
        max_kv_len + seq_len,
        num_layers,
        2,
        max_kv_len,
        64,
        num_layers,
        2,
        max_kv_len,
        64,
        1,
    ]
    return {"dims": dims, "dimCount": len(dims)}


def _alloc_dataset(num_buffers: int, sizes: list[int]) -> tuple[Any, list[tuple[int, int]]]:
    ds = acl.mdl.create_dataset()
    allocs: list[tuple[int, int]] = []
    for i in range(num_buffers):
        size = int(sizes[i])
        ptr = _unpack(acl.rt.malloc(size, ACL_MEM_MALLOC_HUGE_FIRST), f"malloc[{i}]")
        buf = acl.create_data_buffer(ptr, size)
        _unpack(acl.mdl.add_dataset_buffer(ds, buf), f"add_dataset_buffer[{i}]")
        allocs.append((ptr, size))
    return ds, allocs


def _free_dataset(ds: Any, allocs: list[tuple[int, int]]) -> None:
    if ds is None:
        return
    num = acl.mdl.get_dataset_num_buffers(ds)
    for i in range(num):
        buf = acl.mdl.get_dataset_buffer(ds, i)
        acl.destroy_data_buffer(buf)
    acl.mdl.destroy_dataset(ds)
    for ptr, _ in allocs:
        acl.rt.free(ptr)


def _find_output_indices(desc: Any, n_out: int) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for i in range(n_out):
        raw_name = str(acl.mdl.get_output_name_by_index(desc, i))
        for target in MODEL_OUTPUT_NAMES:
            if raw_name == target or raw_name.endswith(f":{target}") or target in raw_name:
                if target not in mapping:
                    mapping[target] = i
    if len(mapping) != len(MODEL_OUTPUT_NAMES):
        # Fall back to positional order if ATC stripped names unexpectedly.
        mapping = {name: idx for idx, name in enumerate(MODEL_OUTPUT_NAMES)}
    return mapping


def _find_input_indices(desc: Any, n_in: int) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for i in range(n_in):
        name = str(acl.mdl.get_input_name_by_index(desc, i))
        mapping[name] = i
    return mapping


def _compare(ref: np.ndarray, actual: np.ndarray, is_logits: bool) -> dict[str, Any]:
    r = ref.astype(np.float32)
    a = actual.astype(np.float32)
    diff = np.abs(r - a)
    res: dict[str, Any] = {
        "finite": bool(np.isfinite(a).all()),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
    }
    if is_logits:
        r_top = int(np.argmax(r.reshape(-1)))
        a_top = int(np.argmax(a.reshape(-1)))
        res["ref_argmax"] = r_top
        res["npu_argmax"] = a_top
        res["argmax_match"] = r_top == a_top
    return res


def _readback_inputs(
    in_allocs: list[tuple[int, int]],
    in_idx_map: dict[str, int],
    data: Any,
) -> dict[str, Any]:
    """Copy every uploaded device input back and compare byte-for-byte to the source."""
    inputs: dict[str, Any] = {}
    for name in MODEL_INPUT_NAMES:
        expected = np.ascontiguousarray(data[name])
        idx = in_idx_map[name]
        ptr, _cap = in_allocs[idx]
        nbytes = int(expected.nbytes)
        host = np.empty(nbytes, dtype=np.uint8)
        _check(
            acl.rt.memcpy(host.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
            f"D2H readback {name}",
        )
        expected_u8 = np.frombuffer(expected.tobytes(), dtype=np.uint8)
        mismatch = int(np.count_nonzero(host != expected_u8))
        inputs[name] = {
            "shape": [int(x) for x in expected.shape],
            "dtype": str(expected.dtype),
            "nbytes": nbytes,
            "mismatch_bytes": mismatch,
        }
    return {
        "all_match": all(v["mismatch_bytes"] == 0 for v in inputs.values()),
        "inputs": inputs,
    }


def _describe_outputs(desc: Any, n_out: int, out_sizes: list[int]) -> list[dict[str, Any]]:
    """Record what pyACL reports for each model output (name, order, dtype, dims, bytes)."""
    infos: list[dict[str, Any]] = []
    for i in range(n_out):
        entry: dict[str, Any] = {
            "index": i,
            "name": str(acl.mdl.get_output_name_by_index(desc, i)),
            "size_bytes": int(out_sizes[i]),
        }
        try:
            dt = acl.mdl.get_output_data_type(desc, i)
            if isinstance(dt, tuple) and len(dt) == 2 and isinstance(dt[1], int):
                dt = dt[0]
            entry["acl_data_type"] = int(dt) if isinstance(dt, (int, np.integer)) else str(dt)
        except Exception as exc:  # pragma: no cover - board API detail
            entry["acl_data_type"] = f"unavailable: {exc}"
        try:
            dm = acl.mdl.get_output_dims(desc, i)
            if isinstance(dm, tuple) and len(dm) == 2 and isinstance(dm[1], int):
                dm = dm[0]
            if isinstance(dm, dict):
                entry["acl_dims"] = [int(x) for x in dm.get("dims", [])]
            else:
                entry["acl_dims"] = str(dm)
        except Exception as exc:  # pragma: no cover - board API detail
            entry["acl_dims"] = f"unavailable: {exc}"
        infos.append(entry)
    return infos


def _run_case(
    *,
    model_id: int,
    desc: Any,
    in_ds: Any,
    in_allocs: list[tuple[int, int]],
    out_ds: Any,
    out_allocs: list[tuple[int, int]],
    in_idx_map: dict[str, int],
    out_idx_map: dict[str, int],
    ref_npz: Path,
    seq_len: int,
    num_layers: int,
    max_kv_len: int,
    dynamic_dims: bool,
    warmup: int,
    iters: int,
    save_outputs_npz: Path | None = None,
) -> dict[str, Any]:
    data = np.load(ref_npz)
    # Copy inputs to device.
    for name in MODEL_INPUT_NAMES:
        arr = np.ascontiguousarray(data[name])
        idx = in_idx_map[name]
        ptr, cap = in_allocs[idx]
        if arr.nbytes > cap:
            raise RuntimeError(f"Input {name} size {arr.nbytes} exceeds buffer capacity {cap}")
        # Pass arr.ctypes.data (not bytes_to_ptr(arr.tobytes())): the temporary
        # bytes object would be freed before memcpy runs, leaving a dangling ptr.
        # `arr` stays alive until the synchronous memcpy below completes.
        _check(
            acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE),
            f"H2D {name}",
        )

    input_readback = _readback_inputs(in_allocs, in_idx_map, data)

    dyn_idx = in_idx_map.get(DYNAMIC_DIMS_INPUT_NAME)
    if dynamic_dims:
        if dyn_idx is None:
            raise RuntimeError(
                f"Dynamic dims input {DYNAMIC_DIMS_INPUT_NAME!r} not found in {list(in_idx_map)}"
            )
        payload = build_dynamic_dims_payload(seq_len, num_layers, max_kv_len)
        gear_count = _unpack(
            acl.mdl.get_input_dynamic_gear_count(desc, -1), "get_input_dynamic_gear_count"
        )
        gears = _unpack(
            acl.mdl.get_input_dynamic_dims(desc, -1, gear_count), "get_input_dynamic_dims"
        )
        registered_dims = [list(g["dims"]) for g in gears]
        if payload["dims"] not in registered_dims:
            raise RuntimeError(
                f"Dynamic dims {payload['dims']} not found in registered gears: {registered_dims}"
            )
        _check(
            acl.mdl.set_input_dynamic_dims(model_id, in_ds, dyn_idx, payload),
            f"set_input_dynamic_dims(S={seq_len}, dimCount={payload['dimCount']})",
        )

    # Correctness run.
    _check(acl.mdl.execute(model_id, in_ds, out_ds), f"execute parity S={seq_len}")
    expected_out_shapes = {
        "logits": (1, int(data["ref_logits"].shape[-1])),
        "new_k": (num_layers, 2, seq_len, 64),
        "new_v": (num_layers, 2, seq_len, 64),
    }
    parity: dict[str, Any] = {}
    np_outputs: dict[str, np.ndarray] = {}
    output_checks: dict[str, Any] = {}
    for name in MODEL_OUTPUT_NAMES:
        idx = out_idx_map[name]
        ptr, cap = out_allocs[idx]
        shape = expected_out_shapes[name]
        nbytes = int(np.prod(shape)) * 2
        if nbytes > cap:
            raise RuntimeError(f"Output {name} size {nbytes} exceeds cap {cap}")
        host = np.empty(shape, dtype=np.float16)
        _check(
            acl.rt.memcpy(host.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
            f"D2H {name}",
        )
        acl_name = str(acl.mdl.get_output_name_by_index(desc, idx))
        output_checks[name] = {
            "acl_output_index": idx,
            "acl_output_name": acl_name,
            "acl_size_bytes": int(cap),
            "dtype": str(host.dtype),
            "expected_shape": [int(x) for x in shape],
            "actual_shape": [int(x) for x in host.shape],
            "nbytes": nbytes,
            "size_matches": int(cap) == nbytes,
            "name_matches": acl_name == name or acl_name.endswith(f":{name}") or name in acl_name,
        }
        np_outputs[name] = host
        parity[name] = _compare(data[f"ref_{name}"], host, is_logits=(name == "logits"))

    if save_outputs_npz is not None:
        save_outputs_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_outputs_npz, **np_outputs)

    # Warmup & timed runs.
    for _ in range(warmup):
        _check(acl.mdl.execute(model_id, in_ds, out_ds), "warmup execute")
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _check(acl.mdl.execute(model_id, in_ds, out_ds), "timed execute")
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = _percentile(times_ms, 50.0)
    p95 = _percentile(times_ms, 95.0)
    mean_ms = statistics.mean(times_ms)
    scale_24 = 24.0 / float(num_layers)
    return {
        "seq_len": seq_len,
        "input_readback": input_readback,
        "output_checks": output_checks,
        "saved_outputs_npz": str(save_outputs_npz) if save_outputs_npz is not None else None,
        "parity_vs_ort": parity,
        "warmup": warmup,
        "iters": iters,
        "execute_ms_mean": round(mean_ms, 3),
        "execute_ms_p50": round(p50, 3),
        "execute_ms_p95": round(p95, 3),
        "extrapolated_24l_ms_rough": round(p50 * scale_24, 2),
        "extrapolated_24l_tok_s_rough": round((seq_len * 1000.0) / (p50 * scale_24), 2),
        "npu_after_case": _npu_snapshot(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--om-path", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["static_s1", "static_s64", "dynamic_dims"], required=True
    )
    parser.add_argument("--ref-s1", type=Path)
    parser.add_argument("--ref-s64", type=Path)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--max-kv-len", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--save-outputs-npz", type=Path, default=None)
    args = parser.parse_args()
    if args.mode in ("static_s1", "dynamic_dims") and args.ref_s1 is None:
        parser.error(f"--ref-s1 is required for --mode {args.mode}")
    if args.mode == "static_s64" and args.ref_s64 is None:
        parser.error("--ref-s64 is required for --mode static_s64")

    _check(acl.init(), "acl.init")
    _check(acl.rt.set_device(0), "acl.rt.set_device")
    model_id = None
    desc = None
    in_ds = None
    out_ds = None
    in_allocs: list[tuple[int, int]] = []
    out_allocs: list[tuple[int, int]] = []
    try:
        mem_before = _npu_snapshot()
        model_id = _unpack(acl.mdl.load_from_file(str(args.om_path)), "load_from_file")
        desc = acl.mdl.create_desc()
        _check(acl.mdl.get_desc(desc, model_id), "get_desc")

        n_in = acl.mdl.get_num_inputs(desc)
        n_out = acl.mdl.get_num_outputs(desc)
        in_sizes = [acl.mdl.get_input_size_by_index(desc, i) for i in range(n_in)]
        out_sizes = [acl.mdl.get_output_size_by_index(desc, i) for i in range(n_out)]
        # Some pyACL builds return (val, ret) for add_dataset_buffer; handled in _alloc_dataset.
        in_idx_map = _find_input_indices(desc, n_in)
        out_idx_map = _find_output_indices(desc, n_out)
        in_ds, in_allocs = _alloc_dataset(n_in, in_sizes)
        out_ds, out_allocs = _alloc_dataset(n_out, out_sizes)
        mem_loaded = _npu_snapshot()

        cases: dict[str, Any] = {}
        if args.mode in ("static_s1", "dynamic_dims") and args.ref_s1 is not None:
            cases["s1"] = _run_case(
                model_id=model_id,
                desc=desc,
                in_ds=in_ds,
                in_allocs=in_allocs,
                out_ds=out_ds,
                out_allocs=out_allocs,
                in_idx_map=in_idx_map,
                out_idx_map=out_idx_map,
                ref_npz=args.ref_s1,
                seq_len=1,
                num_layers=args.num_layers,
                max_kv_len=args.max_kv_len,
                dynamic_dims=(args.mode == "dynamic_dims"),
                warmup=args.warmup,
                iters=args.iters,
                save_outputs_npz=args.save_outputs_npz,
            )
        if args.mode in ("static_s64", "dynamic_dims") and args.ref_s64 is not None:
            cases["s64"] = _run_case(
                model_id=model_id,
                desc=desc,
                in_ds=in_ds,
                in_allocs=in_allocs,
                out_ds=out_ds,
                out_allocs=out_allocs,
                in_idx_map=in_idx_map,
                out_idx_map=out_idx_map,
                ref_npz=args.ref_s64,
                seq_len=64,
                num_layers=args.num_layers,
                max_kv_len=args.max_kv_len,
                dynamic_dims=(args.mode == "dynamic_dims"),
                warmup=args.warmup,
                iters=args.iters,
                save_outputs_npz=args.save_outputs_npz,
            )

        report = {
            "schema_version": 1,
            "generated_at_utc": _utc_now(),
            "om_path": str(args.om_path),
            "om_bytes": args.om_path.stat().st_size,
            "mode": args.mode,
            "input_names": list(in_idx_map.keys()),
            "output_names": [str(acl.mdl.get_output_name_by_index(desc, i)) for i in range(n_out)],
            "output_index_map": out_idx_map,
            "output_layout": _describe_outputs(desc, n_out, out_sizes),
            "mem_before_load": mem_before,
            "mem_after_load": mem_loaded,
            "cases": cases,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print("QWEN_OM_POC " + json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        _free_dataset(in_ds, in_allocs)
        _free_dataset(out_ds, out_allocs)
        if desc is not None:
            acl.mdl.destroy_desc(desc)
        if model_id is not None:
            acl.mdl.unload(model_id)
        acl.rt.reset_device(0)
        acl.finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
