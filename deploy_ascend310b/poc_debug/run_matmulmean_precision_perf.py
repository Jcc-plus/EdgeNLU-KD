#!/usr/bin/env python3
"""Step-6 board precision + performance runner (Dump OFF) for static S64 OM.

Adapted from the verified Step-5 pyACL runner.  Loads one static-S64 .om,
performs N repeated correctness executions with byte-for-byte input readback,
output metadata / finiteness checks and run-to-run stability, then times
warmup + iters executions with Dump disabled (no acl.mdl.init_dump call).
"""
from __future__ import annotations

import argparse
import hashlib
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
MODEL_INPUT_NAMES = ("input_ids", "cos", "sin", "attention_mask", "past_k", "past_v", "last_idx")
MODEL_OUTPUT_NAMES = ("logits", "new_k", "new_v")
EXPECTED_OUT_SHAPES = {"logits": (1, 151936), "new_k": (2, 2, 64, 64), "new_v": (2, 2, 64, 64)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check(ret: int, op: str) -> None:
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (rank - lo)) + ordered[hi] * (rank - lo)


def alloc_dataset(sizes: list[int]) -> tuple[Any, list[tuple[int, int]]]:
    ds = acl.mdl.create_dataset()
    allocs: list[tuple[int, int]] = []
    for i, size in enumerate(sizes):
        ptr = unpack(acl.rt.malloc(int(size), ACL_MEM_MALLOC_HUGE_FIRST), f"malloc[{i}]")
        buf = acl.create_data_buffer(ptr, int(size))
        unpack(acl.mdl.add_dataset_buffer(ds, buf), f"add_dataset_buffer[{i}]")
        allocs.append((ptr, int(size)))
    return ds, allocs


def free_dataset(ds: Any, allocs: list[tuple[int, int]]) -> None:
    if ds is None:
        return
    num = acl.mdl.get_dataset_num_buffers(ds)
    for i in range(num):
        buf = acl.mdl.get_dataset_buffer(ds, i)
        acl.destroy_data_buffer(buf)
    acl.mdl.destroy_dataset(ds)
    for ptr, _ in allocs:
        acl.rt.free(ptr)


def parse_dtype(val: Any) -> int | None:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], int):
        val = val[0]
    return int(val) if isinstance(val, (int, np.integer)) else None


def parse_dims(val: Any) -> list[int] | None:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], int):
        val = val[0]
    if isinstance(val, dict):
        return [int(x) for x in val.get("dims", [])]
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    return None


def find_output_indices(desc: Any, n_out: int) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for i in range(n_out):
        raw_name = str(acl.mdl.get_output_name_by_index(desc, i))
        for target in MODEL_OUTPUT_NAMES:
            if target not in mapping and (
                raw_name == target or raw_name.endswith(f":{target}") or target in raw_name
            ):
                mapping[target] = i
    if len(mapping) != len(MODEL_OUTPUT_NAMES):
        mapping = {name: idx for idx, name in enumerate(MODEL_OUTPUT_NAMES)}
    return mapping


def metrics_vs_ref(actual: np.ndarray, ref: np.ndarray, is_logits: bool = False) -> dict[str, Any]:
    a = actual.astype(np.float32)
    r = ref.astype(np.float32)
    d = np.abs(a - r)
    out: dict[str, Any] = {
        "finite": bool(np.isfinite(a).all()),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rmse": float(np.sqrt(np.mean((a - r) ** 2))),
        "exact_equal": bool(np.array_equal(actual, ref)),
    }
    if is_logits:
        out["npu_argmax"] = int(np.argmax(a.reshape(-1)))
        out["ref_argmax"] = int(np.argmax(r.reshape(-1)))
        out["argmax_match"] = out["npu_argmax"] == out["ref_argmax"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--om-path", type=Path, required=True)
    ap.add_argument("--ref-npz", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref = np.load(args.ref_npz)

    report: dict[str, Any] = {
        "schema_version": 1,
        "label": args.label,
        "generated_at_utc": utc_now(),
        "om_path": str(args.om_path),
        "om_bytes": args.om_path.stat().st_size,
        "om_sha256": sha256_file(args.om_path),
        "ref_npz": str(args.ref_npz),
        "dump_enabled": False,
        "runs": args.runs,
        "warmup": args.warmup,
        "iters": args.iters,
    }

    check(acl.init(), "acl.init")
    check(acl.rt.set_device(0), "acl.rt.set_device")
    model_id = desc = in_ds = out_ds = None
    in_allocs: list[tuple[int, int]] = []
    out_allocs: list[tuple[int, int]] = []
    try:
        report["mem_before_load"] = npu_snapshot()
        model_id = unpack(acl.mdl.load_from_file(str(args.om_path)), "load_from_file")
        desc = acl.mdl.create_desc()
        check(acl.mdl.get_desc(desc, model_id), "get_desc")
        n_in = acl.mdl.get_num_inputs(desc)
        n_out = acl.mdl.get_num_outputs(desc)

        in_metas = []
        in_idx: dict[str, int] = {}
        for i in range(n_in):
            name = str(acl.mdl.get_input_name_by_index(desc, i))
            in_idx[name] = i
            in_metas.append(
                {
                    "index": i,
                    "name": name,
                    "size_bytes": int(acl.mdl.get_input_size_by_index(desc, i)),
                    "acl_dims": parse_dims(acl.mdl.get_input_dims(desc, i)),
                    "acl_data_type": parse_dtype(acl.mdl.get_input_data_type(desc, i)),
                }
            )
        out_metas = []
        out_idx: dict[str, int] = {}
        for i in range(n_out):
            name = str(acl.mdl.get_output_name_by_index(desc, i))
            out_idx[name] = i
            out_metas.append(
                {
                    "index": i,
                    "name": name,
                    "size_bytes": int(acl.mdl.get_output_size_by_index(desc, i)),
                    "acl_dims": parse_dims(acl.mdl.get_output_dims(desc, i)),
                    "acl_data_type": parse_dtype(acl.mdl.get_output_data_type(desc, i)),
                }
            )
        report["input_meta"] = in_metas
        report["output_meta"] = out_metas
        report["output_name_to_index"] = out_idx
        report["input_name_to_index"] = in_idx

        out_name_map: dict[str, int] = {}
        for target in MODEL_OUTPUT_NAMES:
            for i, meta in enumerate(out_metas):
                raw = meta["name"]
                if raw == target or raw.endswith(f":{target}") or target in raw:
                    out_name_map[target] = i
                    break
        if len(out_name_map) != len(MODEL_OUTPUT_NAMES):
            raise RuntimeError(f"cannot map outputs: {out_name_map} from {out_metas}")

        in_sizes = [m["size_bytes"] for m in in_metas]
        out_sizes = [m["size_bytes"] for m in out_metas]
        in_ds, in_allocs = alloc_dataset(in_sizes)
        out_ds, out_allocs = alloc_dataset(out_sizes)
        report["mem_after_load"] = npu_snapshot()

        # Prepare H2D input arrays once (kept alive through each H2D memcpy).
        input_arrays = {name: np.ascontiguousarray(ref[name]) for name in MODEL_INPUT_NAMES}

        run_outputs: dict[str, np.ndarray] = {}
        run_records = []
        for run in range(args.runs):
            for name in MODEL_INPUT_NAMES:
                arr = input_arrays[name]
                idx = in_idx[name]
                ptr, cap = in_allocs[idx]
                if arr.nbytes != cap:
                    raise RuntimeError(f"input {name}: nbytes={arr.nbytes} != cap={cap}")
                check(acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE), f"H2D {name}")
            readback = {}
            for name in MODEL_INPUT_NAMES:
                arr = input_arrays[name]
                idx = in_idx[name]
                ptr, cap = in_allocs[idx]
                host = np.empty(cap, dtype=np.uint8)
                check(acl.rt.memcpy(host.ctypes.data, cap, ptr, cap, ACL_MEMCPY_DEVICE_TO_HOST), f"readback {name}")
                exp = np.frombuffer(arr.tobytes(), dtype=np.uint8)
                readback[name] = {
                    "nbytes": int(arr.nbytes),
                    "acl_size_bytes": int(cap),
                    "mismatch_bytes": int(np.count_nonzero(host != exp)),
                }
            t0 = time.perf_counter()
            check(acl.mdl.execute(model_id, in_ds, out_ds), f"correctness execute run{run}")
            ms = (time.perf_counter() - t0) * 1000.0
            outs = {}
            out_checks = {}
            for name in MODEL_OUTPUT_NAMES:
                idx = out_name_map[name]
                ptr, cap = out_allocs[idx]
                shape = EXPECTED_OUT_SHAPES[name]
                nbytes = int(np.prod(shape)) * 2
                if nbytes != cap:
                    raise RuntimeError(f"output {name}: nbytes={nbytes} != cap={cap}")
                host = np.empty(shape, dtype=np.float16)
                check(acl.rt.memcpy(host.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST), f"D2H {name}")
                outs[name] = host
                run_outputs[f"run{run}_{name}"] = host
                meta = out_metas[idx]
                out_checks[name] = {
                    "acl_output_index": idx,
                    "acl_output_name": meta["name"],
                    "acl_size_bytes": int(cap),
                    "acl_dims": meta["acl_dims"],
                    "acl_data_type": meta["acl_data_type"],
                    "expected_shape": [int(x) for x in shape],
                    "nbytes": nbytes,
                    "size_matches": nbytes == cap,
                    "finite": bool(np.isfinite(host).all()),
                    "dtype": str(host.dtype),
                }
            rec = {
                "run": run,
                "execute_ms": round(ms, 3),
                "input_readback": readback,
                "input_readback_all_match": all(v["mismatch_bytes"] == 0 for v in readback.values()),
                "output_checks": out_checks,
                "vs_ref_ort_original": {
                    "logits": metrics_vs_ref(outs["logits"], ref["ref_logits"], is_logits=True),
                    "new_k": metrics_vs_ref(outs["new_k"], ref["ref_new_k"]),
                    "new_v": metrics_vs_ref(outs["new_v"], ref["ref_new_v"]),
                },
            }
            run_records.append(rec)
        report["correctness_runs"] = run_records

        # Run-to-run stability.
        stability = {}
        for name in MODEL_OUTPUT_NAMES:
            base = run_outputs[f"run0_{name}"]
            diffs = []
            for run in range(1, args.runs):
                other = run_outputs[f"run{run}_{name}"]
                diffs.append(float(np.abs(base.astype(np.float32) - other.astype(np.float32)).max()))
            stability[name] = {
                "max_abs_diff_vs_run0": diffs,
                "all_runs_bit_equal": all(bool(np.array_equal(base, run_outputs[f"run{run}_{name}"])) for run in range(1, args.runs)),
            }
        report["stability"] = stability
        np.savez(args.output_dir / f"{args.label}_outputs.npz", **run_outputs)

        # Dump-off timing protocol: same warmup / iters as old baseline.
        for _ in range(args.warmup):
            check(acl.mdl.execute(model_id, in_ds, out_ds), "warmup execute")
        times_ms: list[float] = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            check(acl.mdl.execute(model_id, in_ds, out_ds), "timed execute")
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = percentile(times_ms, 50.0)
        p95 = percentile(times_ms, 95.0)
        report["performance"] = {
            "warmup": args.warmup,
            "iters": args.iters,
            "execute_ms_mean": round(statistics.mean(times_ms), 3),
            "execute_ms_p50": round(p50, 3),
            "execute_ms_p95": round(p95, 3),
            "execute_ms_min": round(min(times_ms), 3),
            "execute_ms_max": round(max(times_ms), 3),
            "timed_runs_ms": [round(x, 3) for x in times_ms],
            "npu_after": npu_snapshot(),
        }
        report["outputs_npz"] = str(args.output_dir / f"{args.label}_outputs.npz")
        (args.output_dir / f"{args.label}_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{args.label.upper()}_OK", json.dumps({
            "om_bytes": report["om_bytes"],
            "mem_before_load": report["mem_before_load"],
            "mem_after_load": report["mem_after_load"],
            "run0_logits": run_records[0]["vs_ref_ort_original"]["logits"],
            "run0_new_k_max_abs": run_records[0]["vs_ref_ort_original"]["new_k"]["max_abs"],
            "run0_new_v_max_abs": run_records[0]["vs_ref_ort_original"]["new_v"]["max_abs"],
            "stability": stability,
            "performance": report["performance"],
        }, ensure_ascii=False), flush=True)
    finally:
        free_dataset(in_ds, in_allocs)
        free_dataset(out_ds, out_allocs)
        if desc is not None:
            acl.mdl.destroy_desc(desc)
        if model_id is not None:
            acl.mdl.unload(model_id)
        acl.rt.reset_device(0)
        acl.finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())