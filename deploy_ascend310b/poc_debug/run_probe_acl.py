"""Generic minimal pyACL runner for RMSNorm probe OMs.

Implements safe H2D (arr.ctypes.data with array alive during synchronous memcpy),
byte-for-byte D2H input readback, output metadata checks, repeated runs and
per-run output archiving.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import acl
import numpy as np

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

# acl_base.h ACL data types
ACL_DTYPE_MAP = {
    0: np.dtype("float32"),
    1: np.dtype("float16"),
    3: np.dtype("int32"),
    9: np.dtype("int64"),
    11: np.dtype("float64"),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _alloc_dataset(sizes: list[int]) -> tuple[Any, list[tuple[int, int]]]:
    ds = acl.mdl.create_dataset()
    allocs: list[tuple[int, int]] = []
    for i, size in enumerate(sizes):
        ptr = _unpack(acl.rt.malloc(int(size), ACL_MEM_MALLOC_HUGE_FIRST), f"malloc[{i}]")
        buf = acl.create_data_buffer(ptr, int(size))
        _unpack(acl.mdl.add_dataset_buffer(ds, buf), f"add_dataset_buffer[{i}]")
        allocs.append((ptr, int(size)))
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


def _parse_dims(dm: Any) -> list[int] | None:
    if isinstance(dm, tuple) and len(dm) == 2 and isinstance(dm[1], int):
        dm = dm[0]
    if isinstance(dm, dict):
        return [int(x) for x in dm.get("dims", [])]
    if isinstance(dm, (list, tuple)):
        return [int(x) for x in dm]
    return None


def _parse_dtype(dt: Any) -> int | None:
    if isinstance(dt, tuple) and len(dt) == 2 and isinstance(dt[1], int):
        dt = dt[0]
    if isinstance(dt, (int, np.integer)):
        return int(dt)
    return None


def _input_meta(desc: Any, i: int) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "index": i,
        "name": str(acl.mdl.get_input_name_by_index(desc, i)),
        "size_bytes": int(acl.mdl.get_input_size_by_index(desc, i)),
    }
    try:
        meta["acl_dims"] = _parse_dims(acl.mdl.get_input_dims(desc, i))
    except Exception as exc:
        meta["acl_dims"] = f"unavailable: {exc}"
    try:
        meta["acl_data_type"] = _parse_dtype(acl.mdl.get_input_data_type(desc, i))
    except Exception as exc:
        meta["acl_data_type"] = f"unavailable: {exc}"
    return meta


def _output_meta(desc: Any, i: int) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "index": i,
        "name": str(acl.mdl.get_output_name_by_index(desc, i)),
        "size_bytes": int(acl.mdl.get_output_size_by_index(desc, i)),
    }
    try:
        meta["acl_dims"] = _parse_dims(acl.mdl.get_output_dims(desc, i))
    except Exception as exc:
        meta["acl_dims"] = f"unavailable: {exc}"
    try:
        meta["acl_data_type"] = _parse_dtype(acl.mdl.get_output_data_type(desc, i))
    except Exception as exc:
        meta["acl_data_type"] = f"unavailable: {exc}"
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--om-path", type=Path, required=True)
    ap.add_argument("--case", action="append", required=True, help="name=path/to/input.npz")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for spec in args.case:
        name, path = spec.split("=", 1)
        cases.append((name, Path(path)))

    _check(acl.init(), "acl.init")
    _check(acl.rt.set_device(0), "acl.rt.set_device")
    model_id = None
    desc = None
    in_ds = None
    out_ds = None
    in_allocs: list[tuple[int, int]] = []
    out_allocs: list[tuple[int, int]] = []
    try:
        model_id = _unpack(acl.mdl.load_from_file(str(args.om_path)), "load_from_file")
        desc = acl.mdl.create_desc()
        _check(acl.mdl.get_desc(desc, model_id), "get_desc")
        n_in = acl.mdl.get_num_inputs(desc)
        n_out = acl.mdl.get_num_outputs(desc)
        in_metas = [_input_meta(desc, i) for i in range(n_in)]
        out_metas = [_output_meta(desc, i) for i in range(n_out)]
        in_name_to_idx = {m["name"]: m["index"] for m in in_metas}
        in_sizes = [m["size_bytes"] for m in in_metas]
        out_sizes = [m["size_bytes"] for m in out_metas]
        in_ds, in_allocs = _alloc_dataset(in_sizes)
        out_ds, out_allocs = _alloc_dataset(out_sizes)

        report: dict[str, Any] = {
            "schema_version": 1,
            "generated_at_utc": _utc_now(),
            "om_path": str(args.om_path),
            "om_bytes": args.om_path.stat().st_size,
            "om_sha256": _sha256_file(args.om_path),
            "input_meta": in_metas,
            "output_meta": out_metas,
            "runs_per_case": args.runs,
            "cases": {},
        }

        for case_name, case_path in cases:
            data = np.load(case_path)
            in_checks: dict[str, Any] = {}
            for m in in_metas:
                name = m["name"]
                if name not in data:
                    raise RuntimeError(f"{case_name}: missing input {name!r} in {case_path}")
                arr = np.ascontiguousarray(data[name])
                idx = m["index"]
                ptr, cap = in_allocs[idx]
                if arr.nbytes != cap:
                    raise RuntimeError(
                        f"{case_name}: input {name} nbytes={arr.nbytes} != acl buffer size={cap}"
                    )
                _check(
                    acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE),
                    f"{case_name} H2D {name}",
                )
                in_checks[name] = {
                    "shape": [int(x) for x in arr.shape],
                    "dtype": str(arr.dtype),
                    "nbytes": int(arr.nbytes),
                    "acl_size_bytes": int(cap),
                    "size_matches": int(arr.nbytes) == int(cap),
                    "acl_data_type": m.get("acl_data_type"),
                    "acl_dims": m.get("acl_dims"),
                }
            # Byte-for-byte device readback
            for m in in_metas:
                name = m["name"]
                arr = np.ascontiguousarray(data[name])
                ptr, cap = in_allocs[m["index"]]
                host = np.empty(cap, dtype=np.uint8)
                _check(
                    acl.rt.memcpy(host.ctypes.data, cap, ptr, cap, ACL_MEMCPY_DEVICE_TO_HOST),
                    f"{case_name} D2H readback {name}",
                )
                expected_u8 = np.frombuffer(arr.tobytes(), dtype=np.uint8)
                mismatch = int(np.count_nonzero(host != expected_u8))
                in_checks[name]["mismatch_bytes"] = mismatch
                in_checks[name]["readback_match"] = mismatch == 0
            readback_all = all(v["readback_match"] for v in in_checks.values())
            if not readback_all:
                raise RuntimeError(f"{case_name}: input readback mismatch {in_checks}")

            # resolve output shapes/dtypes
            out_plan: list[tuple[str, tuple[int, ...], np.dtype]] = []
            out_checks: dict[str, Any] = {}
            for m in out_metas:
                dt_int = m.get("acl_data_type")
                if not isinstance(dt_int, int) or dt_int not in ACL_DTYPE_MAP:
                    raise RuntimeError(f"{case_name}: unsupported acl data type {dt_int} for {m['name']}")
                dtype = ACL_DTYPE_MAP[dt_int]
                dims = m.get("acl_dims")
                if not isinstance(dims, list):
                    raise RuntimeError(f"{case_name}: unavailable acl dims for {m['name']}: {dims}")
                nbytes = int(np.prod(dims)) * dtype.itemsize
                out_plan.append((m["name"], tuple(dims), dtype))
                out_checks[m["name"]] = {
                    "acl_output_index": m["index"],
                    "acl_output_name": m["name"],
                    "acl_size_bytes": m["size_bytes"],
                    "acl_data_type": dt_int,
                    "dtype": str(dtype),
                    "acl_dims": dims,
                    "nbytes": nbytes,
                    "size_matches": nbytes == m["size_bytes"],
                }
                if nbytes != m["size_bytes"]:
                    raise RuntimeError(
                        f"{case_name}: output {m['name']} derived nbytes={nbytes} != acl size={m['size_bytes']}"
                    )

            np_outputs: dict[str, np.ndarray] = {}
            run_records = []
            for run in range(args.runs):
                t0 = time.perf_counter()
                _check(acl.mdl.execute(model_id, in_ds, out_ds), f"{case_name} execute run{run}")
                ms = (time.perf_counter() - t0) * 1000.0
                run_out = {}
                for name, shape, dtype in out_plan:
                    idx = next(m["index"] for m in out_metas if m["name"] == name)
                    ptr, cap = out_allocs[idx]
                    host = np.empty(shape, dtype=dtype)
                    _check(
                        acl.rt.memcpy(host.ctypes.data, host.nbytes, ptr, host.nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
                        f"{case_name} D2H {name} run{run}",
                    )
                    np_outputs[f"run{run}__{name}"] = host
                    run_out[name] = host
                run_records.append(
                    {
                        "run": run,
                        "execute_ms": round(ms, 3),
                        "finite": {n: bool(np.isfinite(run_out[n]).all()) for n in run_out},
                    }
                )
            np.savez(args.output_dir / f"{case_name}_outputs.npz", **np_outputs)

            stability: dict[str, Any] = {}
            for name in [p[0] for p in out_plan]:
                base = np_outputs[f"run0__{name}"]
                diffs = []
                for run in range(1, args.runs):
                    other = np_outputs[f"run{run}__{name}"]
                    diffs.append(float(np.abs(base.astype(np.float32) - other.astype(np.float32)).max()))
                stability[name] = {
                    "max_abs_diff_vs_run0": diffs,
                    "all_runs_bit_equal": all(
                        bool(np.array_equal(base, np_outputs[f"run{run}__{name}"]))
                        for run in range(1, args.runs)
                    ),
                }

            report["cases"][case_name] = {
                "input_npz": str(case_path),
                "inputs": in_checks,
                "input_readback_all_match": readback_all,
                "output_checks": out_checks,
                "runs": run_records,
                "stability": stability,
                "saved_outputs_npz": str(args.output_dir / f"{case_name}_outputs.npz"),
            }
            print(
                f"CASE {case_name} readback={readback_all} ms={[r['execute_ms'] for r in run_records]} "
                f"stable={[stability[p[0]]['all_runs_bit_equal'] for p in out_plan]}",
                flush=True,
            )

        (args.output_dir / "probe_run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("PROBE_RUN_DONE", flush=True)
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