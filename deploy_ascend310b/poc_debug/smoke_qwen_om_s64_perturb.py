"""Run Qwen2.5 static-S64 OM on a list of perturbed-input cases, repeated N times per case."""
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
    return datetime.now(timezone.utc).isoformat()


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


def _find_input_indices(desc: Any, n_in: int) -> dict[str, int]:
    return {str(acl.mdl.get_input_name_by_index(desc, i)): i for i in range(n_in)}


def _find_output_indices(desc: Any, n_out: int) -> dict[str, int]:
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


def _readback_inputs(
    in_allocs: list[tuple[int, int]],
    in_idx_map: dict[str, int],
    data: Any,
) -> dict[str, Any]:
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
    return {"all_match": all(v["mismatch_bytes"] == 0 for v in inputs.values()), "inputs": inputs}


def _describe_outputs(desc: Any, n_out: int, out_sizes: list[int]) -> list[dict[str, Any]]:
    infos = []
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
        except Exception as exc:
            entry["acl_data_type"] = f"unavailable: {exc}"
        try:
            dm = acl.mdl.get_output_dims(desc, i)
            if isinstance(dm, tuple) and len(dm) == 2 and isinstance(dm[1], int):
                dm = dm[0]
            entry["acl_dims"] = [int(x) for x in dm["dims"]] if isinstance(dm, dict) else str(dm)
        except Exception as exc:
            entry["acl_dims"] = f"unavailable: {exc}"
        infos.append(entry)
    return infos


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--om-path", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    case_ids = [c["case_id"] for c in manifest["cases"]]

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
        in_sizes = [acl.mdl.get_input_size_by_index(desc, i) for i in range(n_in)]
        out_sizes = [acl.mdl.get_output_size_by_index(desc, i) for i in range(n_out)]
        in_idx_map = _find_input_indices(desc, n_in)
        out_idx_map = _find_output_indices(desc, n_out)
        in_ds, in_allocs = _alloc_dataset(n_in, in_sizes)
        out_ds, out_allocs = _alloc_dataset(n_out, out_sizes)
        output_layout = _describe_outputs(desc, n_out, out_sizes)

        expected_out_shapes = {
            "logits": (1, 151936),
            "new_k": (args.num_layers, 2, args.seq_len, 64),
            "new_v": (args.num_layers, 2, args.seq_len, 64),
        }

        report: dict[str, Any] = {
            "schema_version": 1,
            "generated_at_utc": _utc_now(),
            "om_path": str(args.om_path),
            "om_bytes": args.om_path.stat().st_size,
            "om_sha256": _sha256_file(args.om_path),
            "input_names": list(in_idx_map.keys()),
            "output_names": [str(acl.mdl.get_output_name_by_index(desc, i)) for i in range(n_out)],
            "output_index_map": out_idx_map,
            "output_layout": output_layout,
            "runs_per_case": args.runs,
            "cases": {},
        }

        for case_id in case_ids:
            case_path = args.manifest.parent / "cases" / f"{case_id}.npz"
            data = np.load(case_path)
            # H2D
            for name in MODEL_INPUT_NAMES:
                arr = np.ascontiguousarray(data[name])
                idx = in_idx_map[name]
                ptr, cap = in_allocs[idx]
                if arr.nbytes > cap:
                    raise RuntimeError(f"{case_id}: input {name} size {arr.nbytes} > cap {cap}")
                _check(
                    acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE),
                    f"{case_id} H2D {name}",
                )
            readback = _readback_inputs(in_allocs, in_idx_map, data)
            if not readback["all_match"]:
                raise RuntimeError(f"{case_id}: input readback mismatch: {readback}")

            np_outputs: dict[str, np.ndarray] = {}
            run_records = []
            for run in range(args.runs):
                t0 = time.perf_counter()
                _check(acl.mdl.execute(model_id, in_ds, out_ds), f"{case_id} execute run{run}")
                ms = (time.perf_counter() - t0) * 1000.0
                out_map = {}
                for name in MODEL_OUTPUT_NAMES:
                    idx = out_idx_map[name]
                    ptr, cap = out_allocs[idx]
                    shape = expected_out_shapes[name]
                    nbytes = int(np.prod(shape)) * 2
                    if nbytes > cap:
                        raise RuntimeError(f"{case_id}: output {name} size {nbytes} > cap {cap}")
                    host = np.empty(shape, dtype=np.float16)
                    _check(
                        acl.rt.memcpy(host.ctypes.data, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST),
                        f"{case_id} D2H {name} run{run}",
                    )
                    np_outputs[f"run{run}_{name}"] = host
                    out_map[name] = host
                run_records.append(
                    {
                        "run": run,
                        "execute_ms": round(ms, 3),
                        "finite": {n: bool(np.isfinite(out_map[n]).all()) for n in MODEL_OUTPUT_NAMES},
                    }
                )

            np.savez(args.output_dir / f"{case_id}_outputs.npz", **np_outputs)

            # Stability across runs
            stability: dict[str, Any] = {}
            for name in MODEL_OUTPUT_NAMES:
                base = np_outputs[f"run0_{name}"]
                diffs = []
                for run in range(1, args.runs):
                    other = np_outputs[f"run{run}_{name}"]
                    diffs.append(float(np.abs(base.astype(np.float32) - other.astype(np.float32)).max()))
                stability[name] = {
                    "max_abs_diff_vs_run0": diffs,
                    "all_runs_bit_equal": all(bool(np.array_equal(base, np_outputs[f"run{run}_{name}"])) for run in range(1, args.runs)),
                }

            checks: dict[str, Any] = {}
            for name in MODEL_OUTPUT_NAMES:
                idx = out_idx_map[name]
                shape = expected_out_shapes[name]
                nbytes = int(np.prod(shape)) * 2
                acl_name = str(acl.mdl.get_output_name_by_index(desc, idx))
                checks[name] = {
                    "acl_output_index": idx,
                    "acl_output_name": acl_name,
                    "acl_size_bytes": int(out_allocs[idx][1]),
                    "dtype": str(np_outputs[f"run0_{name}"].dtype),
                    "expected_shape": [int(x) for x in shape],
                    "actual_shape": [int(x) for x in np_outputs[f"run0_{name}"].shape],
                    "nbytes": nbytes,
                    "size_matches": int(out_allocs[idx][1]) == nbytes,
                    "name_matches": acl_name == name or acl_name.endswith(f":{name}") or name in acl_name,
                }

            report["cases"][case_id] = {
                "case_npz": str(case_path),
                "input_readback": readback,
                "output_checks": checks,
                "runs": run_records,
                "stability": stability,
                "saved_outputs_npz": str(args.output_dir / f"{case_id}_outputs.npz"),
            }
            print(f"CASE {case_id} readback={readback['all_match']} "
                  f"ms={[r['execute_ms'] for r in run_records]} "
                  f"stable={[stability[n]['all_runs_bit_equal'] for n in MODEL_OUTPUT_NAMES]}", flush=True)

        (args.output_dir / "board_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("PERTURB_DONE", len(case_ids), flush=True)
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