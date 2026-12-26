"""Run original static S64 Qwen OM once with ACL targeted dump enabled.

Uses safe H2D (contiguous ndarray ctypes.data kept alive through memcpy),
byte-for-byte input readback, one execution to avoid duplicate dump files, and
verifies that the original fault (argmax mismatch and L0 V cross-row scaling)
is still present while ACL dump is active.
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
MODEL_INPUT_NAMES = ("input_ids", "cos", "sin", "attention_mask", "past_k", "past_v", "last_idx")
MODEL_OUTPUT_NAMES = ("logits", "new_k", "new_v")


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


def fit_layer0_alpha(npu_new_v: np.ndarray, ref_new_v: np.ndarray, data: np.lib.npyio.NpzFile) -> dict[str, Any]:
    """Fit V_npu - bv = alpha_t * (V_ref - bv) per token/head at Layer 0."""
    # new_v shape [2,2,64,64] fp16; bias bv [128] fp16 (head_dim*2)
    bv = np.asarray(data["bv"], dtype=np.float32) if "bv" in data else None
    if bv is None:
        # fallback: estimate bias from smallest channel? cannot; return raw error only
        d = np.abs(npu_new_v.astype(np.float32) - ref_new_v.astype(np.float32))
        return {"has_bv": False, "max_abs": float(d.max()), "mean_abs": float(d.mean())}
    bv = bv.reshape(2, 64)
    npu = npu_new_v[0].astype(np.float64)  # [2,64,64]
    ref = ref_new_v[0].astype(np.float64)
    alphas = np.zeros((2, 64), dtype=np.float64)
    resid = np.zeros((2, 64), dtype=np.float64)
    for h in range(2):
        b = bv[h].astype(np.float64)
        for t in range(64):
            r = ref[h, t] - b
            a = npu[h, t] - b
            alpha = float(np.dot(r, a) / np.dot(r, r))
            alphas[h, t] = alpha
            resid[h, t] = float(np.max(np.abs(a - alpha * r)))
    return {
        "has_bv": True,
        "alpha_h0": [float(x) for x in alphas[0]],
        "alpha_h1": [float(x) for x in alphas[1]],
        "alpha_head_max_diff": float(np.max(np.abs(alphas[0] - alphas[1]))),
        "alpha_min": float(alphas.min()),
        "alpha_max": float(alphas.max()),
        "alpha_resid_max": float(resid.max()),
        "alpha_t8": float(alphas[0, 8]),
        "alpha_t0": float(alphas[0, 0]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--om-path", type=Path, required=True)
    ap.add_argument("--ref-npz", type=Path, required=True)
    ap.add_argument("--dump-cfg", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref = np.load(args.ref_npz)

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "om_path": str(args.om_path),
        "om_bytes": args.om_path.stat().st_size,
        "om_sha256": sha256_file(args.om_path),
        "dump_cfg_path": str(args.dump_cfg),
        "dump_cfg": json.loads(args.dump_cfg.read_text()),
        "ref_npz": str(args.ref_npz),
        "input_readback": {},
        "output_meta": [],
        "input_meta": [],
    }

    check(acl.init(), "acl.init")
    check(acl.rt.set_device(0), "acl.rt.set_device")
    check(acl.mdl.init_dump(), "acl.mdl.init_dump")
    check(acl.mdl.set_dump(str(args.dump_cfg)), "acl.mdl.set_dump")
    model_id = desc = in_ds = out_ds = None
    in_allocs: list[tuple[int, int]] = []
    out_allocs: list[tuple[int, int]] = []
    dump_finalized = False
    try:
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
            in_metas.append({
                "index": i,
                "name": name,
                "size_bytes": int(acl.mdl.get_input_size_by_index(desc, i)),
                "acl_dims": parse_dims(acl.mdl.get_input_dims(desc, i)),
                "acl_data_type": parse_dtype(acl.mdl.get_input_data_type(desc, i)),
            })
        out_metas = []
        out_idx: dict[str, int] = {}
        for i in range(n_out):
            name = str(acl.mdl.get_output_name_by_index(desc, i))
            out_idx[name] = i
            out_metas.append({
                "index": i,
                "name": name,
                "size_bytes": int(acl.mdl.get_output_size_by_index(desc, i)),
                "acl_dims": parse_dims(acl.mdl.get_output_dims(desc, i)),
                "acl_data_type": parse_dtype(acl.mdl.get_output_data_type(desc, i)),
            })
        report["input_meta"] = in_metas
        report["output_meta"] = out_metas
        in_sizes = [m["size_bytes"] for m in in_metas]
        out_sizes = [m["size_bytes"] for m in out_metas]
        in_ds, in_allocs = alloc_dataset(in_sizes)
        out_ds, out_allocs = alloc_dataset(out_sizes)

        for name in MODEL_INPUT_NAMES:
            if name not in in_idx:
                raise RuntimeError(f"missing model input {name}; got {list(in_idx)}")
            arr = np.ascontiguousarray(ref[name])
            idx = in_idx[name]
            ptr, cap = in_allocs[idx]
            if arr.nbytes != cap:
                raise RuntimeError(f"{name}: nbytes={arr.nbytes} != acl cap={cap}")
            check(acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE), f"H2D {name}")
        # Byte-for-byte input readback
        for name in MODEL_INPUT_NAMES:
            arr = np.ascontiguousarray(ref[name])
            idx = in_idx[name]
            ptr, cap = in_allocs[idx]
            host = np.empty(cap, dtype=np.uint8)
            check(acl.rt.memcpy(host.ctypes.data, cap, ptr, cap, ACL_MEMCPY_DEVICE_TO_HOST), f"D2H readback {name}")
            expected = np.frombuffer(arr.tobytes(), dtype=np.uint8)
            mismatch = int(np.count_nonzero(host != expected))
            report["input_readback"][name] = {
                "shape": [int(x) for x in arr.shape],
                "dtype": str(arr.dtype),
                "nbytes": int(arr.nbytes),
                "acl_size_bytes": int(cap),
                "mismatch_bytes": mismatch,
            }
        report["input_readback_all_match"] = all(v["mismatch_bytes"] == 0 for v in report["input_readback"].values())

        t0 = time.perf_counter()
        check(acl.mdl.execute(model_id, in_ds, out_ds), "execute with dump")
        report["execute_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        out_arrays: dict[str, np.ndarray] = {}
        for name in MODEL_OUTPUT_NAMES:
            idx = out_idx.get(name)
            if idx is None:
                # fallback suffix match
                for k, v in out_idx.items():
                    if k.endswith(f":{name}") or name in k:
                        idx = v
                        break
            if idx is None:
                raise RuntimeError(f"missing output {name}; got {list(out_idx)}")
            meta = next(m for m in out_metas if m["index"] == idx)
            ptr, cap = out_allocs[idx]
            # derive shape from report meta / known expected
            if name == "logits":
                shape = (1, int(ref["ref_logits"].shape[-1]))
                dtype = np.float16
            else:
                shape = (2, 2, 64, 64)
                dtype = np.float16
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if nbytes != cap:
                raise RuntimeError(f"output {name}: nbytes={nbytes} != cap={cap}")
            host = np.empty(shape, dtype=dtype)
            check(acl.rt.memcpy(host.ctypes.data, cap, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST), f"D2H {name}")
            out_arrays[name] = host
            meta["derived_shape"] = list(shape)
            meta["dtype"] = str(dtype)
            meta["size_matches"] = nbytes == cap
            meta["finite"] = bool(np.isfinite(host).all())
        np.savez(args.output_dir / "poc_static_s64_dump_outputs.npz", **out_arrays)

        logits = out_arrays["logits"].astype(np.float32).reshape(-1)
        ref_logits = ref["ref_logits"].astype(np.float32).reshape(-1)
        npu_argmax = int(np.argmax(logits))
        ref_argmax = int(np.argmax(ref_logits))
        diff = np.abs(logits - ref_logits)
        report["logits"] = {
            "npu_argmax": npu_argmax,
            "ref_argmax": ref_argmax,
            "argmax_match": npu_argmax == ref_argmax,
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
            "finite": bool(np.isfinite(logits).all()),
        }
        l0k_npu = out_arrays["new_k"][0]
        l0k_ref = ref["ref_new_k"][0]
        l0v_npu = out_arrays["new_v"][0]
        l0v_ref = ref["ref_new_v"][0]
        report["l0_new_k"] = {
            "max_abs": float(np.max(np.abs(l0k_npu.astype(np.float32) - l0k_ref.astype(np.float32)))),
            "mean_abs": float(np.mean(np.abs(l0k_npu.astype(np.float32) - l0k_ref.astype(np.float32)))),
        }
        report["l0_new_v"] = {
            "max_abs": float(np.max(np.abs(l0v_npu.astype(np.float32) - l0v_ref.astype(np.float32)))),
            "mean_abs": float(np.mean(np.abs(l0v_npu.astype(np.float32) - l0v_ref.astype(np.float32)))),
        }
        report["l0_new_v"]["alpha_fit"] = fit_layer0_alpha(out_arrays["new_v"], ref["ref_new_v"], ref)

        check(acl.mdl.finalize_dump(), "acl.mdl.finalize_dump")
        dump_finalized = True
        report["dump_finalized"] = True
        (args.output_dir / "main_om_dump_run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("MAIN_DUMP_RUN_OK", json.dumps(report, ensure_ascii=False), flush=True)
    except Exception:
        report["error"] = True
        try:
            if not dump_finalized:
                acl.mdl.finalize_dump()
        except Exception:
            pass
        (args.output_dir / "main_om_dump_run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise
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