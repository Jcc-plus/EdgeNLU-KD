"""Minimal pyACL runner to validate ACL model dump on Probe A OM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import acl
import numpy as np

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def check(ret: int, op: str) -> None:
    if int(ret) != 0:
        raise RuntimeError(f"{op} failed ret={ret} msg={acl.get_recent_err_msg()}")


def unpack(res, op: str):
    val, ret = res
    check(ret, op)
    return val


def alloc_dataset(sizes):
    ds = acl.mdl.create_dataset()
    allocs = []
    for i, size in enumerate(sizes):
        ptr = unpack(acl.rt.malloc(int(size), ACL_MEM_MALLOC_HUGE_FIRST), f"malloc[{i}]")
        unpack(acl.mdl.add_dataset_buffer(ds, acl.create_data_buffer(ptr, int(size))), f"addbuf[{i}]")
        allocs.append((ptr, int(size)))
    return ds, allocs


def main() -> int:
    om_path = Path(sys.argv[1])
    input_npz = Path(sys.argv[2])
    dump_cfg = Path(sys.argv[3])
    out_npz = Path(sys.argv[4])
    check(acl.init(), "acl.init")
    check(acl.rt.set_device(0), "set_device")
    check(acl.mdl.init_dump(), "init_dump")
    check(acl.mdl.set_dump(str(dump_cfg)), "set_dump")
    model_id = desc = in_ds = out_ds = None
    in_allocs, out_allocs = [], []
    try:
        model_id = unpack(acl.mdl.load_from_file(str(om_path)), "load_from_file")
        desc = acl.mdl.create_desc()
        check(acl.mdl.get_desc(desc, model_id), "get_desc")
        n_in = acl.mdl.get_num_inputs(desc)
        n_out = acl.mdl.get_num_outputs(desc)
        in_sizes = [acl.mdl.get_input_size_by_index(desc, i) for i in range(n_in)]
        out_sizes = [acl.mdl.get_output_size_by_index(desc, i) for i in range(n_out)]
        in_names = [str(acl.mdl.get_input_name_by_index(desc, i)) for i in range(n_in)]
        out_names = [str(acl.mdl.get_output_name_by_index(desc, i)) for i in range(n_out)]
        print("inputs", in_names, in_sizes, flush=True)
        print("outputs", out_names, out_sizes, flush=True)
        in_ds, in_allocs = alloc_dataset(in_sizes)
        out_ds, out_allocs = alloc_dataset(out_sizes)
        data = np.load(input_npz)
        for i, name in enumerate(in_names):
            arr = np.ascontiguousarray(data[name])
            ptr, cap = in_allocs[i]
            if arr.nbytes != cap:
                raise RuntimeError(f"{name} nbytes {arr.nbytes} != {cap}")
            check(acl.rt.memcpy(ptr, cap, arr.ctypes.data, arr.nbytes, ACL_MEMCPY_HOST_TO_DEVICE), f"H2D {name}")
        check(acl.mdl.execute(model_id, in_ds, out_ds), "execute")
        out = {}
        for i, name in enumerate(out_names):
            ptr, cap = out_allocs[i]
            host = np.empty(cap // 2, dtype=np.float16)
            check(acl.rt.memcpy(host.ctypes.data, cap, ptr, cap, ACL_MEMCPY_DEVICE_TO_HOST), f"D2H {name}")
            out[f"out{i}"] = host
            print("out", i, name, host.shape, "finite", bool(np.isfinite(host).all()), "sum", float(host.astype(np.float32).sum()), flush=True)
        np.savez(out_npz, **out)
        check(acl.mdl.finalize_dump(), "finalize_dump")
        print("PROBE_DUMP_OK", flush=True)
    finally:
        for ds, allocs in ((in_ds, in_allocs), (out_ds, out_allocs)):
            if ds is not None:
                num = acl.mdl.get_dataset_num_buffers(ds)
                for i in range(num):
                    acl.destroy_data_buffer(acl.mdl.get_dataset_buffer(ds, i))
                acl.mdl.destroy_dataset(ds)
                for ptr, _ in allocs:
                    acl.rt.free(ptr)
        if desc is not None:
            acl.mdl.destroy_desc(desc)
        if model_id is not None:
            acl.mdl.unload(model_id)
        acl.rt.reset_device(0)
        acl.finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())