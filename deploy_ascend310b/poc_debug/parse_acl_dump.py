"""Parse CANN 7.0 RC1 ACL dump files (protobuf header + raw tensor blobs).

File layout:
  uint64 little-endian header_length
  header_length bytes of dump_data_pb2.DumpData protobuf
  serialized raw data blobs in order: input[], output[], buffer[], space[]
Each tensor entry has data_type, format, shape, original_shape, sub_format, size.
"""
from __future__ import annotations

import os

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "step5" / "qwen_om_poc" / "main_graph_dump" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import dump_data_pb2 as DD  # noqa: E402

DTYPE_MAP = {
    "DT_FLOAT": np.dtype("<f4"),
    "DT_FLOAT16": np.dtype("<f2"),
    "DT_INT8": np.dtype("i1"),
    "DT_UINT8": np.dtype("u1"),
    "DT_INT16": np.dtype("<i2"),
    "DT_UINT16": np.dtype("<u2"),
    "DT_INT32": np.dtype("<i4"),
    "DT_INT64": np.dtype("<i8"),
    "DT_UINT32": np.dtype("<u4"),
    "DT_UINT64": np.dtype("<u8"),
    "DT_BOOL": np.dtype("?"),
    "DT_DOUBLE": np.dtype("<f8"),
    "DT_BF16": np.dtype("<u2"),
}


def _enum_name(desc, value: int) -> str:
    try:
        return desc.values_by_number[value].name
    except Exception:
        return str(value)


def parse_dump_file(path: Path) -> dict[str, Any]:
    blob = path.read_bytes()
    header_len = struct.unpack_from("<Q", blob, 0)[0]
    hdr = DD.DumpData()
    hdr.ParseFromString(blob[8 : 8 + header_len])
    pos = 8 + header_len

    def tensor_meta(t: Any, role: str, index: int) -> dict[str, Any]:
        nonlocal pos
        meta: dict[str, Any] = {
            "role": role,
            "index": index,
            "data_type": _enum_name(DD.OutputDataType.DESCRIPTOR, t.data_type),
            "format": _enum_name(DD.OutputFormat.DESCRIPTOR, t.format),
            "shape": [int(x) for x in t.shape.dim],
            "original_shape": [int(x) for x in t.original_shape.dim] if t.HasField("original_shape") else [],
            "sub_format": int(t.sub_format) if hasattr(t, "sub_format") else None,
            "size": int(t.size),
            "address": int(t.address) if hasattr(t, "address") else None,
            "offset": int(t.offset) if hasattr(t, "offset") else None,
            "data_offset": int(pos),
        }
        if role == "output":
            meta["original_op"] = {
                "name": t.original_op.name,
                "output_index": int(t.original_op.output_index),
                "data_type": _enum_name(DD.OutputDataType.DESCRIPTOR, t.original_op.data_type),
                "format": _enum_name(DD.OutputFormat.DESCRIPTOR, t.original_op.format),
            }
            if len(t.dim_range):
                meta["dim_range"] = [[int(r.dim_start), int(r.dim_end)] for r in t.dim_range]
        meta["raw"] = blob[pos : pos + meta["size"]]
        pos += meta["size"]
        return meta

    tensors = []
    for i, t in enumerate(hdr.input):
        tensors.append(tensor_meta(t, "input", i))
    for i, t in enumerate(hdr.output):
        tensors.append(tensor_meta(t, "output", i))
    buffers = []
    for i, t in enumerate(hdr.buffer):
        meta = {
            "role": "buffer",
            "index": i,
            "buffer_type": _enum_name(DD.BufferType.DESCRIPTOR, t.buffer_type),
            "size": int(t.size),
            "data_offset": int(pos),
            "raw": blob[pos : pos + int(t.size)],
        }
        pos += int(t.size)
        buffers.append(meta)
    spaces = []
    for i, t in enumerate(hdr.space):
        meta = {
            "role": "space",
            "index": i,
            "type": int(t.type),
            "size": int(t.size),
            "data_offset": int(pos),
            "raw": blob[pos : pos + int(t.size)],
        }
        pos += int(t.size)
        spaces.append(meta)
    if pos != len(blob):
        raise ValueError(f"{path}: parsed {pos} bytes != file size {len(blob)}")
    return {
        "path": str(path),
        "file_size": len(blob),
        "header_len": int(header_len),
        "version": hdr.version,
        "dump_time": int(hdr.dump_time),
        "op_name": hdr.op_name,
        "attrs": [(a.name, a.value) for a in hdr.attr],
        "tensors": tensors,
        "buffers": buffers,
        "spaces": spaces,
    }


def decode_tensor(meta: dict[str, Any]) -> np.ndarray:
    dtype = DTYPE_MAP[meta["data_type"]]
    raw = meta["raw"]
    if len(raw) != meta["size"]:
        raise ValueError(f"raw size mismatch {meta['role']} {meta['index']}")
    if meta["format"] in ("FORMAT_ND", "FORMAT_NCHW", "FORMAT_NHWC"):
        shape = meta["shape"] if meta["shape"] else meta["original_shape"]
        arr = np.frombuffer(raw, dtype=dtype)
        expected = int(np.prod(shape)) if shape else 0
        if arr.size != expected:
            raise ValueError(f"element count {arr.size} != shape {shape} for {meta}")
        return arr.reshape(shape).copy()
    if meta["format"] == "FORMAT_FRACTAL_NZ":
        # Raw NZ buffer: device layout [N, C1, H, W, C0] (or [C1, H, W, N, C0]?).
        # Keep raw flat here; conversion helper handles explicit shapes.
        return np.frombuffer(raw, dtype=dtype).copy()
    return np.frombuffer(raw, dtype=dtype).copy()


if __name__ == "__main__":
    import json

    for arg in sys.argv[1:]:
        p = Path(arg)
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if not f.is_file() or f.name.endswith(".npz"):
                continue
            info = parse_dump_file(f)
            print("=" * 100)
            print(f"FILE {f} size={info['file_size']} header_len={info['header_len']} version={info['version']} op_name={info['op_name']}")
            print("attrs:", info["attrs"])
            for t in info["tensors"]:
                print(
                    f"  {t['role']}[{t['index']}] dtype={t['data_type']} fmt={t['format']} shape={t['shape']} "
                    f"orig_shape={t['original_shape']} sub={t['sub_format']} size={t['size']} addr={t['address']} off={t['offset']} "
                    + (f"orig_op={t['original_op']}" if "original_op" in t else "")
                )
            for t in info["buffers"]:
                print(f"  buffer[{t['index']}] type={t['buffer_type']} size={t['size']}")
            for t in info["spaces"]:
                print(f"  space[{t['index']}] type={t['type']} size={t['size']}")