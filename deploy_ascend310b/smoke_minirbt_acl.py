"""Run one static MiniRBT input through an Ascend offline model with pyACL."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_INT64 = 9
ACL_FLOAT = 0


class SmokeError(RuntimeError):
    """Raised when the ACL smoke test cannot complete safely."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_status(acl: Any, status: Any, operation: str) -> None:
    if int(status) != 0:
        detail = ""
        try:
            detail = str(acl.get_recent_err_msg())
        except Exception:
            pass
        raise SmokeError(f"{operation} failed with status={status}: {detail}")


def _unpack(acl: Any, result: Any, operation: str) -> Any:
    if not isinstance(result, tuple) or len(result) != 2:
        raise SmokeError(f"{operation} returned unexpected result: {result!r}")
    payload, status = result
    _check_status(acl, status, operation)
    return payload


def _load_fixture(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("seq_len") != 192:
        raise SmokeError(f"expected seq_len=192, got {payload.get('seq_len')!r}")
    for key in ("input_ids", "attention_mask", "token_type_ids"):
        values = payload.get(key)
        if not isinstance(values, list) or len(values) != 192:
            raise SmokeError(f"{key} must contain exactly 192 values")
        if not all(isinstance(value, int) for value in values):
            raise SmokeError(f"{key} must contain integers")

    expected = payload.get("expected")
    if not isinstance(expected, dict):
        raise SmokeError("fixture must contain an expected object")
    intent = expected.get("intent_argmax")
    slots = expected.get("slot_argmax")
    valid_len = sum(payload["attention_mask"])
    if not isinstance(intent, int) or not 0 <= intent < 11:
        raise SmokeError("expected.intent_argmax must be an integer in [0, 11)")
    if not isinstance(slots, list) or len(slots) != valid_len:
        slot_count = len(slots) if isinstance(slots, list) else None
        raise SmokeError(f"expected.slot_argmax must have length {valid_len}, got {slot_count}")
    if not all(isinstance(value, int) and 0 <= value < 41 for value in slots):
        raise SmokeError("expected.slot_argmax values must be integers in [0, 41)")
    intent_logits = expected.get("intent_logits")
    slot_logits = expected.get("slot_logits")
    if intent_logits is not None and (
        not isinstance(intent_logits, list) or len(intent_logits) != 11
    ):
        raise SmokeError("expected.intent_logits must contain exactly 11 values")
    if slot_logits is not None and (
        not isinstance(slot_logits, list) or len(slot_logits) != 192 * 41
    ):
        raise SmokeError("expected.slot_logits must contain exactly 7,872 values")
    return payload, expected


def _destroy_dataset(
    acl: Any,
    dataset: int | None,
    data_buffers: list[int],
) -> list[str]:
    errors: list[str] = []
    if dataset is not None:
        status = acl.mdl.destroy_dataset(dataset)
        if int(status) != 0:
            errors.append(f"destroy_dataset status={status}")
    for buffer in data_buffers:
        status = acl.destroy_data_buffer(buffer)
        if int(status) != 0:
            errors.append(f"destroy_data_buffer status={status}")
    return errors


def run_smoke(model_path: Path, input_path: Path, output_path: Path) -> dict[str, Any]:
    try:
        import acl
        import numpy as np
    except ImportError as exc:
        raise SmokeError("ascend-toolkit pyACL and NumPy must be available on the board") from exc

    fixture, expected = _load_fixture(input_path)
    started = time.perf_counter()
    initialized = False
    context: int | None = None
    stream: int | None = None
    model_id: int | None = None
    model_desc: int | None = None
    input_dataset: int | None = None
    output_dataset: int | None = None
    input_buffers: list[int] = []
    output_buffers: list[int] = []
    input_device_ptrs: list[int] = []
    output_device_ptrs: list[int] = []

    try:
        _check_status(acl, acl.init(), "acl.init")
        initialized = True
        _check_status(acl, acl.rt.set_device(0), "acl.rt.set_device")
        context = _unpack(acl, acl.rt.create_context(0), "acl.rt.create_context")
        stream = _unpack(acl, acl.rt.create_stream(), "acl.rt.create_stream")
        model_id = _unpack(
            acl,
            acl.mdl.load_from_file(str(model_path)),
            "acl.mdl.load_from_file",
        )
        model_desc = acl.mdl.create_desc()
        _check_status(acl, acl.mdl.get_desc(model_desc, model_id), "acl.mdl.get_desc")

        num_inputs = int(acl.mdl.get_num_inputs(model_desc))
        num_outputs = int(acl.mdl.get_num_outputs(model_desc))
        if num_inputs != 3 or num_outputs != 2:
            raise SmokeError(
                f"unexpected model I/O count: inputs={num_inputs}, outputs={num_outputs}"
            )

        input_dataset = acl.mdl.create_dataset()
        input_metadata: list[dict[str, Any]] = []
        for index in range(num_inputs):
            name = acl.mdl.get_input_name_by_index(model_desc, index)
            dims_info = _unpack(
                acl,
                acl.mdl.get_input_dims(model_desc, index),
                f"get_input_dims[{index}]",
            )
            data_type = int(acl.mdl.get_input_data_type(model_desc, index))
            expected_bytes = int(acl.mdl.get_input_size_by_index(model_desc, index))
            if data_type != ACL_INT64:
                raise SmokeError(f"input {name} data type is {data_type}, expected INT64")
            values = fixture.get(name)
            if not isinstance(values, list):
                raise SmokeError(f"fixture has no input array named {name}")
            array = np.ascontiguousarray(values, dtype=np.int64)
            if array.nbytes != expected_bytes:
                raise SmokeError(
                    f"input {name} is {array.nbytes} bytes, model expects {expected_bytes}"
                )
            ptr = _unpack(
                acl,
                acl.rt.malloc(array.nbytes, ACL_MEM_MALLOC_HUGE_FIRST),
                f"malloc input {name}",
            )
            input_device_ptrs.append(ptr)
            _check_status(
                acl,
                acl.rt.memcpy(
                    ptr,
                    array.nbytes,
                    array.ctypes.data,
                    array.nbytes,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                ),
                f"copy input {name}",
            )
            buffer = acl.create_data_buffer(ptr, array.nbytes)
            input_buffers.append(buffer)
            _unpack(
                acl,
                acl.mdl.add_dataset_buffer(input_dataset, buffer),
                f"add input buffer {name}",
            )
            input_metadata.append(
                {
                    "index": index,
                    "name": name,
                    "shape": list(dims_info["dims"]),
                    "bytes": array.nbytes,
                }
            )

        output_dataset = acl.mdl.create_dataset()
        output_metadata: list[dict[str, Any]] = []
        output_arrays: list[Any] = []
        for index in range(num_outputs):
            name = acl.mdl.get_output_name_by_index(model_desc, index)
            dims_info = _unpack(
                acl,
                acl.mdl.get_output_dims(model_desc, index),
                f"get_output_dims[{index}]",
            )
            data_type = int(acl.mdl.get_output_data_type(model_desc, index))
            expected_bytes = int(acl.mdl.get_output_size_by_index(model_desc, index))
            if data_type != ACL_FLOAT:
                raise SmokeError(f"output {name} data type is {data_type}, expected FLOAT")
            if expected_bytes % np.dtype(np.float32).itemsize != 0:
                raise SmokeError(f"output {name} byte size {expected_bytes} is not float32-aligned")
            ptr = _unpack(
                acl,
                acl.rt.malloc(expected_bytes, ACL_MEM_MALLOC_HUGE_FIRST),
                f"malloc output {name}",
            )
            output_device_ptrs.append(ptr)
            buffer = acl.create_data_buffer(ptr, expected_bytes)
            output_buffers.append(buffer)
            _unpack(
                acl,
                acl.mdl.add_dataset_buffer(output_dataset, buffer),
                f"add output buffer {name}",
            )
            output_arrays.append(np.empty(expected_bytes // 4, dtype=np.float32))
            output_metadata.append(
                {
                    "index": index,
                    "name": name,
                    "shape": list(dims_info["dims"]),
                    "bytes": expected_bytes,
                }
            )

        execute_started = time.perf_counter()
        _check_status(
            acl,
            acl.mdl.execute(model_id, input_dataset, output_dataset),
            "acl.mdl.execute",
        )
        _check_status(
            acl,
            acl.rt.synchronize_stream(stream),
            "acl.rt.synchronize_stream",
        )
        execute_seconds = time.perf_counter() - execute_started

        for index, (array, ptr) in enumerate(zip(output_arrays, output_device_ptrs, strict=True)):
            size = array.nbytes
            _check_status(
                acl,
                acl.rt.memcpy(
                    array.ctypes.data,
                    size,
                    ptr,
                    size,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                ),
                f"copy output {index}",
            )

        intent_output: Any | None = None
        slot_output: Any | None = None
        for metadata, array in zip(output_metadata, output_arrays, strict=True):
            shape = metadata["shape"]
            if shape == [1, 11]:
                intent_output = array.reshape(shape)
            elif shape == [1, 192, 41]:
                slot_output = array.reshape(shape)
        if intent_output is None or slot_output is None:
            raise SmokeError(
                f"unexpected output shapes: {[item['shape'] for item in output_metadata]}"
            )
        if not (np.isfinite(intent_output).all() and np.isfinite(slot_output).all()):
            raise SmokeError("Ascend outputs contain NaN or Inf")

        actual_intent = int(intent_output[0].argmax())
        valid_len = int(sum(fixture["attention_mask"]))
        actual_slot = [int(value) for value in slot_output[0, :valid_len].argmax(axis=-1).tolist()]
        match_intent = actual_intent == expected["intent_argmax"]
        match_slots = actual_slot == expected["slot_argmax"]
        if not match_intent or not match_slots:
            raise SmokeError(
                f"Ascend output mismatch: intent_match={match_intent}, slot_match={match_slots}"
            )

        logits_comparison: dict[str, Any] | None = None
        if "intent_logits" in expected and "slot_logits" in expected:
            reference_intent = np.asarray(expected["intent_logits"], dtype=np.float32).reshape(
                1, 11
            )
            reference_slot = np.asarray(expected["slot_logits"], dtype=np.float32).reshape(
                1, 192, 41
            )
            intent_diff = np.abs(intent_output - reference_intent)
            slot_diff = np.abs(slot_output - reference_slot)
            logits_comparison = {
                "reference": "ONNX Runtime CPUExecutionProvider float32",
                "intent_max_abs_diff": float(intent_diff.max()),
                "intent_mean_abs_diff": float(intent_diff.mean()),
                "slot_max_abs_diff": float(slot_diff.max()),
                "slot_mean_abs_diff": float(slot_diff.mean()),
            }

        report = {
            "schema_version": 1,
            "status": "passed",
            "sample_id": fixture.get("sample_id"),
            "model_path": str(model_path),
            "model_bytes": model_path.stat().st_size,
            "model_sha256": _sha256_file(model_path),
            "input_path": str(input_path),
            "input_sha256": _sha256_file(input_path),
            "inputs": input_metadata,
            "outputs": output_metadata,
            "valid_len": valid_len,
            "actual_intent_argmax": actual_intent,
            "expected_intent_argmax": expected["intent_argmax"],
            "intent_argmax_match": match_intent,
            "actual_slot_argmax": actual_slot,
            "expected_slot_argmax": expected["slot_argmax"],
            "slot_argmax_match_count": sum(
                left == right
                for left, right in zip(actual_slot, expected["slot_argmax"], strict=True)
            ),
            "slot_argmax_total": len(actual_slot),
            "slot_argmax_match_rate": (
                sum(
                    left == right
                    for left, right in zip(actual_slot, expected["slot_argmax"], strict=True)
                )
                / len(actual_slot)
            ),
            "intent_logits_range": [
                float(intent_output.min()),
                float(intent_output.max()),
            ],
            "slot_logits_range": [
                float(slot_output.min()),
                float(slot_output.max()),
            ],
            "logits_comparison": logits_comparison,
            "execute_seconds": execute_seconds,
            "total_seconds": time.perf_counter() - started,
            "runtime": {
                "acl_version": str(acl.get_version()),
                "soc_name": str(acl.get_soc_name()),
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return report
    finally:
        cleanup_errors: list[str] = []
        cleanup_errors.extend(_destroy_dataset(acl, input_dataset, input_buffers))
        cleanup_errors.extend(_destroy_dataset(acl, output_dataset, output_buffers))
        for ptr in output_device_ptrs + input_device_ptrs:
            status = acl.rt.free(ptr)
            if int(status) != 0:
                cleanup_errors.append(f"free status={status}")
        if model_id is not None:
            status = acl.mdl.unload(model_id)
            if int(status) != 0:
                cleanup_errors.append(f"unload status={status}")
        if model_desc is not None:
            status = acl.mdl.destroy_desc(model_desc)
            if int(status) != 0:
                cleanup_errors.append(f"destroy_desc status={status}")
        if stream is not None:
            status = acl.rt.destroy_stream(stream)
            if int(status) != 0:
                cleanup_errors.append(f"destroy_stream status={status}")
        if context is not None:
            status = acl.rt.destroy_context(context)
            if int(status) != 0:
                cleanup_errors.append(f"destroy_context status={status}")
        if initialized:
            status = acl.rt.reset_device(0)
            if int(status) != 0:
                cleanup_errors.append(f"reset_device status={status}")
            status = acl.finalize()
            if int(status) != 0:
                cleanup_errors.append(f"finalize status={status}")
        if cleanup_errors:
            raise SmokeError(f"ACL cleanup failed: {cleanup_errors}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_smoke(args.model, args.input, args.output)
    except (OSError, ValueError, SmokeError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
