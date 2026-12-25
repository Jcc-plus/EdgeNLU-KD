"""Validate and benchmark the static MiniRBT offline model with AscendCL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
REQUIRED_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
EXPECTED_INPUT_SHAPES = {name: [1, 192] for name in REQUIRED_INPUTS}
EXPECTED_OUTPUT_SHAPES = {"intent_logits": [1, 11], "slot_logits": [1, 192, 41]}


class BenchmarkError(RuntimeError):
    """Raised when setup, validation, or benchmark invariants fail."""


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
        raise BenchmarkError(f"{operation} failed with status={status}: {detail}")


def _unpack(acl: Any, result: Any, operation: str) -> Any:
    if not isinstance(result, tuple) or len(result) != 2:
        raise BenchmarkError(f"{operation} returned unexpected result: {result!r}")
    payload, status = result
    _check_status(acl, status, operation)
    return payload


def _memory_snapshot() -> dict[str, Any]:
    values: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, raw = line.split(":", 1)
        values[key] = int(raw.strip().split()[0])

    proc_status: dict[str, str] = {}
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            proc_status[key] = value.strip()
    return {
        "mem_total_mb": values.get("MemTotal", 0) / 1024.0,
        "mem_available_mb": values.get("MemAvailable", 0) / 1024.0,
        "swap_total_mb": values.get("SwapTotal", 0) / 1024.0,
        "swap_free_mb": values.get("SwapFree", 0) / 1024.0,
        "vm_rss_mb": int(proc_status.get("VmRSS", "0 kB").split()[0]) / 1024.0,
        "vm_hwm_mb": int(proc_status.get("VmHWM", "0 kB").split()[0]) / 1024.0,
        "vm_swap_mb": int(proc_status.get("VmSwap", "0 kB").split()[0]) / 1024.0,
    }


def _rusage_snapshot() -> dict[str, float]:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "minor_faults": float(usage.ru_minflt),
        "major_faults": float(usage.ru_majflt),
        "max_rss_kb": float(usage.ru_maxrss),
        "user_cpu_seconds": float(usage.ru_utime),
        "system_cpu_seconds": float(usage.ru_stime),
    }


def _parse_npu_smi(output: str) -> dict[str, Any]:
    first = re.search(
        r"\|\s*0\s+310B4\s*\|\s*(\w+)\s*\|\s*"
        r"([0-9.]+|N/A)\s+([0-9.]+|N/A)\s+([0-9]+)\s*/\s*([0-9]+)",
        output,
    )
    second = re.search(
        r"\|\s*0\s+0\s*\|\s*([^|]+)\|\s*"
        r"([0-9.]+)\s+([0-9]+)\s*/\s*([0-9]+)",
        output,
    )
    if first is None or second is None:
        raise BenchmarkError(f"cannot parse npu-smi info:\n{output}")
    return {
        "npu_health": first.group(1),
        "power_w": None if first.group(2) == "N/A" else float(first.group(2)),
        "temperature_c": None if first.group(3) == "N/A" else float(first.group(3)),
        "hugepages_used": int(first.group(4)),
        "hugepages_total": int(first.group(5)),
        "aicore_percent": float(second.group(2)),
        "npu_memory_used_mb": int(second.group(3)),
        "npu_memory_total_mb": int(second.group(4)),
    }


def _capture_telemetry() -> dict[str, Any]:
    timestamp = time.perf_counter()
    completed = subprocess.run(
        ["npu-smi", "info"],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    if completed.returncode != 0:
        raise BenchmarkError(
            f"npu-smi info failed with exit {completed.returncode}: {completed.stderr.strip()}"
        )
    reading = _parse_npu_smi(completed.stdout)
    reading.update(_memory_snapshot())
    reading["timestamp_s"] = timestamp
    return reading


class TelemetrySampler(threading.Thread):
    """Collect lightweight npu-smi and /proc readings without blocking inference."""

    def __init__(self, interval_seconds: float) -> None:
        super().__init__(daemon=True)
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self.error: str | None = None

    def run(self) -> None:
        deadline = time.monotonic()
        while not self.stop_event.is_set():
            try:
                self.samples.append(_capture_telemetry())
            except Exception as exc:  # keep the benchmark alive and report the sampling error
                self.error = f"{type(exc).__name__}: {exc}"
            deadline += self.interval_seconds
            self.stop_event.wait(max(0.0, deadline - time.monotonic()))

    def stop(self) -> list[dict[str, Any]]:
        self.stop_event.set()
        self.join(timeout=15)
        if self.is_alive():
            raise BenchmarkError("telemetry sampler did not stop")
        return self.samples


def _distribution(values: list[float]) -> dict[str, float]:
    if not values:
        raise BenchmarkError("cannot compute distribution for an empty sample")
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "p95": ordered[int(0.95 * (len(ordered) - 1))],
        "p99": ordered[int(0.99 * (len(ordered) - 1))],
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def _summary_stats(values: list[float]) -> dict[str, float]:
    if not values:
        raise BenchmarkError("cannot summarize an empty metric")
    return {
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BenchmarkError(f"expected JSON object: {path}")
    return payload


def _decode_samples(
    payload: dict[str, Any],
    *,
    include_reference: bool,
) -> list[dict[str, Any]]:
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise BenchmarkError("sample file contains no samples")
    decoded: list[dict[str, Any]] = []
    for sample in samples:
        if not isinstance(sample, dict):
            raise BenchmarkError("sample entry must be an object")
        item: dict[str, Any] = {"sample_id": str(sample["sample_id"])}
        for name in REQUIRED_INPUTS:
            values = sample.get(name)
            if not isinstance(values, list) or len(values) != 192:
                raise BenchmarkError(f"{sample.get('sample_id')}:{name} must have length 192")
            if not all(isinstance(value, int) for value in values):
                raise BenchmarkError(f"{sample.get('sample_id')}:{name} must contain integers")
            item[name] = values
        valid_len = sum(item["attention_mask"])
        if not 0 < valid_len <= 192:
            raise BenchmarkError(f"{sample['sample_id']}: invalid valid_len={valid_len}")
        item["valid_len"] = valid_len
        if include_reference:
            item["expected_intent_argmax"] = int(sample["expected_intent_argmax"])
            item["expected_slot_argmax"] = [int(value) for value in sample["expected_slot_argmax"]]
            item["reference_intent_logits"] = [
                float(value) for value in sample["reference_intent_logits"]
            ]
            item["reference_slot_logits"] = [
                float(value) for value in sample["reference_slot_logits"]
            ]
        decoded.append(item)
    return decoded


class AclRuntime:
    def __init__(self, model_path: Path, device_id: int) -> None:
        try:
            import acl
            import numpy as np
        except ImportError as exc:
            raise BenchmarkError("pyACL and NumPy must be available on the board") from exc
        self.acl = acl
        self.np = np
        self.model_path = model_path
        self.device_id = device_id
        self.initialized = False
        self.context: int | None = None
        self.stream: int | None = None
        self.model_id: int | None = None
        self.desc: int | None = None
        self.input_dataset: int | None = None
        self.output_dataset: int | None = None
        self.input_buffers: list[int] = []
        self.output_buffers: list[int] = []
        self.input_ptrs: dict[str, int] = {}
        self.output_ptrs: list[int] = []
        self.input_names: list[str] = []
        self.output_metadata: list[dict[str, Any]] = []
        self.host_outputs: list[Any] = []

    def setup(self) -> None:
        acl = self.acl
        np = self.np
        _check_status(acl, acl.init(), "acl.init")
        self.initialized = True
        _check_status(acl, acl.rt.set_device(self.device_id), "acl.rt.set_device")
        self.context = _unpack(acl, acl.rt.create_context(self.device_id), "acl.rt.create_context")
        self.stream = _unpack(acl, acl.rt.create_stream(), "acl.rt.create_stream")
        self.model_id = _unpack(
            acl,
            acl.mdl.load_from_file(str(self.model_path)),
            "acl.mdl.load_from_file",
        )
        self.desc = acl.mdl.create_desc()
        _check_status(acl, acl.mdl.get_desc(self.desc, self.model_id), "acl.mdl.get_desc")

        input_count = int(acl.mdl.get_num_inputs(self.desc))
        output_count = int(acl.mdl.get_num_outputs(self.desc))
        if input_count != len(REQUIRED_INPUTS) or output_count != len(EXPECTED_OUTPUT_SHAPES):
            raise BenchmarkError(
                f"unexpected I/O counts: inputs={input_count}, outputs={output_count}"
            )

        self.input_dataset = acl.mdl.create_dataset()
        for index in range(input_count):
            name = str(acl.mdl.get_input_name_by_index(self.desc, index))
            dims = _unpack(acl, acl.mdl.get_input_dims(self.desc, index), f"input dims[{index}]")
            shape = list(dims["dims"])
            expected_shape = EXPECTED_INPUT_SHAPES.get(name)
            if expected_shape is None or shape != expected_shape:
                raise BenchmarkError(f"unexpected input shape: {name} {shape}")
            size = int(acl.mdl.get_input_size_by_index(self.desc, index))
            if size != 192 * np.dtype(np.int64).itemsize:
                raise BenchmarkError(f"unexpected input byte size for {name}: {size}")
            ptr = _unpack(
                acl,
                acl.rt.malloc(size, ACL_MEM_MALLOC_HUGE_FIRST),
                f"malloc input {name}",
            )
            buffer = acl.create_data_buffer(ptr, size)
            self.input_buffers.append(buffer)
            self.input_ptrs[name] = ptr
            _unpack(
                acl,
                acl.mdl.add_dataset_buffer(self.input_dataset, buffer),
                f"add input buffer {name}",
            )
            self.input_names.append(name)

        self.output_dataset = acl.mdl.create_dataset()
        for index in range(output_count):
            name = str(acl.mdl.get_output_name_by_index(self.desc, index))
            dims = _unpack(acl, acl.mdl.get_output_dims(self.desc, index), f"output dims[{index}]")
            shape = list(dims["dims"])
            if shape == EXPECTED_OUTPUT_SHAPES["intent_logits"]:
                canonical = "intent_logits"
            elif shape == EXPECTED_OUTPUT_SHAPES["slot_logits"]:
                canonical = "slot_logits"
            else:
                raise BenchmarkError(f"unexpected output shape: {name} {shape}")
            size = int(acl.mdl.get_output_size_by_index(self.desc, index))
            expected_bytes = int(np.prod(shape)) * np.dtype(np.float32).itemsize
            if size != expected_bytes:
                raise BenchmarkError(f"unexpected output byte size for {name}: {size}")
            ptr = _unpack(
                acl,
                acl.rt.malloc(size, ACL_MEM_MALLOC_HUGE_FIRST),
                f"malloc output {name}",
            )
            buffer = acl.create_data_buffer(ptr, size)
            self.output_buffers.append(buffer)
            self.output_ptrs.append(ptr)
            self.host_outputs.append(np.empty(expected_bytes // 4, dtype=np.float32))
            _unpack(
                acl,
                acl.mdl.add_dataset_buffer(self.output_dataset, buffer),
                f"add output buffer {name}",
            )
            self.output_metadata.append(
                {
                    "index": index,
                    "raw_name": name,
                    "canonical_name": canonical,
                    "shape": shape,
                    "bytes": size,
                }
            )

    def _copy_inputs(self, sample: dict[str, Any]) -> tuple[Any, ...]:
        acl = self.acl
        arrays: list[Any] = []
        for name in self.input_names:
            array = self.np.ascontiguousarray(sample[name], dtype=self.np.int64)
            arrays.append(array)
            _check_status(
                acl,
                acl.rt.memcpy(
                    self.input_ptrs[name],
                    array.nbytes,
                    array.ctypes.data,
                    array.nbytes,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                ),
                f"copy input {name}",
            )
        return tuple(arrays)

    def _copy_outputs(self) -> tuple[Any, Any]:
        acl = self.acl
        for ptr, host in zip(self.output_ptrs, self.host_outputs, strict=True):
            _check_status(
                acl,
                acl.rt.memcpy(
                    host.ctypes.data,
                    host.nbytes,
                    ptr,
                    host.nbytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                ),
                "copy output",
            )
        intent = None
        slot = None
        for metadata, host in zip(self.output_metadata, self.host_outputs, strict=True):
            shaped = host.reshape(metadata["shape"])
            if metadata["canonical_name"] == "intent_logits":
                intent = shaped
            elif metadata["canonical_name"] == "slot_logits":
                slot = shaped
        if intent is None or slot is None:
            raise BenchmarkError("model outputs do not match the expected names/shapes")
        return intent, slot

    def execute(self, sample: dict[str, Any]) -> tuple[dict[str, Any], Any, Any]:
        acl = self.acl
        started = time.perf_counter_ns()
        self._copy_inputs(sample)
        h2d_done = time.perf_counter_ns()
        _check_status(
            acl,
            acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset),
            "acl.mdl.execute",
        )
        _check_status(acl, acl.rt.synchronize_stream(self.stream), "acl.rt.synchronize_stream")
        executed = time.perf_counter_ns()
        intent, slot = self._copy_outputs()
        d2h_done = time.perf_counter_ns()
        intent_argmax = int(intent[0].argmax())
        slot_argmax = slot[0, : sample["valid_len"]].argmax(axis=-1).astype(self.np.int64)
        finished = time.perf_counter_ns()
        metrics = {
            "total_ms": (finished - started) / 1_000_000.0,
            "h2d_ms": (h2d_done - started) / 1_000_000.0,
            "execute_ms": (executed - h2d_done) / 1_000_000.0,
            "d2h_ms": (d2h_done - executed) / 1_000_000.0,
            "postprocess_ms": (finished - d2h_done) / 1_000_000.0,
            "intent_argmax": intent_argmax,
            "slot_argmax": slot_argmax,
            "intent_finite": bool(self.np.isfinite(intent).all()),
            "slot_finite": bool(self.np.isfinite(slot).all()),
        }
        return metrics, intent, slot

    def cleanup(self) -> list[str]:
        if not self.initialized:
            return []
        acl = self.acl
        errors: list[str] = []
        try:
            if self.input_dataset is not None:
                status = acl.mdl.destroy_dataset(self.input_dataset)
                if int(status) != 0:
                    errors.append(f"destroy input dataset status={status}")
            if self.output_dataset is not None:
                status = acl.mdl.destroy_dataset(self.output_dataset)
                if int(status) != 0:
                    errors.append(f"destroy output dataset status={status}")
            for buffer in self.input_buffers + self.output_buffers:
                status = acl.destroy_data_buffer(buffer)
                if int(status) != 0:
                    errors.append(f"destroy data buffer status={status}")
            for ptr in self.input_ptrs.values():
                status = acl.rt.free(ptr)
                if int(status) != 0:
                    errors.append(f"free input status={status}")
            for ptr in self.output_ptrs:
                status = acl.rt.free(ptr)
                if int(status) != 0:
                    errors.append(f"free output status={status}")
            if self.model_id is not None:
                status = acl.mdl.unload(self.model_id)
                if int(status) != 0:
                    errors.append(f"unload status={status}")
            if self.desc is not None:
                status = acl.mdl.destroy_desc(self.desc)
                if int(status) != 0:
                    errors.append(f"destroy_desc status={status}")
            if self.stream is not None:
                status = acl.rt.destroy_stream(self.stream)
                if int(status) != 0:
                    errors.append(f"destroy_stream status={status}")
            if self.context is not None:
                status = acl.rt.destroy_context(self.context)
                if int(status) != 0:
                    errors.append(f"destroy_context status={status}")
            status = acl.rt.reset_device(self.device_id)
            if int(status) != 0:
                errors.append(f"reset_device status={status}")
            status = acl.finalize()
            if int(status) != 0:
                errors.append(f"finalize status={status}")
        finally:
            self.initialized = False
        return errors


def _numeric(values: list[float | int | None]) -> list[float]:
    return [float(value) for value in values if isinstance(value, (int, float))]


def _telemetry_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    power_values = _numeric([item.get("power_w") for item in samples])
    temperature_values = _numeric([item.get("temperature_c") for item in samples])
    aicore_values = _numeric([item.get("aicore_percent") for item in samples])
    npu_memory_values = _numeric([item.get("npu_memory_used_mb") for item in samples])
    available_values = _numeric([item.get("mem_available_mb") for item in samples])
    vm_swap_values = _numeric([item.get("vm_swap_mb") for item in samples])
    return {
        "sample_count": len(samples),
        "power_mean_w": statistics.fmean(power_values) if power_values else None,
        "power_min_w": min(power_values) if power_values else None,
        "power_max_w": max(power_values) if power_values else None,
        "temperature_mean_c": (
            statistics.fmean(temperature_values) if temperature_values else None
        ),
        "temperature_max_c": max(temperature_values) if temperature_values else None,
        "aicore_mean_percent": statistics.fmean(aicore_values) if aicore_values else None,
        "aicore_max_percent": max(aicore_values) if aicore_values else None,
        "npu_memory_mean_mb": (statistics.fmean(npu_memory_values) if npu_memory_values else None),
        "npu_memory_max_mb": max(npu_memory_values) if npu_memory_values else None,
        "system_mem_available_min_mb": min(available_values) if available_values else None,
        "vm_swap_max_mb": max(vm_swap_values) if vm_swap_values else None,
    }


def _round_metrics(
    records: list[dict[str, Any]],
    telemetry: list[dict[str, Any]],
    *,
    round_index: int,
    elapsed_seconds: float,
    idle_power_w: float | None,
) -> dict[str, Any]:
    total = _distribution([row["total_ms"] for row in records])
    execute = _distribution([row["execute_ms"] for row in records])
    tele = _telemetry_summary(telemetry)
    mean_power = tele["power_mean_w"]
    total_j_per_query = (
        mean_power * elapsed_seconds / len(records) if mean_power is not None else None
    )
    delta_power = (
        mean_power - idle_power_w if mean_power is not None and idle_power_w is not None else None
    )
    delta_j_per_query = (
        delta_power * elapsed_seconds / len(records) if delta_power is not None else None
    )
    return {
        "round": round_index,
        "requests": len(records),
        "elapsed_seconds": elapsed_seconds,
        "requests_per_second": len(records) / elapsed_seconds,
        "latency_total_ms": total,
        "latency_execute_only_ms": execute,
        "latency_h2d_mean_ms": statistics.fmean([row["h2d_ms"] for row in records]),
        "latency_d2h_mean_ms": statistics.fmean([row["d2h_ms"] for row in records]),
        "latency_postprocess_mean_ms": statistics.fmean([row["postprocess_ms"] for row in records]),
        "telemetry": tele,
        "total_npu_rail_j_per_query": total_j_per_query,
        "delta_npu_rail_j_per_query": delta_j_per_query,
    }


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "round",
        "sequence",
        "sample_id",
        "total_ms",
        "h2d_ms",
        "execute_ms",
        "d2h_ms",
        "postprocess_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    dev_payload = _load_json(args.dev_input)
    stress_payload = _load_json(args.stress_input)
    dev_samples = _decode_samples(dev_payload, include_reference=True)
    stress_samples = _decode_samples(stress_payload, include_reference=False)
    if len(dev_samples) < 1 or len(stress_samples) < 1:
        raise BenchmarkError("empty validation or performance input set")
    if stress_payload.get("split") != "stress":
        raise BenchmarkError("performance input must be the independent stress split")
    if not all(sample["sample_id"].startswith("dev_") for sample in dev_samples):
        raise BenchmarkError("validation input contains a non-Dev sample")
    if not all(sample["sample_id"].startswith("stress_") for sample in stress_samples):
        raise BenchmarkError("performance input contains a non-stress sample")

    before_acl = _memory_snapshot()
    rusage_process_start = _rusage_snapshot()
    runtime = AclRuntime(args.model, args.device_id)
    report: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "minirbt_h256_ascend310b4_fp16",
        "model_path": str(args.model),
        "model_bytes": args.model.stat().st_size,
        "model_sha256": _sha256_file(args.model),
        "inputs": {
            "dev_split": "dev",
            "dev_path": str(args.dev_input),
            "dev_sha256": _sha256_file(args.dev_input),
            "stress_split": stress_payload["split"],
            "stress_path": str(args.stress_input),
            "stress_sha256": _sha256_file(args.stress_input),
        },
        "protocol": {
            "rounds": args.rounds,
            "round_seconds": args.round_seconds,
            "minimum_requests_per_round": args.minimum_requests,
            "warmup_seconds": args.warmup_seconds,
            "idle_seconds": args.idle_seconds,
            "telemetry_interval_seconds": args.telemetry_interval,
            "sample_order": "cycle stress.jsonl tokenized inputs in fixed file order",
            "timing_scope": "H2D + acl.mdl.execute + stream sync + D2H + argmax postprocess",
            "power_scope": "npu-smi NPU rail only; not whole-board or wall power",
        },
        "environment": {
            "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.replace("\n", " "),
            "pid": os.getpid(),
        },
        "memory_before_acl_mb": before_acl,
        "rusage_process_start": rusage_process_start,
    }
    cleanup_errors: list[str] = []
    try:
        runtime.setup()
        after_setup = _memory_snapshot()
        report["memory_after_setup_mb"] = after_setup
        report["memory_delta_after_setup_mb"] = {
            "process_rss": after_setup["vm_rss_mb"] - before_acl["vm_rss_mb"],
            "process_hwm": after_setup["vm_hwm_mb"] - before_acl["vm_hwm_mb"],
            "system_available": before_acl["mem_available_mb"] - after_setup["mem_available_mb"],
        }
        report["environment"]["acl_version"] = str(runtime.acl.get_version())
        report["environment"]["soc_name"] = str(runtime.acl.get_soc_name())

        idle_sampler = TelemetrySampler(args.telemetry_interval)
        idle_sampler.start()
        time.sleep(args.idle_seconds)
        idle_samples = idle_sampler.stop()
        idle_summary = _telemetry_summary(idle_samples)
        idle_power_w = idle_summary["power_mean_w"]
        report["idle"] = {
            "summary": idle_summary,
            "samples": idle_samples,
            "sampler_error": idle_sampler.error,
        }

        dev_results: list[dict[str, Any]] = []
        for sample in dev_samples:
            metrics, intent, slot = runtime.execute(sample)
            reference_intent = runtime.np.asarray(
                sample["reference_intent_logits"], dtype=runtime.np.float32
            )
            reference_slot = runtime.np.asarray(
                sample["reference_slot_logits"], dtype=runtime.np.float32
            ).reshape(192, 41)
            expected_slots = runtime.np.asarray(
                sample["expected_slot_argmax"], dtype=runtime.np.int64
            )
            intent_diff = runtime.np.abs(intent.reshape(-1) - reference_intent)
            slot_diff = runtime.np.abs(
                slot[0, : sample["valid_len"]] - reference_slot[: sample["valid_len"]]
            )
            result = {
                "sample_id": sample["sample_id"],
                "valid_len": sample["valid_len"],
                "intent_argmax": metrics["intent_argmax"],
                "expected_intent_argmax": sample["expected_intent_argmax"],
                "intent_argmax_match": metrics["intent_argmax"] == sample["expected_intent_argmax"],
                "slot_argmax_match_count": int((metrics["slot_argmax"] == expected_slots).sum()),
                "slot_argmax_total": sample["valid_len"],
                "slot_argmax_match_rate": float((metrics["slot_argmax"] == expected_slots).mean()),
                "intent_finite": metrics["intent_finite"],
                "slot_finite": metrics["slot_finite"],
                "intent_max_abs_diff": float(intent_diff.max()),
                "intent_mean_abs_diff": float(intent_diff.mean()),
                "slot_valid_max_abs_diff": float(slot_diff.max()),
                "slot_valid_mean_abs_diff": float(slot_diff.mean()),
                "execute_ms": metrics["execute_ms"],
            }
            result["pass"] = bool(
                result["intent_argmax_match"]
                and result["slot_argmax_match_rate"] == 1.0
                and result["intent_finite"]
                and result["slot_finite"]
            )
            dev_results.append(result)
        report["dev_validation"] = {
            "samples": dev_results,
            "all_pass": all(item["pass"] for item in dev_results),
        }
        if not report["dev_validation"]["all_pass"]:
            raise BenchmarkError("one or more fixed Dev validation samples failed")

        warmup_started = time.perf_counter()
        warmup_count = 0
        warmup_deadline = warmup_started + args.warmup_seconds
        while time.perf_counter() < warmup_deadline:
            sample = stress_samples[warmup_count % len(stress_samples)]
            runtime.execute(sample)
            warmup_count += 1
        warmup_elapsed = time.perf_counter() - warmup_started
        report["warmup"] = {
            "requests": warmup_count,
            "elapsed_seconds": warmup_elapsed,
            "requests_per_second": warmup_count / warmup_elapsed,
        }
        rusage_before_rounds = _rusage_snapshot()

        all_records: list[dict[str, Any]] = []
        all_telemetry: list[dict[str, Any]] = []
        rounds: list[dict[str, Any]] = []
        sequence = 0
        for round_index in range(1, args.rounds + 1):
            sampler = TelemetrySampler(args.telemetry_interval)
            sampler.start()
            round_started = time.perf_counter()
            records: list[dict[str, Any]] = []
            while True:
                elapsed = time.perf_counter() - round_started
                if len(records) >= args.minimum_requests and elapsed >= args.round_seconds:
                    break
                sample = stress_samples[len(records) % len(stress_samples)]
                metrics, _, _ = runtime.execute(sample)
                record = {
                    "round": round_index,
                    "sequence": sequence,
                    "sample_id": sample["sample_id"],
                    "total_ms": metrics["total_ms"],
                    "h2d_ms": metrics["h2d_ms"],
                    "execute_ms": metrics["execute_ms"],
                    "d2h_ms": metrics["d2h_ms"],
                    "postprocess_ms": metrics["postprocess_ms"],
                }
                records.append(record)
                all_records.append(record)
                sequence += 1
            elapsed_seconds = time.perf_counter() - round_started
            telemetry = sampler.stop()
            all_telemetry.extend(telemetry)
            round_result = _round_metrics(
                records,
                telemetry,
                round_index=round_index,
                elapsed_seconds=elapsed_seconds,
                idle_power_w=idle_power_w,
            )
            round_result["telemetry"]["sampler_error"] = sampler.error
            round_result["telemetry"]["samples"] = telemetry
            rounds.append(round_result)

        report["rounds"] = rounds
        report["latency_csv"] = str(args.latency_csv)
        after_rounds = _memory_snapshot()
        report["memory_after_rounds_mb"] = after_rounds
        report["memory_delta_after_rounds_mb"] = {
            "process_rss": after_rounds["vm_rss_mb"] - before_acl["vm_rss_mb"],
            "process_hwm": after_rounds["vm_hwm_mb"] - before_acl["vm_hwm_mb"],
            "system_available": before_acl["mem_available_mb"] - after_rounds["mem_available_mb"],
        }
        report["rusage_before_rounds"] = rusage_before_rounds
        report["rusage_after_rounds"] = _rusage_snapshot()
        report["telemetry_all_samples"] = all_telemetry
        report["_records_for_csv"] = all_records
        return report
    finally:
        cleanup_errors.extend(runtime.cleanup())
        report["cleanup_errors"] = cleanup_errors
        if cleanup_errors:
            raise BenchmarkError(f"ACL cleanup failed: {cleanup_errors}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dev-input", type=Path, required=True)
    parser.add_argument("--stress-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency-csv", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round-seconds", type=float, default=30.0)
    parser.add_argument("--minimum-requests", type=int, default=1000)
    parser.add_argument("--warmup-seconds", type=float, default=10.0)
    parser.add_argument("--idle-seconds", type=float, default=15.0)
    parser.add_argument("--telemetry-interval", type=float, default=10.0)
    parser.add_argument("--device-id", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_benchmark(args)
        report["summary"] = summarize_rounds(
            report["rounds"],
            report["idle"]["summary"],
            dev_all_pass=report["dev_validation"]["all_pass"],
            minimum_requests=args.minimum_requests,
            minimum_seconds=args.round_seconds,
            rusage_before=report["rusage_before_rounds"],
            rusage_after=report["rusage_after_rounds"],
            memory_after_rounds=report["memory_after_rounds_mb"],
        )
        report["status"] = "passed" if report["summary"]["all_pass"] else "failed"
        report["summary"]["memory"] = {
            "after_setup": report["memory_delta_after_setup_mb"],
            "after_rounds": report["memory_delta_after_rounds_mb"],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.latency_csv.parent.mkdir(parents=True, exist_ok=True)
        _write_csv(args.latency_csv, report.pop("_records_for_csv"))
        report["report_path"] = str(args.output)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        return 0 if report["status"] == "passed" else 2
    except (OSError, ValueError, BenchmarkError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def summarize_rounds(
    rounds: list[dict[str, Any]],
    idle_summary: dict[str, Any],
    *,
    dev_all_pass: bool,
    minimum_requests: int,
    minimum_seconds: float,
    rusage_before: dict[str, float],
    rusage_after: dict[str, float],
    memory_after_rounds: dict[str, Any],
) -> dict[str, Any]:
    metric_paths = {
        "requests": lambda item: [item["requests"]],
        "elapsed_seconds": lambda item: [item["elapsed_seconds"]],
        "requests_per_second": lambda item: [item["requests_per_second"]],
        "total_ms_p50": lambda item: [item["latency_total_ms"]["p50"]],
        "total_ms_p95": lambda item: [item["latency_total_ms"]["p95"]],
        "execute_ms_p50": lambda item: [item["latency_execute_only_ms"]["p50"]],
        "execute_ms_p95": lambda item: [item["latency_execute_only_ms"]["p95"]],
        "power_mean_w": lambda item: [item["telemetry"]["power_mean_w"]],
        "temperature_max_c": lambda item: [item["telemetry"]["temperature_max_c"]],
        "aicore_mean_percent": lambda item: [item["telemetry"]["aicore_mean_percent"]],
        "npu_memory_max_mb": lambda item: [item["telemetry"]["npu_memory_max_mb"]],
        "total_npu_rail_j_per_query": lambda item: [item["total_npu_rail_j_per_query"]],
        "delta_npu_rail_j_per_query": lambda item: [item["delta_npu_rail_j_per_query"]],
    }
    summary: dict[str, Any] = {"idle": idle_summary, "metrics": {}}
    for name, getter in metric_paths.items():
        values: list[float] = []
        for item in rounds:
            raw = getter(item)[0]
            if raw is not None:
                values.append(float(raw))
        if values:
            summary["metrics"][name] = _summary_stats(values)
        else:
            summary["metrics"][name] = None
    major_faults_delta = rusage_after["major_faults"] - rusage_before["major_faults"]
    max_vm_swap_mb = max(
        [memory_after_rounds["vm_swap_mb"]]
        + [sample["vm_swap_mb"] for item in rounds for sample in item["telemetry"]["samples"]]
    )
    sampler_errors = [
        item["telemetry"]["sampler_error"]
        for item in rounds
        if item["telemetry"]["sampler_error"] is not None
    ]
    summary["checks"] = {
        "dev_validation_all_pass": dev_all_pass,
        "rounds_count": len(rounds),
        "all_rounds_meet_duration_and_request_floor": all(
            item["requests"] >= minimum_requests and item["elapsed_seconds"] >= minimum_seconds
            for item in rounds
        ),
        "all_rounds_positive_latency": all(
            item["latency_total_ms"]["p50"] > 0 and item["latency_total_ms"]["p95"] > 0
            for item in rounds
        ),
        "major_faults_delta": major_faults_delta,
        "major_faults_zero": major_faults_delta == 0,
        "process_vm_swap_max_mb": max_vm_swap_mb,
        "process_swap_zero": max_vm_swap_mb == 0,
        "telemetry_sampler_errors": sampler_errors,
        "telemetry_complete": not sampler_errors
        and all(item["telemetry"]["sample_count"] > 0 for item in rounds),
    }
    summary["all_pass"] = all(
        (
            dev_all_pass,
            len(rounds) >= 1,
            summary["checks"]["all_rounds_meet_duration_and_request_floor"],
            summary["checks"]["all_rounds_positive_latency"],
            summary["checks"]["major_faults_zero"],
            summary["checks"]["process_swap_zero"],
            summary["checks"]["telemetry_complete"],
        )
    )
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
