"""Benchmark llama-server CPU inference on Ascend 310B4 using Python 3.10 stdlib only.

Measures client-side TTFT P50/P95, end-to-end latency P50/P95, server-reported
prompt/decode timings and cache reuse (`cache_n`), dual memory metrics (server
VmRSS/VmHWM and system MemAvailable delta), swap/major-fault guards, and idle
NPU device rail telemetry (`npu-smi info`, explicitly NOT whole-board CPU power).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import re
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STOP_STRINGS = ["<|im_end|>", "<|endoftext|>"]


class LlamaCpuBenchError(RuntimeError):
    """Raised when benchmark guards, server startup, or cache invariants fail."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _median_std(values: list[float | None]) -> dict[str, float | None]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"median": None, "stddev": None}
    return {
        "median": round(statistics.median(clean), 4),
        "stddev": round(statistics.stdev(clean), 4) if len(clean) >= 2 else 0.0,
    }


def parse_proc_meminfo(text: str) -> dict[str, float]:
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        parts = raw.strip().split()
        if parts:
            values[key] = int(parts[0])
    return {
        "mem_total_mb": values.get("MemTotal", 0) / 1024.0,
        "mem_available_mb": values.get("MemAvailable", 0) / 1024.0,
        "swap_total_mb": values.get("SwapTotal", 0) / 1024.0,
        "swap_free_mb": values.get("SwapFree", 0) / 1024.0,
    }


def parse_proc_status(text: str) -> dict[str, float]:
    fields: dict[str, float] = {"vm_rss_mb": 0.0, "vm_hwm_mb": 0.0, "vm_swap_mb": 0.0}
    mapping = {
        "VmRSS": "vm_rss_mb",
        "VmHWM": "vm_hwm_mb",
        "VmSwap": "vm_swap_mb",
    }
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        out_key = mapping.get(key.strip())
        if out_key is not None:
            parts = raw.strip().split()
            if parts:
                fields[out_key] = int(parts[0]) / 1024.0
    return fields


def parse_proc_stat(text: str) -> dict[str, int]:
    """Parse minflt/majflt/utime/stime robustly even when comm contains spaces or parens."""
    close_idx = text.rfind(")")
    if close_idx == -1:
        raise LlamaCpuBenchError(f"cannot parse /proc/<pid>/stat: {text!r}")
    rest = text[close_idx + 1 :].strip().split()
    # Field 1 is pid, field 2 is (comm), so rest[0] is field 3 (state).
    # minflt=field 10 (rest[7]), majflt=field 12 (rest[9]), utime=field 14 (rest[11]),
    # stime=field 15 (rest[12]).
    if len(rest) < 13:
        raise LlamaCpuBenchError(f"truncated /proc/<pid>/stat fields: {len(rest)}")
    return {
        "minflt": int(rest[7]),
        "majflt": int(rest[9]),
        "utime_ticks": int(rest[11]),
        "stime_ticks": int(rest[12]),
    }


def parse_npu_smi(output: str) -> dict[str, Any]:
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
        raise LlamaCpuBenchError(f"cannot parse npu-smi info:\n{output}")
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


def _snapshot_memory(server_pid: int | None) -> dict[str, Any]:
    snap: dict[str, Any] = parse_proc_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8"))
    if server_pid is not None:
        status_path = Path(f"/proc/{server_pid}/status")
        stat_path = Path(f"/proc/{server_pid}/stat")
        if status_path.is_file():
            snap.update(
                {
                    f"server_{k}": v
                    for k, v in parse_proc_status(status_path.read_text(encoding="utf-8")).items()
                }
            )
        if stat_path.is_file():
            snap.update(
                {
                    f"server_{k}": v
                    for k, v in parse_proc_stat(stat_path.read_text(encoding="utf-8")).items()
                }
            )
    return snap


def _capture_telemetry(server_pid: int | None) -> dict[str, Any]:
    ts = time.perf_counter()
    reading: dict[str, Any] = {"timestamp_s": ts}
    completed = subprocess.run(
        ["npu-smi", "info"],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    if completed.returncode == 0:
        reading.update(parse_npu_smi(completed.stdout))
    else:
        reading["npu_smi_error"] = f"rc={completed.returncode}: {completed.stderr.strip()}"
    reading.update(_snapshot_memory(server_pid))
    return reading


class TelemetrySampler(threading.Thread):
    def __init__(self, interval_seconds: float, server_pid: int | None) -> None:
        super().__init__(daemon=True)
        self.interval_seconds = interval_seconds
        self.server_pid = server_pid
        self.samples: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.samples.append(_capture_telemetry(self.server_pid))
            except Exception as exc:
                self.error = exc
                return
            self._stop_event.wait(self.interval_seconds)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=max(5.0, self.interval_seconds + 2.0))


def _summarize_telemetry(samples: list[dict[str, Any]]) -> dict[str, Any]:
    def _vals(key: str) -> list[float]:
        return [float(s[key]) for s in samples if isinstance(s.get(key), (int, float))]

    powers = _vals("power_w")
    temps = _vals("temperature_c")
    aicore = _vals("aicore_percent")
    npu_mem = _vals("npu_memory_used_mb")
    mem_avail = _vals("mem_available_mb")
    swap_free = _vals("swap_free_mb")
    rss = _vals("server_vm_rss_mb")
    hwm = _vals("server_vm_hwm_mb")
    vm_swap = _vals("server_vm_swap_mb")
    return {
        "sample_count": len(samples),
        "power_rail_note": "npu-smi NPU device rail (NPU idle during CPU inference)",
        "npu_power_w_mean": round(statistics.mean(powers), 3) if powers else None,
        "npu_power_w_max": max(powers) if powers else None,
        "npu_temp_c_max": max(temps) if temps else None,
        "npu_aicore_pct_mean": round(statistics.mean(aicore), 3) if aicore else None,
        "npu_mem_used_mb_max": max(npu_mem) if npu_mem else None,
        "sys_mem_available_mb_min": min(mem_avail) if mem_avail else None,
        "sys_swap_free_mb_min": min(swap_free) if swap_free else None,
        "server_vm_rss_mb_max": max(rss) if rss else None,
        "server_vm_hwm_mb_max": max(hwm) if hwm else None,
        "server_vm_swap_mb_max": max(vm_swap) if vm_swap else None,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_for_server(
    base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 180.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise LlamaCpuBenchError(f"llama-server exited early with code {proc.returncode}")
        try:
            health = _http_json(f"{base_url}/health", timeout=5.0)
            if isinstance(health, dict) and health.get("status") == "ok":
                return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        time.sleep(0.5)
    raise LlamaCpuBenchError(f"llama-server failed to become ready within {timeout_s}s")


def parse_sse_completion_stream(
    lines: list[bytes] | Any,
    *,
    started_s: float,
    clock: Any = time.perf_counter,
) -> dict[str, Any]:
    """Parse llama-server SSE stream, capturing true client TTFT and final timings."""
    first_token_s: float | None = None
    chunks: list[str] = []
    final_event: dict[str, Any] = {}
    event_count = 0

    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        event = json.loads(data_str)
        event_count += 1
        content = event.get("content")
        if isinstance(content, str) and content:
            if first_token_s is None:
                first_token_s = clock()
            chunks.append(content)
        final_event = event
        if event.get("stop") is True:
            break

    ended_s = clock()
    full_text = "".join(chunks)
    timings = final_event.get("timings") or {}
    prompt_n = int(timings.get("prompt_n", 0) or 0)
    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    predicted_n = int(timings.get("predicted_n", final_event.get("tokens_predicted", 0)) or 0)
    predicted_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
    cache_n = int(timings.get("cache_n", 0) or 0)
    tokens_cached = final_event.get("tokens_cached")
    if tokens_cached is not None:
        tokens_cached = int(tokens_cached)
    decode_tok_s = (predicted_n / (predicted_ms / 1000.0)) if predicted_ms > 0 else None
    client_ttft_ms = ((first_token_s - started_s) * 1000.0) if first_token_s is not None else None
    client_e2e_ms = (ended_s - started_s) * 1000.0
    return {
        "content": full_text,
        "output_sha256": _sha256_text(full_text),
        "event_count": event_count,
        "client_ttft_ms": client_ttft_ms,
        "client_e2e_ms": client_e2e_ms,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "decode_tok_s": decode_tok_s,
        "cache_n": cache_n,
        "tokens_cached": tokens_cached,
        "stopped_eos": bool(final_event.get("stopped_eos", False)),
        "stopped_word": bool(final_event.get("stopped_word", False)),
        "stopped_limit": bool(final_event.get("stopped_limit", False)),
        "stop_type": final_event.get("stop_type"),
    }


def _stream_completion(
    host: str,
    port: int,
    *,
    prompt: str,
    max_new_tokens: int,
    cache_prompt: bool,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    payload = {
        "prompt": prompt,
        "stream": True,
        "n_predict": max_new_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": 0,
        "cache_prompt": cache_prompt,
        "stop": STOP_STRINGS,
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    started_s = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/completion",
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise LlamaCpuBenchError(f"/completion HTTP {resp.status}: {err_body[:500]}")
        return parse_sse_completion_stream(resp, started_s=started_s)
    finally:
        conn.close()


def _detect_mmap_flag(llama_server: Path, mmap_mode: str) -> list[str]:
    completed = subprocess.run(
        [str(llama_server), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    help_text = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if "--load-mode" in help_text:
        return ["--load-mode", "mmap" if mmap_mode == "mmap" else "none"]
    if mmap_mode == "no_mmap" and "--no-mmap" in help_text:
        return ["--no-mmap"]
    return []


def _load_prompt_bundle(path: Path) -> dict[str, Any]:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    for key in ("zero_shot_base", "few_shot5_base", "schema_switch_probes"):
        for item in bundle.get(key, []):
            if item.get("split") == "locked_test":
                raise LlamaCpuBenchError(f"Refusing locked_test row in prompt bundle ({key})")
    return bundle


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if not args.llama_server.is_file():
        raise LlamaCpuBenchError(f"llama-server not found: {args.llama_server}")
    if not args.gguf_path.is_file():
        raise LlamaCpuBenchError(f"GGUF model not found: {args.gguf_path}")

    gguf_sha = _sha256_file(args.gguf_path)
    if args.expected_gguf_sha256 and gguf_sha != args.expected_gguf_sha256:
        raise LlamaCpuBenchError(
            f"GGUF SHA-256 mismatch: expected={args.expected_gguf_sha256}, actual={gguf_sha}"
        )

    bundle = _load_prompt_bundle(args.prompts_json)
    prompts: list[dict[str, Any]] = list(bundle[args.prompt_set])
    if not prompts:
        raise LlamaCpuBenchError(f"prompt set {args.prompt_set!r} is empty")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    server_log_path = output_dir / "llama_server.log"

    before_mem = _snapshot_memory(None)
    before_npu = _capture_telemetry(None)
    mmap_flags = _detect_mmap_flag(args.llama_server, args.mmap_mode)
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(args.llama_server),
        "-m",
        str(args.gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        "1",
        "-ngl",
        "0",
        "-t",
        str(args.threads),
        "-tb",
        str(args.threads),
        "-c",
        str(args.ctx_size),
        "-b",
        str(args.batch_size),
        "-ub",
        str(args.ubatch_size),
        *mmap_flags,
    ]

    started_at_utc = _utc_now()
    cache_enabled = args.cache_mode == "on"
    round_summaries: list[dict[str, Any]] = []
    per_request_rows: list[dict[str, Any]] = []
    schema_switch_report: dict[str, Any] | None = None
    template_checks: list[dict[str, Any]] = []
    token_stats: dict[str, Any] = {}
    after_load_mem: dict[str, Any] = {}
    idle_summary: dict[str, Any] = {}
    server_exit_code: int | None = None

    with server_log_path.open("wb") as server_log:
        proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            _wait_for_server(base_url, proc, timeout_s=args.startup_timeout)
            after_load_mem = _snapshot_memory(proc.pid)

            # Optional /apply-template parity check against host-rendered ChatML.
            for item in prompts[:3]:
                try:
                    tpl_resp = _http_json(
                        f"{base_url}/apply-template",
                        {"messages": item["messages"]},
                        timeout=30.0,
                    )
                    rendered = tpl_resp.get("prompt")
                    exact = rendered == item["prompt"]
                    template_checks.append(
                        {
                            "sample_id": item["sample_id"],
                            "supported": True,
                            "exact_match": exact,
                        }
                    )
                    if not exact:
                        raise LlamaCpuBenchError(f"/apply-template mismatch on {item['sample_id']}")
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
                        template_checks.append(
                            {
                                "sample_id": item["sample_id"],
                                "supported": False,
                                "exact_match": None,
                            }
                        )
                        break
                    raise

            # Tokenize all prompts to verify context window budget.
            prompt_tok_lens: list[int] = []
            for item in prompts:
                tok_resp = _http_json(
                    f"{base_url}/tokenize",
                    {"content": item["prompt"], "add_special": False, "parse_special": True},
                    timeout=30.0,
                )
                n_tok = len(tok_resp["tokens"])
                prompt_tok_lens.append(n_tok)
                if n_tok + args.max_new_tokens > args.ctx_size:
                    raise LlamaCpuBenchError(
                        f"prompt {item['sample_id']} ({n_tok} tok) + max_new_tokens "
                        f"({args.max_new_tokens}) exceeds ctx_size ({args.ctx_size})"
                    )
            token_stats = {
                "count": len(prompt_tok_lens),
                "min_tokens": min(prompt_tok_lens),
                "mean_tokens": round(statistics.mean(prompt_tok_lens), 2),
                "max_tokens": max(prompt_tok_lens),
            }

            # Idle baseline telemetry.
            idle_sampler = TelemetrySampler(args.telemetry_interval, proc.pid)
            idle_sampler.start()
            time.sleep(args.idle_seconds)
            idle_sampler.stop()
            idle_summary = _summarize_telemetry(idle_sampler.samples)

            # Warmup (excluded from statistics).
            for w_idx in range(args.warmup_requests):
                item = prompts[w_idx % len(prompts)]
                res = _stream_completion(
                    "127.0.0.1",
                    port,
                    prompt=item["prompt"],
                    max_new_tokens=args.max_new_tokens,
                    cache_prompt=cache_enabled,
                )
                print(
                    f"WARMUP {w_idx + 1}/{args.warmup_requests} "
                    f"id={item['sample_id']} cache_n={res['cache_n']} "
                    f"prompt_n={res['prompt_n']} ttft_ms={res['client_ttft_ms']} "
                    f"e2e_ms={res['client_e2e_ms']:.1f} pred_n={res['predicted_n']}",
                    flush=True,
                )

            # Formal rounds.
            for round_idx in range(1, args.rounds + 1):
                start_mem = _snapshot_memory(proc.pid)
                sampler = TelemetrySampler(args.telemetry_interval, proc.pid)
                sampler.start()
                round_start_s = time.perf_counter()
                round_rows: list[dict[str, Any]] = []
                req_idx = 0
                while True:
                    item = prompts[req_idx % len(prompts)]
                    res = _stream_completion(
                        "127.0.0.1",
                        port,
                        prompt=item["prompt"],
                        max_new_tokens=args.max_new_tokens,
                        cache_prompt=cache_enabled,
                    )
                    req_idx += 1
                    row_rec = {
                        "round": round_idx,
                        "req_index": req_idx,
                        "sample_id": item["sample_id"],
                        "cache_mode": args.cache_mode,
                        "prompt_n": res["prompt_n"],
                        "cache_n": res["cache_n"],
                        "tokens_cached": res["tokens_cached"],
                        "predicted_n": res["predicted_n"],
                        "client_ttft_ms": (
                            round(res["client_ttft_ms"], 3)
                            if res["client_ttft_ms"] is not None
                            else None
                        ),
                        "client_e2e_ms": round(res["client_e2e_ms"], 3),
                        "server_prompt_ms": round(res["prompt_ms"], 3),
                        "server_predicted_ms": round(res["predicted_ms"], 3),
                        "decode_tok_s": (
                            round(res["decode_tok_s"], 3)
                            if res["decode_tok_s"] is not None
                            else None
                        ),
                        "stop_type": res["stop_type"],
                        "output_sha256": res["output_sha256"],
                    }
                    round_rows.append(row_rec)
                    per_request_rows.append(row_rec)
                    if req_idx == 1 or req_idx % 20 == 0:
                        print(
                            f"ROUND {round_idx} req={req_idx} id={item['sample_id']} "
                            f"cache_n={res['cache_n']} prompt_n={res['prompt_n']} "
                            f"ttft={row_rec['client_ttft_ms']}ms e2e={row_rec['client_e2e_ms']}ms "
                            f"dec={row_rec['decode_tok_s']}tok/s",
                            flush=True,
                        )
                    elapsed_s = time.perf_counter() - round_start_s
                    if req_idx >= args.min_requests and elapsed_s >= args.min_seconds:
                        break
                round_elapsed_s = time.perf_counter() - round_start_s
                sampler.stop()
                if sampler.error is not None:
                    raise LlamaCpuBenchError(f"telemetry sampler failed: {sampler.error}")
                end_mem = _snapshot_memory(proc.pid)

                # Cache assertions.
                cache_ns = [int(r["cache_n"]) for r in round_rows]
                if not cache_enabled and any(c != 0 for c in cache_ns):
                    raise LlamaCpuBenchError(
                        f"cache_mode=off expected cache_n==0, got max={max(cache_ns)}"
                    )
                if cache_enabled and args.min_requests >= 2 and max(cache_ns) == 0:
                    raise LlamaCpuBenchError(
                        "cache_mode=on expected cache_n>0 on warm requests, got all zeros"
                    )

                ttfts = [
                    float(r["client_ttft_ms"])
                    for r in round_rows
                    if r["client_ttft_ms"] is not None
                ]
                e2es = [float(r["client_e2e_ms"]) for r in round_rows]
                prompt_mss = [float(r["server_prompt_ms"]) for r in round_rows]
                dec_tps = [
                    float(r["decode_tok_s"]) for r in round_rows if r["decode_tok_s"] is not None
                ]
                pred_ns = [int(r["predicted_n"]) for r in round_rows]
                tel_sum = _summarize_telemetry(sampler.samples)
                majflt_delta = (
                    end_mem.get("server_majflt", 0) - start_mem.get("server_majflt", 0)
                    if "server_majflt" in end_mem and "server_majflt" in start_mem
                    else None
                )
                round_summary = {
                    "round": round_idx,
                    "requests": len(round_rows),
                    "elapsed_s": round(round_elapsed_s, 4),
                    "req_per_s": round(len(round_rows) / round_elapsed_s, 4),
                    "ttft_p50_ms": round(_percentile(ttfts, 50.0), 3) if ttfts else None,
                    "ttft_p95_ms": round(_percentile(ttfts, 95.0), 3) if ttfts else None,
                    "server_prompt_p50_ms": round(_percentile(prompt_mss, 50.0), 3),
                    "server_prompt_p95_ms": round(_percentile(prompt_mss, 95.0), 3),
                    "e2e_p50_ms": round(_percentile(e2es, 50.0), 3),
                    "e2e_p95_ms": round(_percentile(e2es, 95.0), 3),
                    "decode_tok_s_mean": round(statistics.mean(dec_tps), 3) if dec_tps else None,
                    "decode_tok_s_p50": round(_percentile(dec_tps, 50.0), 3) if dec_tps else None,
                    "cache_n_min": min(cache_ns),
                    "cache_n_mean": round(statistics.mean(cache_ns), 2),
                    "cache_n_max": max(cache_ns),
                    "cache_hit_requests": sum(1 for c in cache_ns if c > 0),
                    "predicted_n_mean": round(statistics.mean(pred_ns), 2),
                    "server_majflt_delta": majflt_delta,
                    "server_vm_swap_end_mb": end_mem.get("server_vm_swap_mb"),
                    "server_vm_hwm_end_mb": end_mem.get("server_vm_hwm_mb"),
                    "mem_available_end_mb": end_mem.get("mem_available_mb"),
                    "telemetry": tel_sum,
                }
                round_summaries.append(round_summary)

            # Optional 5-step schema switch probe (Cache OFF reference vs Cache ON LCP).
            if args.run_schema_switch:
                probes = list(bundle["schema_switch_probes"])
                off_refs: list[dict[str, Any]] = []
                for p in probes:
                    ref = _stream_completion(
                        "127.0.0.1",
                        port,
                        prompt=p["prompt"],
                        max_new_tokens=args.max_new_tokens,
                        cache_prompt=False,
                    )
                    off_refs.append(ref)

                # Prime slot with an unrelated short request before sequential Cache-ON test.
                _stream_completion(
                    "127.0.0.1",
                    port,
                    prompt="<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                    max_new_tokens=4,
                    cache_prompt=True,
                )

                transitions: list[dict[str, Any]] = []
                all_exact = True
                for p, ref in zip(probes, off_refs, strict=True):
                    on_res = _stream_completion(
                        "127.0.0.1",
                        port,
                        prompt=p["prompt"],
                        max_new_tokens=args.max_new_tokens,
                        cache_prompt=True,
                    )
                    exact_match = on_res["content"] == ref["content"]
                    if not exact_match:
                        all_exact = False
                    transitions.append(
                        {
                            "probe_name": p["probe_name"],
                            "sample_id": p["sample_id"],
                            "schema_id": p["schema_id"],
                            "expected_prefix_behavior": p["expected_prefix_behavior"],
                            "cache_off": {
                                "cache_n": ref["cache_n"],
                                "prompt_n": ref["prompt_n"],
                                "client_ttft_ms": (
                                    round(ref["client_ttft_ms"], 3)
                                    if ref["client_ttft_ms"] is not None
                                    else None
                                ),
                                "server_prompt_ms": round(ref["prompt_ms"], 3),
                                "client_e2e_ms": round(ref["client_e2e_ms"], 3),
                                "predicted_n": ref["predicted_n"],
                                "output_sha256": ref["output_sha256"],
                            },
                            "cache_on": {
                                "cache_n": on_res["cache_n"],
                                "prompt_n": on_res["prompt_n"],
                                "tokens_cached": on_res["tokens_cached"],
                                "client_ttft_ms": (
                                    round(on_res["client_ttft_ms"], 3)
                                    if on_res["client_ttft_ms"] is not None
                                    else None
                                ),
                                "server_prompt_ms": round(on_res["prompt_ms"], 3),
                                "client_e2e_ms": round(on_res["client_e2e_ms"], 3),
                                "predicted_n": on_res["predicted_n"],
                                "output_sha256": on_res["output_sha256"],
                            },
                            "exact_output_match": exact_match,
                            "output_preview": on_res["content"][:160],
                        }
                    )
                schema_switch_report = {
                    "schema_version": 1,
                    "generated_at_utc": _utc_now(),
                    "gguf_file": args.gguf_path.name,
                    "gguf_sha256": gguf_sha,
                    "all_exact_output_match": all_exact,
                    "transitions": transitions,
                }
                (output_dir / "schema_switch.json").write_text(
                    json.dumps(schema_switch_report, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
        finally:
            proc.terminate()
            try:
                server_exit_code = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                server_exit_code = proc.wait(timeout=5)

    # Aggregate across rounds.
    hwms = [
        r["server_vm_hwm_end_mb"] for r in round_summaries if r["server_vm_hwm_end_mb"] is not None
    ]
    mem_avail_mins = [
        r["telemetry"]["sys_mem_available_mb_min"]
        for r in round_summaries
        if r["telemetry"]["sys_mem_available_mb_min"] is not None
    ]
    vm_swap_maxs = [
        r["telemetry"]["server_vm_swap_mb_max"]
        for r in round_summaries
        if r["telemetry"]["server_vm_swap_mb_max"] is not None
    ]
    majflt_deltas = [
        r["server_majflt_delta"] for r in round_summaries if r["server_majflt_delta"] is not None
    ]
    mem_delta_mb = (
        round(before_mem["mem_available_mb"] - min(mem_avail_mins), 2) if mem_avail_mins else None
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "started_at_utc": started_at_utc,
        "finished_at_utc": _utc_now(),
        "platform": "Atlas 200I A2 / Ascend310B4",
        "backend": "llama-server ARM CPU",
        "config": {
            "gguf_path": str(args.gguf_path),
            "gguf_file": args.gguf_path.name,
            "gguf_bytes": args.gguf_path.stat().st_size,
            "gguf_sha256": gguf_sha,
            "prompt_set": args.prompt_set,
            "prompt_version": bundle["prompt_versions"][args.prompt_set],
            "cache_mode": args.cache_mode,
            "mmap_mode": args.mmap_mode,
            "mmap_flags": mmap_flags,
            "threads": args.threads,
            "ctx_size": args.ctx_size,
            "batch_size": args.batch_size,
            "ubatch_size": args.ubatch_size,
            "max_new_tokens": args.max_new_tokens,
            "rounds": args.rounds,
            "min_requests": args.min_requests,
            "min_seconds": args.min_seconds,
            "warmup_requests": args.warmup_requests,
            "idle_seconds": args.idle_seconds,
            "telemetry_interval_s": args.telemetry_interval,
        },
        "command": cmd,
        "server_exit_code": server_exit_code,
        "template_parity": template_checks,
        "prompt_token_stats": token_stats,
        "memory": {
            "before_server_start": before_mem,
            "after_server_loaded": after_load_mem,
            "server_vm_hwm_max_mb": round(max(hwms), 2) if hwms else None,
            "sys_mem_available_min_mb": round(min(mem_avail_mins), 2) if mem_avail_mins else None,
            "sys_mem_available_delta_mb": mem_delta_mb,
            "server_vm_swap_max_mb": round(max(vm_swap_maxs), 2) if vm_swap_maxs else None,
            "server_majflt_delta_total": sum(majflt_deltas) if majflt_deltas else None,
        },
        "npu_before": before_npu,
        "idle_telemetry": idle_summary,
        "power_rail_note": (
            "npu-smi reports the NPU device rail only (NPU remains idle during ARM CPU "
            "inference); whole-board / CPU power cannot be read via npu-smi."
        ),
        "rounds": round_summaries,
        "aggregate": {
            "req_per_s": _median_std([r["req_per_s"] for r in round_summaries]),
            "ttft_p50_ms": _median_std([r["ttft_p50_ms"] for r in round_summaries]),
            "ttft_p95_ms": _median_std([r["ttft_p95_ms"] for r in round_summaries]),
            "server_prompt_p50_ms": _median_std(
                [r["server_prompt_p50_ms"] for r in round_summaries]
            ),
            "server_prompt_p95_ms": _median_std(
                [r["server_prompt_p95_ms"] for r in round_summaries]
            ),
            "e2e_p50_ms": _median_std([r["e2e_p50_ms"] for r in round_summaries]),
            "e2e_p95_ms": _median_std([r["e2e_p95_ms"] for r in round_summaries]),
            "decode_tok_s_mean": _median_std([r["decode_tok_s_mean"] for r in round_summaries]),
            "decode_tok_s_p50": _median_std([r["decode_tok_s_p50"] for r in round_summaries]),
            "npu_idle_power_w": idle_summary.get("npu_power_w_mean"),
            "npu_load_power_w": _median_std(
                [r["telemetry"]["npu_power_w_mean"] for r in round_summaries]
            ),
        },
        "schema_switch_summary": (
            {
                "all_exact_output_match": schema_switch_report["all_exact_output_match"],
                "transition_count": len(schema_switch_report["transitions"]),
            }
            if schema_switch_report is not None
            else None
        ),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if per_request_rows:
        fieldnames = list(per_request_rows[0].keys())
        with (output_dir / "per_request.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_request_rows)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--gguf-path", type=Path, required=True)
    parser.add_argument("--expected-gguf-sha256")
    parser.add_argument("--prompts-json", type=Path, required=True)
    parser.add_argument(
        "--prompt-set",
        choices=["zero_shot_base", "few_shot5_base"],
        default="zero_shot_base",
    )
    parser.add_argument("--cache-mode", choices=["off", "on"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ctx-size", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--ubatch-size", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--mmap-mode", choices=["mmap", "no_mmap"], default="mmap")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--min-requests", type=int, default=100)
    parser.add_argument("--min-seconds", type=float, default=30.0)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--idle-seconds", type=float, default=20.0)
    parser.add_argument("--telemetry-interval", type=float, default=5.0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--run-schema-switch", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(args)
    except (LlamaCpuBenchError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(
        "CPU_BENCH_SUMMARY "
        + json.dumps(
            {
                "gguf_file": report["config"]["gguf_file"],
                "cache_mode": report["config"]["cache_mode"],
                "aggregate": report["aggregate"],
                "memory": {
                    "server_vm_hwm_max_mb": report["memory"]["server_vm_hwm_max_mb"],
                    "sys_mem_available_delta_mb": report["memory"]["sys_mem_available_delta_mb"],
                    "server_vm_swap_max_mb": report["memory"]["server_vm_swap_max_mb"],
                    "server_majflt_delta_total": report["memory"]["server_majflt_delta_total"],
                },
                "schema_switch_summary": report["schema_switch_summary"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
