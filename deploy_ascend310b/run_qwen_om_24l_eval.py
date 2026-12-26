#!/usr/bin/env python3
"""Ascend 310B4 CLI runner for 24-layer Qwen2.5-0.5B dynamic-dims .om (external embed).

Modes:
  parity    : Check S=1 and S=64 parity against ref_s1.npz/ref_s64.npz + warmup/timed execute.
  dev       : Run pre-tokenized Dev-32 samples (greedy, max_new_tokens=128) for Gate 3.
  benchmark : Run stress100 (Cache OFF / ON / both) + 5-step schema switch with npu-smi
              power/temperature sampling and full per-request CSV + summary JSON.

Compatible with board Python 3.10 (uses timezone.utc, depends only on acl + numpy).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from qwen_om_engine import (  # noqa: E402
    MODEL_INPUT_NAMES,
    PrefixCache,
    QwenOMEngine,
    npu_snapshot,
    sha256_file,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (rank - lo)) + ordered[hi] * (rank - lo)


class NpuTelemetrySampler:
    """Background npu-smi info power/temperature/AI-Core/mem sampler."""

    def __init__(self, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"ts": time.monotonic()}
        proc = subprocess.run(["npu-smi", "info"], check=False, capture_output=True, text=True)
        if proc.returncode == 0:
            m1 = re.search(
                r"\|\s*0\s+310B4\s*\|\s*(\w+)\s*\|\s*([0-9.]+|N/A)\s+([0-9.]+|N/A)",
                proc.stdout,
            )
            m2 = re.search(
                r"\|\s*0\s+0\s*\|\s*([^|]+)\|\s*([0-9.]+)\s+([0-9]+)\s*/\s*([0-9]+)",
                proc.stdout,
            )
            if m1 and m2:
                entry["health"] = m1.group(1)
                entry["power_w"] = None if m1.group(2) == "N/A" else float(m1.group(2))
                entry["temp_c"] = None if m1.group(3) == "N/A" else float(m1.group(3))
                entry["aicore_pct"] = float(m2.group(2))
                entry["mem_used_mb"] = int(m2.group(3))
        return entry

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._poll_once())
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if not self.samples:
            self.samples.append(self._poll_once())
        return list(self.samples)


def _summarize_telemetry(samples: list[dict[str, Any]]) -> dict[str, Any]:
    powers = [s["power_w"] for s in samples if s.get("power_w") is not None]
    temps = [s["temp_c"] for s in samples if s.get("temp_c") is not None]
    aicore = [s["aicore_pct"] for s in samples if s.get("aicore_pct") is not None]
    mem = [s["mem_used_mb"] for s in samples if s.get("mem_used_mb") is not None]
    return {
        "samples": len(samples),
        "power_mean_w": round(statistics.mean(powers), 3) if powers else None,
        "power_max_w": round(max(powers), 3) if powers else None,
        "temp_max_c": round(max(temps), 1) if temps else None,
        "aicore_mean_pct": round(statistics.mean(aicore), 2) if aicore else None,
        "mem_used_max_mb": max(mem) if mem else None,
        "all_health_ok": all(s.get("health") == "OK" for s in samples if "health" in s),
    }


def _compare(ref: np.ndarray, actual: np.ndarray, is_logits: bool) -> dict[str, Any]:
    r = ref.astype(np.float32)
    a = actual.astype(np.float32)
    diff = np.abs(r - a)
    denom = float(np.linalg.norm(a.reshape(-1)) * np.linalg.norm(r.reshape(-1)))
    cos = float(np.dot(a.reshape(-1), r.reshape(-1)) / denom) if denom > 0 else 1.0
    out: dict[str, Any] = {
        "finite": bool(np.isfinite(a).all()),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "cosine": cos,
    }
    if is_logits:
        r_top = int(np.argmax(r.reshape(-1)))
        a_top = int(np.argmax(a.reshape(-1)))
        out["ref_argmax"] = r_top
        out["npu_argmax"] = a_top
        out["argmax_match"] = r_top == a_top
    return out


def run_parity(engine: QwenOMEngine, args: argparse.Namespace) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for seq_len, ref_path in ((1, args.ref_s1), (64, args.ref_s64)):
        if ref_path is None:
            continue
        data = np.load(ref_path)
        feed = {k: np.ascontiguousarray(data[k]) for k in MODEL_INPUT_NAMES}
        last_idx = int(feed["last_idx"][0])
        logits, nk, nv, _ = engine.run_step(
            seq_len=seq_len,
            inputs_embeds=feed["inputs_embeds"],
            cos=feed["cos"],
            sin=feed["sin"],
            attention_mask=feed["attention_mask"],
            past_k=feed["past_k"],
            past_v=feed["past_v"],
            last_idx=last_idx,
        )
        parity = {
            "logits": _compare(data["ref_logits"], logits, is_logits=True),
            "new_k": _compare(data["ref_new_k"], nk, is_logits=False),
            "new_v": _compare(data["ref_new_v"], nv, is_logits=False),
        }
        # Warmup and timed execute (pure acl.mdl.execute, no copies).
        for _ in range(args.warmup):
            engine.run_step(
                seq_len=seq_len,
                inputs_embeds=feed["inputs_embeds"],
                cos=feed["cos"],
                sin=feed["sin"],
                attention_mask=feed["attention_mask"],
                past_k=feed["past_k"],
                past_v=feed["past_v"],
                last_idx=last_idx,
                timed_only_execute=True,
            )
        times_ms: list[float] = []
        for _ in range(args.iters):
            _, _, _, exec_ms = engine.run_step(
                seq_len=seq_len,
                inputs_embeds=feed["inputs_embeds"],
                cos=feed["cos"],
                sin=feed["sin"],
                attention_mask=feed["attention_mask"],
                past_k=feed["past_k"],
                past_v=feed["past_v"],
                last_idx=last_idx,
                timed_only_execute=True,
            )
            times_ms.append(exec_ms)
        cases[f"s{seq_len}"] = {
            "seq_len": seq_len,
            "parity_vs_ort": parity,
            "warmup": args.warmup,
            "iters": args.iters,
            "execute_ms_mean": round(statistics.mean(times_ms), 3),
            "execute_ms_p50": round(_percentile(times_ms, 50.0), 3),
            "execute_ms_p95": round(_percentile(times_ms, 95.0), 3),
            "npu_after_case": npu_snapshot(),
        }
    report = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "mode": "parity",
        "om_path": str(args.om_path),
        "om_bytes": args.om_path.stat().st_size,
        "om_sha256": sha256_file(args.om_path),
        "load_file_ms": round(engine.load_file_ms, 3),
        "load_total_ms": round(engine.load_total_ms, 3),
        "mem_before_load": engine.mem_before_load,
        "mem_after_load": engine.mem_after_load,
        "cases": cases,
    }
    return report


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp_path.replace(path)


def run_dev(engine: QwenOMEngine, args: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(args.inputs_json.read_text(encoding="utf-8"))
    eos_ids = tuple(int(x) for x in payload["eos_token_ids"])
    samples = payload["samples"][: args.limit] if args.limit else payload["samples"]
    om_sha = sha256_file(args.om_path)
    inputs_sha = sha256_file(args.inputs_json)
    use_cache = bool(args.dev_use_prefix_cache)
    cache = PrefixCache(max_slots=2) if use_cache else None
    partial_path = args.output_json.with_name(f"{args.output_json.name}.partial.json")

    results: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    prior_wall_s = 0.0
    if args.resume and partial_path.exists():
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        if (
            partial.get("om_sha256") == om_sha
            and partial.get("inputs_sha256") == inputs_sha
            and bool(partial.get("dev_use_prefix_cache")) == use_cache
        ):
            results = list(partial.get("samples", []))
            done_ids = {str(r["sample_id"]) for r in results}
            prior_wall_s = float(partial.get("elapsed_wall_s", 0.0))
            print(
                f"DEV_RESUME loaded {len(results)}/{len(samples)} samples from {partial_path}",
                flush=True,
            )
        else:
            print(
                f"DEV_RESUME_IGNORED hash/cache mismatch in {partial_path}; starting fresh",
                flush=True,
            )

    sampler = NpuTelemetrySampler(interval_s=5.0)
    min_ddr_free = float("inf")
    max_vm_hwm = 0.0
    max_vm_swap = 0.0
    completed_this_session = 0
    sampler.start()
    t_wall0 = time.monotonic()
    raw_samples: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(samples):
            sid = str(item["sample_id"])
            if sid in done_ids:
                continue
            res = engine.prefill_and_decode(
                item["input_ids"],
                max_new_tokens=args.max_new_tokens,
                eos_token_ids=eos_ids,
                prefix_cache=cache,
            )
            rec = {
                "index": idx,
                "sample_id": sid,
                "subset": item.get("subset"),
                "schema_id": item.get("schema_id"),
                **res,
            }
            results.append(rec)
            done_ids.add(sid)
            completed_this_session += 1

            snap_str = ""
            if idx == 0 or (idx + 1) % 25 == 0 or idx + 1 == len(samples):
                snap = npu_snapshot()
                min_ddr_free = min(min_ddr_free, float(snap["acl_ddr_free_mb"]))
                max_vm_hwm = max(max_vm_hwm, float(snap.get("vm_hwm_mb", 0.0)))
                max_vm_swap = max(max_vm_swap, float(snap.get("vm_swap_mb", 0.0)))
                snap_str = f" swap={snap.get('vm_swap_mb', '?')}MB"

            print(
                f"DEV {idx + 1}/{len(samples)} {sid} "
                f"tok={res['prompt_tokens']} hit={res['lcp_hit_tokens']} "
                f"gen={res['generated_tokens']} ttft={res['ttft_ms']}ms "
                f"dec={res['decode_tok_s']}tok/s e2e={res['e2e_ms']}ms{snap_str}",
                flush=True,
            )

            if (
                args.checkpoint_every > 0
                and completed_this_session % args.checkpoint_every == 0
                and len(results) < len(samples)
            ):
                _atomic_write_json(
                    partial_path,
                    {
                        "schema_version": 1,
                        "updated_at_utc": _utc_now(),
                        "mode": "dev_partial",
                        "om_sha256": om_sha,
                        "inputs_sha256": inputs_sha,
                        "dev_use_prefix_cache": use_cache,
                        "elapsed_wall_s": round(prior_wall_s + (time.monotonic() - t_wall0), 3),
                        "completed_count": len(results),
                        "total_count": len(samples),
                        "samples": results,
                    },
                )
                print(
                    f"DEV_CHECKPOINT saved {len(results)}/{len(samples)} -> {partial_path}",
                    flush=True,
                )
    finally:
        raw_samples = sampler.stop()
    wall_s = prior_wall_s + (time.monotonic() - t_wall0)
    tele = _summarize_telemetry(raw_samples)
    mem_after_dev = npu_snapshot()
    min_ddr_free = min(min_ddr_free, float(mem_after_dev["acl_ddr_free_mb"]))
    max_vm_hwm = max(max_vm_hwm, float(mem_after_dev.get("vm_hwm_mb", 0.0)))
    max_vm_swap = max(max_vm_swap, float(mem_after_dev.get("vm_swap_mb", 0.0)))

    results.sort(key=lambda r: int(r["index"]))
    ttfts = [r["ttft_ms"] for r in results]
    e2es = [r["e2e_ms"] for r in results]
    dec_tok_s = [r["decode_tok_s"] for r in results if r["decode_steps"] > 0]
    hits = [r["lcp_hit_tokens"] for r in results]
    return {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "mode": "dev",
        "om_path": str(args.om_path),
        "om_bytes": args.om_path.stat().st_size,
        "om_sha256": om_sha,
        "inputs_json": str(args.inputs_json),
        "inputs_sha256": inputs_sha,
        "max_new_tokens": args.max_new_tokens,
        "dev_use_prefix_cache": use_cache,
        "load_file_ms": round(engine.load_file_ms, 3),
        "load_total_ms": round(engine.load_total_ms, 3),
        "mem_before_load": engine.mem_before_load,
        "mem_after_load": engine.mem_after_load,
        "mem_after_dev": mem_after_dev,
        "telemetry": tele,
        "summary": {
            "count": len(results),
            "wall_s": round(wall_s, 3),
            "ttft_p50_ms": round(_percentile(ttfts, 50.0), 3),
            "ttft_p95_ms": round(_percentile(ttfts, 95.0), 3),
            "e2e_p50_ms": round(_percentile(e2es, 50.0), 3),
            "e2e_p95_ms": round(_percentile(e2es, 95.0), 3),
            "decode_tok_s_mean": round(statistics.mean(dec_tok_s), 3) if dec_tok_s else 0.0,
            "lcp_hit_tokens_mean": round(statistics.mean(hits), 1) if hits else 0.0,
            "vm_hwm_max_mb": round(max_vm_hwm, 2),
            "vm_swap_max_mb": round(max_vm_swap, 2),
            "acl_ddr_free_min_mb": round(min_ddr_free, 2) if min_ddr_free < float("inf") else None,
        },
        "samples": results,
    }


def _ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()


def _run_stress_pass(
    engine: QwenOMEngine,
    *,
    label: str,
    prompts: list[dict[str, Any]],
    eos_ids: tuple[int, ...],
    max_new_tokens: int,
    use_cache: bool,
    idle_power_w: float | None,
    out_dir: Path,
) -> dict[str, Any]:
    cache = PrefixCache(max_slots=2) if use_cache else None
    sampler = NpuTelemetrySampler(interval_s=2.0)
    # One warmup call on a tiny non-overlapping prompt token (avoid polluting stress[0]).
    _ = engine.prefill_and_decode([151644, 872, 198], max_new_tokens=2, eos_token_ids=eos_ids)

    rows: list[dict[str, Any]] = []
    min_ddr_free = float("inf")
    max_vm_hwm = 0.0
    max_vm_swap = 0.0

    sampler.start()
    t_wall0 = time.monotonic()
    for idx, item in enumerate(prompts):
        res = engine.prefill_and_decode(
            item["input_ids"],
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_ids,
            prefix_cache=cache,
        )
        snap = (
            npu_snapshot() if (idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(prompts)) else {}
        )
        if snap:
            min_ddr_free = min(min_ddr_free, float(snap["acl_ddr_free_mb"]))
            max_vm_hwm = max(max_vm_hwm, float(snap.get("vm_hwm_mb", 0.0)))
            max_vm_swap = max(max_vm_swap, float(snap.get("vm_swap_mb", 0.0)))
        row = {
            "index": idx,
            "sample_id": item["sample_id"],
            "prompt_tokens": res["prompt_tokens"],
            "lcp_hit_tokens": res["lcp_hit_tokens"],
            "prefill_chunks": res["prefill_chunks"],
            "generated_tokens": res["generated_tokens"],
            "decode_steps": res["decode_steps"],
            "hit_eos": res["hit_eos"],
            "ttft_ms": res["ttft_ms"],
            "decode_ms": res["decode_ms"],
            "e2e_ms": res["e2e_ms"],
            "decode_tok_s": res["decode_tok_s"],
            "output_ids_sha256": _ids_sha256(res["output_ids"]),
        }
        rows.append(row)
        if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(prompts):
            print(
                f"BENCH[{label}] {idx + 1}/{len(prompts)} hit={res['lcp_hit_tokens']} "
                f"gen={res['generated_tokens']} ttft={res['ttft_ms']}ms "
                f"dec={res['decode_tok_s']}tok/s e2e={res['e2e_ms']}ms "
                f"swap={snap.get('vm_swap_mb', '?')}MB",
                flush=True,
            )
    wall_s = time.monotonic() - t_wall0
    raw_samples = sampler.stop()
    tele = _summarize_telemetry(raw_samples)

    csv_path = out_dir / f"requests_{label}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ttfts = [r["ttft_ms"] for r in rows]
    e2es = [r["e2e_ms"] for r in rows]
    dec_rates = [r["decode_tok_s"] for r in rows if r["decode_steps"] > 0]
    total_gen_tokens = sum(r["generated_tokens"] for r in rows)
    total_decode_steps = sum(r["decode_steps"] for r in rows)
    total_decode_s = sum(r["decode_ms"] for r in rows) / 1000.0
    hits = [r["lcp_hit_tokens"] for r in rows]

    # Warm metrics exclude request 0 (cold prefix fill).
    warm_rows = rows[1:] if len(rows) > 1 else rows
    warm_ttfts = [r["ttft_ms"] for r in warm_rows]
    warm_e2es = [r["e2e_ms"] for r in warm_rows]

    p_load = tele["power_mean_w"]
    j_total = (p_load * wall_s / len(rows)) if (p_load is not None and rows) else None
    j_net = (
        max(0.0, p_load - idle_power_w) * wall_s / len(rows)
        if (p_load is not None and idle_power_w is not None and rows)
        else None
    )

    summary = {
        "label": label,
        "cache_enabled": use_cache,
        "request_count": len(rows),
        "wall_s": round(wall_s, 3),
        "throughput_req_s": round(len(rows) / wall_s, 4) if wall_s > 0 else 0.0,
        "total_generated_tokens": total_gen_tokens,
        "total_decode_steps": total_decode_steps,
        "aggregate_decode_tok_s": (
            round(total_decode_steps / total_decode_s, 3) if total_decode_s > 0 else 0.0
        ),
        "decode_tok_s_mean_per_req": round(statistics.mean(dec_rates), 3) if dec_rates else 0.0,
        "ttft_p50_ms": round(_percentile(ttfts, 50.0), 3),
        "ttft_p95_ms": round(_percentile(ttfts, 95.0), 3),
        "ttft_warm_p50_ms": round(_percentile(warm_ttfts, 50.0), 3),
        "ttft_warm_p95_ms": round(_percentile(warm_ttfts, 95.0), 3),
        "e2e_p50_ms": round(_percentile(e2es, 50.0), 3),
        "e2e_p95_ms": round(_percentile(e2es, 95.0), 3),
        "e2e_warm_p50_ms": round(_percentile(warm_e2es, 50.0), 3),
        "e2e_warm_p95_ms": round(_percentile(warm_e2es, 95.0), 3),
        "lcp_hit_tokens_mean": round(statistics.mean(hits), 1) if hits else 0.0,
        "lcp_hit_tokens_warm_mean": (
            round(statistics.mean(r["lcp_hit_tokens"] for r in warm_rows), 1) if warm_rows else 0.0
        ),
        "power_idle_w": idle_power_w,
        "power_load_mean_w": p_load,
        "power_load_max_w": tele["power_max_w"],
        "temp_max_c": tele["temp_max_c"],
        "aicore_mean_pct": tele["aicore_mean_pct"],
        "j_per_query_total": round(j_total, 4) if j_total is not None else None,
        "j_per_query_net": round(j_net, 4) if j_net is not None else None,
        "acl_ddr_free_min_mb": round(min_ddr_free, 2) if min_ddr_free < float("inf") else None,
        "vm_hwm_max_mb": round(max_vm_hwm, 2),
        "vm_swap_max_mb": round(max_vm_swap, 2),
        "telemetry": tele,
        "csv_path": csv_path.name,
    }
    return {"summary": summary, "rows": rows}


def run_schema_switch_check(
    engine: QwenOMEngine,
    probes: list[dict[str, Any]],
    eos_ids: tuple[int, ...],
    max_new_tokens: int,
) -> dict[str, Any]:
    off_results = []
    for p in probes:
        r = engine.prefill_and_decode(
            p["input_ids"], max_new_tokens=max_new_tokens, eos_token_ids=eos_ids, prefix_cache=None
        )
        off_results.append(
            {
                "probe_name": p.get("probe_name"),
                "schema_id": p.get("schema_id"),
                "ttft_ms": r["ttft_ms"],
                "e2e_ms": r["e2e_ms"],
                "decode_tok_s": r["decode_tok_s"],
                "output_ids_sha256": _ids_sha256(r["output_ids"]),
                "generated_tokens": r["generated_tokens"],
            }
        )
    cache = PrefixCache(max_slots=2)
    on_results = []
    for p in probes:
        r = engine.prefill_and_decode(
            p["input_ids"],
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_ids,
            prefix_cache=cache,
        )
        on_results.append(
            {
                "probe_name": p.get("probe_name"),
                "schema_id": p.get("schema_id"),
                "lcp_hit_tokens": r["lcp_hit_tokens"],
                "ttft_ms": r["ttft_ms"],
                "e2e_ms": r["e2e_ms"],
                "decode_tok_s": r["decode_tok_s"],
                "output_ids_sha256": _ids_sha256(r["output_ids"]),
                "generated_tokens": r["generated_tokens"],
            }
        )
    matches = [
        o["output_ids_sha256"] == n["output_ids_sha256"]
        for o, n in zip(off_results, on_results, strict=True)
    ]
    return {
        "steps": len(probes),
        "exact_match_count": sum(matches),
        "all_exact_match": all(matches),
        "matches": matches,
        "off": off_results,
        "on": on_results,
    }


def run_benchmark(engine: QwenOMEngine, args: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(args.inputs_json.read_text(encoding="utf-8"))
    eos_ids = tuple(int(x) for x in payload["eos_token_ids"])
    prompts = payload["zero_shot_base"][: args.limit] if args.limit else payload["zero_shot_base"]
    probes = payload.get("schema_switch_probes", [])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Idle power baseline (10 s after model load).
    idle_sampler = NpuTelemetrySampler(interval_s=2.0)
    idle_sampler.start()
    time.sleep(10.0)
    idle_tele = _summarize_telemetry(idle_sampler.stop())
    idle_power_w = idle_tele["power_mean_w"]
    print(f"IDLE_TELEMETRY {json.dumps(idle_tele)}", flush=True)

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "mode": "benchmark",
        "om_path": str(args.om_path),
        "om_bytes": args.om_path.stat().st_size,
        "om_sha256": sha256_file(args.om_path),
        "inputs_json": str(args.inputs_json),
        "inputs_sha256": sha256_file(args.inputs_json),
        "max_new_tokens": args.max_new_tokens,
        "cache_mode": args.cache_mode,
        "load_file_ms": round(engine.load_file_ms, 3),
        "load_total_ms": round(engine.load_total_ms, 3),
        "mem_before_load": engine.mem_before_load,
        "mem_after_load": engine.mem_after_load,
        "idle_telemetry": idle_tele,
        "runs": {},
    }

    rows_off: list[dict[str, Any]] | None = None
    rows_on: list[dict[str, Any]] | None = None
    if args.cache_mode in ("off", "both"):
        res_off = _run_stress_pass(
            engine,
            label="off",
            prompts=prompts,
            eos_ids=eos_ids,
            max_new_tokens=args.max_new_tokens,
            use_cache=False,
            idle_power_w=idle_power_w,
            out_dir=args.output_dir,
        )
        report["runs"]["off"] = res_off["summary"]
        rows_off = res_off["rows"]
        (args.output_dir / "benchmark_off.json").write_text(
            json.dumps(res_off["summary"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if args.cache_mode in ("on", "both"):
        res_on = _run_stress_pass(
            engine,
            label="on",
            prompts=prompts,
            eos_ids=eos_ids,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            idle_power_w=idle_power_w,
            out_dir=args.output_dir,
        )
        report["runs"]["on"] = res_on["summary"]
        rows_on = res_on["rows"]
        (args.output_dir / "benchmark_on.json").write_text(
            json.dumps(res_on["summary"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if rows_off is not None and rows_on is not None:
        mismatches = [
            {"index": a["index"], "sample_id": a["sample_id"]}
            for a, b in zip(rows_off, rows_on, strict=True)
            if a["output_ids_sha256"] != b["output_ids_sha256"]
        ]
        report["off_vs_on_output_match"] = {
            "total": len(rows_off),
            "matched": len(rows_off) - len(mismatches),
            "mismatches": mismatches,
        }
    if probes and args.cache_mode in ("on", "both"):
        sw = run_schema_switch_check(engine, probes, eos_ids, args.max_new_tokens)
        report["schema_switch"] = sw
        (args.output_dir / "benchmark_schema_switch.json").write_text(
            json.dumps(sw, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    report["mem_after_benchmark"] = npu_snapshot()
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--om-path", type=Path, required=True)
    ap.add_argument("--emb-npy", type=Path, required=True)
    ap.add_argument("--mode", choices=["parity", "dev", "benchmark"], required=True)
    ap.add_argument("--num-layers", type=int, default=24)
    ap.add_argument("--max-kv-len", type=int, default=1024)
    ap.add_argument("--ref-s1", type=Path, default=None)
    ap.add_argument("--ref-s64", type=Path, default=None)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--inputs-json", type=Path, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--dev-use-prefix-cache", action="store_true")
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save partial dev results every N samples",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume dev mode from <output_json>.partial.json if hashes match",
    )
    ap.add_argument("--cache-mode", choices=["off", "on", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.mode in ("dev", "benchmark") and args.inputs_json is None:
        ap.error(f"--inputs-json is required for --mode {args.mode}")
    if args.mode == "benchmark" and args.output_dir is None:
        args.output_dir = args.output_json.parent

    engine = QwenOMEngine(
        args.om_path,
        args.emb_npy,
        num_layers=args.num_layers,
        max_kv_len=args.max_kv_len,
    )
    try:
        engine.load()
        if args.mode == "parity":
            report = run_parity(engine, args)
        elif args.mode == "dev":
            report = run_dev(engine, args)
        else:
            report = run_benchmark(engine, args)
    finally:
        engine.close()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    partial_path = args.output_json.with_name(f"{args.output_json.name}.partial.json")
    if args.mode == "dev" and partial_path.exists():
        partial_path.unlink()
    print(f"RUN_{args.mode.upper()}_OK {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
