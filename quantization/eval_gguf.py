"""Evaluate a GGUF model via llama-server with strict Dev/Locked guards.

Preflight guarantees:
- Checks ``/tokenize`` parity against HF ``AutoTokenizer`` on the first 3 rows
  so silent special-token mismatches can never corrupt scores.
- Deterministic greedy decoding: ``temperature=0.0, top_k=1, top_p=1.0,
  repeat_penalty=1.0, seed=0, cache_prompt=false``.
- Stops cleanly on ``<|im_end|>`` and ``<|endoftext|>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.eval_nlu import run_evaluation
from training.encoding import TEACHER_PROMPT_VERSION, render_zero_shot_prompt
from training.prompting import PROMPT_VERSION, load_few_shot_examples, render_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"
DEFAULT_LLAMA_SERVER = Path("/root/rivermind-data/tools/llama.cpp/build/bin/llama-server")
STOP_STRINGS = ["<|im_end|>", "<|endoftext|>"]


class GGUFEvalError(RuntimeError):
    """Raised when GGUF evaluation guards, parity, or llama-server fail."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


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
    base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 120.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise GGUFEvalError(f"llama-server exited early with code {proc.returncode}")
        try:
            health = _http_json(f"{base_url}/health", timeout=5.0)
            if isinstance(health, dict) and health.get("status") == "ok":
                return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        time.sleep(0.5)
    raise GGUFEvalError(f"llama-server failed to become ready within {timeout_s}s")


def validate_data_guard(data_path: Path, expected_split: str, allow_locked: bool) -> None:
    is_locked = (
        expected_split == "locked_test"
        or "locked" in str(data_path).lower()
        or data_path.name.lower() == "test.jsonl"
    )
    if is_locked and not allow_locked:
        raise GGUFEvalError(
            f"Refusing to evaluate GGUF on locked/test split ({data_path}) without --allow-locked"
        )


def _load_rows(data_path: Path, expected_split: str, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with data_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise GGUFEvalError(f"{data_path}:{line_number}: blank line")
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise GGUFEvalError(
                    f"{data_path}:{line_number}: expected split={expected_split!r}, "
                    f"got {row.get('split')!r}"
                )
            rows.append(row)
    if not rows:
        raise GGUFEvalError("evaluation data is empty")
    return rows[:limit] if limit is not None else rows


def evaluate_gguf(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    validate_data_guard(args.data, args.expected_split, bool(args.allow_locked))
    if not args.gguf_path.is_file():
        raise GGUFEvalError(f"GGUF file not found: {args.gguf_path}")
    if not args.llama_server.is_file():
        raise GGUFEvalError(f"llama-server binary not found: {args.llama_server}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    if predictions_path.exists():
        if args.allow_overwrite:
            predictions_path.unlink()
        else:
            raise GGUFEvalError(f"refusing to overwrite existing predictions: {predictions_path}")

    gbnf_text: str | None = None
    gbnf_sha256: str | None = None
    if args.gbnf_path is not None:
        if not args.gbnf_path.is_file():
            raise GGUFEvalError(f"GBNF file not found: {args.gbnf_path}")
        gbnf_text = args.gbnf_path.read_text(encoding="utf-8")
        gbnf_sha256 = _sha256_file(args.gbnf_path)

    rows = _load_rows(args.data, args.expected_split, args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    if args.prompt_mode == "zero_shot":
        rendered = [render_zero_shot_prompt(tokenizer, row) for row in rows]
        prompt_version = TEACHER_PROMPT_VERSION
    else:
        few_shot = load_few_shot_examples(args.train_data)
        rendered = [render_prompt(tokenizer, row, few_shot) for row in rows]
        prompt_version = PROMPT_VERSION

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_log_path = output_dir / "llama_server.log"
    cmd = [
        str(args.llama_server),
        "-m",
        str(args.gguf_path),
        "-ngl",
        str(args.ngl),
        "-c",
        str(args.ctx_size),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        "1",
    ]
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    tokenization_checks: list[dict[str, Any]] = []
    generated_tokens: list[int] = []

    with server_log_path.open("wb") as server_log:
        proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            _wait_for_server(base_url, proc)

            # Preflight tokenization parity against HF AutoTokenizer.
            for idx in range(min(3, len(rows))):
                hf_ids = list(tokenizer(rendered[idx], add_special_tokens=False).input_ids)
                tok_resp = _http_json(
                    f"{base_url}/tokenize",
                    {
                        "content": rendered[idx],
                        "add_special": False,
                        "parse_special": True,
                    },
                )
                llama_ids = [int(t) for t in tok_resp["tokens"]]
                exact = hf_ids == llama_ids
                tokenization_checks.append(
                    {
                        "sample_id": rows[idx]["sample_id"],
                        "hf_len": len(hf_ids),
                        "llama_len": len(llama_ids),
                        "exact_match": exact,
                    }
                )
                if not exact:
                    raise GGUFEvalError(
                        f"Tokenization mismatch on {rows[idx]['sample_id']}: "
                        f"hf_len={len(hf_ids)} llama_len={len(llama_ids)} "
                        f"hf_head={hf_ids[:10]} llama_head={llama_ids[:10]}"
                    )

            with predictions_path.open("w", encoding="utf-8", newline="\n") as out_handle:
                for idx, (row, prompt) in enumerate(zip(rows, rendered, strict=True), start=1):
                    payload: dict[str, Any] = {
                        "prompt": prompt,
                        "n_predict": args.max_new_tokens,
                        "temperature": 0.0,
                        "top_k": 1,
                        "top_p": 1.0,
                        "repeat_penalty": 1.0,
                        "seed": 0,
                        "cache_prompt": False,
                        "stop": STOP_STRINGS,
                    }
                    if gbnf_text is not None:
                        payload["grammar"] = gbnf_text
                    resp = _http_json(f"{base_url}/completion", payload, timeout=120.0)
                    raw_output = str(resp.get("content", ""))
                    if "tokens_predicted" in resp:
                        generated_tokens.append(int(resp["tokens_predicted"]))
                    out_handle.write(
                        json.dumps(
                            {
                                "sample_id": row["sample_id"],
                                "raw_output": raw_output,
                                "prompt_version": prompt_version,
                                "model_id": args.model_id,
                            },
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    if idx % 100 == 0 or idx == len(rows):
                        print(f"PROGRESS {args.model_id} {idx}/{len(rows)}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    elapsed = time.perf_counter() - started
    support_path = output_dir / "eval_support_ids.txt"
    support_path.write_text(
        "".join(str(row["sample_id"]) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    eval_report, per_sample_rows = run_evaluation(
        args.data,
        predictions_path,
        support_ids_path=support_path,
        missing_policy="fail",
    )
    _write_json(output_dir / "eval_report.json", eval_report)
    _write_jsonl(output_dir / "per_sample.jsonl", per_sample_rows)

    overall = eval_report["overall"]
    id_subset = eval_report["by_subset"].get("id", {})
    summary = {
        "schema_version": 1,
        "model_id": args.model_id,
        "backend": "llama_cpp_server",
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "gguf_path": str(args.gguf_path),
        "gguf_bytes": args.gguf_path.stat().st_size,
        "gguf_mb": round(args.gguf_path.stat().st_size / (1024 * 1024), 2),
        "gguf_sha256": _sha256_file(args.gguf_path),
        "tokenizer_path": str(args.tokenizer_path),
        "prompt_mode": args.prompt_mode,
        "prompt_version": prompt_version,
        "gbnf_enabled": gbnf_text is not None,
        "gbnf_path": str(args.gbnf_path) if args.gbnf_path else None,
        "gbnf_sha256": gbnf_sha256,
        "data_path": str(args.data),
        "data_sha256": _sha256_file(args.data),
        "expected_split": args.expected_split,
        "evaluated_n": int(eval_report["evaluated_n"]),
        "limit": args.limit,
        "ngl": args.ngl,
        "ctx_size": args.ctx_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "tokenization_parity": tokenization_checks,
        "elapsed_seconds": elapsed,
        "requests_per_second": len(rows) / elapsed if elapsed > 0 else None,
        "mean_generated_tokens": (
            sum(generated_tokens) / len(generated_tokens) if generated_tokens else None
        ),
        "overall_em_percent": overall["em_percent"],
        "id_em_percent": id_subset.get("em_percent"),
        "id_slot_micro_f1": id_subset.get("slot_micro", {}).get("f1"),
        "slot_micro_f1": overall["slot_micro"]["f1"],
        "reject_f1": overall["reject"]["f1"],
        "clarify_f1": overall["clarify"]["f1"],
        "json_parse_fail_count": overall["json_parse_fail_count"],
        "json_parse_success_rate": overall["json_parse_success_rate"],
        "schema_valid_rate": overall["schema_valid_rate"],
        "primary_error_counts": overall["primary_error_counts"],
        "predictions_sha256": _sha256_file(predictions_path),
    }
    _write_json(output_dir / "eval_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-path", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--expected-split", choices=["dev", "locked_test"], default="dev")
    parser.add_argument("--prompt-mode", choices=["zero_shot", "few_shot5"], default="zero_shot")
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--gbnf-path", type=Path)
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-locked", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = evaluate_gguf(args)
    except (GGUFEvalError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("GGUF_EVAL_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
