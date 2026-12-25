"""Prepare Train-derived calibration corpus for llama.cpp imatrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.encoding import TEACHER_PROMPT_VERSION, canonical_gold_json
from training.prompting import build_prompt_messages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "calibration.jsonl"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_imatrix_corpus(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    rows: list[dict[str, Any]] = []
    with args.calibration_data.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "calibration":
                raise ValueError(
                    f"{args.calibration_data}:{line_number}: expected split='calibration', "
                    f"got {row.get('split')!r}"
                )
            if row.get("raw_split") not in (None, "train"):
                raise ValueError(
                    f"{args.calibration_data}:{line_number}: calibration row must derive from "
                    f"train, got raw_split={row.get('raw_split')!r}"
                )
            rows.append(row)
    if not rows:
        raise ValueError("calibration dataset is empty")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    chunks: list[str] = []
    total_tokens = 0
    for row in rows:
        messages = build_prompt_messages(row, ())
        full_messages = [
            *messages,
            {"role": "assistant", "content": canonical_gold_json(row["gold"])},
        ]
        text = str(
            tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
        chunks.append(text)
        total_tokens += len(tokenizer(text, add_special_tokens=False).input_ids)

    args.output_txt.parent.mkdir(parents=True, exist_ok=True)
    args.output_txt.write_text("\n\n".join(chunks) + "\n", encoding="utf-8", newline="\n")

    meta = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "prompt_version": TEACHER_PROMPT_VERSION,
        "calibration_data": str(args.calibration_data),
        "calibration_data_sha256": _sha256_file(args.calibration_data),
        "model_path": str(args.model_path),
        "rows": len(rows),
        "total_tokens": total_tokens,
        "output_txt": str(args.output_txt),
        "output_txt_bytes": args.output_txt.stat().st_size,
        "output_txt_sha256": _sha256_file(args.output_txt),
    }
    meta_path = args.output_txt.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output-txt", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        meta = build_imatrix_corpus(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("IMATRIX_CORPUS_META " + json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
