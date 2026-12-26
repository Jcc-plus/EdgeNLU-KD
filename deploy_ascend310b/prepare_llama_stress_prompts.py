"""Generate frozen Qwen2.5 ChatML stress prompts for Ascend llama.cpp CPU benchmarking.

Builds three non-Locked-Test bundles from ``edge_nlu_v1/stress.jsonl`` and
synthetic ``dev_ood`` probes:
1. ``zero_shot_base``: 100 stress rows matching ``teacher_sft_zero_shot_v1`` (0.5B Q4_K_M).
2. ``few_shot5_base``: 100 stress rows matching ``step2_fewshot5_v1`` (1.5B Base Q4_K_M).
3. ``schema_switch_probes``: 5-step sequence testing warm LCP hit (base -> base) and
   OOD schema switch partial LCP hit (base -> dev_ood -> dev_ood -> base).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.encoding import TEACHER_PROMPT_VERSION
from training.prompting import PROMPT_VERSION, build_prompt_messages, load_few_shot_examples

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STRESS_PATH = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "stress.jsonl"
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "data_pipeline" / "schema_v1.json"
DEFAULT_MAPPING_PATH = PROJECT_ROOT / "data_pipeline" / "label_mapping.csv"
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "artifacts" / "step5" / "benchmark" / "ascend_cpu" / "stress_prompts_ascend.json"
)


class StressPromptError(ValueError):
    """Raised when stress prompt inputs violate isolation or schema rules."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def render_qwen25_chatml(messages: list[dict[str, str]]) -> str:
    """Render exact Qwen2.5 Instruct ChatML prompt ending with assistant turn prefix."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg["role"])
        content = str(msg["content"])
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def validate_stress_path(stress_path: Path) -> None:
    lowered = str(stress_path).lower()
    if "locked" in lowered or stress_path.name.lower() == "test.jsonl":
        raise StressPromptError(
            f"Refusing to generate benchmark prompts from locked/test path: {stress_path}"
        )


def _load_stress_rows(stress_path: Path) -> list[dict[str, Any]]:
    validate_stress_path(stress_path)
    if not stress_path.is_file():
        raise StressPromptError(f"stress dataset not found: {stress_path}")

    rows: list[dict[str, Any]] = []
    with stress_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise StressPromptError(f"{stress_path}:{line_number}: blank line")
            row = json.loads(line)
            if row.get("split") != "stress":
                raise StressPromptError(
                    f"{stress_path}:{line_number}: expected split='stress', "
                    f"got {row.get('split')!r}"
                )
            schema_id = str(row.get("schema_id") or "base")
            if schema_id != "base":
                raise StressPromptError(
                    f"{stress_path}:{line_number}: expected schema_id='base', got {schema_id!r}"
                )
            rows.append(row)
    if not rows:
        raise StressPromptError("stress dataset is empty")
    return rows


def _make_entry(
    *,
    sample_id: str,
    schema_id: str,
    prompt_version: str,
    messages: list[dict[str, str]],
    probe_name: str | None = None,
    expected_prefix_behavior: str | None = None,
) -> dict[str, Any]:
    prompt = render_qwen25_chatml(messages)
    entry: dict[str, Any] = {
        "sample_id": sample_id,
        "split": "stress" if probe_name is None else "synthetic_probe",
        "schema_id": schema_id,
        "prompt_version": prompt_version,
        "messages": messages,
        "prompt": prompt,
        "prompt_chars": len(prompt),
    }
    if probe_name is not None:
        entry["probe_name"] = probe_name
    if expected_prefix_behavior is not None:
        entry["expected_prefix_behavior"] = expected_prefix_behavior
    return entry


def build_stress_prompt_bundle(
    *,
    stress_path: Path,
    train_path: Path,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
) -> dict[str, Any]:
    stress_rows = _load_stress_rows(stress_path)
    few_shot_examples = load_few_shot_examples(train_path)

    zero_shot_base: list[dict[str, Any]] = []
    few_shot5_base: list[dict[str, Any]] = []
    for row in stress_rows:
        sample_id = str(row["sample_id"])
        zs_messages = build_prompt_messages(row, ())
        fs_messages = build_prompt_messages(row, few_shot_examples)
        zero_shot_base.append(
            _make_entry(
                sample_id=sample_id,
                schema_id="base",
                prompt_version=TEACHER_PROMPT_VERSION,
                messages=zs_messages,
            )
        )
        few_shot5_base.append(
            _make_entry(
                sample_id=sample_id,
                schema_id="base",
                prompt_version=PROMPT_VERSION,
                messages=fs_messages,
            )
        )

    # Deterministic 5-step schema switch sequence using ONLY base and synthetic dev_ood.
    by_id = {str(r["sample_id"]): r for r in stress_rows}
    for required_id in ("stress_0001", "stress_0002", "stress_0003"):
        if required_id not in by_id:
            raise StressPromptError(f"missing expected stress row: {required_id}")

    dev_ood_row_1 = {
        "sample_id": "probe_dev_ood_flight_001",
        "schema_id": "dev_ood",
        "history": [],
        "query": "帮我订明天去上海的机票",
    }
    dev_ood_row_2 = {
        "sample_id": "probe_dev_ood_translate_002",
        "schema_id": "dev_ood",
        "history": [],
        "query": "把hello world翻译成中文",
    }

    probe_specs = [
        ("base_cold", by_id["stress_0001"], "base", "cold_miss"),
        ("base_warm", by_id["stress_0002"], "base", "warm_hit_segment_a_plus_b_base"),
        ("ood_switch_1", dev_ood_row_1, "dev_ood", "partial_lcp_hit_segment_a_recompute_b_ood"),
        ("ood_warm_2", dev_ood_row_2, "dev_ood", "warm_hit_segment_a_plus_b_ood"),
        ("base_switch_back", by_id["stress_0003"], "base", "partial_lcp_hit_segment_a_recompute_b"),
    ]
    schema_switch_probes: list[dict[str, Any]] = []
    for probe_name, row, schema_id, behavior in probe_specs:
        messages = build_prompt_messages(row, ())
        schema_switch_probes.append(
            _make_entry(
                sample_id=str(row["sample_id"]),
                schema_id=schema_id,
                prompt_version=TEACHER_PROMPT_VERSION,
                messages=messages,
                probe_name=probe_name,
                expected_prefix_behavior=behavior,
            )
        )

    def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        lens = [int(x["prompt_chars"]) for x in items]
        return {
            "count": len(items),
            "min_chars": min(lens),
            "mean_chars": round(sum(lens) / len(lens), 1),
            "max_chars": max(lens),
        }

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "chat_template": "qwen2.5_chatml_exact",
        "source_files": {
            "stress_path": str(stress_path),
            "stress_sha256": _sha256_file(stress_path),
            "train_path": str(train_path),
            "train_sha256": _sha256_file(train_path),
            "schema_sha256": _sha256_file(schema_path),
            "mapping_sha256": _sha256_file(mapping_path),
        },
        "few_shot_train_ids": [str(r["sample_id"]) for r in few_shot_examples],
        "prompt_versions": {
            "zero_shot_base": TEACHER_PROMPT_VERSION,
            "few_shot5_base": PROMPT_VERSION,
            "schema_switch_probes": TEACHER_PROMPT_VERSION,
        },
        "summary": {
            "zero_shot_base": _stats(zero_shot_base),
            "few_shot5_base": _stats(few_shot5_base),
            "schema_switch_probes": _stats(schema_switch_probes),
        },
        "zero_shot_base": zero_shot_base,
        "few_shot5_base": few_shot5_base,
        "schema_switch_probes": schema_switch_probes,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-path", type=Path, default=DEFAULT_STRESS_PATH)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--mapping-path", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    bundle = build_stress_prompt_bundle(
        stress_path=args.stress_path,
        train_path=args.train_path,
        schema_path=args.schema_path,
        mapping_path=args.mapping_path,
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "output_path": str(args.output_path),
                "bytes": args.output_path.stat().st_size,
                "sha256": _sha256_file(args.output_path),
                "summary": bundle["summary"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
