"""Unit tests for structural-only GBNF grammar (OOD-compatible) and GGUF guard."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from eval.nlu_contract import normalize_output
from quantization.eval_gguf import GGUFEvalError, validate_data_guard

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GBNF_PATH = PROJECT_ROOT / "quantization" / "nlu_schema.gbnf"
DEV_PATH = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"


def _structurally_matches_gbnf(obj: object) -> bool:
    """Mirror the structural contract encoded in quantization/nlu_schema.gbnf."""

    def is_action(item: object) -> bool:
        if not isinstance(item, dict) or set(item.keys()) != {"intent", "slots"}:
            return False
        if not isinstance(item["intent"], str) or not item["intent"]:
            return False
        slots = item["slots"]
        if not isinstance(slots, dict):
            return False
        return all(isinstance(k, str) and bool(k) and isinstance(v, str) for k, v in slots.items())

    if isinstance(obj, list):
        return bool(obj) and all(is_action(item) for item in obj)
    if not isinstance(obj, dict):
        return False
    intent = obj.get("intent")
    if intent == "clarify":
        missing = obj.get("missing_slots")
        return (
            set(obj.keys()) == {"intent", "missing_slots"}
            and isinstance(missing, list)
            and bool(missing)
            and all(isinstance(s, str) and bool(s) for s in missing)
        )
    if intent == "reject":
        return set(obj.keys()) == {"intent", "slots"} and obj["slots"] == {}
    return is_action(obj)


def test_gbnf_has_no_domain_enums() -> None:
    text = GBNF_PATH.read_text(encoding="utf-8")
    forbidden_domain_terms = (
        "set_ac",
        "inform_hotel",
        "inform_restaurant",
        "inform_attraction",
        "play_music",
        "get_weather",
        "temperature",
        "destination",
    )
    for term in forbidden_domain_terms:
        assert term not in text, f"GBNF must stay structural/OOD-compatible, found {term!r}"
    # Only structural keywords allowed.
    quoted = re.findall(r'\\"([^\\"]+)\\"', text)
    assert set(quoted) <= {"intent", "slots", "clarify", "missing_slots", "reject"}


def test_all_dev_gold_jsons_conform_to_gbnf_structure() -> None:
    assert DEV_PATH.is_file()
    count = 0
    for line in DEV_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        gold = row["gold"]
        normalize_output(gold)
        assert _structurally_matches_gbnf(gold), f"failed on {row['sample_id']}: {gold}"
        count += 1
    assert count == 500


def test_gguf_eval_guard_refuses_locked_by_default() -> None:
    with pytest.raises(GGUFEvalError, match="--allow-locked"):
        validate_data_guard(
            Path("artifacts/datasets/edge_nlu_v1/locked_test.jsonl"), "locked_test", False
        )
    validate_data_guard(Path("artifacts/datasets/edge_nlu_v1/dev.jsonl"), "dev", False)
    validate_data_guard(
        Path("artifacts/datasets/edge_nlu_v1/locked_test.jsonl"), "locked_test", True
    )
