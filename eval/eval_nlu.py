"""Evaluate NLU predictions against strict gold records.

Example:
    python -m eval.eval_nlu \
        --gold data/dev.jsonl \
        --predictions predictions.jsonl \
        --output report.json \
        --per-sample-output per_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from eval.nlu_contract import (
    RESERVED_ERROR_CODES,
    STRICT_ERROR_CODES,
    NormalizedOutput,
    SchemaValidationError,
    StrictJSONError,
    normalize_output,
    normalize_text,
    strict_json_loads,
)

MISSING_POLICIES = ("score_wrong", "fail")

_ERROR_PRIORITY = (
    "missing_prediction",
    "json_parse_fail",
    "schema_violation",
    "false_reject_or_miss_reject",
    "wrong_intent",
    "hallucinated_slot",
    "missing_slot",
    "wrong_slot_value",
)


class EvaluationInputError(ValueError):
    """Raised for malformed or unaligned evaluation input."""


@dataclass(frozen=True, slots=True)
class GoldSample:
    """Validated gold record."""

    sample_id: str
    group_id: str
    subset: str
    gold: NormalizedOutput


@dataclass(frozen=True, slots=True)
class ScoredSample:
    """Internal scored record with public output and canonical objects."""

    row: dict[str, Any]
    gold: NormalizedOutput
    prediction: NormalizedOutput | None


def _read_strict_jsonl(path: Path, *, label: str) -> list[tuple[int, dict[str, Any]]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationInputError(f"cannot read {label} file {path}: {exc}") from exc

    records: list[tuple[int, dict[str, Any]]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise EvaluationInputError(f"{label} line {line_number} is blank")
        try:
            value = strict_json_loads(line)
        except StrictJSONError as exc:
            raise EvaluationInputError(
                f"{label} line {line_number} is not strict JSON: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise EvaluationInputError(f"{label} line {line_number} must be an object")
        records.append((line_number, value))
    return records


def _required_identifier(record: dict[str, Any], field: str, *, context: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise EvaluationInputError(f"{context}: {field} must be a non-empty string")
    return value


def _normalize_subset(value: str, *, context: str) -> str:
    normalized = normalize_text(value).replace("-", "_").replace(" ", "_")
    if not normalized:
        raise EvaluationInputError(f"{context}: subset must not be empty")
    return normalized


def load_gold(path: Path) -> dict[str, GoldSample]:
    """Load, validate, and canonicalize a gold JSONL file."""

    samples: dict[str, GoldSample] = {}
    for line_number, record in _read_strict_jsonl(path, label="gold"):
        context = f"gold line {line_number}"
        sample_id = _required_identifier(record, "sample_id", context=context)
        if sample_id in samples:
            raise EvaluationInputError(f"{context}: duplicate sample_id {sample_id!r}")
        group_id = _required_identifier(record, "group_id", context=context)
        raw_subset = _required_identifier(record, "subset", context=context)
        subset = _normalize_subset(raw_subset, context=context)
        if "gold" not in record:
            raise EvaluationInputError(f"{context}: missing gold field")
        try:
            gold = normalize_output(record["gold"])
        except SchemaValidationError as exc:
            raise EvaluationInputError(f"{context}: invalid gold output: {exc}") from exc
        samples[sample_id] = GoldSample(
            sample_id=sample_id,
            group_id=group_id,
            subset=subset,
            gold=gold,
        )
    if not samples:
        raise EvaluationInputError("gold file contains no samples")
    return samples


def load_predictions(path: Path) -> dict[str, str]:
    """Load strict prediction rows keyed by sample_id."""

    predictions: dict[str, str] = {}
    for line_number, record in _read_strict_jsonl(path, label="predictions"):
        context = f"predictions line {line_number}"
        sample_id = _required_identifier(record, "sample_id", context=context)
        if sample_id in predictions:
            raise EvaluationInputError(f"{context}: duplicate sample_id {sample_id!r}")
        raw_output = record.get("raw_output")
        if not isinstance(raw_output, str):
            raise EvaluationInputError(f"{context}: raw_output must be a string")
        predictions[sample_id] = raw_output
    return predictions


def load_support_ids(path: Path) -> set[str]:
    """Load one supported sample_id per non-empty UTF-8 line."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationInputError(f"cannot read support ID file {path}: {exc}") from exc
    support: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        sample_id = line.strip()
        if not sample_id:
            continue
        if sample_id in support:
            raise EvaluationInputError(
                f"support ID line {line_number}: duplicate sample_id {sample_id!r}"
            )
        support.add(sample_id)
    if not support:
        raise EvaluationInputError("support ID file contains no IDs")
    return support


def _slot_keys(output: NormalizedOutput) -> Counter[tuple[str, str]]:
    return Counter(
        (action.intent, slot_key) for action in output.actions for slot_key, _ in action.slots
    )


def _slot_triples(output: NormalizedOutput) -> Counter[tuple[str, str, str]]:
    return Counter(
        (action.intent, slot_key, value)
        for action in output.actions
        for slot_key, value in action.slots
    )


def _semantic_errors(gold: NormalizedOutput, prediction: NormalizedOutput) -> tuple[str, ...]:
    if gold == prediction:
        return ()

    if gold.kind == "reject" or prediction.kind == "reject":
        if gold.kind != prediction.kind:
            return ("false_reject_or_miss_reject",)

    errors: set[str] = set()
    if gold.kind in {"action", "multi"} and prediction.kind in {"action", "multi"}:
        gold_intents = Counter(action.intent for action in gold.actions)
        prediction_intents = Counter(action.intent for action in prediction.actions)
        if gold_intents != prediction_intents or gold.kind != prediction.kind:
            errors.add("wrong_intent")

        gold_keys = _slot_keys(gold)
        prediction_keys = _slot_keys(prediction)
        if prediction_keys - gold_keys:
            errors.add("hallucinated_slot")
        if gold_keys - prediction_keys:
            errors.add("missing_slot")

        gold_triples = _slot_triples(gold)
        prediction_triples = _slot_triples(prediction)
        common_keys = gold_keys & prediction_keys
        gold_by_key: dict[tuple[str, str], Counter[str]] = {}
        prediction_by_key: dict[tuple[str, str], Counter[str]] = {}
        for intent, slot_key, value in gold_triples.elements():
            gold_by_key.setdefault((intent, slot_key), Counter())[value] += 1
        for intent, slot_key, value in prediction_triples.elements():
            prediction_by_key.setdefault((intent, slot_key), Counter())[value] += 1
        if any(
            gold_by_key.get(key, Counter()) != prediction_by_key.get(key, Counter())
            for key in common_keys
        ):
            errors.add("wrong_slot_value")
    elif gold.kind == prediction.kind == "clarify":
        if gold.missing_slots != prediction.missing_slots:
            errors.add("wrong_intent")
    else:
        errors.add("wrong_intent")

    return tuple(code for code in _ERROR_PRIORITY if code in errors)


def score_prediction(sample: GoldSample, raw_output: str | None) -> ScoredSample:
    """Score one prediction. ``None`` denotes a missing prediction row."""

    if raw_output is None:
        row = {
            "sample_id": sample.sample_id,
            "group_id": sample.group_id,
            "subset": sample.subset,
            "prediction_present": False,
            "json_parse_success": False,
            "schema_valid": False,
            "em": False,
            "predicted_kind": None,
            "predicted_intent": None,
            "normalized_prediction": None,
            "primary_error": "missing_prediction",
            "error_codes": ["missing_prediction"],
        }
        return ScoredSample(row=row, gold=sample.gold, prediction=None)

    prediction: NormalizedOutput | None = None
    try:
        parsed = strict_json_loads(raw_output)
    except StrictJSONError:
        parse_success = False
        errors = ("json_parse_fail",)
    else:
        parse_success = True
        try:
            prediction = normalize_output(parsed)
        except SchemaValidationError:
            errors = ("schema_violation",)
        else:
            errors = _semantic_errors(sample.gold, prediction)

    em = prediction is not None and prediction == sample.gold
    row = {
        "sample_id": sample.sample_id,
        "group_id": sample.group_id,
        "subset": sample.subset,
        "prediction_present": True,
        "json_parse_success": parse_success,
        "schema_valid": prediction is not None,
        "em": em,
        "predicted_kind": prediction.kind if prediction is not None else None,
        "predicted_intent": (prediction.predicted_intent if prediction is not None else None),
        "normalized_prediction": (prediction.to_jsonable() if prediction is not None else None),
        "primary_error": errors[0] if errors else None,
        "error_codes": list(errors),
    }
    return ScoredSample(row=row, gold=sample.gold, prediction=prediction)


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _f1_counts(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _boundary_counts(
    rows: list[ScoredSample], target: Literal["reject", "clarify"]
) -> dict[str, Any]:
    tp = fp = fn = 0
    for row in rows:
        gold_positive = row.gold.kind == target
        prediction_positive = row.prediction is not None and row.prediction.kind == target
        if gold_positive and prediction_positive:
            tp += 1
        elif prediction_positive:
            fp += 1
        elif gold_positive:
            fn += 1
    return _f1_counts(tp, fp, fn)


def _metric_bundle(rows: list[ScoredSample]) -> dict[str, Any]:
    n = len(rows)
    em_correct = sum(bool(row.row["em"]) for row in rows)
    parse_success = sum(bool(row.row["json_parse_success"]) for row in rows)
    schema_valid = sum(bool(row.row["schema_valid"]) for row in rows)
    missing_predictions = sum(not row.row["prediction_present"] for row in rows)

    gold_triples: Counter[tuple[str, str, str]] = Counter()
    prediction_triples: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        gold_triples.update(_slot_triples(row.gold))
        if row.prediction is not None:
            prediction_triples.update(_slot_triples(row.prediction))
    tp = sum((gold_triples & prediction_triples).values())
    fp = sum((prediction_triples - gold_triples).values())
    fn = sum((gold_triples - prediction_triples).values())
    slot_micro = _f1_counts(tp, fp, fn)

    primary_counts = Counter(
        row.row["primary_error"] for row in rows if row.row["primary_error"] is not None
    )
    error_counts = Counter(code for row in rows for code in row.row["error_codes"])

    id_rows = [row for row in rows if row.row["subset"] == "id"]
    id_correct = sum(
        row.prediction is not None
        and row.gold.single_intent is not None
        and row.prediction.single_intent == row.gold.single_intent
        for row in id_rows
    )
    id_intent_accuracy = _safe_ratio(id_correct, len(id_rows)) if id_rows else None

    return {
        "n": n,
        "em_correct": em_correct,
        "em_rate": _safe_ratio(em_correct, n),
        "em_percent": 100.0 * _safe_ratio(em_correct, n),
        "slot_micro": slot_micro,
        "reject": _boundary_counts(rows, "reject"),
        "clarify": _boundary_counts(rows, "clarify"),
        "id_intent_accuracy": id_intent_accuracy,
        "json_parse_success_count": parse_success,
        "json_parse_success_rate": _safe_ratio(parse_success, n),
        "json_parse_fail_count": error_counts["json_parse_fail"],
        "json_parse_fail_rate": _safe_ratio(error_counts["json_parse_fail"], n),
        "schema_valid_count": schema_valid,
        "schema_valid_rate": _safe_ratio(schema_valid, n),
        "missing_prediction_count": missing_predictions,
        "missing_prediction_rate": _safe_ratio(missing_predictions, n),
        "failed_sample_count": n - em_correct,
        "primary_error_counts": {
            code: primary_counts[code] for code in _ERROR_PRIORITY if primary_counts[code]
        },
        "error_code_counts": {
            code: error_counts[code]
            for code in (*_ERROR_PRIORITY, *STRICT_ERROR_CODES, *RESERVED_ERROR_CODES)
            if error_counts[code]
        },
        "reserved_error_codes_not_attributed": list(RESERVED_ERROR_CODES),
    }


def run_evaluation(
    gold_path: Path,
    predictions_path: Path,
    *,
    support_ids_path: Path | None = None,
    missing_policy: str = "score_wrong",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate predictions and return a JSON report and per-sample rows."""

    if missing_policy not in MISSING_POLICIES:
        raise EvaluationInputError(f"missing_policy must be one of {', '.join(MISSING_POLICIES)}")

    gold_samples = load_gold(gold_path)
    predictions = load_predictions(predictions_path)
    unknown_prediction_ids = set(predictions) - set(gold_samples)
    if unknown_prediction_ids:
        examples = ", ".join(sorted(unknown_prediction_ids)[:5])
        raise EvaluationInputError(f"unknown prediction sample_id values: {examples}")

    if support_ids_path is not None:
        support_ids = load_support_ids(support_ids_path)
        unknown_support_ids = support_ids - set(gold_samples)
        if unknown_support_ids:
            examples = ", ".join(sorted(unknown_support_ids)[:5])
            raise EvaluationInputError(f"unknown support sample_id values: {examples}")
        selected = [sample for sample in gold_samples.values() if sample.sample_id in support_ids]
    else:
        support_ids = set(gold_samples)
        selected = list(gold_samples.values())

    missing_ids = [sample.sample_id for sample in selected if sample.sample_id not in predictions]
    if missing_ids and missing_policy == "fail":
        examples = ", ".join(missing_ids[:5])
        raise EvaluationInputError(f"missing predictions for sample_id values: {examples}")

    scored = [score_prediction(sample, predictions.get(sample.sample_id)) for sample in selected]
    scored_rows = [item.row for item in scored]

    subsets: dict[str, list[ScoredSample]] = {}
    for item in scored:
        subsets.setdefault(item.row["subset"], []).append(item)

    report = {
        "schema_version": 1,
        "gold_n": len(gold_samples),
        "evaluated_n": len(scored),
        "support_applied": support_ids_path is not None,
        "support_n": len(support_ids),
        "ignored_prediction_count": len(set(predictions) - support_ids),
        "missing_policy": missing_policy,
        "overall": _metric_bundle(scored),
        "by_subset": {subset: _metric_bundle(subsets[subset]) for subset in sorted(subsets)},
        "reserved_error_codes": list(RESERVED_ERROR_CODES),
    }
    return report, scored_rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8", newline="\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="Gold JSONL file.")
    parser.add_argument("--predictions", type=Path, required=True, help="Prediction JSONL file.")
    parser.add_argument(
        "--support-ids",
        type=Path,
        help="Optional text file with one supported sample_id per line.",
    )
    parser.add_argument(
        "--missing-policy",
        choices=MISSING_POLICIES,
        default="score_wrong",
        help="Score missing predictions as wrong (default) or fail before evaluation.",
    )
    parser.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Alias that switches the missing-prediction policy to fail.",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON report path.")
    parser.add_argument(
        "--per-sample-output",
        type=Path,
        required=True,
        help="Per-sample result JSONL path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    missing_policy = "fail" if args.fail_on_missing else args.missing_policy
    try:
        report, rows = run_evaluation(
            args.gold,
            args.predictions,
            support_ids_path=args.support_ids,
            missing_policy=missing_policy,
        )
    except EvaluationInputError as exc:
        parser.exit(2, f"error: {exc}\n")
    _write_json(args.output, report)
    _write_jsonl(args.per_sample_output, rows)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
