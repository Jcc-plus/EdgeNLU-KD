from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.eval_nlu import EvaluationInputError, main, run_evaluation


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _gold_rows() -> list[dict[str, object]]:
    return [
        {
            "sample_id": "id-1",
            "group_id": "g-id-1",
            "subset": "id",
            "gold": {"intent": "set_ac", "slots": {"room": "客厅", "temperature": "24"}},
        },
        {
            "sample_id": "id-2",
            "group_id": "g-id-2",
            "subset": "id",
            "gold": {"intent": "play_music", "slots": {"song": "七里香"}},
        },
        {
            "sample_id": "multi-1",
            "group_id": "g-multi",
            "subset": "multi_turn",
            "gold": [
                {"intent": "set_light", "slots": {"room": "客厅"}},
                {"intent": "set_ac", "slots": {"temperature": "24度"}},
            ],
        },
        {
            "sample_id": "asr-1",
            "group_id": "g-asr",
            "subset": "asr",
            "gold": {"intent": "weather", "slots": {"city": "北京"}},
        },
        {
            "sample_id": "ood-1",
            "group_id": "g-ood",
            "subset": "ood",
            "gold": {"intent": "translate", "slots": {"text": "hello"}},
        },
        {
            "sample_id": "reject-1",
            "group_id": "g-reject",
            "subset": "boundary",
            "gold": {"intent": "reject", "slots": {}},
        },
        {
            "sample_id": "clarify-1",
            "group_id": "g-clarify",
            "subset": "boundary",
            "gold": {"intent": "clarify", "missing_slots": ["time"]},
        },
        {
            "sample_id": "broken-1",
            "group_id": "g-broken",
            "subset": "ood",
            "gold": {"intent": "open_app", "slots": {"app": "music"}},
        },
    ]


def _prediction_rows() -> list[dict[str, str]]:
    return [
        {
            "sample_id": "id-1",
            "raw_output": json.dumps(
                {
                    "slots": {"temperature": "二十四", "room": "客厅"},
                    "intent": "SET_AC",
                },
                ensure_ascii=False,
            ),
        },
        {
            "sample_id": "id-2",
            "raw_output": json.dumps(
                {"intent": "play_music", "slots": {"song": "晴天"}},
                ensure_ascii=False,
            ),
        },
        {
            "sample_id": "multi-1",
            "raw_output": json.dumps(
                [
                    {"intent": "set_ac", "slots": {"temperature": "二十四度"}},
                    {"intent": "set_light", "slots": {"room": "客厅"}},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "sample_id": "asr-1",
            "raw_output": json.dumps(
                {"intent": "alarm", "slots": {"city": "北京"}},
                ensure_ascii=False,
            ),
        },
        {
            "sample_id": "ood-1",
            "raw_output": json.dumps(
                {"intent": "translate", "slots": ["hello"]},
                ensure_ascii=False,
            ),
        },
        {
            "sample_id": "reject-1",
            "raw_output": json.dumps({"Intent": "Reject", "Slots": {}}),
        },
        {
            "sample_id": "broken-1",
            "raw_output": "```json\n{}\n```",
        },
    ]


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    gold = tmp_path / "gold.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(gold, _gold_rows())
    _write_jsonl(predictions, _prediction_rows())
    return gold, predictions


def test_metrics_cover_em_slots_boundaries_and_missing_predictions(
    tmp_path: Path,
) -> None:
    gold, predictions = _write_fixture(tmp_path)
    report, rows = run_evaluation(gold, predictions)

    overall = report["overall"]
    assert report["evaluated_n"] == 8
    assert overall["em_correct"] == 3
    assert overall["em_rate"] == pytest.approx(3 / 8)
    assert overall["slot_micro"] == {
        "tp": 4,
        "fp": 2,
        "fn": 4,
        "precision": pytest.approx(4 / 6),
        "recall": pytest.approx(4 / 8),
        "f1": pytest.approx(4 / 7),
    }
    assert overall["reject"]["f1"] == 1.0
    assert overall["clarify"] == {
        "tp": 0,
        "fp": 0,
        "fn": 1,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert overall["id_intent_accuracy"] == 1.0
    assert overall["json_parse_success_count"] == 6
    assert overall["json_parse_fail_count"] == 1
    assert overall["json_parse_fail_rate"] == pytest.approx(1 / 8)
    assert overall["schema_valid_count"] == 5
    assert overall["missing_prediction_count"] == 1
    assert overall["missing_prediction_rate"] == pytest.approx(1 / 8)
    assert overall["primary_error_counts"] == {
        "missing_prediction": 1,
        "json_parse_fail": 1,
        "schema_violation": 1,
        "wrong_intent": 1,
        "wrong_slot_value": 1,
    }
    assert "asr_noise_error" not in overall["error_code_counts"]
    assert report["reserved_error_codes"] == ["asr_noise_error"]

    by_id = {row["sample_id"]: row for row in rows}
    assert by_id["id-1"]["em"] is True
    assert by_id["multi-1"]["em"] is True
    assert by_id["asr-1"]["primary_error"] == "wrong_intent"
    assert "asr_noise_error" not in by_id["asr-1"]["error_codes"]
    assert by_id["clarify-1"]["error_codes"] == ["missing_prediction"]
    assert by_id["broken-1"]["error_codes"] == ["json_parse_fail"]


def test_missing_predictions_can_fail_instead_of_scoring_wrong(
    tmp_path: Path,
) -> None:
    gold, predictions = _write_fixture(tmp_path)
    with pytest.raises(EvaluationInputError, match="missing predictions"):
        run_evaluation(gold, predictions, missing_policy="fail")


def test_support_ids_limit_the_denominator_and_report_ignored_predictions(
    tmp_path: Path,
) -> None:
    gold, predictions = _write_fixture(tmp_path)
    support = tmp_path / "support.txt"
    support.write_text("id-1\nid-2\n", encoding="utf-8")

    report, rows = run_evaluation(gold, predictions, support_ids_path=support)
    assert report["support_applied"] is True
    assert report["gold_n"] == 8
    assert report["evaluated_n"] == 2
    assert report["ignored_prediction_count"] == 5
    assert report["overall"]["em_correct"] == 1
    assert report["overall"]["em_rate"] == 0.5
    assert [row["sample_id"] for row in rows] == ["id-1", "id-2"]


def test_duplicate_and_unknown_prediction_ids_are_rejected(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    _write_jsonl(gold, _gold_rows()[:1])

    duplicate = tmp_path / "duplicate.jsonl"
    _write_jsonl(
        duplicate,
        [
            {"sample_id": "id-1", "raw_output": "{}"},
            {"sample_id": "id-1", "raw_output": "{}"},
        ],
    )
    with pytest.raises(EvaluationInputError, match="duplicate sample_id"):
        run_evaluation(gold, duplicate)

    unknown = tmp_path / "unknown.jsonl"
    _write_jsonl(unknown, [{"sample_id": "missing", "raw_output": "{}"}])
    with pytest.raises(EvaluationInputError, match="unknown prediction"):
        run_evaluation(gold, unknown)


def test_cli_writes_json_report_and_per_sample_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gold, predictions = _write_fixture(tmp_path)
    output = tmp_path / "out" / "report.json"
    per_sample = tmp_path / "out" / "per_sample.jsonl"

    exit_code = main(
        [
            "--gold",
            str(gold),
            "--predictions",
            str(predictions),
            "--output",
            str(output),
            "--per-sample-output",
            str(per_sample),
        ]
    )

    assert exit_code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall"]["em_correct"] == 3
    output_rows = [json.loads(line) for line in per_sample.read_text(encoding="utf-8").splitlines()]
    assert len(output_rows) == 8
    assert json.loads(capsys.readouterr().out)["evaluated_n"] == 8
