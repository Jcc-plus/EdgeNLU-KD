from __future__ import annotations

import json
import math
from pathlib import Path

from data_pipeline.audit_crosswoz import audit_split
from eval.compare_runs import compare_runs
from eval.eval_nlu import run_evaluation

FIXTURES = Path(__file__).parent / "fixtures"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_twenty_row_dummy_evaluation_and_comparison(tmp_path: Path) -> None:
    gold = FIXTURES / "dummy_gold.jsonl"
    candidate_report, candidate_rows = run_evaluation(
        gold,
        FIXTURES / "dummy_predictions.jsonl",
    )
    baseline_report, baseline_rows = run_evaluation(
        gold,
        FIXTURES / "dummy_baseline_predictions.jsonl",
    )

    assert candidate_report["gold_n"] == 20
    assert candidate_report["evaluated_n"] == 20
    assert candidate_report["overall"]["em_correct"] == 13
    assert candidate_report["overall"]["missing_prediction_count"] == 2
    assert candidate_report["overall"]["json_parse_fail_count"] == 1
    assert candidate_report["overall"]["schema_valid_count"] == 16
    assert baseline_report["overall"]["em_correct"] == 2
    assert {row["subset"] for row in candidate_rows} == {
        "id",
        "multi_turn",
        "asr",
        "ood",
        "boundary",
    }

    candidate_path = tmp_path / "candidate.jsonl"
    baseline_path = tmp_path / "baseline.jsonl"
    write_jsonl(candidate_path, candidate_rows)
    write_jsonl(baseline_path, baseline_rows)
    spec_path = tmp_path / "pairs.json"
    spec_path.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "name": "dummy",
                        "candidate": candidate_path.name,
                        "baseline": baseline_path.name,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    comparison = compare_runs(spec_path, resamples=200, seed=7)
    pair = comparison["pairs"][0]
    assert pair["n_samples"] == 20
    assert pair["candidate_em_percent"] == 65.0
    assert pair["baseline_em_percent"] == 10.0
    assert math.isclose(pair["difference_pp"], 55.0, rel_tol=0.0, abs_tol=1e-12)
    assert pair["b"] == 11
    assert pair["c"] == 0


def test_crosswoz_audit_handles_documented_messages_key(tmp_path: Path) -> None:
    split_path = tmp_path / "train.json"
    split_path.write_text(
        json.dumps(
            {
                "d1": {
                    "type": "single",
                    "messages": [
                        {
                            "role": "usr",
                            "content": "找一家酒店",
                            "dialog_act": [["Inform", "酒店", "酒店类型", "经济型"]],
                        },
                        {
                            "role": "sys",
                            "content": "好的",
                            "dialog_act": [],
                        },
                    ],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = audit_split(split_path)
    assert report["dialogues"] == 1
    assert report["user_turns"] == 1
    assert report["roles"] == {"sys": 1, "usr": 1}
    assert report["act_type_domains"] == {"Inform:酒店": 1}
    assert report["slots"] == {"酒店类型": 1}
