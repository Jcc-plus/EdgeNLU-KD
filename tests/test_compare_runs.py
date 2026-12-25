from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.compare_runs import (
    ComparisonInputError,
    compare_per_sample,
    compare_runs,
    exact_mcnemar,
    holm_bonferroni,
    load_per_sample,
    paired_group_bootstrap,
)


def _write_per_sample(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _rows(correct: list[bool]) -> list[dict[str, object]]:
    return [
        {
            "sample_id": f"s-{index}",
            "group_id": f"g-{index}",
            "subset": "id",
            "em": value,
        }
        for index, value in enumerate(correct)
    ]


def test_exact_mcnemar_known_values() -> None:
    assert exact_mcnemar(0, 0) == 1.0
    assert exact_mcnemar(0, 5) == pytest.approx(0.0625)
    assert exact_mcnemar(1, 4) == pytest.approx(0.375)
    assert exact_mcnemar(2, 3) == pytest.approx(1.0)


def test_holm_bonferroni_is_step_down_monotone_and_capped() -> None:
    adjusted = holm_bonferroni(
        {
            "a": 0.01,
            "b": 0.04,
            "c": 0.03,
            "d": 0.20,
        }
    )
    assert adjusted == pytest.approx({"a": 0.04, "b": 0.09, "c": 0.09, "d": 0.20})
    capped = holm_bonferroni({"a": 0.8, "b": 0.9})
    assert capped == {"a": 1.0, "b": 1.0}


def test_group_bootstrap_is_reproducible_and_order_invariant() -> None:
    candidate = np.array([1, 1, 0, 1, 0, 1], dtype=np.int8)
    baseline = np.array([0, 0, 1, 1, 1, 0], dtype=np.int8)
    groups = ["g-a", "g-a", "g-b", "g-c", "g-d", "g-d"]
    first = paired_group_bootstrap(
        candidate,
        baseline,
        groups,
        resamples=200,
        seed=1234,
    )
    second = paired_group_bootstrap(
        candidate,
        baseline,
        groups,
        resamples=200,
        seed=1234,
    )
    permutation = [5, 2, 0, 4, 1, 3]
    reordered = paired_group_bootstrap(
        candidate[permutation],
        baseline[permutation],
        [groups[index] for index in permutation],
        resamples=200,
        seed=1234,
    )
    assert first == second == reordered
    assert -100.0 <= first[0] <= first[1] <= 100.0


def test_compare_per_sample_counts_discordant_pairs_and_ci(tmp_path: Path) -> None:
    candidate_path = tmp_path / "candidate.jsonl"
    baseline_path = tmp_path / "baseline.jsonl"
    _write_per_sample(candidate_path, _rows([True, True, False, True, False]))
    _write_per_sample(baseline_path, _rows([False, False, True, True, True]))

    result = compare_per_sample(
        load_per_sample(candidate_path),
        load_per_sample(baseline_path),
        resamples=300,
        seed=17,
    )
    assert result["n_samples"] == 5
    assert result["b"] == 2
    assert result["c"] == 2
    assert result["both_correct"] == 1
    assert result["both_wrong"] == 0
    assert result["difference_pp"] == pytest.approx(0.0)
    assert result["mcnemar_exact_two_sided_p"] == 1.0
    assert -100.0 <= result["bootstrap_ci95_pp"][0] <= 0.0
    assert 0.0 <= result["bootstrap_ci95_pp"][1] <= 100.0
    assert result["bootstrap_seed"] == 17


def test_compare_rejects_misaligned_ids_groups_and_subsets(tmp_path: Path) -> None:
    candidate_path = tmp_path / "candidate.jsonl"
    baseline_path = tmp_path / "baseline.jsonl"
    _write_per_sample(
        candidate_path, [{"sample_id": "a", "group_id": "g", "subset": "id", "em": True}]
    )
    _write_per_sample(
        baseline_path, [{"sample_id": "b", "group_id": "g", "subset": "id", "em": True}]
    )
    with pytest.raises(ComparisonInputError, match="sample_id sets differ"):
        compare_per_sample(
            load_per_sample(candidate_path),
            load_per_sample(baseline_path),
            resamples=10,
            seed=1,
        )

    _write_per_sample(
        baseline_path,
        [{"sample_id": "a", "group_id": "other", "subset": "id", "em": True}],
    )
    with pytest.raises(ComparisonInputError, match="group_id differs"):
        compare_per_sample(
            load_per_sample(candidate_path),
            load_per_sample(baseline_path),
            resamples=10,
            seed=1,
        )

    _write_per_sample(
        baseline_path,
        [{"sample_id": "a", "group_id": "g", "subset": "ood", "em": True}],
    )
    with pytest.raises(ComparisonInputError, match="subset differs"):
        compare_per_sample(
            load_per_sample(candidate_path),
            load_per_sample(baseline_path),
            resamples=10,
            seed=1,
        )


def test_pair_spec_runs_batch_holm_and_fixed_bootstrap(tmp_path: Path) -> None:
    candidate_a = tmp_path / "candidate_a.jsonl"
    baseline_a = tmp_path / "baseline_a.jsonl"
    candidate_b = tmp_path / "candidate_b.jsonl"
    baseline_b = tmp_path / "baseline_b.jsonl"
    _write_per_sample(
        candidate_a,
        _rows([True, True, True, True, True, False, False]),
    )
    _write_per_sample(
        baseline_a,
        _rows([False, False, False, False, False, False, False]),
    )
    _write_per_sample(
        candidate_b,
        _rows([True, True, False, False, False]),
    )
    _write_per_sample(
        baseline_b,
        _rows([False, False, True, True, True]),
    )
    spec = tmp_path / "pairs.json"
    spec.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "name": "strong_vs_base",
                        "candidate": candidate_a.name,
                        "baseline": baseline_a.name,
                    },
                    {
                        "name": "tied_vs_base",
                        "candidate": candidate_b.name,
                        "baseline": baseline_b.name,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    report = compare_runs(spec, alpha=0.05, resamples=250, seed=99)
    assert report["family_size"] == 2
    assert report["bootstrap"] == {
        "unit": "group_id",
        "paired": True,
        "resamples": 250,
        "seed": 99,
        "ci_method": "percentile_linear",
    }
    first, second = report["pairs"]
    assert first["name"] == "strong_vs_base"
    assert first["b"] == 5
    assert first["c"] == 0
    assert first["difference_pp"] == pytest.approx(5 / 7 * 100)
    assert first["mcnemar_exact_two_sided_p"] == pytest.approx(0.0625)
    assert first["holm_adjusted_p"] == pytest.approx(0.125)
    assert first["positive_and_significant"] is False
    assert second["difference_pp"] == pytest.approx(-20.0)
    assert second["holm_adjusted_p"] == 1.0
    assert first["bootstrap_seed"] == second["bootstrap_seed"] == 99


def test_per_sample_loader_requires_strict_json_and_boolean_em(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        '{"sample_id":"a","group_id":"g","subset":"id","em":true,"em":false}\n',
        encoding="utf-8",
    )
    with pytest.raises(ComparisonInputError, match="not strict JSON"):
        load_per_sample(duplicate)

    wrong_type = tmp_path / "wrong_type.jsonl"
    wrong_type.write_text(
        '{"sample_id":"a","group_id":"g","subset":"id","em":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ComparisonInputError, match="JSON boolean"):
        load_per_sample(wrong_type)
