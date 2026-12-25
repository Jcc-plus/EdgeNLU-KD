"""Batch paired comparisons for per-sample NLU evaluation results.

The pair specification is strict JSON:

{
  "pairs": [
    {
      "name": "best_kd_vs_best_sft",
      "candidate": "kd.per_sample.jsonl",
      "baseline": "sft.per_sample.jsonl"
    }
  ]
}

Relative paths are resolved from the pair specification file directory.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from eval.nlu_contract import StrictJSONError, strict_json_loads

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_SEED = 20_261_224
DEFAULT_ALPHA = 0.05


class ComparisonInputError(ValueError):
    """Raised for malformed or unaligned comparison inputs."""


@dataclass(frozen=True, slots=True)
class PairSpec:
    """One named candidate-versus-baseline comparison."""

    name: str
    candidate: Path
    baseline: Path


@dataclass(frozen=True, slots=True)
class SampleResult:
    """Minimal per-sample result needed for paired comparison."""

    sample_id: str
    group_id: str
    subset: str
    em: bool


def load_pair_spec(path: Path) -> list[PairSpec]:
    """Load and validate a pair specification file."""

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ComparisonInputError(f"cannot read pair spec {path}: {exc}") from exc
    try:
        payload = strict_json_loads(raw)
    except StrictJSONError as exc:
        raise ComparisonInputError(f"pair spec is not strict JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ComparisonInputError("pair spec must be an object")
    raw_pairs = payload.get("pairs")
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ComparisonInputError("pair spec pairs must be a non-empty array")

    base_dir = path.parent
    pairs: list[PairSpec] = []
    seen_names: set[str] = set()
    for index, raw_pair in enumerate(raw_pairs):
        context = f"pair spec entry {index}"
        if not isinstance(raw_pair, dict):
            raise ComparisonInputError(f"{context} must be an object")
        name = raw_pair.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ComparisonInputError(f"{context}: name must be a non-empty string")
        if name in seen_names:
            raise ComparisonInputError(f"{context}: duplicate pair name {name!r}")
        seen_names.add(name)

        paths: list[Path] = []
        for role in ("candidate", "baseline"):
            value = raw_pair.get(role)
            if not isinstance(value, str) or not value.strip():
                raise ComparisonInputError(f"{context}: {role} must be a non-empty path string")
            candidate_path = Path(value)
            paths.append(
                candidate_path if candidate_path.is_absolute() else base_dir / candidate_path
            )
        pairs.append(PairSpec(name=name, candidate=paths[0], baseline=paths[1]))
    return pairs


def load_per_sample(path: Path) -> dict[str, SampleResult]:
    """Load per-sample JSONL emitted by ``eval.eval_nlu``."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ComparisonInputError(f"cannot read per-sample file {path}: {exc}") from exc
    results: dict[str, SampleResult] = {}
    for line_number, line in enumerate(lines, start=1):
        context = f"{path} line {line_number}"
        if not line.strip():
            raise ComparisonInputError(f"{context} is blank")
        try:
            row = strict_json_loads(line)
        except StrictJSONError as exc:
            raise ComparisonInputError(f"{context} is not strict JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ComparisonInputError(f"{context} must be an object")
        fields: dict[str, str] = {}
        for field in ("sample_id", "group_id", "subset"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ComparisonInputError(f"{context}: {field} must be a non-empty string")
            fields[field] = value
        em = row.get("em")
        if not isinstance(em, bool):
            raise ComparisonInputError(f"{context}: em must be a JSON boolean")
        sample_id = fields["sample_id"]
        if sample_id in results:
            raise ComparisonInputError(f"{context}: duplicate sample_id {sample_id!r}")
        results[sample_id] = SampleResult(
            sample_id=sample_id,
            group_id=fields["group_id"],
            subset=fields["subset"],
            em=em,
        )
    if not results:
        raise ComparisonInputError(f"per-sample file {path} contains no samples")
    return results


def exact_mcnemar(b: int, c: int) -> float:
    """Return the exact two-sided McNemar p-value from discordant counts."""

    if (
        not isinstance(b, int)
        or isinstance(b, bool)
        or not isinstance(c, int)
        or isinstance(c, bool)
        or b < 0
        or c < 0
    ):
        raise ValueError("discordant counts must be non-negative integers")
    discordant = b + c
    if discordant == 0:
        return 1.0
    return float(binomtest(b, discordant, 0.5, alternative="two-sided").pvalue)


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Apply step-down Holm-Bonferroni adjustment while preserving key order."""

    if not p_values:
        return {}
    for name, p_value in p_values.items():
        if not isinstance(name, str) or not name:
            raise ValueError("p-value names must be non-empty strings")
        if (
            isinstance(p_value, bool)
            or not isinstance(p_value, (int, float))
            or not math.isfinite(p_value)
        ):
            raise ValueError(f"p-value for {name!r} must be finite")
        if not 0.0 <= p_value <= 1.0:
            raise ValueError(f"p-value for {name!r} must be within [0, 1]")

    total = len(p_values)
    ranked = sorted(enumerate(p_values.items()), key=lambda item: (item[1][1], item[0]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (_, (name, p_value)) in enumerate(ranked):
        candidate = min(1.0, (total - rank) * float(p_value))
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return {name: adjusted[name] for name in p_values}


def paired_group_bootstrap(
    candidate_correct: np.ndarray,
    baseline_correct: np.ndarray,
    group_ids: list[str],
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Return a percentile 95% CI for paired EM-difference percentage points."""

    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not (len(candidate_correct) == len(baseline_correct) == len(group_ids) > 0):
        raise ValueError("paired arrays and group IDs must have the same non-zero length")

    grouped_indices: dict[str, list[int]] = {}
    for index, group_id in enumerate(group_ids):
        grouped_indices.setdefault(group_id, []).append(index)
    ordered_groups = sorted(grouped_indices)
    candidate_sums = np.array(
        [candidate_correct[grouped_indices[group]].sum() for group in ordered_groups],
        dtype=np.int64,
    )
    baseline_sums = np.array(
        [baseline_correct[grouped_indices[group]].sum() for group in ordered_groups],
        dtype=np.int64,
    )
    group_sizes = np.array(
        [len(grouped_indices[group]) for group in ordered_groups],
        dtype=np.int64,
    )

    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    group_count = len(ordered_groups)
    for sample_index in range(resamples):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        denominator = int(group_sizes[sampled_groups].sum())
        numerator = int(candidate_sums[sampled_groups].sum() - baseline_sums[sampled_groups].sum())
        differences[sample_index] = 100.0 * numerator / denominator
    low, high = np.quantile(differences, [0.025, 0.975], method="linear")
    return float(low), float(high)


def compare_per_sample(
    candidate: dict[str, SampleResult],
    baseline: dict[str, SampleResult],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compare aligned candidate and baseline per-sample records."""

    candidate_ids = set(candidate)
    baseline_ids = set(baseline)
    if candidate_ids != baseline_ids:
        only_candidate = sorted(candidate_ids - baseline_ids)
        only_baseline = sorted(baseline_ids - candidate_ids)
        raise ComparisonInputError(
            "candidate and baseline sample_id sets differ: "
            f"only_candidate={only_candidate[:5]}, only_baseline={only_baseline[:5]}"
        )

    ordered_ids = sorted(candidate_ids)
    candidate_flags: list[int] = []
    baseline_flags: list[int] = []
    group_ids: list[str] = []
    both_correct = both_wrong = b = c = 0
    for sample_id in ordered_ids:
        candidate_row = candidate[sample_id]
        baseline_row = baseline[sample_id]
        if candidate_row.group_id != baseline_row.group_id:
            raise ComparisonInputError(
                f"sample {sample_id!r}: group_id differs between candidate and baseline"
            )
        if candidate_row.subset != baseline_row.subset:
            raise ComparisonInputError(
                f"sample {sample_id!r}: subset differs between candidate and baseline"
            )
        candidate_ok = candidate_row.em
        baseline_ok = baseline_row.em
        candidate_flags.append(int(candidate_ok))
        baseline_flags.append(int(baseline_ok))
        group_ids.append(candidate_row.group_id)
        if candidate_ok and baseline_ok:
            both_correct += 1
        elif not candidate_ok and not baseline_ok:
            both_wrong += 1
        elif candidate_ok:
            b += 1
        else:
            c += 1

    candidate_array = np.asarray(candidate_flags, dtype=np.int8)
    baseline_array = np.asarray(baseline_flags, dtype=np.int8)
    n_samples = len(ordered_ids)
    candidate_em = float(candidate_array.mean())
    baseline_em = float(baseline_array.mean())
    difference_pp = 100.0 * (candidate_em - baseline_em)
    ci_low, ci_high = paired_group_bootstrap(
        candidate_array,
        baseline_array,
        group_ids,
        resamples=resamples,
        seed=seed,
    )
    return {
        "n_samples": n_samples,
        "n_groups": len(set(group_ids)),
        "candidate_em_rate": candidate_em,
        "candidate_em_percent": 100.0 * candidate_em,
        "baseline_em_rate": baseline_em,
        "baseline_em_percent": 100.0 * baseline_em,
        "difference_pp": difference_pp,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "b": b,
        "c": c,
        "discordant": b + c,
        "mcnemar_exact_two_sided_p": exact_mcnemar(b, c),
        "bootstrap_ci95_pp": [ci_low, ci_high],
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
    }


def compare_runs(
    spec_path: Path,
    *,
    alpha: float = DEFAULT_ALPHA,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare all pre-specified pairs and apply Holm across the family."""

    if not 0.0 < alpha < 1.0:
        raise ComparisonInputError("alpha must be between 0 and 1")
    if resamples < 1:
        raise ComparisonInputError("resamples must be at least 1")
    if seed < 0:
        raise ComparisonInputError("seed must be non-negative")

    pairs = load_pair_spec(spec_path)
    cache: dict[Path, dict[str, SampleResult]] = {}

    def cached(path: Path) -> dict[str, SampleResult]:
        resolved = path.resolve()
        if resolved not in cache:
            cache[resolved] = load_per_sample(path)
        return cache[resolved]

    raw_results: list[dict[str, Any]] = []
    raw_p_values: dict[str, float] = {}
    for pair in pairs:
        result = compare_per_sample(
            cached(pair.candidate),
            cached(pair.baseline),
            resamples=resamples,
            seed=seed,
        )
        result = {
            "name": pair.name,
            "candidate": str(pair.candidate),
            "baseline": str(pair.baseline),
            **result,
        }
        raw_results.append(result)
        raw_p_values[pair.name] = result["mcnemar_exact_two_sided_p"]

    adjusted = holm_bonferroni(raw_p_values)
    for result in raw_results:
        adjusted_p = adjusted[result["name"]]
        result["holm_adjusted_p"] = adjusted_p
        result["holm_significant"] = adjusted_p <= alpha
        result["positive_and_significant"] = result["difference_pp"] > 0.0 and adjusted_p <= alpha

    return {
        "schema_version": 1,
        "pair_spec": str(spec_path),
        "alpha": alpha,
        "multiple_testing": "Holm-Bonferroni",
        "family_size": len(pairs),
        "bootstrap": {
            "unit": "group_id",
            "paired": True,
            "resamples": resamples,
            "seed": seed,
            "ci_method": "percentile_linear",
        },
        "pairs": raw_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = compare_runs(
            args.pair_spec,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
        )
    except ComparisonInputError as exc:
        parser.exit(2, f"error: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
