"""Build the deterministic EdgeNLU-KD v1 benchmark from mapped sources."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_pipeline.crosswoz_mapping import (
    CROSSWOZ_SOURCE,
    OOD_HELD_OUT_INTENTS,
    map_dialog_acts,
)
from data_pipeline.leakage import (
    build_group_map,
    find_group_leakage,
    normalize_grouping_text,
    validate_group_leakage,
)
from data_pipeline.synthetic_edge import VERSION as SYNTHETIC_VERSION
from data_pipeline.synthetic_edge import derive_asr_record, generate_synthetic_records
from eval.nlu_contract import SchemaValidationError, normalize_output

DATASET_VERSION = "edge_nlu_v1"
CROSSWOZ_REVISION = "df82c9fdff91b9b130f2d6b89110d3870ba6260e"
BUILD_SEED = "edge_nlu_v1_seed_20261224"
NEAR_DUP_THRESHOLD = 0.90
MAX_HISTORY_MESSAGES = 4

TRAIN_TOTAL = 10_000
TRAIN_ASR_TOTAL = 1_500
TRAIN_SYNTHETIC_ASR = 100
TRAIN_REAL_ASR = TRAIN_ASR_TOTAL - TRAIN_SYNTHETIC_ASR

DEV_REAL_ID = 232
DEV_REAL_MULTI = 50
DEV_REAL_HISTORY = 50
DEV_REAL_ASR = 80

TEST_REAL_ID = 276
TEST_REAL_MULTI = 75
TEST_REAL_HISTORY = 75
TEST_REAL_ASR = 200
TEST_REAL_OOD = 80

CALIBRATION_TOTAL = 200
STRESS_TOTAL = 100

DEV_OOD_INTENTS = frozenset({"book_flight", "transfer_money", "translate_text"})
HELD_OUT_INTENTS = frozenset(OOD_HELD_OUT_INTENTS)


class DatasetBuildError(ValueError):
    """Raised when source data or project-level quotas are inconsistent."""


@dataclass(frozen=True, slots=True)
class SourceLoad:
    rows: list[dict[str, Any]]
    dialogue_count: int
    user_message_count: int
    skipped_none_gold: int
    mapping_anomalies: dict[str, int]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _stable_rank(seed: str, value: str) -> str:
    return _sha256_text(f"{seed}:{value}")


def _strict_json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _gold_intents(gold: Any) -> tuple[str, ...]:
    if isinstance(gold, dict):
        intent = gold.get("intent")
        if isinstance(intent, str) and intent not in {"reject", "clarify"}:
            return (intent,)
        return ()
    if isinstance(gold, list):
        return tuple(
            sorted(
                {
                    action["intent"]
                    for action in gold
                    if isinstance(action, dict) and isinstance(action.get("intent"), str)
                }
            )
        )
    return ()


def _history_from_messages(
    messages: list[dict[str, Any]], current_index: int
) -> list[dict[str, str]]:
    start = max(0, current_index - MAX_HISTORY_MESSAGES)
    history: list[dict[str, str]] = []
    for message in messages[start:current_index]:
        role = {"usr": "user", "sys": "assistant"}.get(str(message.get("role")))
        content = message.get("content")
        if role is not None and isinstance(content, str) and content.strip():
            history.append({"role": role, "content": content})
    return history


def load_crosswoz_candidates(extracted_dir: Path) -> SourceLoad:
    """Map all user turns from the pinned raw CrossWOZ splits."""

    rows: list[dict[str, Any]] = []
    dialogue_count = 0
    user_message_count = 0
    skipped_none_gold = 0
    anomaly_totals: Counter[str] = Counter()

    for raw_split in ("train", "val", "test"):
        path = extracted_dir / f"{raw_split}.json"
        try:
            dialogues = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetBuildError(f"cannot load CrossWOZ split {path}: {exc}") from exc
        if not isinstance(dialogues, dict):
            raise DatasetBuildError(f"{path}: expected dialogue mapping")

        for raw_dialogue_id, dialogue in dialogues.items():
            if not isinstance(dialogue, dict):
                raise DatasetBuildError(f"{path}: dialogue {raw_dialogue_id!r} is not an object")
            messages = dialogue.get("messages")
            if not isinstance(messages, list):
                raise DatasetBuildError(f"{path}: dialogue {raw_dialogue_id!r} lacks messages")
            dialogue_count += 1
            dialogue_id = f"crosswoz:{raw_split}:{raw_dialogue_id}"

            for turn_index, message in enumerate(messages):
                if not isinstance(message, dict) or message.get("role") != "usr":
                    continue
                user_message_count += 1
                result = map_dialog_acts(message.get("dialog_act"))
                stats = result.stats.as_dict()
                for field, count in stats.items():
                    anomaly_totals[field] += count
                if result.stats.anomaly_count:
                    continue
                if result.gold is None:
                    skipped_none_gold += 1
                    continue

                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    continue
                intents = _gold_intents(result.gold)
                travel_intents = sorted(set(intents) & HELD_OUT_INTENTS)
                all_travel = bool(intents) and len(travel_intents) == len(intents)
                any_travel = bool(travel_intents)
                history = _history_from_messages(messages, turn_index)
                sample_id = f"cwz_{raw_split}_{raw_dialogue_id}_{turn_index}"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "source": CROSSWOZ_SOURCE,
                        "source_record_id": f"crosswoz/{raw_split}/{raw_dialogue_id}/{turn_index}",
                        "source_revision": CROSSWOZ_REVISION,
                        "raw_split": raw_split,
                        "raw_dialogue_id": str(raw_dialogue_id),
                        "raw_turn_index": turn_index,
                        "dialogue_id": dialogue_id,
                        "query": content.strip(),
                        "history": history,
                        "gold": result.gold,
                        "template_id": None,
                        "construction": "original_crosswoz",
                        "task_type": (
                            "multi_intent" if isinstance(result.gold, list) else "single_intent"
                        ),
                        "intents": list(intents),
                        "all_travel": all_travel,
                        "any_travel": any_travel,
                        "has_select": bool(result.select_observations),
                        "metadata": {
                            "commentary_count": len(result.commentary),
                            "select_count": len(result.select_observations),
                            "source_stats": stats,
                        },
                    }
                )

    return SourceLoad(
        rows=rows,
        dialogue_count=dialogue_count,
        user_message_count=user_message_count,
        skipped_none_gold=skipped_none_gold,
        mapping_anomalies=dict(anomaly_totals),
    )


def _prepare_synthetic_rows() -> list[dict[str, Any]]:
    rows = generate_synthetic_records()
    for row in rows:
        row["desired_split"] = "locked_test" if row["split"] == "test" else row["split"]
    return rows


def _attach_groups(all_rows: list[dict[str, Any]]) -> dict[str, str]:
    try:
        group_map = build_group_map(all_rows, near_dup_threshold=NEAR_DUP_THRESHOLD)
    except ValueError as exc:
        raise DatasetBuildError(f"group construction failed: {exc}") from exc
    for row in all_rows:
        row["group_id"] = group_map[row["sample_id"]]
    return group_map


def _split_group_rows(
    crosswoz_rows: list[dict[str, Any]],
    synthetic_rows: list[dict[str, Any]],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    set[str],
    dict[str, int],
]:
    synthetic_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in synthetic_rows:
        synthetic_by_group[row["group_id"]].append(row)

    target_by_group: dict[str, set[str]] = {}
    for group_id, rows in synthetic_by_group.items():
        targets = {row["desired_split"] for row in rows}
        if len(targets) != 1:
            raise DatasetBuildError(
                f"synthetic group {group_id} spans target splits: {sorted(targets)}"
            )
        target_by_group[group_id] = targets

    crosswoz_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dropped_crosswoz = 0
    for row in crosswoz_rows:
        group_id = row["group_id"]
        if group_id in synthetic_by_group:
            dropped_crosswoz += 1
            if row["any_travel"]:
                raise DatasetBuildError(
                    f"held-out travel row merged with synthetic group {group_id}"
                )
            continue
        crosswoz_by_group[group_id].append(row)

    heldout_groups = {
        group_id
        for group_id, rows in crosswoz_by_group.items()
        if any(row["any_travel"] for row in rows)
    }
    core_groups = set(crosswoz_by_group) - heldout_groups
    return (
        crosswoz_by_group,
        synthetic_by_group,
        core_groups,
        {"crosswoz_rows_dropped_with_synthetic_group": dropped_crosswoz},
    )


def _core_usable_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if not row["any_travel"] and not row["has_select"] and row["gold"] is not None
    ]


def _row_sort_key(
    row: dict[str, Any],
    *,
    purpose: str,
    preferred_raw_split: str | None,
) -> tuple[int, int, str, str]:
    raw_penalty = 0 if row.get("raw_split") == preferred_raw_split else 1
    history_penalty = 0 if not row.get("history") else 1 if purpose.endswith(("_id", "_asr")) else 0
    return (
        raw_penalty,
        history_penalty,
        _stable_rank(BUILD_SEED, f"{purpose}:row:{row['sample_id']}"),
        row["sample_id"],
    )


def _choose_groups(
    pools: Mapping[str, list[dict[str, Any]]],
    eligible_group_ids: set[str],
    *,
    count: int,
    purpose: str,
    preferred_raw_split: str,
    predicate: Callable[[dict[str, Any]], bool],
    allocated: set[str],
) -> list[dict[str, Any]]:
    options: list[tuple[str, list[dict[str, Any]], list[tuple[int, int, str, str]]]] = []
    for group_id in sorted(eligible_group_ids - allocated):
        matches = [row for row in pools[group_id] if predicate(row)]
        if not matches:
            continue
        preferred = [
            row for row in matches if row.get("raw_split") == preferred_raw_split
        ] or matches
        best_key = min(
            _row_sort_key(row, purpose=purpose, preferred_raw_split=preferred_raw_split)
            for row in preferred
        )
        options.append((group_id, preferred, [best_key]))

    options.sort(
        key=lambda item: (
            0 if any(row.get("raw_split") == preferred_raw_split for row in item[1]) else 1,
            _stable_rank(BUILD_SEED, f"{purpose}:group:{item[0]}"),
            item[0],
        )
    )
    if len(options) < count:
        raise DatasetBuildError(
            f"not enough groups for {purpose}: need {count}, found {len(options)}"
        )

    selected: list[dict[str, Any]] = []
    for group_id, matches, _ in options[:count]:
        row = min(
            matches,
            key=lambda item: _row_sort_key(
                item, purpose=purpose, preferred_raw_split=preferred_raw_split
            ),
        )
        selected.append({**row, "selection_group_id": group_id})
        allocated.add(group_id)
    return selected


def _choose_ood_rows(
    crosswoz_by_group: Mapping[str, list[dict[str, Any]]],
    heldout_groups: set[str],
    *,
    count: int,
    allocated: set[str],
) -> list[dict[str, Any]]:
    candidates: dict[str, tuple[list[str], dict[str, Any]]] = {}
    for group_id in sorted(heldout_groups - allocated):
        rows = [
            row
            for row in crosswoz_by_group[group_id]
            if row["all_travel"] and not row["has_select"] and row["gold"] is not None
        ]
        if not rows:
            continue
        best = min(
            rows,
            key=lambda row: (
                0 if row.get("raw_split") == "test" else 1,
                0 if not row["history"] else 1,
                len(row["intents"]),
                _stable_rank(BUILD_SEED, f"locked_ood:row:{row['sample_id']}"),
                row["sample_id"],
            ),
        )
        candidates[group_id] = (list(best["intents"]), best)

    selected: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    remaining = set(candidates) - allocated
    while len(selected) < count and remaining:
        target_intent = min(
            sorted(HELD_OUT_INTENTS),
            key=lambda intent: (class_counts[intent], intent),
        )
        eligible = [group_id for group_id in remaining if target_intent in candidates[group_id][0]]
        if not eligible:
            eligible = list(remaining)
        group_id = min(
            eligible,
            key=lambda item: (
                0 if candidates[item][1].get("raw_split") == "test" else 1,
                _stable_rank(BUILD_SEED, f"locked_ood:group:{item}"),
                item,
            ),
        )
        row = candidates[group_id][1]
        selected.append({**row, "selection_group_id": group_id})
        allocated.add(group_id)
        remaining.remove(group_id)
        for intent in row["intents"]:
            if intent in HELD_OUT_INTENTS:
                class_counts[intent] += 1

    if len(selected) < count:
        raise DatasetBuildError(
            f"not enough held-out travel groups: need {count}, found {len(selected)}"
        )
    if any(class_counts[intent] == 0 for intent in HELD_OUT_INTENTS):
        raise DatasetBuildError(f"held-out OOD class missing: {dict(class_counts)}")
    return selected


def _schema_id(split: str, subset: str) -> str:
    if split == "dev" and subset == "ood":
        return "dev_ood"
    if split == "locked_test" and subset == "ood":
        return "locked_test_ood"
    return "base"


def _finalize(
    source: Mapping[str, Any],
    *,
    sample_id: str,
    split: str,
    subset: str,
    dataset_version: str = DATASET_VERSION,
) -> dict[str, Any]:
    row = dict(source)
    row.pop("selection_group_id", None)
    row.pop("desired_split", None)
    row.pop("all_travel", None)
    row.pop("any_travel", None)
    row.pop("has_select", None)
    row.pop("intents", None)
    row.update(
        {
            "origin_sample_id": source["sample_id"],
            "sample_id": sample_id,
            "split": split,
            "subset": subset,
            "schema_id": _schema_id(split, subset),
            "dataset_version": dataset_version,
        }
    )
    return row


def _category_rows(
    selected: list[dict[str, Any]],
    *,
    prefix: str,
    split: str,
    subset: str,
) -> list[dict[str, Any]]:
    return [
        _finalize(row, sample_id=f"{prefix}_{index:04d}", split=split, subset=subset)
        for index, row in enumerate(selected, start=1)
    ]


def _make_asr_from_final_parent(
    parent: dict[str, Any],
    *,
    sample_id: str,
    rule_version: str,
    include_parent_reference: bool,
    noise_index: int,
) -> dict[str, Any]:
    derived = derive_asr_record(
        parent,
        sample_id=sample_id,
        rule_version=rule_version,
    )
    derived["origin_sample_id"] = parent.get("origin_sample_id", parent["sample_id"])
    derived["noise_parent_source_id"] = parent.get("origin_sample_id", parent["sample_id"])
    derived["split"] = parent["split"]
    derived["subset"] = "asr"
    derived["schema_id"] = "base"
    derived["dataset_version"] = DATASET_VERSION
    derived["noise_index"] = noise_index
    if include_parent_reference:
        derived["noise_parent"] = parent["sample_id"]
        derived.pop("noise_parent_source_id", None)
    else:
        derived.pop("noise_parent", None)
    if derived["query"] == parent["query"]:
        raise DatasetBuildError(f"ASR noise did not change parent {parent['sample_id']}")
    return derived


def _round_robin_train_rows(
    remaining_groups: set[str],
    crosswoz_by_group: Mapping[str, list[dict[str, Any]]],
    *,
    count: int,
    already_seen_texts: set[str],
) -> list[dict[str, Any]]:
    queues: dict[str, list[dict[str, Any]]] = {}
    for group_id in sorted(remaining_groups):
        rows = sorted(
            _core_usable_rows(crosswoz_by_group[group_id]),
            key=lambda row: _row_sort_key(row, purpose="train_clean", preferred_raw_split="train"),
        )
        if rows:
            queues[group_id] = rows

    selected: list[dict[str, Any]] = []
    seen_texts = set(already_seen_texts)
    group_order = sorted(
        queues,
        key=lambda group_id: (
            0 if any(row.get("raw_split") == "train" for row in queues[group_id]) else 1,
            _stable_rank(BUILD_SEED, f"train_clean:group:{group_id}"),
            group_id,
        ),
    )
    while len(selected) < count:
        progressed = False
        for group_id in group_order:
            queue = queues[group_id]
            while queue:
                row = queue.pop(0)
                normalized = normalize_grouping_text(row["query"])
                if normalized in seen_texts:
                    continue
                seen_texts.add(normalized)
                selected.append({**row, "selection_group_id": group_id})
                progressed = True
                break
            if len(selected) == count:
                break
        if not progressed:
            break
    if len(selected) != count:
        raise DatasetBuildError(
            f"not enough unique remaining CrossWOZ rows for train: "
            f"need {count}, found {len(selected)}"
        )
    return selected


def _select_asr_parents(
    train_rows: list[dict[str, Any]],
    *,
    count: int,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        if row["source"] == CROSSWOZ_SOURCE:
            groups[row["group_id"]].append(row)
    for rows in groups.values():
        rows.sort(
            key=lambda row: (
                0 if len(row["query"]) >= 10 else 1,
                _stable_rank(BUILD_SEED, f"train_asr:row:{row['sample_id']}"),
                row["sample_id"],
            )
        )
    selected: list[dict[str, Any]] = []
    group_order = sorted(
        groups,
        key=lambda group_id: (
            _stable_rank(BUILD_SEED, f"train_asr:group:{group_id}"),
            group_id,
        ),
    )
    while len(selected) < count:
        progressed = False
        for group_id in group_order:
            if groups[group_id]:
                selected.append(groups[group_id].pop(0))
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            break
    if len(selected) != count:
        raise DatasetBuildError(f"not enough real ASR parents: need {count}, found {len(selected)}")
    return selected


def _quantile_summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "median": None, "max": None, "mean": None}
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        float(ordered[middle]) if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "min": ordered[0],
        "median": median,
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 3),
    }


def validate_final_records(rows: list[dict[str, Any]]) -> None:
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        repeated = sorted(
            sample_id for sample_id, count in Counter(sample_ids).items() if count > 1
        )
        raise DatasetBuildError(f"duplicate sample_id in built dataset, examples={repeated[:10]}")

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
        try:
            normalize_output(row["gold"])
        except SchemaValidationError as exc:
            raise DatasetBuildError(f"invalid gold for {row['sample_id']}: {exc}") from exc

    expected_quota = {
        "train": (TRAIN_TOTAL, TRAIN_TOTAL),
        "dev": (500, 500),
        "locked_test": (800, 800),
        "calibration": (CALIBRATION_TOTAL, CALIBRATION_TOTAL),
        "stress": (STRESS_TOTAL, STRESS_TOTAL),
    }
    for split, (low, high) in expected_quota.items():
        count = len(by_split[split])
        if not low <= count <= high:
            raise DatasetBuildError(f"{split}: expected {low}..{high} rows, got {count}")

    for split in ("dev", "locked_test", "calibration", "stress"):
        group_counts = Counter(row["group_id"] for row in by_split[split])
        repeated = [group for group, count in group_counts.items() if count > 1]
        if repeated:
            raise DatasetBuildError(
                f"{split}: multiple scoring rows share group_id, examples={repeated[:3]}"
            )

    locked_subsets = Counter(row["subset"] for row in by_split["locked_test"])
    expected_locked = {
        "id": 300,
        "multi_turn": 150,
        "asr": 200,
        "ood": 80,
        "boundary": 70,
    }
    if dict(locked_subsets) != expected_locked:
        raise DatasetBuildError(
            f"locked_test subsets mismatch: {dict(locked_subsets)} != {expected_locked}"
        )
    boundary = Counter(
        row["gold"]["intent"] for row in by_split["locked_test"] if row["subset"] == "boundary"
    )
    if dict(boundary) != {"reject": 35, "clarify": 35}:
        raise DatasetBuildError(f"locked boundary counts mismatch: {dict(boundary)}")

    for split in ("train", "calibration", "stress"):
        for row in by_split[split]:
            intents = set(_gold_intents(row["gold"]))
            if intents & HELD_OUT_INTENTS:
                raise DatasetBuildError(
                    f"{split} row {row['sample_id']} leaks travel OOD intent: {intents}"
                )
            if intents & DEV_OOD_INTENTS:
                raise DatasetBuildError(
                    f"{split} row {row['sample_id']} leaks dev OOD intent: {intents}"
                )

    for row in by_split["dev"]:
        intents = set(_gold_intents(row["gold"]))
        if intents & HELD_OUT_INTENTS:
            raise DatasetBuildError(f"dev row {row['sample_id']} leaks travel OOD intent")
        if row["subset"] == "ood" and not intents <= DEV_OOD_INTENTS:
            raise DatasetBuildError(f"dev OOD row has unexpected intents: {row['sample_id']}")
        if row["subset"] != "ood" and intents & DEV_OOD_INTENTS:
            raise DatasetBuildError(f"dev non-OOD row leaks dev OOD intent: {row['sample_id']}")

    for row in by_split["locked_test"]:
        intents = set(_gold_intents(row["gold"]))
        if row["subset"] == "ood":
            if not intents or not intents <= HELD_OUT_INTENTS:
                raise DatasetBuildError(
                    f"locked OOD row has unexpected intents: {row['sample_id']} {intents}"
                )
        else:
            if intents & HELD_OUT_INTENTS:
                raise DatasetBuildError(
                    f"locked non-OOD row uses held-out travel intent: {row['sample_id']}"
                )
            if intents & DEV_OOD_INTENTS:
                raise DatasetBuildError(
                    f"locked non-OOD row uses dev OOD intent: {row['sample_id']}"
                )

    validate_group_leakage(rows)
    recomputed = build_group_map(rows, near_dup_threshold=NEAR_DUP_THRESHOLD)
    recomputed_rows = [{**row, "recomputed_group_id": recomputed[row["sample_id"]]} for row in rows]
    near_issues = [
        issue
        for issue in find_group_leakage(
            [
                {
                    **row,
                    "group_id": row["recomputed_group_id"],
                }
                for row in recomputed_rows
            ]
        )
        if issue["type"] == "group_crosses_splits"
    ]
    if near_issues:
        raise DatasetBuildError(
            f"final dataset has recomputed near-duplicate split leakage: {near_issues[:3]}"
        )


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    summary: dict[str, Any] = {}
    for split in sorted(by_split):
        split_rows = by_split[split]
        intents: Counter[str] = Counter()
        for row in split_rows:
            intents.update(_gold_intents(row["gold"]))
        summary[split] = {
            "rows": len(split_rows),
            "groups": len({row["group_id"] for row in split_rows}),
            "by_source": dict(sorted(Counter(row["source"] for row in split_rows).items())),
            "by_subset": dict(sorted(Counter(row["subset"] for row in split_rows).items())),
            "by_construction": dict(
                sorted(Counter(row["construction"] for row in split_rows).items())
            ),
            "by_schema": dict(sorted(Counter(row["schema_id"] for row in split_rows).items())),
            "with_history": sum(bool(row["history"]) for row in split_rows),
            "history_messages": _quantile_summary([len(row["history"]) for row in split_rows]),
            "query_characters": _quantile_summary([len(row["query"]) for row in split_rows]),
            "intent_counts": dict(intents.most_common()),
        }
    return summary


def manifest_record(row: dict[str, Any]) -> dict[str, Any]:
    gold_text = json.dumps(
        row["gold"],
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "dataset_version": row["dataset_version"],
        "sample_id": row["sample_id"],
        "group_id": row["group_id"],
        "source": row["source"],
        "source_record_id": row["source_record_id"],
        "source_revision": row["source_revision"],
        "raw_split": row.get("raw_split"),
        "raw_dialogue_id": row.get("raw_dialogue_id"),
        "raw_turn_index": row.get("raw_turn_index"),
        "split": row["split"],
        "subset": row["subset"],
        "schema_id": row["schema_id"],
        "construction": row["construction"],
        "template_id": row.get("template_id"),
        "noise_parent": row.get("noise_parent"),
        "noise_parent_source_id": row.get("noise_parent_source_id"),
        "query_sha256": _sha256_text(row["query"]),
        "gold_sha256": _sha256_text(gold_text),
    }


def _write_dataset_files(
    rows: list[dict[str, Any]],
    *,
    output_dir: Path,
    manifest_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)

    dataset_files: dict[str, Any] = {}
    manifest_files: dict[str, Any] = {}
    for split in ("train", "dev", "locked_test", "calibration", "stress"):
        split_rows = sorted(by_split[split], key=lambda row: row["sample_id"])
        dataset_path = output_dir / f"{split}.jsonl"
        dataset_text = "".join(_strict_json_line(row) + "\n" for row in split_rows)
        dataset_path.write_text(dataset_text, encoding="utf-8", newline="\n")
        dataset_files[split] = {
            "path": dataset_path.as_posix(),
            "rows": len(split_rows),
            "bytes": len(dataset_text.encode("utf-8")),
            "sha256": _sha256_text(dataset_text),
        }

        manifest_path = manifest_dir / f"{split}_manifest.jsonl"
        manifest_text = "".join(
            _strict_json_line(manifest_record(row)) + "\n" for row in split_rows
        )
        manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
        manifest_files[split] = {
            "path": manifest_path.as_posix(),
            "rows": len(split_rows),
            "bytes": len(manifest_text.encode("utf-8")),
            "sha256": _sha256_text(manifest_text),
        }

    index = {
        "schema_version": 1,
        "dataset_version": DATASET_VERSION,
        "build_seed": BUILD_SEED,
        "near_duplicate_threshold": NEAR_DUP_THRESHOLD,
        "dataset_files": dataset_files,
        "manifest_files": manifest_files,
    }
    index_text = json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (output_dir / "sha256_manifest.json").write_text(index_text, encoding="utf-8", newline="\n")
    (manifest_dir / "sha256_manifest.json").write_text(index_text, encoding="utf-8", newline="\n")
    return index


def build_dataset(
    *,
    extracted_dir: Path,
    output_dir: Path,
    manifest_dir: Path,
) -> dict[str, Any]:
    """Build, validate, and persist all v1 splits and manifests."""

    source = load_crosswoz_candidates(extracted_dir)
    synthetic = _prepare_synthetic_rows()
    all_candidates = [*source.rows, *synthetic]
    group_map = _attach_groups(all_candidates)
    (
        crosswoz_by_group,
        synthetic_by_group,
        core_groups,
        grouping_audit,
    ) = _split_group_rows(source.rows, synthetic)
    heldout_groups = set(crosswoz_by_group) - core_groups
    core_pools = {group_id: crosswoz_by_group[group_id] for group_id in core_groups}
    allocated: set[str] = set()

    # Locked Test: real OOD and constrained core categories first.
    locked_ood_sources = _choose_ood_rows(
        crosswoz_by_group,
        heldout_groups,
        count=TEST_REAL_OOD,
        allocated=allocated,
    )
    locked_asr_parents = _choose_groups(
        core_pools,
        core_groups,
        count=TEST_REAL_ASR,
        purpose="locked_asr",
        preferred_raw_split="test",
        predicate=lambda row: isinstance(row["gold"], dict) and len(row["query"]) >= 8,
        allocated=allocated,
    )
    locked_multi = _choose_groups(
        core_pools,
        core_groups,
        count=TEST_REAL_MULTI,
        purpose="locked_multi",
        preferred_raw_split="test",
        predicate=lambda row: isinstance(row["gold"], list),
        allocated=allocated,
    )
    locked_history = _choose_groups(
        core_pools,
        core_groups,
        count=TEST_REAL_HISTORY,
        purpose="locked_history",
        preferred_raw_split="test",
        predicate=lambda row: isinstance(row["gold"], dict) and bool(row["history"]),
        allocated=allocated,
    )
    locked_id = _choose_groups(
        core_pools,
        core_groups,
        count=TEST_REAL_ID,
        purpose="locked_id",
        preferred_raw_split="test",
        predicate=lambda row: isinstance(row["gold"], dict),
        allocated=allocated,
    )

    # Dev core categories. Synthetic ID/OOD/boundary rows are reserved separately.
    dev_asr_parents = _choose_groups(
        core_pools,
        core_groups,
        count=DEV_REAL_ASR,
        purpose="dev_asr",
        preferred_raw_split="val",
        predicate=lambda row: isinstance(row["gold"], dict) and len(row["query"]) >= 8,
        allocated=allocated,
    )
    dev_multi = _choose_groups(
        core_pools,
        core_groups,
        count=DEV_REAL_MULTI,
        purpose="dev_multi",
        preferred_raw_split="val",
        predicate=lambda row: isinstance(row["gold"], list),
        allocated=allocated,
    )
    dev_history = _choose_groups(
        core_pools,
        core_groups,
        count=DEV_REAL_HISTORY,
        purpose="dev_history",
        preferred_raw_split="val",
        predicate=lambda row: isinstance(row["gold"], dict) and bool(row["history"]),
        allocated=allocated,
    )
    dev_id = _choose_groups(
        core_pools,
        core_groups,
        count=DEV_REAL_ID,
        purpose="dev_id",
        preferred_raw_split="val",
        predicate=lambda row: isinstance(row["gold"], dict),
        allocated=allocated,
    )

    calibration_sources = _choose_groups(
        core_pools,
        core_groups,
        count=CALIBRATION_TOTAL,
        purpose="calibration",
        preferred_raw_split="train",
        predicate=lambda row: bool(row["gold"]),
        allocated=allocated,
    )
    stress_sources = _choose_groups(
        core_pools,
        core_groups,
        count=STRESS_TOTAL,
        purpose="stress",
        preferred_raw_split="train",
        predicate=lambda row: bool(row["gold"]),
        allocated=allocated,
    )

    # Start final rows with reserved synthetic records.
    final_rows: list[dict[str, Any]] = []
    synthetic_train_final: list[dict[str, Any]] = []
    for row in synthetic:
        split = row["desired_split"]
        final = _finalize(
            row,
            sample_id=row["sample_id"],
            split=split,
            subset=row["subset"],
        )
        final_rows.append(final)
        if split == "train":
            synthetic_train_final.append(final)

    # Locked Test rows.
    locked_id_rows = _category_rows(locked_id, prefix="locked_id", split="locked_test", subset="id")
    locked_multi_rows = _category_rows(
        locked_multi, prefix="locked_multi", split="locked_test", subset="multi_turn"
    )
    locked_history_rows = _category_rows(
        locked_history, prefix="locked_history", split="locked_test", subset="multi_turn"
    )
    locked_ood_rows = _category_rows(
        locked_ood_sources, prefix="locked_ood", split="locked_test", subset="ood"
    )
    locked_asr_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(locked_asr_parents, start=1):
        parent = _finalize(
            source_row,
            sample_id=f"locked_asr_parent_{index:04d}",
            split="locked_test",
            subset="asr_parent",
        )
        locked_asr_rows.append(
            _make_asr_from_final_parent(
                parent,
                sample_id=f"locked_asr_{index:04d}",
                rule_version="test_v1",
                include_parent_reference=False,
                noise_index=index,
            )
        )

    # Dev rows.
    dev_id_rows = _category_rows(dev_id, prefix="dev_id", split="dev", subset="id")
    dev_multi_rows = _category_rows(dev_multi, prefix="dev_multi", split="dev", subset="multi_turn")
    dev_history_rows = _category_rows(
        dev_history, prefix="dev_history", split="dev", subset="multi_turn"
    )
    dev_asr_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(dev_asr_parents, start=1):
        parent = _finalize(
            source_row,
            sample_id=f"dev_asr_parent_{index:04d}",
            split="dev",
            subset="asr_parent",
        )
        dev_asr_rows.append(
            _make_asr_from_final_parent(
                parent,
                sample_id=f"dev_asr_{index:04d}",
                rule_version="dev_v1",
                include_parent_reference=False,
                noise_index=index,
            )
        )

    final_rows.extend(
        [
            *locked_id_rows,
            *locked_multi_rows,
            *locked_history_rows,
            *locked_asr_rows,
            *locked_ood_rows,
            *dev_id_rows,
            *dev_multi_rows,
            *dev_history_rows,
            *dev_asr_rows,
        ]
    )

    # Auxiliary rows are independent held-out groups from the raw Train source pool.
    calibration_rows = _category_rows(
        calibration_sources,
        prefix="calibration",
        split="calibration",
        subset="calibration",
    )
    stress_rows = _category_rows(
        stress_sources,
        prefix="stress",
        split="stress",
        subset="stress",
    )
    final_rows.extend([*calibration_rows, *stress_rows])

    # Train clean rows: all synthetic train rows plus exactly enough real rows.
    synthetic_clean_total = len(synthetic_train_final)
    real_clean_target = TRAIN_TOTAL - TRAIN_ASR_TOTAL - synthetic_clean_total
    if real_clean_target < 1:
        raise DatasetBuildError("synthetic train rows exceed clean-row budget")
    train_remaining_groups = core_groups - allocated
    seen_synthetic_texts = {normalize_grouping_text(row["query"]) for row in synthetic_train_final}
    real_train_sources = _round_robin_train_rows(
        train_remaining_groups,
        crosswoz_by_group,
        count=real_clean_target,
        already_seen_texts=seen_synthetic_texts,
    )
    real_train_rows = _category_rows(
        real_train_sources,
        prefix="train_clean",
        split="train",
        subset="train",
    )
    # Synthetic Train rows were appended with the other reserved synthetic splits above.
    final_rows.extend(real_train_rows)

    # Train ASR: 1,500 derived rows, with independent rule versions from Dev/Test.
    real_asr_parents = _select_asr_parents(real_train_rows, count=TRAIN_REAL_ASR)
    real_asr_rows = [
        _make_asr_from_final_parent(
            parent,
            sample_id=f"train_asr_real_{index:04d}",
            rule_version="train_v1",
            include_parent_reference=True,
            noise_index=index,
        )
        for index, parent in enumerate(real_asr_parents, start=1)
    ]
    synthetic_parents = sorted(
        synthetic_train_final,
        key=lambda row: (
            _stable_rank(BUILD_SEED, f"train_asr_synthetic:{row['sample_id']}"),
            row["sample_id"],
        ),
    )[:TRAIN_SYNTHETIC_ASR]
    synthetic_asr_rows = [
        _make_asr_from_final_parent(
            parent,
            sample_id=f"train_asr_synthetic_{index:04d}",
            rule_version="train_v1",
            include_parent_reference=True,
            noise_index=TRAIN_REAL_ASR + index,
        )
        for index, parent in enumerate(synthetic_parents, start=1)
    ]
    final_rows.extend([*real_asr_rows, *synthetic_asr_rows])

    validate_final_records(final_rows)
    index = _write_dataset_files(
        final_rows,
        output_dir=output_dir,
        manifest_dir=manifest_dir,
    )
    summary = _summary(final_rows)
    report = {
        "schema_version": 1,
        "dataset_version": DATASET_VERSION,
        "source": {
            "crosswoz_revision": CROSSWOZ_REVISION,
            "synthetic_version": SYNTHETIC_VERSION,
            "dialogues_loaded": source.dialogue_count,
            "user_messages_loaded": source.user_message_count,
            "skipped_none_gold": source.skipped_none_gold,
            "mapping_anomalies": source.mapping_anomalies,
            "candidate_rows": len(all_candidates),
            "candidate_groups": len(set(group_map.values())),
            "core_groups": len(core_groups),
            "heldout_travel_groups": len(heldout_groups),
            "synthetic_groups": len(synthetic_by_group),
            **grouping_audit,
        },
        "allocation": {
            "train_real_clean": real_clean_target,
            "train_synthetic_clean": synthetic_clean_total,
            "train_real_asr": TRAIN_REAL_ASR,
            "train_synthetic_asr": TRAIN_SYNTHETIC_ASR,
            "dev_real_core": len(dev_id) + len(dev_multi) + len(dev_history) + len(dev_asr_parents),
            "locked_real_core": (
                len(locked_id) + len(locked_multi) + len(locked_history) + len(locked_asr_parents)
            ),
            "locked_real_ood": len(locked_ood_sources),
            "calibration_groups": len(calibration_sources),
            "stress_groups": len(stress_sources),
            "allocated_core_groups": len(allocated),
            "unused_core_groups": len(train_remaining_groups),
        },
        "summary": summary,
        "sha256_index": index,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (output_dir / "build_report.json").write_text(report_text, encoding="utf-8", newline="\n")
    (manifest_dir / "build_report.json").write_text(report_text, encoding="utf-8", newline="\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = build_dataset(
            extracted_dir=args.extracted_dir,
            output_dir=args.output_dir,
            manifest_dir=args.manifest_dir,
        )
    except (DatasetBuildError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
