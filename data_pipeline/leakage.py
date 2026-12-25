"""Deterministic grouping and split-leakage checks for NLU records.

The grouping stage connects records through:

* the same normalized ``source`` and dialogue/session/group hint;
* identical normalized text;
* the same non-empty ``template_id``;
* explicit ``derived_from`` or ``noise_parent`` references; and
* deterministic character-shingle near-duplicate candidates.

Near-duplicate candidates are generated with a fixed MinHash/LSH index and
verified with the Dice coefficient over character shingle sets. Texts shorter
than ``min_near_dup_length`` only use exact/direct relations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_NEAR_DUP_THRESHOLD = 0.90
DEFAULT_SHINGLE_SIZE = 2
DEFAULT_MIN_NEAR_DUP_LENGTH = 10

_MINHASH_COUNT = 32
_MASK_64 = (1 << 64) - 1
_DIALOGUE_FIELDS = ("dialogue_id", "session_id", "group_hint")
_REFERENCE_FIELDS = ("derived_from", "noise_parent")
_SHINGLE_HASH_PERSON = b"edge-nlu"


class LeakageInputError(ValueError):
    """Raised when grouping or validation input has an invalid shape."""


class LeakageError(ValueError):
    """Raised when duplicate IDs or cross-split leakage are detected."""

    def __init__(self, issues: list[dict[str, Any]]) -> None:
        self.issues = issues
        counts = Counter(issue["type"] for issue in issues)
        detail = ", ".join(f"{key}={counts[key]}" for key in sorted(counts))
        super().__init__(f"detected {len(issues)} leakage/integrity issue(s): {detail}")


@dataclass(frozen=True, slots=True)
class _NormalizedRecord:
    sample_id: str
    source: str
    dialogue_hints: tuple[str, ...]
    template_id: str | None
    references: tuple[str, ...]
    text: str


@dataclass(frozen=True, slots=True)
class _GroupingBuild:
    group_map: dict[str, str]
    records: tuple[_NormalizedRecord, ...]
    near_duplicate_checks: int
    unresolved_reference_count: int


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1
        return True


def normalize_grouping_text(value: str) -> str:
    """Normalize text for grouping without changing Chinese numeral characters."""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(
        character
        for character in normalized
        if not character.isspace() and unicodedata.category(character)[0] not in {"P", "Z"}
    )


def _normalize_identifier(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return " ".join(normalized.split())


def _required_string(record: Mapping[str, Any], field: str, *, context: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LeakageInputError(f"{context}: {field} must be a non-empty string")
    return value


def _optional_scalar_string(value: Any, *, field: str, context: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise LeakageInputError(f"{context}: {field} must be a string or integer")
    normalized = _normalize_identifier(str(value))
    return normalized or None


def _select_text(record: Mapping[str, Any], *, context: str) -> str:
    field = "query" if record.get("query") is not None else "text"
    value = record.get(field)
    if not isinstance(value, str):
        raise LeakageInputError(f"{context}: query or text must be a string")
    return value


def _reference_values(value: Any, *, field: str, context: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        raw_values = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_values = list(value)
    else:
        raise LeakageInputError(f"{context}: {field} must be an ID or an array of IDs")

    normalized: set[str] = set()
    for raw_value in raw_values:
        if isinstance(raw_value, bool) or not isinstance(raw_value, (str, int)):
            raise LeakageInputError(f"{context}: {field} contains a non-string ID")
        value_text = unicodedata.normalize("NFKC", str(raw_value)).strip()
        if value_text:
            normalized.add(value_text)
    return tuple(sorted(normalized))


def _prepare_records(records: Iterable[Mapping[str, Any]]) -> tuple[_NormalizedRecord, ...]:
    prepared: list[_NormalizedRecord] = []
    seen_ids: set[str] = set()
    for offset, record in enumerate(records):
        context = f"record {offset}"
        if not isinstance(record, Mapping):
            raise LeakageInputError(f"{context} must be a mapping")
        raw_sample_id = _required_string(record, "sample_id", context=context)
        sample_id = unicodedata.normalize("NFKC", raw_sample_id).strip()
        if sample_id in seen_ids:
            raise LeakageInputError(f"{context}: duplicate sample_id {sample_id!r}")
        seen_ids.add(sample_id)

        raw_source = _required_string(record, "source", context=context)
        source = _normalize_identifier(raw_source)
        raw_text = _select_text(record, context=context)
        text = normalize_grouping_text(raw_text)

        dialogue_hints: set[str] = set()
        for field in _DIALOGUE_FIELDS:
            hint = _optional_scalar_string(record.get(field), field=field, context=context)
            if hint is not None:
                dialogue_hints.add(hint)

        template_id = _optional_scalar_string(
            record.get("template_id"), field="template_id", context=context
        )
        references = tuple(
            sorted(
                {
                    reference
                    for field in _REFERENCE_FIELDS
                    for reference in _reference_values(
                        record.get(field), field=field, context=context
                    )
                }
            )
        )
        prepared.append(
            _NormalizedRecord(
                sample_id=sample_id,
                source=source,
                dialogue_hints=tuple(sorted(dialogue_hints)),
                template_id=template_id,
                references=references,
                text=text,
            )
        )
    prepared.sort(key=lambda record: record.sample_id)
    return tuple(prepared)


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & _MASK_64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK_64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK_64
    return (value ^ (value >> 31)) & _MASK_64


_MINHASH_MULTIPLIERS = tuple(
    _splitmix64(0x243F6A8885A308D3 + 2 * index) | 1 for index in range(_MINHASH_COUNT)
)
_MINHASH_ADDENDS = tuple(
    _splitmix64(0x13198A2E03707344 + 2 * index + 1) for index in range(_MINHASH_COUNT)
)


def _stable_shingle_hash(shingle: str) -> int:
    digest = hashlib.blake2b(
        shingle.encode("utf-8"),
        digest_size=8,
        person=_SHINGLE_HASH_PERSON,
    ).digest()
    return int.from_bytes(digest, "big")


def _minhash_signature(shingle_hashes: frozenset[int]) -> tuple[int, ...]:
    signature = [_MASK_64] * _MINHASH_COUNT
    for shingle_hash in shingle_hashes:
        for index, (multiplier, addend) in enumerate(
            zip(_MINHASH_MULTIPLIERS, _MINHASH_ADDENDS, strict=True)
        ):
            candidate = (shingle_hash * multiplier + addend) & _MASK_64
            if candidate < signature[index]:
                signature[index] = candidate
    return tuple(signature)


def _dice_similarity(left: frozenset[int], right: frozenset[int]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    return 2.0 * intersection / (len(left) + len(right))


def _lsh_band_rows(threshold: float) -> int:
    # For Dice d, equal-sized sets have Jaccard d / (2 - d). Use smaller bands
    # for deliberately low thresholds so configurable thresholds retain recall.
    equivalent_jaccard = threshold / (2.0 - threshold)
    return 2 if equivalent_jaccard < 0.55 else 4


def _stable_group_id(sample_ids: Iterable[str]) -> str:
    members = sorted(sample_ids)
    payload = json.dumps(
        members,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.blake2b(
        payload,
        digest_size=16,
        person=b"nlu-group",
    ).hexdigest()
    return f"grp_{digest}"


def _build_grouping(
    records: Iterable[Mapping[str, Any]],
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    *,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
    min_near_dup_length: int = DEFAULT_MIN_NEAR_DUP_LENGTH,
) -> _GroupingBuild:
    if (
        isinstance(near_dup_threshold, bool)
        or not isinstance(near_dup_threshold, (int, float))
        or not math.isfinite(near_dup_threshold)
        or not 0.0 < near_dup_threshold <= 1.0
    ):
        raise LeakageInputError("near_dup_threshold must be within (0, 1]")
    if not isinstance(shingle_size, int) or shingle_size < 1:
        raise LeakageInputError("shingle_size must be a positive integer")
    if not isinstance(min_near_dup_length, int) or min_near_dup_length < 1:
        raise LeakageInputError("min_near_dup_length must be a positive integer")

    normalized = _prepare_records(records)
    disjoint = _DisjointSet(len(normalized))
    sample_index = {record.sample_id: index for index, record in enumerate(normalized)}

    exact_text_anchor: dict[str, int] = {}
    session_anchor: dict[tuple[str, str], int] = {}
    template_anchor: dict[str, int] = {}
    for index, record in enumerate(normalized):
        if record.text:
            if record.text in exact_text_anchor:
                disjoint.union(index, exact_text_anchor[record.text])
            else:
                exact_text_anchor[record.text] = index

        for hint in record.dialogue_hints:
            key = (record.source, hint)
            if key in session_anchor:
                disjoint.union(index, session_anchor[key])
            else:
                session_anchor[key] = index

        if record.template_id is not None:
            if record.template_id in template_anchor:
                disjoint.union(index, template_anchor[record.template_id])
            else:
                template_anchor[record.template_id] = index

    unresolved_reference_count = 0
    for index, record in enumerate(normalized):
        for reference in record.references:
            target = sample_index.get(reference)
            if target is None:
                unresolved_reference_count += 1
            else:
                disjoint.union(index, target)

    shingle_cache: dict[str, int] = {}
    shingles_by_index: dict[int, frozenset[int]] = {}
    signatures: dict[int, tuple[int, ...]] = {}
    for index, record in enumerate(normalized):
        text_length = len(record.text)
        if text_length < max(min_near_dup_length, shingle_size):
            continue
        raw_shingles = {
            record.text[offset : offset + shingle_size]
            for offset in range(text_length - shingle_size + 1)
        }
        shingle_hashes_list: list[int] = []
        for shingle in raw_shingles:
            if shingle not in shingle_cache:
                shingle_cache[shingle] = _stable_shingle_hash(shingle)
            shingle_hashes_list.append(shingle_cache[shingle])
        shingle_hashes = frozenset(shingle_hashes_list)
        shingles_by_index[index] = shingle_hashes
        signatures[index] = _minhash_signature(shingle_hashes)

    rows_per_band = _lsh_band_rows(near_dup_threshold)
    band_count = _MINHASH_COUNT // rows_per_band
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    near_duplicate_checks = 0

    for index in sorted(signatures):
        signature = signatures[index]
        for band in range(band_count):
            start = band * rows_per_band
            key = (band, signature[start : start + rows_per_band])
            existing = buckets.get(key)
            if existing:
                for other in existing:
                    if disjoint.find(index) == disjoint.find(other):
                        continue
                    near_duplicate_checks += 1
                    if (
                        _dice_similarity(
                            shingles_by_index[index],
                            shingles_by_index[other],
                        )
                        >= near_dup_threshold
                    ):
                        disjoint.union(index, other)

        # Keep one representative per current component in every band bucket.
        # This avoids quadratic scans when exact duplicates already form a
        # large component before near-duplicate verification starts.
        for band in range(band_count):
            start = band * rows_per_band
            key = (band, signature[start : start + rows_per_band])
            representatives: dict[int, int] = {}
            for item in (*buckets.get(key, ()), index):
                representatives.setdefault(disjoint.find(item), item)
            buckets[key] = list(representatives.values())

    components: dict[int, list[str]] = defaultdict(list)
    for index, record in enumerate(normalized):
        components[disjoint.find(index)].append(record.sample_id)
    member_to_group: dict[str, str] = {}
    for members in components.values():
        group_id = _stable_group_id(members)
        for sample_id in members:
            member_to_group[sample_id] = group_id
    group_map = {sample_id: member_to_group[sample_id] for sample_id in sorted(member_to_group)}
    return _GroupingBuild(
        group_map=group_map,
        records=normalized,
        near_duplicate_checks=near_duplicate_checks,
        unresolved_reference_count=unresolved_reference_count,
    )


def build_group_map(
    records: Iterable[Mapping[str, Any]],
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    *,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
    min_near_dup_length: int = DEFAULT_MIN_NEAR_DUP_LENGTH,
) -> dict[str, str]:
    """Construct a deterministic ``sample_id -> group_id`` mapping."""

    return _build_grouping(
        records,
        near_dup_threshold,
        shingle_size=shingle_size,
        min_near_dup_length=min_near_dup_length,
    ).group_map


def _validation_string(row: Mapping[str, Any], field: str, *, context: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LeakageInputError(f"{context}: {field} must be a non-empty string")
    return unicodedata.normalize("NFKC", value).strip()


def _row_session_keys(row: Mapping[str, Any], *, context: str) -> set[tuple[str, str]]:
    raw_source = row.get("source")
    if raw_source is None:
        source = ""
    elif isinstance(raw_source, str):
        source = _normalize_identifier(raw_source)
    else:
        raise LeakageInputError(f"{context}: source must be a string")

    keys: set[tuple[str, str]] = set()
    for field in _DIALOGUE_FIELDS:
        hint = _optional_scalar_string(row.get(field), field=field, context=context)
        if hint is not None:
            keys.add((source, hint))
    return keys


def find_group_leakage(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return deterministic issue records without raising on detected leakage."""

    materialized: list[tuple[str, str, str, Mapping[str, Any], int]] = []
    sample_occurrences: Counter[str] = Counter()
    sample_splits: dict[str, set[str]] = defaultdict(set)
    for offset, row in enumerate(rows):
        context = f"row {offset}"
        if not isinstance(row, Mapping):
            raise LeakageInputError(f"{context} must be a mapping")
        sample_id = _validation_string(row, "sample_id", context=context)
        group_id = _validation_string(row, "group_id", context=context)
        split = _normalize_identifier(_validation_string(row, "split", context=context))
        sample_occurrences[sample_id] += 1
        sample_splits[sample_id].add(split)
        materialized.append((sample_id, group_id, split, row, offset))

    issues: dict[tuple[Any, ...], dict[str, Any]] = {}
    for sample_id in sorted(sample_occurrences):
        count = sample_occurrences[sample_id]
        if count > 1:
            issues[("duplicate_sample_id", sample_id)] = {
                "type": "duplicate_sample_id",
                "sample_id": sample_id,
                "occurrences": count,
                "splits": sorted(sample_splits[sample_id]),
            }

    group_entries: dict[str, list[tuple[str, str]]] = defaultdict(list)
    session_entries: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for sample_id, group_id, split, row, offset in materialized:
        group_entries[group_id].append((split, sample_id))
        for key in _row_session_keys(row, context=f"row {offset}"):
            session_entries[key].append((split, sample_id))

    for group_id in sorted(group_entries):
        entries = group_entries[group_id]
        splits = sorted({split for split, _ in entries})
        if len(splits) > 1:
            issues[("group_crosses_splits", group_id)] = {
                "type": "group_crosses_splits",
                "group_id": group_id,
                "splits": splits,
                "sample_ids": sorted({sample_id for _, sample_id in entries}),
            }

    for (source, hint), entries in sorted(session_entries.items()):
        splits = sorted({split for split, _ in entries})
        if len(splits) > 1:
            issues[("session_crosses_splits", source, hint)] = {
                "type": "session_crosses_splits",
                "source": source,
                "dialogue_hint": hint,
                "splits": splits,
                "sample_ids": sorted({sample_id for _, sample_id in entries}),
            }

    return [issues[key] for key in sorted(issues, key=repr)]


def validate_group_leakage(rows: Iterable[Mapping[str, Any]]) -> None:
    """Raise :class:`LeakageError` if duplicate IDs or split leakage exist."""

    issues = find_group_leakage(rows)
    if issues:
        raise LeakageError(issues)


def _strict_json_loads(raw: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON constant is forbidden: {token}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result

    return json.loads(
        raw,
        parse_constant=reject_constant,
        object_pairs_hook=unique_object,
    )


def _load_records(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LeakageInputError(f"cannot read input file {path}: {exc}") from exc
    stripped = raw.lstrip()
    if stripped.startswith("["):
        try:
            payload = _strict_json_loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            raise LeakageInputError(f"input array is not strict JSON: {exc}") from exc
        if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
            raise LeakageInputError("input JSON array must contain only objects")
        return payload

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = _strict_json_loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            raise LeakageInputError(f"input line {line_number} is not strict JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise LeakageInputError(f"input line {line_number} must be an object")
        records.append(payload)
    if not records:
        raise LeakageInputError("input contains no records")
    return records


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8", newline="\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--mapping-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=DEFAULT_NEAR_DUP_THRESHOLD,
    )
    parser.add_argument("--shingle-size", type=int, default=DEFAULT_SHINGLE_SIZE)
    parser.add_argument(
        "--min-near-dup-length",
        type=int,
        default=DEFAULT_MIN_NEAR_DUP_LENGTH,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        raw_records = _load_records(args.input)
        build = _build_grouping(
            raw_records,
            args.near_dup_threshold,
            shingle_size=args.shingle_size,
            min_near_dup_length=args.min_near_dup_length,
        )
    except LeakageInputError as exc:
        parser.exit(2, f"error: {exc}\n")

    group_sizes = Counter(build.group_map.values())
    size_histogram = Counter(group_sizes.values())
    mapping_rows = [
        {
            "sample_id": record.sample_id,
            "group_id": build.group_map[record.sample_id],
            "source": record.source,
        }
        for record in build.records
    ]

    split_values = [row.get("split") for row in raw_records]
    all_have_split = all(isinstance(value, str) and value.strip() for value in split_values)
    any_has_split = any(value is not None for value in split_values)
    leakage: dict[str, Any]
    exit_code = 0
    if all_have_split:
        augmented = [
            {
                **row,
                "group_id": build.group_map[_validation_string(row, "sample_id", context="row")],
            }
            for row in raw_records
        ]
        issues = find_group_leakage(augmented)
        leakage = {"checked": True, "ok": not issues, "issues": issues}
        if issues:
            exit_code = 1
    elif any_has_split:
        leakage = {
            "checked": False,
            "ok": None,
            "reason": "some records have a missing or invalid split",
            "issues": [],
        }
    else:
        leakage = {
            "checked": False,
            "ok": None,
            "reason": "records do not contain splits",
            "issues": [],
        }

    report = {
        "schema_version": 1,
        "config": {
            "near_dup_threshold": args.near_dup_threshold,
            "similarity": "character_shingle_dice",
            "minhash_count": _MINHASH_COUNT,
            "shingle_size": args.shingle_size,
            "min_near_dup_length": args.min_near_dup_length,
        },
        "counts": {
            "records": len(build.records),
            "groups": len(group_sizes),
            "largest_group": max(group_sizes.values(), default=0),
            "singleton_groups": sum(size == 1 for size in group_sizes.values()),
            "group_size_histogram": {
                str(size): size_histogram[size] for size in sorted(size_histogram)
            },
            "near_duplicate_checks": build.near_duplicate_checks,
            "unresolved_reference_count": build.unresolved_reference_count,
        },
        "leakage": leakage,
    }
    _write_jsonl(args.mapping_output, mapping_rows)
    _write_json(args.report_output, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
