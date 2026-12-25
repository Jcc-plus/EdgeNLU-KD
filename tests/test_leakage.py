from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_pipeline.leakage import (
    LeakageError,
    LeakageInputError,
    build_group_map,
    find_group_leakage,
    main,
    normalize_grouping_text,
    validate_group_leakage,
)


def _record(
    sample_id: str,
    text_value: str,
    *,
    source: str = "smp",
    **extra: object,
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "source": source,
        "query": text_value,
        **extra,
    }


def _same_group(mapping: dict[str, str], *sample_ids: str) -> bool:
    groups = {mapping[sample_id] for sample_id in sample_ids}
    return len(groups) == 1


def test_normalization_removes_space_and_punctuation_but_keeps_chinese_numerals() -> None:
    assert normalize_grouping_text(" 二号线 ＡＢＣ，  ！\n") == "二号线abc"


def test_exact_normalized_duplicates_merge_even_across_sources() -> None:
    records = [
        _record("a", "帮我查询明天北京的天气。", source="smp"),
        _record("b", " 帮我查询明天北京的天气！ ", source="crosswoz"),
        _record("c", "播放周杰伦的七里香", source="smp"),
    ]
    mapping = build_group_map(records, near_dup_threshold=0.95)
    assert _same_group(mapping, "a", "b")
    assert mapping["c"] != mapping["a"]


def test_near_duplicate_long_text_merges_but_short_text_does_not() -> None:
    long_a = "请帮我查询从北京南站到上海虹桥站明天上午九点出发的高铁列车还有多少张余票"
    long_b = long_a.replace("九", "十")
    short_a = "明天天气"
    short_b = "明天天气呀"
    records = [
        _record("long-a", long_a),
        _record("long-b", long_b),
        _record("short-a", short_a),
        _record("short-b", short_b),
    ]

    mapping = build_group_map(records, near_dup_threshold=0.90)
    assert _same_group(mapping, "long-a", "long-b")
    assert mapping["short-a"] != mapping["short-b"]

    strict_mapping = build_group_map(records, near_dup_threshold=0.99)
    assert strict_mapping["long-a"] != strict_mapping["long-b"]


def test_unrelated_long_texts_remain_separate() -> None:
    mapping = build_group_map(
        [
            _record("a", "请把客厅空调温度调到二十四度并关闭卧室的灯"),
            _record("b", "帮我订一张周四下午去成都的高铁车票并选择靠窗座位"),
        ],
        near_dup_threshold=0.50,
    )
    assert mapping["a"] != mapping["b"]


def test_dialogue_group_hint_is_scoped_to_source() -> None:
    mapping = build_group_map(
        [
            _record("a", "今天北京天气怎么样", source="smp", dialogue_id="d-1"),
            _record("b", "那明天呢", source="SMP", group_hint=" D-1 "),
            _record("c", "完全不同的另一句话", source="other", dialogue_id="d-1"),
        ],
        near_dup_threshold=0.95,
    )
    assert _same_group(mapping, "a", "b")
    assert mapping["c"] != mapping["a"]


def test_template_and_explicit_relations_union_transitively() -> None:
    records = [
        _record("base", "查询北京明天的天气", source="a"),
        _record(
            "template-a",
            "明天上海会下雨吗",
            source="b",
            template_id=" WEATHER_SLOT_V1 ",
        ),
        _record(
            "template-b",
            "帮我看看广州是否有雪",
            source="c",
            template_id="weather_slot_v1",
        ),
        _record(
            "derived",
            "请查询深圳的天气状况",
            source="d",
            derived_from="base",
        ),
        _record(
            "noise",
            "请查寻深圳的天气状况",
            source="e",
            noise_parent=["derived"],
        ),
        _record(
            "orphan",
            "帮我设置一个明天早晨的提醒",
            source="f",
            derived_from="missing-parent",
        ),
    ]
    mapping = build_group_map(records, near_dup_threshold=0.95)
    assert _same_group(mapping, "template-a", "template-b")
    assert _same_group(mapping, "base", "derived", "noise")
    assert mapping["base"] != mapping["template-a"]
    assert mapping["orphan"] not in {
        mapping["base"],
        mapping["template-a"],
    }


def test_mapping_is_stable_across_input_order_and_repeated_runs() -> None:
    records = [
        _record("z", "播放周杰伦的七里香", source="s1"),
        _record("a", "帮我查询明天北京的天气", source="s2"),
        _record("m", "帮我查询明天北京的天气！", source="s3"),
        _record("d", "改到晚上十点提醒我", source="s4", derived_from="a"),
    ]
    first = build_group_map(records, near_dup_threshold=0.90)
    second = build_group_map(reversed(records), near_dup_threshold=0.90)
    third = build_group_map(records, near_dup_threshold=0.90)
    assert first == second == third
    assert list(first) == sorted(first)

    with_unrelated = build_group_map(
        [*records, _record("x", "另外一件完全不同的事情", source="s5")],
        near_dup_threshold=0.90,
    )
    assert with_unrelated["a"] == first["a"]
    assert with_unrelated["d"] == first["d"]
    assert with_unrelated["z"] == first["z"]


def test_build_rejects_duplicate_or_malformed_records() -> None:
    with pytest.raises(LeakageInputError, match="duplicate sample_id"):
        build_group_map(
            [
                _record("a", "第一句话"),
                _record("a", "第二句话"),
            ]
        )
    with pytest.raises(LeakageInputError, match="query or text"):
        build_group_map([{"sample_id": "a", "source": "smp"}])


def test_validate_detects_group_duplicate_id_and_session_leakage() -> None:
    group_rows = [
        {"sample_id": "a", "group_id": "g", "split": "train"},
        {"sample_id": "b", "group_id": "g", "split": "dev"},
    ]
    with pytest.raises(LeakageError) as exc_info:
        validate_group_leakage(group_rows)
    assert exc_info.value.issues == [
        {
            "type": "group_crosses_splits",
            "group_id": "g",
            "splits": ["dev", "train"],
            "sample_ids": ["a", "b"],
        }
    ]

    duplicate_rows = [
        {"sample_id": "dup", "group_id": "g1", "split": "train"},
        {"sample_id": "dup", "group_id": "g2", "split": "train"},
    ]
    assert find_group_leakage(duplicate_rows)[0]["type"] == "duplicate_sample_id"
    with pytest.raises(LeakageError, match="duplicate_sample_id"):
        validate_group_leakage(duplicate_rows)

    session_rows = [
        {
            "sample_id": "s1",
            "group_id": "g1",
            "split": "train",
            "source": "SMP",
            "dialogue_id": "D-1",
        },
        {
            "sample_id": "s2",
            "group_id": "g2",
            "split": "test",
            "source": "smp",
            "group_hint": "d-1",
        },
    ]
    issues = find_group_leakage(session_rows)
    assert issues == [
        {
            "type": "session_crosses_splits",
            "source": "smp",
            "dialogue_hint": "d-1",
            "splits": ["test", "train"],
            "sample_ids": ["s1", "s2"],
        }
    ]


def test_validate_accepts_clean_rows_and_different_source_sessions() -> None:
    rows = [
        {
            "sample_id": "a",
            "group_id": "g1",
            "split": "train",
            "source": "s1",
            "dialogue_id": "same",
        },
        {
            "sample_id": "b",
            "group_id": "g2",
            "split": "test",
            "source": "s2",
            "dialogue_id": "same",
        },
    ]
    validate_group_leakage(rows)
    assert find_group_leakage(rows) == []


def test_cli_outputs_mapping_and_clean_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "records.jsonl"
    records = [
        _record(
            "a",
            "帮我查询明天北京的天气",
            source="smp",
            dialogue_id="d1",
            split="train",
        ),
        _record(
            "b",
            "那明天呢",
            source="smp",
            dialogue_id="d1",
            split="train",
        ),
        _record(
            "c",
            "播放周杰伦的七里香",
            source="smp",
            split="dev",
        ),
    ]
    input_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    mapping_path = tmp_path / "mapping.jsonl"
    report_path = tmp_path / "report.json"

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--mapping-output",
            str(mapping_path),
            "--report-output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    mapping_rows = [
        json.loads(line) for line in mapping_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["sample_id"] for row in mapping_rows] == ["a", "b", "c"]
    assert mapping_rows[0]["group_id"] == mapping_rows[1]["group_id"]
    assert mapping_rows[2]["group_id"] != mapping_rows[0]["group_id"]

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["counts"]["records"] == 3
    assert report["counts"]["groups"] == 2
    assert report["leakage"] == {"checked": True, "ok": True, "issues": []}
    assert json.loads(capsys.readouterr().out)["counts"]["records"] == 3


def test_cli_writes_report_and_returns_nonzero_for_cross_split_leakage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "records.json"
    records = [
        _record("a", "帮我查询明天北京的天气", split="train"),
        _record("b", "帮我查询明天北京的天气！", split="test"),
    ]
    input_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    mapping_path = tmp_path / "mapping.jsonl"
    report_path = tmp_path / "report.json"

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--mapping-output",
            str(mapping_path),
            "--report-output",
            str(report_path),
        ]
    )
    assert exit_code == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["leakage"]["checked"] is True
    assert report["leakage"]["ok"] is False
    assert report["leakage"]["issues"][0]["type"] == "group_crosses_splits"
    assert mapping_path.exists()
    assert json.loads(capsys.readouterr().out)["leakage"]["ok"] is False
