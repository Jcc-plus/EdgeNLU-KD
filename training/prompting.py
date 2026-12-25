"""Frozen unified prompt and JSON-schema compiler for EdgeNLU-KD v1."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROMPT_VERSION = "step2_fewshot5_v1"
FEW_SHOT_TRAIN_IDS = (
    "train_clean_0009",
    "train_clean_0169",
    "syn_train_set_ac_02239eb2db",
    "syn_train_train_reject_000",
    "syn_train_train_clarify_000",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PromptError(ValueError):
    """Raised when prompt data or a fixed few-shot example is inconsistent."""


@dataclass(frozen=True, slots=True)
class SchemaIntent:
    name: str
    allowed_slots: tuple[str, ...]
    required_slots: tuple[str, ...]


def _load_schema_definition(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "edge_nlu_schema_v1":
        raise PromptError(f"unexpected schema definition: {path}")
    return payload


def _mapping_allowed_slots(mapping_path: Path) -> dict[str, tuple[str, ...]]:
    slots: dict[str, set[str]] = defaultdict(set)
    with mapping_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["included"].strip().lower() != "true":
                continue
            intent = row["canonical_intent"].strip()
            slot = row["canonical_slot"].strip()
            if intent and slot:
                slots[intent].add(slot)
    return {intent: tuple(sorted(values)) for intent, values in slots.items()}


def compile_schema(
    schema_id: str,
    *,
    schema_path: Path | None = None,
    mapping_path: Path | None = None,
) -> tuple[SchemaIntent, ...]:
    definition = _load_schema_definition(
        schema_path or PROJECT_ROOT / "data_pipeline" / "schema_v1.json"
    )
    mapping_slots = _mapping_allowed_slots(
        mapping_path or PROJECT_ROOT / "data_pipeline" / "label_mapping.csv"
    )
    base: dict[str, list[str]] = definition["base"]
    required_by_intent: dict[str, tuple[str, ...]] = {
        intent: tuple(slots) for intent, slots in base.items()
    }

    if schema_id == "base":
        selected = dict(base)
    elif schema_id == "dev_ood":
        selected = {**base, **definition["dev_ood"]}
        required_by_intent.update(
            {intent: tuple(slots) for intent, slots in definition["dev_ood"].items()}
        )
    elif schema_id == "locked_test_ood":
        selected = {**base, **definition["locked_test_ood"]}
        required_by_intent.update(
            {intent: tuple(slots) for intent, slots in definition["locked_test_ood"].items()}
        )
    else:
        raise PromptError(f"unsupported schema_id: {schema_id!r}")

    compiled: list[SchemaIntent] = []
    for intent, synthetic_slots in selected.items():
        allowed = set(mapping_slots.get(intent, ()))
        allowed.update(synthetic_slots)
        if not allowed:
            raise PromptError(f"intent {intent!r} has no allowed slots in schema {schema_id}")
        compiled.append(
            SchemaIntent(
                name=intent,
                allowed_slots=tuple(sorted(allowed)),
                required_slots=required_by_intent[intent],
            )
        )
    return tuple(compiled)


def load_few_shot_examples(train_path: Path) -> tuple[dict[str, Any], ...]:
    rows: dict[str, dict[str, Any]] = {}
    with train_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                raise PromptError("few-shot source contains a non-train row")
            rows[row["sample_id"]] = row

    examples: list[dict[str, Any]] = []
    for sample_id in FEW_SHOT_TRAIN_IDS:
        row = rows.get(sample_id)
        if row is None:
            raise PromptError(f"fixed few-shot sample is missing from Train: {sample_id}")
        if row.get("history"):
            raise PromptError(f"fixed few-shot sample must not contain history: {sample_id}")
        examples.append(row)
    return tuple(examples)


def _system_prompt(schema_id: str) -> str:
    schema = compile_schema(schema_id)
    schema_lines = []
    for item in schema:
        allowed = ", ".join(item.allowed_slots)
        required = ", ".join(item.required_slots) if item.required_slots else "-"
        schema_lines.append(
            f"- {item.name}: allowed_slots=[{allowed}]; required_slots=[{required}]"
        )

    return f"""你是中文端侧 NLU 解析器。把当前用户请求解析为统一 JSON。

输出协议：
1. 单个普通动作输出对象：{{"intent":"意图名","slots":{{"槽位名":"字符串值"}}}}。
2. 同一请求有多个动作时输出非空数组，每个元素都是上述对象。
3. 意图可判定但缺少 required_slots 时输出：{{"intent":"clarify","missing_slots":["槽位名"]}}。
4. 请求超出当前 Schema 时输出：{{"intent":"reject","slots":{{}}}}。
5. 槽位名使用下方 allowed_slots；所有槽位值必须是字符串；requested_* 槽位的值固定为 "true"。
6. 只输出一个合法 JSON 值，不要 Markdown 代码围栏、解释、注释或额外文字。

当前 Schema：{schema_id}
{chr(10).join(schema_lines)}"""


def _current_user_prompt(row: dict[str, Any]) -> str:
    history = row.get("history") or []
    lines: list[str] = []
    if history:
        lines.append("对话历史：")
        for message in history:
            role = "用户" if message.get("role") == "user" else "助手"
            lines.append(f"{role}：{message.get('content', '')}")
        lines.append("")
    lines.append("当前请求：")
    lines.append(str(row["query"]))
    return "\n".join(lines)


def build_prompt_messages(
    row: dict[str, Any],
    few_shot_examples: tuple[dict[str, Any], ...],
) -> list[dict[str, str]]:
    """Build deterministic chat messages for one evaluation row.

    New-schema OOD subsets are strictly zero-shot: no input/output example is
    included. Base-schema rows receive the five frozen Train examples.
    """

    schema_id = str(row.get("schema_id") or "base")
    messages: list[dict[str, str]] = [{"role": "system", "content": _system_prompt(schema_id)}]
    if schema_id == "base":
        for example in few_shot_examples:
            messages.append({"role": "user", "content": _current_user_prompt(example)})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        example["gold"],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
            )
    messages.append({"role": "user", "content": _current_user_prompt(row)})
    return messages


def render_prompt(
    tokenizer: Any,
    row: dict[str, Any],
    few_shot_examples: tuple[dict[str, Any], ...],
) -> str:
    messages = build_prompt_messages(row, few_shot_examples)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
