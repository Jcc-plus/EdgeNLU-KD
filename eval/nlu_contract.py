"""Strict JSON parsing, schema validation, and canonical NLU normalization."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal


class StrictJSONError(ValueError):
    """Raised when text is not a single strict JSON value."""


class SchemaValidationError(ValueError):
    """Raised when a parsed value does not follow the NLU output contract."""


STRICT_ERROR_CODES = (
    "json_parse_fail",
    "schema_violation",
    "wrong_intent",
    "hallucinated_slot",
    "missing_slot",
    "wrong_slot_value",
    "false_reject_or_miss_reject",
)

# Reserved for a later paired-evidence analysis; evaluation never assigns it automatically.
RESERVED_ERROR_CODES = ("asr_noise_error",)

_WHITESPACE_RE = re.compile(r"\s+")
_CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CHINESE_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_CHINESE_LARGE_UNITS = {"万": 10_000, "亿": 100_000_000}
_CHINESE_NUMBER_CHARS = "".join(_CHINESE_DIGITS) + "".join(_CHINESE_SMALL_UNITS)
_CHINESE_NUMBER_CHARS += "".join(_CHINESE_LARGE_UNITS)
_INTEGER_NUMBER_RE = re.compile(rf"[{re.escape(_CHINESE_NUMBER_CHARS)}]+")
_NUMERIC_EXPRESSION_RE = re.compile(
    rf"[{re.escape(_CHINESE_NUMBER_CHARS)}]+(?:点[{re.escape(''.join(_CHINESE_DIGITS))}]+)?"
)
_CHINESE_UNITS = ("分钟", "小时", "公里", "度", "个", "天", "元", "米")
_NUMBER_WITH_UNIT_RE = re.compile(
    rf"(?P<number>[{re.escape(_CHINESE_NUMBER_CHARS)}]+)"
    rf"(?P<unit>{'|'.join(re.escape(unit) for unit in _CHINESE_UNITS)})"
)


def normalize_text(value: str) -> str:
    """Apply NFKC, whitespace compression, and lowercase normalization."""

    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", value)).strip().lower()


def _parse_chinese_integer(text: str) -> int:
    """Parse a conservative subset of Chinese integer numerals.

    The parser rejects malformed or ambiguous forms instead of guessing. For
    example, ``一百二`` is rejected because it can colloquially mean either 102
    or 120, while ``一百零二`` and ``一百二十`` are unambiguous.
    """

    if not text or not _INTEGER_NUMBER_RE.fullmatch(text):
        raise ValueError("not a Chinese integer expression")
    if all(char in _CHINESE_DIGITS for char in text):
        return int("".join(str(_CHINESE_DIGITS[char]) for char in text))

    total = 0
    section = 0
    number: int | None = None
    last_magnitude: int | None = None
    last_small_unit: int | None = None
    pending_zero = False
    zero_bridges_magnitude = False

    for char in text:
        if char in _CHINESE_DIGITS:
            digit = _CHINESE_DIGITS[char]
            if digit == 0:
                if pending_zero or number is not None:
                    raise ValueError("invalid zero placement")
                pending_zero = True
                if last_magnitude is not None:
                    zero_bridges_magnitude = True
                continue

            if pending_zero:
                number = digit
                pending_zero = False
            else:
                if number is not None:
                    raise ValueError("consecutive digits outside a digit-only expression")
                number = digit
            continue

        if pending_zero:
            raise ValueError("a zero placeholder must precede a digit")

        if char in _CHINESE_SMALL_UNITS:
            unit = _CHINESE_SMALL_UNITS[char]
            if number is None:
                leading_ten = unit == 10 and section == 0 and total == 0 and last_small_unit is None
                if not leading_ten:
                    raise ValueError("missing digit before a small unit")
                number = 1
            if last_small_unit is not None and unit >= last_small_unit:
                raise ValueError("small units are not in descending order")
            section += number * unit
            number = None
            last_small_unit = unit
            last_magnitude = unit
            zero_bridges_magnitude = False
            continue

        unit = _CHINESE_LARGE_UNITS[char]
        if number is not None:
            section += number
            number = None
        if section == 0 and not (unit == 100_000_000 and total > 0):
            raise ValueError("missing numeral before a large unit")
        if unit == 10_000:
            total += section * unit
        else:
            total = (total + section) * unit
        section = 0
        last_small_unit = None
        last_magnitude = unit
        zero_bridges_magnitude = False

    if pending_zero:
        raise ValueError("trailing zero placeholder")
    if (
        number is not None
        and last_magnitude is not None
        and last_magnitude > 10
        and not zero_bridges_magnitude
    ):
        raise ValueError("ambiguous trailing digit after a large magnitude")
    return total + section + (number or 0)


def _format_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise SchemaValidationError("slot values must be finite")
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in {"", "-0", "+0"}:
        return "0"
    return text


def _normalize_chinese_numeric_value(value: str) -> str:
    integer_expression = _INTEGER_NUMBER_RE.fullmatch(value)
    if integer_expression:
        try:
            return str(_parse_chinese_integer(value))
        except ValueError:
            return value

    numeric_expression = _NUMERIC_EXPRESSION_RE.fullmatch(value)
    if numeric_expression:
        integer_part, separator, fractional_part = value.partition("点")
        try:
            integer_value = _parse_chinese_integer(integer_part)
        except ValueError:
            return value
        if not separator:
            return str(integer_value)
        if not fractional_part or any(char not in _CHINESE_DIGITS for char in fractional_part):
            return value
        fractional_digits = "".join(str(_CHINESE_DIGITS[char]) for char in fractional_part)
        return f"{integer_value}.{fractional_digits}"

    with_unit = _NUMBER_WITH_UNIT_RE.fullmatch(value)
    if with_unit:
        try:
            return f"{_parse_chinese_integer(with_unit.group('number'))}{with_unit.group('unit')}"
        except ValueError:
            return value
    return value


def normalize_slot_value(value: Any) -> str:
    """Normalize a scalar slot value without inventing fuzzy equivalences."""

    if isinstance(value, bool) or value is None:
        raise SchemaValidationError("slot values must be strings or finite numbers")
    if isinstance(value, str):
        return _normalize_chinese_numeric_value(normalize_text(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Decimal):
        return _format_decimal(value)
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise SchemaValidationError("slot values must be finite")
        return _format_decimal(Decimal(str(value)))
    raise SchemaValidationError("slot values must be strings or finite numbers")


def _normalize_identifier(value: str, *, field: str) -> str:
    normalized = normalize_text(value)
    if not normalized:
        raise SchemaValidationError(f"{field} must not be empty")
    return normalized


def _normalize_slots(value: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, dict):
        raise SchemaValidationError("slots must be an object")
    normalized: dict[str, str] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str):
            raise SchemaValidationError("slot keys must be strings")
        key = _normalize_identifier(raw_key, field="slot key")
        if key in normalized:
            raise SchemaValidationError(f"duplicate normalized slot key: {key}")
        normalized[key] = normalize_slot_value(raw_value)
    return tuple(sorted(normalized.items()))


@dataclass(frozen=True, slots=True)
class NormalizedAction:
    """One normal intent action."""

    intent: str
    slots: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class NormalizedOutput:
    """Canonical representation of one model output."""

    kind: Literal["action", "multi", "clarify", "reject"]
    actions: tuple[NormalizedAction, ...] = ()
    missing_slots: tuple[str, ...] = ()

    @property
    def single_intent(self) -> str | None:
        if self.kind == "action":
            return self.actions[0].intent
        if self.kind in {"clarify", "reject"}:
            return self.kind
        return None

    @property
    def predicted_intent(self) -> str | list[str] | None:
        if self.kind == "multi":
            return [action.intent for action in self.actions]
        return self.single_intent

    def to_jsonable(self) -> dict[str, Any] | list[dict[str, Any]]:
        if self.kind == "action":
            return _action_to_dict(self.actions[0])
        if self.kind == "multi":
            return [_action_to_dict(action) for action in self.actions]
        if self.kind == "clarify":
            return {"intent": "clarify", "missing_slots": list(self.missing_slots)}
        return {"intent": "reject", "slots": {}}


def _action_to_dict(action: NormalizedAction) -> dict[str, Any]:
    return {"intent": action.intent, "slots": dict(action.slots)}


def _normalize_action_object(value: Any) -> NormalizedAction:
    if not isinstance(value, dict):
        raise SchemaValidationError("an action must be an object")

    normalized_keys: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str):
            raise SchemaValidationError("object keys must be strings")
        key = normalize_text(raw_key)
        if key in normalized_keys:
            raise SchemaValidationError(f"duplicate normalized object key: {key}")
        normalized_keys[key] = raw_value

    if set(normalized_keys) != {"intent", "slots"}:
        raise SchemaValidationError("a normal action requires exactly intent and slots")
    intent_value = normalized_keys["intent"]
    if not isinstance(intent_value, str):
        raise SchemaValidationError("intent must be a string")
    intent = _normalize_identifier(intent_value, field="intent")
    if intent in {"clarify", "reject"}:
        raise SchemaValidationError(f"{intent} cannot be represented as a normal action")
    return NormalizedAction(intent=intent, slots=_normalize_slots(normalized_keys["slots"]))


def normalize_output(value: Any) -> NormalizedOutput:
    """Validate and canonicalize one parsed model or gold output."""

    if isinstance(value, list):
        if not value:
            raise SchemaValidationError("multi-action arrays must not be empty")
        actions = tuple(
            sorted(
                (_normalize_action_object(item) for item in value),
                key=lambda action: (action.intent, action.slots),
            )
        )
        if len(set(actions)) != len(actions):
            raise SchemaValidationError("duplicate actions are not allowed after normalization")
        return NormalizedOutput(kind="multi", actions=actions)

    if not isinstance(value, dict):
        raise SchemaValidationError("output must be an action object or multi-action array")

    normalized_keys: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str):
            raise SchemaValidationError("object keys must be strings")
        key = normalize_text(raw_key)
        if key in normalized_keys:
            raise SchemaValidationError(f"duplicate normalized object key: {key}")
        normalized_keys[key] = raw_value

    intent_value = normalized_keys.get("intent")
    if not isinstance(intent_value, str):
        raise SchemaValidationError("intent must be a string")
    intent = _normalize_identifier(intent_value, field="intent")

    if intent == "reject":
        if set(normalized_keys) != {"intent", "slots"}:
            raise SchemaValidationError("reject requires exactly intent and an empty slots object")
        slots = normalized_keys["slots"]
        if not isinstance(slots, dict) or slots:
            raise SchemaValidationError("reject slots must be an empty object")
        return NormalizedOutput(kind="reject")

    if intent == "clarify":
        if set(normalized_keys) != {"intent", "missing_slots"}:
            raise SchemaValidationError("clarify requires exactly intent and missing_slots")
        raw_missing = normalized_keys["missing_slots"]
        if not isinstance(raw_missing, list) or not raw_missing:
            raise SchemaValidationError("missing_slots must be a non-empty array")
        missing: list[str] = []
        for item in raw_missing:
            if not isinstance(item, str):
                raise SchemaValidationError("missing slot names must be strings")
            missing.append(_normalize_identifier(item, field="missing slot"))
        if len(set(missing)) != len(missing):
            raise SchemaValidationError(
                "duplicate missing slots are not allowed after normalization"
            )
        return NormalizedOutput(kind="clarify", missing_slots=tuple(sorted(missing)))

    action = _normalize_action_object(value)
    return NormalizedOutput(kind="action", actions=(action,))


def strict_json_loads(text: str) -> Any:
    """Parse exactly one strict JSON value.

    Standard Python JSON accepts NaN/Infinity and silently keeps the last
    duplicate key. This loader rejects both behaviors as well as code fences
    and trailing non-whitespace text.
    """

    if not isinstance(text, str):
        raise StrictJSONError("input must be a string")

    def reject_constant(token: str) -> None:
        raise StrictJSONError(f"non-finite JSON constant is forbidden: {token}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise StrictJSONError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result

    try:
        return json.loads(
            text,
            parse_float=Decimal,
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except StrictJSONError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJSONError(f"invalid JSON at line {exc.lineno}, column {exc.colno}") from exc
