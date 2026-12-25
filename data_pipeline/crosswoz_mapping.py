"""CrossWOZ user-turn label mapping for the EdgeNLU-KD data builder.

The public entry point is :func:`map_dialog_acts`. It maps only Inform and
Request acts to task gold. General acts are retained as commentary and Select
acts as dialogue metadata observations; neither enters the task gold.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

CROSSWOZ_SOURCE = "crosswoz"
TASK_ACT_TYPES = ("Inform", "Request")
SELECT_ACT_TYPE = "Select"
GENERAL_ACT_TYPE = "General"
FACILITY_SLOT_PREFIX = "酒店设施-"

DOMAIN_TO_CANONICAL: dict[str, str] = {
    "景点": "attraction",
    "酒店": "hotel",
    "餐馆": "restaurant",
    "出租": "taxi",
    "地铁": "metro",
}

SLOT_TO_CANONICAL: dict[str, str] = {
    "名称": "name",
    "评分": "rating",
    "推荐菜": "recommended_dishes",
    "地址": "address",
    "电话": "phone",
    "周边餐馆": "nearby_restaurants",
    "周边景点": "nearby_attractions",
    "游玩时间": "visit_duration",
    "门票": "ticket_price",
    "人均消费": "average_cost",
    "价格": "price_range",
    "酒店类型": "hotel_type",
    "周边酒店": "nearby_hotels",
    "源领域": "source_domain",
    "目的地": "destination",
    "出发地": "departure",
    "营业时间": "business_hours",
    "车牌": "license_plate",
    "车型": "car_type",
    "目的地附近地铁站": "destination_station",
    "出发地附近地铁站": "departure_station",
}

# Exact combinations observed across the pinned CrossWOZ train/val/test data.
# Keeping them explicit prevents unexpected labels from being silently mapped.
OBSERVED_NON_FACILITY_COMBINATIONS: tuple[tuple[str, str, str], ...] = (
    ("Inform", "出租", "出发地"),
    ("Inform", "出租", "目的地"),
    ("Inform", "地铁", "出发地"),
    ("Inform", "地铁", "目的地"),
    ("Inform", "景点", "名称"),
    ("Inform", "景点", "游玩时间"),
    ("Inform", "景点", "评分"),
    ("Inform", "景点", "门票"),
    ("Inform", "酒店", "价格"),
    ("Inform", "酒店", "名称"),
    ("Inform", "酒店", "评分"),
    ("Inform", "酒店", "酒店类型"),
    ("Inform", "餐馆", "人均消费"),
    ("Inform", "餐馆", "名称"),
    ("Inform", "餐馆", "推荐菜"),
    ("Inform", "餐馆", "评分"),
    ("Request", "出租", "车型"),
    ("Request", "出租", "车牌"),
    ("Request", "地铁", "出发地附近地铁站"),
    ("Request", "地铁", "目的地附近地铁站"),
    ("Request", "景点", "名称"),
    ("Request", "景点", "周边景点"),
    ("Request", "景点", "周边酒店"),
    ("Request", "景点", "周边餐馆"),
    ("Request", "景点", "地址"),
    ("Request", "景点", "游玩时间"),
    ("Request", "景点", "电话"),
    ("Request", "景点", "评分"),
    ("Request", "景点", "门票"),
    ("Request", "酒店", "价格"),
    ("Request", "酒店", "名称"),
    ("Request", "酒店", "周边景点"),
    ("Request", "酒店", "周边餐馆"),
    ("Request", "酒店", "地址"),
    ("Request", "酒店", "电话"),
    ("Request", "酒店", "评分"),
    ("Request", "酒店", "酒店类型"),
    ("Request", "餐馆", "人均消费"),
    ("Request", "餐馆", "名称"),
    ("Request", "餐馆", "周边景点"),
    ("Request", "餐馆", "周边酒店"),
    ("Request", "餐馆", "周边餐馆"),
    ("Request", "餐馆", "地址"),
    ("Request", "餐馆", "推荐菜"),
    ("Request", "餐馆", "电话"),
    ("Request", "餐馆", "营业时间"),
    ("Request", "餐馆", "评分"),
    ("Select", "景点", "源领域"),
    ("Select", "酒店", "源领域"),
    ("Select", "餐馆", "源领域"),
)
OBSERVED_COMBINATION_SET = frozenset(OBSERVED_NON_FACILITY_COMBINATIONS)
OBSERVED_GENERAL_DOMAINS = ("thank", "greet", "bye")
SELECT_DOMAINS = ("景点", "酒店", "餐馆")
OOD_HELD_OUT_INTENTS = (
    "inform_taxi",
    "inform_metro",
    "request_taxi",
    "request_metro",
)


@dataclass(frozen=True, slots=True)
class CrossWOZCommentary:
    """A General act retained outside task gold."""

    domain: str
    slot: str
    value: str


@dataclass(frozen=True, slots=True)
class CrossWOZSelectObservation:
    """A Select act retained as dialogue metadata outside task gold."""

    raw_domain: str
    raw_slot: str
    raw_value: str
    canonical_intent: str
    canonical_slot: str
    canonical_value: str


@dataclass(frozen=True, slots=True)
class CrossWOZMappingStats:
    """Counts needed to reject or quarantine a source row during construction."""

    total_acts: int = 0
    mapped_task_acts: int = 0
    excluded_general: int = 0
    excluded_select: int = 0
    malformed: int = 0
    unmapped_act_type: int = 0
    unmapped_domain: int = 0
    unmapped_slot: int = 0
    invalid_value: int = 0
    conflict_splits: int = 0
    emitted_actions: int = 0

    @property
    def anomaly_count(self) -> int:
        """Count structural or unmapped issues that require builder attention."""

        return (
            self.malformed
            + self.unmapped_act_type
            + self.unmapped_domain
            + self.unmapped_slot
            + self.invalid_value
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "total_acts": self.total_acts,
            "mapped_task_acts": self.mapped_task_acts,
            "excluded_general": self.excluded_general,
            "excluded_select": self.excluded_select,
            "malformed": self.malformed,
            "unmapped_act_type": self.unmapped_act_type,
            "unmapped_domain": self.unmapped_domain,
            "unmapped_slot": self.unmapped_slot,
            "invalid_value": self.invalid_value,
            "conflict_splits": self.conflict_splits,
            "emitted_actions": self.emitted_actions,
            "anomaly_count": self.anomaly_count,
        }


JsonAction = dict[str, str]
GoldOutput = JsonAction | list[JsonAction] | None


@dataclass(frozen=True, slots=True)
class CrossWOZMappingResult:
    """Task gold plus metadata and audit counts for one user message."""

    gold: GoldOutput
    commentary: tuple[CrossWOZCommentary, ...]
    select_observations: tuple[CrossWOZSelectObservation, ...]
    stats: CrossWOZMappingStats


def _is_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _canonical_slot(
    act_type: str,
    domain: str,
    raw_slot: str,
    raw_value: str,
) -> tuple[str, str] | None:
    if raw_slot.startswith(FACILITY_SLOT_PREFIX):
        if act_type not in TASK_ACT_TYPES or domain != "酒店":
            return None
        suffix = raw_slot.removeprefix(FACILITY_SLOT_PREFIX)
        if not suffix.strip():
            return None
        slot = "hotel_facility" if act_type == "Inform" else "requested_hotel_facility"
        return slot, suffix

    if (act_type, domain, raw_slot) not in OBSERVED_COMBINATION_SET:
        return None

    canonical_slot = SLOT_TO_CANONICAL[raw_slot]
    if act_type == "Inform":
        return canonical_slot, raw_value
    if act_type == "Request":
        return f"requested_{canonical_slot}", "true"
    return None


def _merge_group(records: list[tuple[str, str]]) -> tuple[list[JsonAction], int]:
    """Merge slots, splitting only when a canonical slot has conflicting values."""

    values_by_slot: OrderedDict[str, list[str]] = OrderedDict()
    for slot, value in records:
        values = values_by_slot.setdefault(slot, [])
        if value not in values:
            values.append(value)

    variants: list[JsonAction] = [{}]
    for slot, values in values_by_slot.items():
        variants = [{**variant, slot: value} for variant in variants for value in values]
    return variants, len(variants) - 1


def map_dialog_acts(dialog_act: Any) -> CrossWOZMappingResult:
    """Map one CrossWOZ user message's ``dialog_act`` value.

    The input must be a JSON-style list of four-string lists. This function
    never coerces types: structurally invalid items increment ``malformed`` and
    are excluded. Inform/Request merge by ``(act_type, domain)``. General and
    Select are retained outside task gold and counted separately.
    """

    if not isinstance(dialog_act, list):
        stats = CrossWOZMappingStats(total_acts=1, malformed=1)
        return CrossWOZMappingResult(None, (), (), stats)

    total_acts = len(dialog_act)
    mapped_task_acts = 0
    excluded_general = 0
    excluded_select = 0
    malformed = 0
    unmapped_act_type = 0
    unmapped_domain = 0
    unmapped_slot = 0
    invalid_value = 0
    commentary: list[CrossWOZCommentary] = []
    select_observations: list[CrossWOZSelectObservation] = []
    groups: OrderedDict[tuple[str, str], list[tuple[str, str]]] = OrderedDict()

    for raw_act in dialog_act:
        if not _is_string_list(raw_act) or len(raw_act) != 4:
            malformed += 1
            continue
        act_type, raw_domain, raw_slot, raw_value = raw_act
        if not act_type.strip() or not raw_domain.strip() or not raw_slot.strip():
            malformed += 1
            continue

        if act_type == GENERAL_ACT_TYPE:
            commentary.append(CrossWOZCommentary(raw_domain, raw_slot, raw_value))
            excluded_general += 1
            continue

        if act_type == SELECT_ACT_TYPE:
            canonical_domain = DOMAIN_TO_CANONICAL.get(raw_domain)
            if canonical_domain is None:
                unmapped_domain += 1
                continue
            if raw_slot != "源领域":
                unmapped_slot += 1
                continue
            canonical_value = DOMAIN_TO_CANONICAL.get(raw_value)
            if canonical_value is None:
                invalid_value += 1
                continue
            select_observations.append(
                CrossWOZSelectObservation(
                    raw_domain=raw_domain,
                    raw_slot=raw_slot,
                    raw_value=raw_value,
                    canonical_intent=f"select_{canonical_domain}",
                    canonical_slot="source_domain",
                    canonical_value=canonical_value,
                )
            )
            excluded_select += 1
            continue

        if act_type not in TASK_ACT_TYPES:
            unmapped_act_type += 1
            continue
        canonical_domain = DOMAIN_TO_CANONICAL.get(raw_domain)
        if canonical_domain is None:
            unmapped_domain += 1
            continue

        if act_type == "Inform" and not raw_value.strip():
            invalid_value += 1
            continue
        if raw_slot.startswith(FACILITY_SLOT_PREFIX):
            suffix = raw_slot.removeprefix(FACILITY_SLOT_PREFIX)
            if not suffix.strip():
                malformed += 1
                continue

        mapped_slot = _canonical_slot(act_type, raw_domain, raw_slot, raw_value)
        if mapped_slot is None:
            unmapped_slot += 1
            continue
        groups.setdefault((act_type, raw_domain), []).append(mapped_slot)
        mapped_task_acts += 1

    actions: list[JsonAction] = []
    conflict_splits = 0
    for (act_type, raw_domain), records in groups.items():
        canonical_domain = DOMAIN_TO_CANONICAL[raw_domain]
        intent = f"{act_type.lower()}_{canonical_domain}"
        variants, added = _merge_group(records)
        conflict_splits += added
        actions.extend({"intent": intent, "slots": variant} for variant in variants)

    if not actions:
        gold: GoldOutput = None
    elif len(actions) == 1:
        gold = actions[0]
    else:
        gold = actions

    stats = CrossWOZMappingStats(
        total_acts=total_acts,
        mapped_task_acts=mapped_task_acts,
        excluded_general=excluded_general,
        excluded_select=excluded_select,
        malformed=malformed,
        unmapped_act_type=unmapped_act_type,
        unmapped_domain=unmapped_domain,
        unmapped_slot=unmapped_slot,
        invalid_value=invalid_value,
        conflict_splits=conflict_splits,
        emitted_actions=len(actions),
    )
    return CrossWOZMappingResult(gold, tuple(commentary), tuple(select_observations), stats)


def mapping_rows() -> tuple[dict[str, str], ...]:
    """Return the public CSV metadata rows without reading source dialogues."""

    rows: list[dict[str, str]] = []
    for act_type, raw_domain, raw_slot in OBSERVED_NON_FACILITY_COMBINATIONS:
        canonical_domain = DOMAIN_TO_CANONICAL[raw_domain]
        canonical_slot = SLOT_TO_CANONICAL[raw_slot]
        if act_type == "Inform":
            canonical_intent = f"inform_{canonical_domain}"
            convert_rule = "preserve_raw_value"
            required_note = "task_action; preserve_raw_value; requiredness_not_inferred"
            included = "true"
        elif act_type == "Request":
            canonical_intent = f"request_{canonical_domain}"
            canonical_slot = f"requested_{canonical_slot}"
            convert_rule = "set_true_ignore_raw_value"
            required_note = "task_action; output_true; requiredness_not_inferred"
            included = "true"
        else:
            canonical_intent = f"select_{canonical_domain}"
            convert_rule = "map_value_with_domain_to_canonical"
            required_note = "dialogue_metadata_only; excluded_from_gold"
            included = "false"
        rows.append(
            {
                "source": CROSSWOZ_SOURCE,
                "raw_act_type": act_type,
                "raw_domain": raw_domain,
                "raw_slot": raw_slot,
                "canonical_intent": canonical_intent,
                "canonical_slot": canonical_slot,
                "convert_rule": convert_rule,
                "required_note": required_note,
                "included": included,
            }
        )

    rows.extend(
        [
            {
                "source": CROSSWOZ_SOURCE,
                "raw_act_type": "Inform",
                "raw_domain": "酒店",
                "raw_slot": "酒店设施-*",
                "canonical_intent": "inform_hotel",
                "canonical_slot": "hotel_facility",
                "convert_rule": "strip_facility_prefix_use_suffix_as_value",
                "required_note": (
                    "task_action; dynamic_slot; conflicts_split_into_actions; "
                    "requiredness_not_inferred"
                ),
                "included": "true",
            },
            {
                "source": CROSSWOZ_SOURCE,
                "raw_act_type": "Request",
                "raw_domain": "酒店",
                "raw_slot": "酒店设施-*",
                "canonical_intent": "request_hotel",
                "canonical_slot": "requested_hotel_facility",
                "convert_rule": "strip_facility_prefix_use_suffix_as_value",
                "required_note": (
                    "task_action; dynamic_slot; bypass_output_true; "
                    "conflicts_split_into_actions; requiredness_not_inferred"
                ),
                "included": "true",
            },
        ]
    )
    rows.extend(
        {
            "source": CROSSWOZ_SOURCE,
            "raw_act_type": GENERAL_ACT_TYPE,
            "raw_domain": raw_domain,
            "raw_slot": "none",
            "canonical_intent": "",
            "canonical_slot": "",
            "convert_rule": "commentary_only_exclude_from_gold",
            "required_note": "excluded_general; retain_as_commentary_only",
            "included": "false",
        }
        for raw_domain in OBSERVED_GENERAL_DOMAINS
    )
    return tuple(rows)
