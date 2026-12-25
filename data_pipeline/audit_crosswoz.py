from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def require_list(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{context}: expected list, got {type(value).__name__}")
    return value


def audit_split(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        dialogues = json.load(handle)
    if not isinstance(dialogues, dict):
        raise ValueError(f"{path}: expected a dialogue mapping")

    role_counts: Counter[str] = Counter()
    act_types: Counter[str] = Counter()
    act_domains: Counter[str] = Counter()
    act_type_domains: Counter[str] = Counter()
    general_types: Counter[str] = Counter()
    slot_counts: Counter[str] = Counter()
    request_slots: Counter[str] = Counter()
    dialogue_types: Counter[str] = Counter()
    user_contents: Counter[str] = Counter()
    message_counts: list[int] = []
    user_turn_counts: list[int] = []
    empty_content_messages = 0
    user_turns_without_acts = 0
    malformed_acts = 0

    for dialogue_id, dialogue in dialogues.items():
        if not isinstance(dialogue, dict):
            raise ValueError(f"{path}: dialogue {dialogue_id} is not an object")
        messages = require_list(dialogue.get("messages"), f"{dialogue_id}.messages")
        message_counts.append(len(messages))
        user_turn_count = 0
        dialogue_types[str(dialogue.get("type", ""))] += 1

        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(f"{dialogue_id}.messages[{message_index}] is not an object")
            role = str(message.get("role", ""))
            role_counts[role] += 1
            content = message.get("content")
            if role == "usr":
                user_turn_count += 1
                user_contents[str(content)] += 1
            if not str(content or "").strip():
                empty_content_messages += 1

            if role != "usr":
                continue
            acts = require_list(
                message.get("dialog_act"), f"{dialogue_id}.messages[{message_index}].dialog_act"
            )
            if not acts:
                user_turns_without_acts += 1
                continue

            for act in acts:
                if not isinstance(act, list) or len(act) != 4:
                    malformed_acts += 1
                    continue
                act_type, domain, slot, _value = (str(item) for item in act)
                act_types[act_type] += 1
                act_domains[domain] += 1
                act_type_domains[f"{act_type}:{domain}"] += 1
                if act_type == "General":
                    general_types[domain] += 1
                else:
                    slot_counts[slot] += 1
                    if act_type == "Request":
                        request_slots[slot] += 1

        user_turn_counts.append(user_turn_count)

    duplicate_content_rows = sum(count - 1 for count in user_contents.values() if count > 1)
    return {
        "path": str(path),
        "dialogues": len(dialogues),
        "messages": sum(message_counts),
        "roles": dict(sorted(role_counts.items())),
        "user_turns": sum(user_turn_counts),
        "user_turns_without_acts": user_turns_without_acts,
        "empty_content_messages": empty_content_messages,
        "malformed_acts": malformed_acts,
        "messages_per_dialogue": {
            "min": min(message_counts, default=0),
            "max": max(message_counts, default=0),
            "mean": round(sum(message_counts) / len(message_counts), 3) if message_counts else 0,
        },
        "user_turns_per_dialogue": {
            "min": min(user_turn_counts, default=0),
            "max": max(user_turn_counts, default=0),
            "mean": round(sum(user_turn_counts) / len(user_turn_counts), 3)
            if user_turn_counts
            else 0,
        },
        "dialogue_types": dict(sorted(dialogue_types.items())),
        "act_types": dict(act_types.most_common()),
        "act_domains": dict(act_domains.most_common()),
        "act_type_domains": dict(act_type_domains.most_common()),
        "general_types": dict(general_types.most_common()),
        "slots": dict(slot_counts.most_common()),
        "request_slots": dict(request_slots.most_common()),
        "unique_user_contents": len(user_contents),
        "duplicate_user_content_rows": duplicate_content_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit extracted CrossWOZ JSON splits")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {
        split: audit_split(args.data_dir / f"{split}.json") for split in ("train", "val", "test")
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
