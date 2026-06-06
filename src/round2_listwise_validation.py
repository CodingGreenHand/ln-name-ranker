from __future__ import annotations

from jsonschema import Draft7Validator


LISTWISE_TIERS = ("S", "A", "B", "C", "D", "E")
LISTWISE_RISK_NOTES = ("none", "ordinary", "weird", "rare_char", "negative", "awkward", "other")
LISTWISE_ANCHOR_TYPES = ("strong_anchor", "mid_high_anchor", "mid_anchor", "weak_anchor", "bad_anchor")

ANCHOR_TYPE_ALIASES = {
    "strong": "strong_anchor",
    "mid_high": "mid_high_anchor",
    "mid": "mid_anchor",
    "weak": "weak_anchor",
    "bad": "bad_anchor",
}

TIER_ALIASES = {
    "A-": "A",
    "B+": "B",
    "B-": "B",
    "C+": "C",
    "C-": "C",
    "D+": "D",
    "D-": "D",
}

RISK_NOTE_ALIASES = {
    "rare": "rare_char",
    "odd": "other",
    "weak": "other",
    "weird_rare": "other",
}


LISTWISE_ITEM_VALIDATOR = Draft7Validator(
    {
        "type": "object",
        "required": [
            "name",
            "tier",
            "within_tier_rank",
            "relative_comment",
            "above_anchor_types",
            "below_anchor_types",
            "risk_note",
        ],
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "tier": {"type": "string", "enum": list(LISTWISE_TIERS)},
            "within_tier_rank": {"type": "integer", "minimum": 1},
            "relative_comment": {"type": "string"},
            "above_anchor_types": {
                "type": "array",
                "items": {"type": "string", "enum": list(LISTWISE_ANCHOR_TYPES)},
            },
            "below_anchor_types": {
                "type": "array",
                "items": {"type": "string", "enum": list(LISTWISE_ANCHOR_TYPES)},
            },
            "risk_note": {"type": "string", "enum": list(LISTWISE_RISK_NOTES)},
        },
        "additionalProperties": True,
    }
)


def _coerce_anchor_type_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        raw_items = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        raw_items = [part.strip() for part in stripped.replace("，", ",").split(",")]
    else:
        raw_items = [value]

    normalized: list[str] = []
    for item in raw_items:
        anchor_type = str(item).strip()
        if not anchor_type:
            continue
        anchor_type = ANCHOR_TYPE_ALIASES.get(anchor_type, anchor_type)
        if anchor_type not in LISTWISE_ANCHOR_TYPES:
            raise ValueError(f"invalid anchor type: {anchor_type}")
        normalized.append(anchor_type)
    return normalized


def _normalize_listwise_item(raw_item: dict, batch_names: set[str]) -> dict:
    if "name" not in raw_item:
        raise ValueError("missing required field: name")

    name = str(raw_item["name"]).strip()
    if name not in batch_names:
        raise ValueError(f"name is not in this batch: {name}")

    try:
        within_tier_rank = int(raw_item.get("within_tier_rank"))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"within_tier_rank is not a positive integer: {raw_item.get('within_tier_rank')!r}"
        ) from exc
    if within_tier_rank < 1:
        within_tier_rank = 1

    normalized_item = {
        "name": name,
        "tier": TIER_ALIASES.get(str(raw_item.get("tier", "")).strip(), str(raw_item.get("tier", "")).strip()),
        "within_tier_rank": within_tier_rank,
        "relative_comment": str(raw_item.get("relative_comment", "")).strip(),
        "above_anchor_types": _coerce_anchor_type_list(raw_item.get("above_anchor_types")),
        "below_anchor_types": _coerce_anchor_type_list(raw_item.get("below_anchor_types")),
        "risk_note": RISK_NOTE_ALIASES.get(
            str(raw_item.get("risk_note", "")).strip(),
            str(raw_item.get("risk_note", "")).strip(),
        ),
    }

    errors = sorted(LISTWISE_ITEM_VALIDATOR.iter_errors(normalized_item), key=lambda error: list(error.path))
    if errors:
        raise ValueError(errors[0].message)

    return normalized_item


def validate_round2_listwise_batch_response(
    batch_index: int,
    batch_names: list[str],
    response_json: dict,
) -> tuple[list[dict], list[str], list[str], list[str]]:
    if not isinstance(response_json, dict):
        raise ValueError("response_json is not a JSON object")

    raw_items = response_json.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("response_json.items must be a list")

    warnings: list[str] = []
    batch_name_set = set(batch_names)
    seen_names: set[str] = set()
    validated_items: list[dict] = []
    unexpected_names: list[str] = []

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            warnings.append(f"Batch {batch_index}: skipped non-object item {raw_item!r}")
            continue

        try:
            normalized_item = _normalize_listwise_item(raw_item, batch_name_set)
        except ValueError as exc:
            warnings.append(f"Batch {batch_index}: skipped invalid item {raw_item!r}: {exc}")
            raw_name = str(raw_item.get("name", "")).strip()
            if raw_name and raw_name not in batch_name_set and raw_name not in unexpected_names:
                unexpected_names.append(raw_name)
            continue

        if normalized_item["name"] in seen_names:
            warnings.append(f"Batch {batch_index}: duplicated name {normalized_item['name']} skipped")
            continue

        seen_names.add(normalized_item["name"])
        validated_items.append(normalized_item)

    missing_names = [name for name in batch_names if name not in seen_names]
    return validated_items, warnings, missing_names, unexpected_names
