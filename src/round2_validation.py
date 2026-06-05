from __future__ import annotations

from jsonschema import Draft7Validator


ROUND2_DECISIONS = ("strong_keep", "keep", "maybe", "weak", "reject")
ROUND2_ZERO_TO_TEN_FIELDS = (
    "round2_plausibility",
    "official_name_fit",
    "distinctiveness",
    "phonetic",
    "visual_form",
    "idol_fit",
    "foreign_name_fit",
    "game_style_fit",
    "ordinary_name_penalty",
    "weirdness_penalty",
    "risk",
)


ROUND2_ITEM_VALIDATOR = Draft7Validator(
    {
        "type": "object",
        "required": [
            "name",
            "round2_plausibility",
            "official_name_fit",
            "distinctiveness",
            "phonetic",
            "visual_form",
            "idol_fit",
            "foreign_name_fit",
            "game_style_fit",
            "ordinary_name_penalty",
            "weirdness_penalty",
            "risk",
            "round2_score",
            "decision",
            "reason",
        ],
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "round2_plausibility": {"type": "number", "minimum": 0, "maximum": 10},
            "official_name_fit": {"type": "number", "minimum": 0, "maximum": 10},
            "distinctiveness": {"type": "number", "minimum": 0, "maximum": 10},
            "phonetic": {"type": "number", "minimum": 0, "maximum": 10},
            "visual_form": {"type": "number", "minimum": 0, "maximum": 10},
            "idol_fit": {"type": "number", "minimum": 0, "maximum": 10},
            "foreign_name_fit": {"type": "number", "minimum": 0, "maximum": 10},
            "game_style_fit": {"type": "number", "minimum": 0, "maximum": 10},
            "ordinary_name_penalty": {"type": "number", "minimum": 0, "maximum": 10},
            "weirdness_penalty": {"type": "number", "minimum": 0, "maximum": 10},
            "risk": {"type": "number", "minimum": 0, "maximum": 10},
            "round2_score": {"type": "number", "minimum": 0, "maximum": 100},
            "decision": {"type": "string", "enum": list(ROUND2_DECISIONS)},
            "reason": {"type": "string"},
        },
        "additionalProperties": True,
    }
)


def _coerce_numeric(value: object, field_name: str, minimum: float, maximum: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} is not numeric: {value!r}") from exc

    if numeric_value < minimum or numeric_value > maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}: {numeric_value}")

    return numeric_value


def _normalize_round2_item(raw_item: dict, batch_names: set[str]) -> dict:
    if "name" not in raw_item:
        raise ValueError("missing required field: name")

    name = str(raw_item["name"]).strip()
    if name not in batch_names:
        raise ValueError(f"name is not in this batch: {name}")

    normalized_item = {"name": name}
    for field_name in ROUND2_ZERO_TO_TEN_FIELDS:
        normalized_item[field_name] = _coerce_numeric(raw_item.get(field_name), field_name, 0, 10)

    normalized_item["round2_score"] = _coerce_numeric(raw_item.get("round2_score"), "round2_score", 0, 100)
    normalized_item["decision"] = str(raw_item.get("decision", "")).strip()
    normalized_item["reason"] = str(raw_item.get("reason", "")).strip()

    errors = sorted(ROUND2_ITEM_VALIDATOR.iter_errors(normalized_item), key=lambda error: error.path)
    if errors:
        raise ValueError(errors[0].message)

    return normalized_item


def validate_round2_batch_response(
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
            normalized_item = _normalize_round2_item(raw_item, batch_name_set)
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
