from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from jsonschema import Draft7Validator

from .candidate_generator import load_filtered_chars
from .char_filter_prompts import build_char_filter_system_prompt, build_char_filter_user_prompt
from .config import (
    BATCH_SIZE,
    CHAR_FILTER_BATCH_DIR,
    CHAR_FILTER_FAILED_BATCHES_PATH,
    CHAR_FILTER_MISSING_PATH,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    FILTERED_DIR,
    RAW_DIR,
    REPORT_DIR,
    REQUEST_SLEEP_SECONDS,
    ensure_dirs,
)
from .deepseek_client import DeepSeekClientError, call_deepseek_json


LLM_CHAR_SCORES_PATH = FILTERED_DIR / "llm_char_scores.csv"
GOOD_CHARS_PATH = FILTERED_DIR / "good_chars.csv"
SOFT_PENALTY_CHARS_PATH = FILTERED_DIR / "soft_penalty_chars.csv"
STOP_CHARS_PATH = FILTERED_DIR / "stop_chars.csv"
UNCERTAIN_REPORT_PATH = REPORT_DIR / "uncertain_chars.md"
L_CHARS_PATH = RAW_DIR / "l_chars.csv"
N_CHARS_PATH = RAW_DIR / "n_chars.csv"


ITEM_VALIDATOR = Draft7Validator(
    {
        "type": "object",
        "required": [
            "char",
            "name_suitability",
            "idol_fit",
            "risk",
            "category",
            "risk_tags",
            "reason",
        ],
        "properties": {
            "char": {"type": "string", "minLength": 1, "maxLength": 1},
            "name_suitability": {"type": "number", "minimum": 0, "maximum": 10},
            "idol_fit": {"type": "number", "minimum": 0, "maximum": 10},
            "risk": {"type": "number", "minimum": 0, "maximum": 10},
            "category": {"type": "string", "enum": ["good", "soft_penalty", "stop"]},
            "risk_tags": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
        },
        "additionalProperties": True,
    }
)


@dataclass
class SourceCharRecord:
    char: str
    source_initials: list[str]
    pinyin_candidates: list[str]


@dataclass
class CharSourceContext:
    l_count: int
    n_count: int
    merged_char_order: list[str]
    source_map: dict[str, SourceCharRecord]


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _split_csv_field(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _chunk_list(items: list[str], batch_size: int) -> list[list[str]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _reset_jsonl_outputs() -> None:
    for path in (CHAR_FILTER_MISSING_PATH, CHAR_FILTER_FAILED_BATCHES_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def load_char_source_context() -> CharSourceContext:
    if not L_CHARS_PATH.exists() or not N_CHARS_PATH.exists():
        raise FileNotFoundError(
            "Missing outputs/raw/l_chars.csv or outputs/raw/n_chars.csv. Run `python -m src.main generate` first."
        )

    l_df = load_filtered_chars(str(L_CHARS_PATH))
    n_df = load_filtered_chars(str(N_CHARS_PATH))

    char_order: list[str] = []
    char_map: dict[str, SourceCharRecord] = {}

    for source_initial, df in (("l", l_df), ("n", n_df)):
        for row in df.to_dict(orient="records"):
            char = row["char"]
            if char not in char_map:
                char_map[char] = SourceCharRecord(
                    char=char,
                    source_initials=[],
                    pinyin_candidates=[],
                )
                char_order.append(char)

            record = char_map[char]
            record.source_initials = _dedupe_keep_order(record.source_initials + [source_initial])
            record.pinyin_candidates = _dedupe_keep_order(
                record.pinyin_candidates + _split_csv_field(row.get("pinyin_candidates", ""))
            )

    return CharSourceContext(
        l_count=len(l_df),
        n_count=len(n_df),
        merged_char_order=char_order,
        source_map=char_map,
    )


def normalize_char_category(row: dict) -> str:
    category = row["category"]
    name_suitability = row["name_suitability"]
    risk = row["risk"]

    if category == "stop":
        return "stop"

    if risk >= 8:
        return "stop"

    if name_suitability <= 2:
        return "stop"

    if category == "soft_penalty":
        return "soft_penalty"

    if risk >= 5:
        return "soft_penalty"

    if name_suitability <= 5:
        return "soft_penalty"

    return "good"


def _is_uncertain(row: dict) -> bool:
    return (
        row["category"] != row["final_category"]
        or 4 <= row["risk"] <= 6
        or 4 <= row["name_suitability"] <= 6
    )


def _coerce_score(value: object, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} is not numeric: {value!r}") from exc

    if numeric_value < 0 or numeric_value > 10:
        raise ValueError(f"{field_name} must be between 0 and 10: {numeric_value}")

    return numeric_value


def _coerce_risk_tags(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]

    if value is None:
        return []

    text = str(value).strip()
    if not text:
        return []

    normalized_text = (
        text.replace("\uFF1B", ";")
        .replace("\uFF0C", ",")
        .replace("\u3001", ",")
        .replace("|", ",")
        .replace("/", ",")
        .replace(";", ",")
    )
    return [part.strip() for part in normalized_text.split(",") if part.strip()]


def _normalize_item(raw_item: dict, batch_chars: set[str]) -> dict:
    if "char" not in raw_item:
        raise ValueError("missing required field: char")

    char = str(raw_item["char"]).strip()
    if char not in batch_chars:
        raise ValueError(f"char is not in this batch: {char}")

    normalized_item = {
        "char": char,
        "name_suitability": _coerce_score(raw_item.get("name_suitability"), "name_suitability"),
        "idol_fit": _coerce_score(raw_item.get("idol_fit"), "idol_fit"),
        "risk": _coerce_score(raw_item.get("risk"), "risk"),
        "category": str(raw_item.get("category", "")).strip(),
        "risk_tags": _coerce_risk_tags(raw_item.get("risk_tags")),
        "reason": str(raw_item.get("reason", "")).strip(),
    }

    errors = sorted(ITEM_VALIDATOR.iter_errors(normalized_item), key=lambda error: error.path)
    if errors:
        raise ValueError(errors[0].message)

    return normalized_item


def _extract_response_json(batch_payload: dict) -> dict:
    if isinstance(batch_payload.get("response_json"), dict):
        return batch_payload["response_json"]
    return batch_payload


def _load_batch_payload(batch_path: Path) -> dict:
    return json.loads(batch_path.read_text(encoding="utf-8"))


def _is_compatible_cached_batch(batch_payload: dict, batch_chars: list[str]) -> bool:
    cached_chars = batch_payload.get("chars")
    return isinstance(cached_chars, list) and cached_chars == batch_chars


def _save_batch_payload(
    batch_path: Path,
    batch_index: int,
    cache_scope: str,
    chars: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
) -> dict:
    batch_data = {
        "batch_index": batch_index,
        "cache_scope": cache_scope,
        "chars": chars,
        "model": response_payload["model"],
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(batch_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return batch_data


def _validate_batch_response(
    batch_index: int,
    batch_chars: list[str],
    batch_payload: dict,
) -> tuple[list[dict], list[str], list[str]]:
    response_json = _extract_response_json(batch_payload)
    if not isinstance(response_json, dict):
        raise ValueError("response_json is not a JSON object")

    raw_items = response_json.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("response_json.items must be a list")

    warnings: list[str] = []
    batch_char_set = set(batch_chars)
    seen_chars: set[str] = set()
    validated_items: list[dict] = []

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            warnings.append(f"Batch {batch_index}: skipped non-object item {raw_item!r}")
            continue

        try:
            normalized_item = _normalize_item(raw_item, batch_char_set)
        except ValueError as exc:
            warnings.append(f"Batch {batch_index}: skipped invalid item {raw_item!r}: {exc}")
            continue

        if normalized_item["char"] in seen_chars:
            warnings.append(f"Batch {batch_index}: duplicated char {normalized_item['char']} skipped")
            continue

        seen_chars.add(normalized_item["char"])
        validated_items.append(normalized_item)

    missing_chars = [char for char in batch_chars if char not in seen_chars]
    return validated_items, warnings, missing_chars


def _build_scored_rows(
    validated_items: list[dict],
    source_map: dict[str, SourceCharRecord],
) -> list[dict]:
    rows: list[dict] = []
    for item in validated_items:
        source_record = source_map[item["char"]]
        row = {
            "char": item["char"],
            "source_initials": ",".join(source_record.source_initials),
            "pinyin_candidates": ",".join(source_record.pinyin_candidates),
            "name_suitability": item["name_suitability"],
            "idol_fit": item["idol_fit"],
            "risk": item["risk"],
            "category": item["category"],
            "risk_tags": ";".join(item["risk_tags"]),
            "reason": item["reason"],
        }
        row["final_category"] = normalize_char_category(row)
        row["uncertain"] = _is_uncertain(row)
        rows.append(row)
    return rows


def _save_category_csvs(scores_df: pd.DataFrame) -> None:
    output_columns = [
        "char",
        "source_initials",
        "pinyin_candidates",
        "name_suitability",
        "idol_fit",
        "risk",
        "category",
        "final_category",
        "risk_tags",
        "reason",
        "uncertain",
    ]

    category_paths = {
        "good": GOOD_CHARS_PATH,
        "soft_penalty": SOFT_PENALTY_CHARS_PATH,
        "stop": STOP_CHARS_PATH,
    }

    for category, path in category_paths.items():
        category_df = scores_df.loc[scores_df["final_category"] == category, output_columns]
        category_df.to_csv(path, index=False, encoding="utf-8-sig")


def _save_uncertain_report(scores_df: pd.DataFrame) -> None:
    uncertain_df = scores_df.loc[scores_df["uncertain"] == True].copy()  # noqa: E712
    lines = [
        "# Uncertain Character Review",
        "",
        f"不确定字数量：{len(uncertain_df)}",
        "",
        "这些字建议人工复核后再进入下一阶段。",
        "",
        "| 字 | 原始 category | final_category | name_suitability | risk | reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for row in uncertain_df.to_dict(orient="records"):
        reason = str(row["reason"]).replace("|", "/")
        lines.append(
            f"| {row['char']} | {row['category']} | {row['final_category']} | "
            f"{row['name_suitability']} | {row['risk']} | {reason} |"
        )

    UNCERTAIN_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_dry_run(system_prompt: str, batches: list[list[str]]) -> None:
    print("Dry run only. No DeepSeek requests will be sent.")
    print(f"Planned batches: {len(batches)}")
    print("System prompt:")
    print(system_prompt)
    for batch_index, batch_chars in enumerate(batches, start=1):
        print(f"User prompt for batch {batch_index:06d}:")
        print(build_char_filter_user_prompt(batch_chars))


def get_cache_scope_label(sample: int | None, full: bool) -> str:
    if full:
        return "full"
    if sample is not None:
        return f"sample_{sample}"
    raise ValueError("Either sample or full mode must be selected.")


def _get_scoped_batch_dir(cache_scope: str) -> Path:
    return CHAR_FILTER_BATCH_DIR / cache_scope


def _get_legacy_batch_path(batch_index: int) -> Path:
    return CHAR_FILTER_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _try_seed_scoped_batch_from_legacy(batch_path: Path, batch_index: int, batch_chars: list[str]) -> bool:
    legacy_path = _get_legacy_batch_path(batch_index)
    if batch_path.exists() or not legacy_path.exists():
        return False

    try:
        legacy_payload = _load_batch_payload(legacy_path)
    except (OSError, json.JSONDecodeError):
        return False

    if not _is_compatible_cached_batch(legacy_payload, batch_chars):
        return False

    batch_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy_path, batch_path)
    return True


def _needs_live_request(batch_path: Path, batch_index: int, batch_chars: list[str], overwrite: bool) -> bool:
    if overwrite:
        return True

    if _try_seed_scoped_batch_from_legacy(batch_path, batch_index, batch_chars):
        return False

    if not batch_path.exists():
        return True

    try:
        batch_payload = _load_batch_payload(batch_path)
    except (OSError, json.JSONDecodeError):
        return True

    return not _is_compatible_cached_batch(batch_payload, batch_chars)


def run_bootstrap_char_filter(
    sample: int | None,
    full: bool,
    dry_run: bool,
    overwrite: bool,
) -> None:
    ensure_dirs()

    context = load_char_source_context()
    target_chars = context.merged_char_order
    if sample is not None:
        if sample <= 0:
            raise ValueError("--sample must be a positive integer")
        target_chars = context.merged_char_order[:sample]

    cache_scope = get_cache_scope_label(sample=sample, full=full)
    batch_dir = _get_scoped_batch_dir(cache_scope)
    batch_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = build_char_filter_system_prompt()
    batches = _chunk_list(target_chars, BATCH_SIZE)

    print(f"L initial chars: {context.l_count}")
    print(f"N initial chars: {context.n_count}")
    print(f"Merged characters selected: {len(target_chars)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Batch count: {len(batches)}")
    print(f"Cache scope: {cache_scope}")
    print(f"Batch cache dir: {batch_dir.relative_to(Path.cwd()).as_posix()}")

    if dry_run:
        _print_dry_run(system_prompt, batches)
        return

    needs_live_request = any(
        _needs_live_request(
            batch_path=batch_dir / f"batch_{batch_index:06d}.json",
            batch_index=batch_index,
            batch_chars=batch_chars,
            overwrite=overwrite,
        )
        for batch_index, batch_chars in enumerate(batches, start=1)
    )
    if needs_live_request and (not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "replace_me"):
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not configured, and this run requires fresh DeepSeek requests. "
            "Set the key in .env or use cached compatible batches."
        )

    _reset_jsonl_outputs()
    all_validated_items: list[dict] = []
    failed_batch_count = 0
    missing_char_count = 0

    for batch_index, batch_chars in enumerate(batches, start=1):
        batch_path = batch_dir / f"batch_{batch_index:06d}.json"
        user_prompt = build_char_filter_user_prompt(batch_chars)

        seeded_from_legacy = _try_seed_scoped_batch_from_legacy(batch_path, batch_index, batch_chars)
        if seeded_from_legacy:
            print(f"Seeded scoped cache from legacy batch: {batch_path.relative_to(Path.cwd()).as_posix()}")

        try:
            if batch_path.exists() and not overwrite:
                batch_payload = _load_batch_payload(batch_path)
                if _is_compatible_cached_batch(batch_payload, batch_chars):
                    print(f"Using cached batch: {batch_path.relative_to(Path.cwd()).as_posix()}")
                else:
                    print(
                        "Cached batch does not match current batch chars. "
                        f"Refreshing {batch_path.relative_to(Path.cwd()).as_posix()}."
                    )
                    response_payload = call_deepseek_json(system_prompt, user_prompt, model=DEEPSEEK_MODEL)
                    batch_payload = _save_batch_payload(
                        batch_path=batch_path,
                        batch_index=batch_index,
                        cache_scope=cache_scope,
                        chars=batch_chars,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_payload=response_payload,
                    )
                    if REQUEST_SLEEP_SECONDS > 0:
                        time.sleep(REQUEST_SLEEP_SECONDS)
            else:
                response_payload = call_deepseek_json(system_prompt, user_prompt, model=DEEPSEEK_MODEL)
                batch_payload = _save_batch_payload(
                    batch_path=batch_path,
                    batch_index=batch_index,
                    cache_scope=cache_scope,
                    chars=batch_chars,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_payload=response_payload,
                )
                if REQUEST_SLEEP_SECONDS > 0:
                    time.sleep(REQUEST_SLEEP_SECONDS)
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            error_message = str(exc)
            print(f"Failed batch {batch_index:06d}: {error_message}")
            _append_jsonl(
                CHAR_FILTER_FAILED_BATCHES_PATH,
                {
                    "cache_scope": cache_scope,
                    "batch_index": batch_index,
                    "chars": batch_chars,
                    "error": error_message,
                },
            )
            continue

        try:
            validated_items, warnings, missing_chars = _validate_batch_response(
                batch_index=batch_index,
                batch_chars=batch_chars,
                batch_payload=batch_payload,
            )
        except ValueError as exc:
            failed_batch_count += 1
            error_message = str(exc)
            print(f"Invalid batch JSON {batch_index:06d}: {error_message}")
            _append_jsonl(
                CHAR_FILTER_FAILED_BATCHES_PATH,
                {
                    "cache_scope": cache_scope,
                    "batch_index": batch_index,
                    "chars": batch_chars,
                    "error": error_message,
                },
            )
            continue

        for warning in warnings:
            print(f"Warning: {warning}")

        for missing_char in missing_chars:
            missing_char_count += 1
            warning_message = f"Missing score for char: {missing_char}"
            print(f"Warning: Batch {batch_index:06d}: {warning_message}")
            _append_jsonl(
                CHAR_FILTER_MISSING_PATH,
                {
                    "cache_scope": cache_scope,
                    "batch_index": batch_index,
                    "char": missing_char,
                    "warning": warning_message,
                },
            )

        all_validated_items.extend(validated_items)

    scored_rows = _build_scored_rows(all_validated_items, context.source_map)
    column_order = [
        "char",
        "source_initials",
        "pinyin_candidates",
        "name_suitability",
        "idol_fit",
        "risk",
        "category",
        "risk_tags",
        "reason",
        "final_category",
        "uncertain",
    ]
    scores_df = pd.DataFrame(scored_rows, columns=column_order)

    if not scores_df.empty:
        score_columns = ["name_suitability", "idol_fit", "risk"]
        for column in score_columns:
            scores_df[column] = scores_df[column].map(
                lambda value: int(value) if float(value).is_integer() else value
            )
        order_map = {char: index for index, char in enumerate(target_chars)}
        scores_df["__order"] = scores_df["char"].map(order_map)
        scores_df = scores_df.sort_values("__order").drop(columns="__order").reset_index(drop=True)

    scores_df.to_csv(LLM_CHAR_SCORES_PATH, index=False, encoding="utf-8-sig")
    _save_category_csvs(scores_df)
    _save_uncertain_report(scores_df)

    print(f"Validated scored chars: {len(scores_df)}")
    print(f"Failed batches: {failed_batch_count}")
    print(f"Missing chars: {missing_char_count}")
    print(f"Saved {LLM_CHAR_SCORES_PATH.relative_to(Path.cwd()).as_posix()}")
    print(f"Saved {GOOD_CHARS_PATH.relative_to(Path.cwd()).as_posix()}")
    print(f"Saved {SOFT_PENALTY_CHARS_PATH.relative_to(Path.cwd()).as_posix()}")
    print(f"Saved {STOP_CHARS_PATH.relative_to(Path.cwd()).as_posix()}")
    print(f"Saved {UNCERTAIN_REPORT_PATH.relative_to(Path.cwd()).as_posix()}")
