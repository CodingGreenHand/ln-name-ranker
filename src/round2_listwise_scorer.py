from __future__ import annotations

import asyncio
import json
import random
import re
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from pathlib import Path

import pandas as pd

from .config import (
    DEEPSEEK_MODEL,
    FILTERED_DIR,
    FULL_ROUND1_CONCURRENCY,
    FULL_ROUND1_MAX_RETRIES,
    FULL_ROUND1_REQUEST_JITTER_SECONDS,
    FULL_ROUND1_RETRY_BASE_SECONDS,
    FULL_ROUND1_RETRY_MAX_SECONDS,
    PROJECT_ROOT,
    REPORT_DIR,
    SCORED_DIR,
    DATA_DIR,
    ensure_dirs,
)
from .deepseek_client import DeepSeekClientError, call_deepseek_json_async, call_deepseek_json_once
from .name_scorer import _append_jsonl
from .round2_listwise_prompts import build_round2_listwise_system_prompt, build_round2_listwise_user_prompt
from .round2_listwise_validation import LISTWISE_ANCHOR_TYPES, validate_round2_listwise_batch_response


ROUND2_CANDIDATES_PATH = SCORED_DIR / "ln_name_round2_candidates.csv"
FULL_ROUND1_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1.csv"

LISTWISE_INPUT_PATH = FILTERED_DIR / "ln_name_round2_listwise_input.csv"
LISTWISE_INPUT_META_PATH = FILTERED_DIR / "ln_name_round2_listwise_meta.json"
LISTWISE_ANCHORS_PATH = FILTERED_DIR / "ln_name_round2_listwise_anchors.csv"
LISTWISE_BATCH_PLAN_PATH = FILTERED_DIR / "ln_name_round2_listwise_batch_plan.csv"
LISTWISE_BATCH_META_PATH = FILTERED_DIR / "ln_name_round2_listwise_batch_meta.json"

LISTWISE_BATCH_DIR = SCORED_DIR / "name_score_batches" / "round2_listwise"
LISTWISE_RAW_ITEMS_PATH = SCORED_DIR / "ln_name_round2_listwise_raw_items.csv"
LISTWISE_PARTIAL_PATH = SCORED_DIR / "ln_name_round2_listwise_partial.csv"
LISTWISE_MISSING_PATH = SCORED_DIR / "round2_listwise_missing.jsonl"
LISTWISE_FAILED_PATH = SCORED_DIR / "round2_listwise_failed_batches.jsonl"

LISTWISE_EXECUTION_PLAN_PATH = REPORT_DIR / "name_score_round2_listwise_execution_plan.md"
LISTWISE_TIMING_REPORT_PATH = REPORT_DIR / "name_score_round2_listwise_timing_report.md"
LISTWISE_MANUAL_MISSING_REPORT_PATH = REPORT_DIR / "round2_listwise_manual_include_missing.md"

MANUAL_LISTWISE_INCLUDE_PATH = DATA_DIR / "manual_round2_listwise_include.txt"

DEFAULT_LISTWISE_REPEATS = 2
DEFAULT_CANDIDATES_PER_BATCH = 15
DEFAULT_ANCHORS_PER_BATCH = 5
DEFAULT_LISTWISE_SEED = 42
LISTWISE_RECOMMENDED_CONCURRENCY = max(5, FULL_ROUND1_CONCURRENCY)

ANCHOR_TYPE_ORDER = ["strong_anchor", "mid_high_anchor", "mid_anchor", "weak_anchor", "bad_anchor"]
TARGET_ANCHORS_PER_TYPE = 5

LISTWISE_LIMITATION_NOTE = (
    "This anchored listwise mode is only a relative-ranking tool for Chinese game-style display names. "
    "It does not represent an official answer and cannot prove that any candidate truly exists or does not exist."
)
LISTWISE_INCOMPLETE_MESSAGE = (
    "Round2 listwise is not complete. Run score-names-round2-listwise until remaining batch is 0."
)

PROMPT_LEAK_TERMS = (
    "r1_",
    "Round1",
    "round1",
    "final_score",
    "plausibility",
    "exclusion_tier",
    "source_stage",
    '"score":',
    "评分",
    "分数",
)

ANCHOR_SUGGESTIONS: dict[str, list[str]] = {
    "strong_anchor": ["莉娜", "露娜", "琉奈", "玲奈", "璐娜"],
    "mid_high_anchor": ["莱诺", "绫乃", "琉诺", "澜诺", "蕾娜"],
    "mid_anchor": ["蓝宁", "陆宁", "林娜", "蓝柠", "洛诺"],
}


@dataclass(frozen=True)
class BatchSpec:
    batch_index: int
    rows: list[dict]
    candidate_count: int
    anchor_count: int

    @property
    def names(self) -> list[str]:
        return [str(row["name"]) for row in self.rows]


@dataclass
class CacheScanResult:
    validated_rows: list[dict]
    missing_name_count: int
    unexpected_name_count: int
    failed_batch_count: int
    completed_batches: set[int]
    pending_batches: list[BatchSpec]
    signature_mismatch_batches: list[int]


@dataclass
class BatchRunResult:
    batch_index: int
    rows: list[dict]
    missing_names: list[str]
    unexpected_names: list[str]
    warnings: list[str]
    success: bool
    failed: bool
    error_message: str
    attempt_count: int
    retry_count: int
    rate_limited_count: int
    elapsed_seconds: float
    started_at: str
    ended_at: str
    api_called: bool
    cache_hit: bool


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _parse_iso_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _boolish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _reset_jsonl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _extract_two_char_names(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]{2}", text)


def _load_manual_include_names() -> list[str]:
    if not MANUAL_LISTWISE_INCLUDE_PATH.exists():
        return []
    names: list[str] = []
    seen: set[str] = set()
    for line in MANUAL_LISTWISE_INCLUDE_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        content = stripped.split("#", 1)[0]
        for name in _extract_two_char_names(content):
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def _write_manual_missing_report(missing_names: list[str]) -> None:
    lines = [
        "# Round2 Listwise Manual Include Missing",
        "",
        f"- missing_count: {len(missing_names)}",
        "",
    ]
    if missing_names:
        lines.extend(f"- {name}" for name in missing_names)
    else:
        lines.append("- none")
    LISTWISE_MANUAL_MISSING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LISTWISE_MANUAL_MISSING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    coerced_df = df.copy()
    for column in columns:
        if column in coerced_df.columns:
            coerced_df[column] = pd.to_numeric(coerced_df[column], errors="raise")
    return coerced_df


def _coerce_bool(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    coerced_df = df.copy()
    for column in columns:
        if column in coerced_df.columns:
            coerced_df[column] = coerced_df[column].apply(_boolish)
    return coerced_df


def build_name_round2_listwise_input() -> None:
    ensure_dirs()
    candidates_df = _load_csv(ROUND2_CANDIDATES_PATH).drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    full_df = _load_csv(FULL_ROUND1_SCORES_PATH).drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)

    if len(candidates_df) != 5829:
        print(f"Warning: expected round2 candidates near 5829, got {len(candidates_df)}")

    round1_rename_map = {
        "final_score": "r1_final_score",
        "risk": "r1_risk",
        "plausibility": "r1_plausibility",
        "commonness": "r1_commonness",
        "creativity": "r1_creativity",
        "phonetic": "r1_phonetic",
        "idol_fit": "r1_idol_fit",
        "foreign_name_fit": "r1_foreign_name_fit",
        "game_style_fit": "r1_game_style_fit",
        "reason": "r1_reason",
    }

    base_columns = [
        "name",
        "first_char",
        "second_char",
        "rule_score",
        "source_stage",
        "exclusion_tier",
        "round2_candidate",
    ]
    optional_base_columns = [
        "rank_full_round1",
        "sample_bucket",
        "source_sample",
        "manual_rescue_candidate",
        "prior_second_char_count",
        "already_scored",
        "first_final_category",
        "second_final_category",
        "first_effective_category",
        "second_effective_category",
        "first_name_suitability",
        "second_name_suitability",
        "first_risk",
        "second_risk",
        "first_override_source",
        "second_override_source",
        "rule_reason",
        "sum_name_suitability",
        "has_foreign_hint",
        "has_idol_hint",
        "has_game_style_hint",
        "both_good",
        "has_soft_penalty",
        "foreign_hint_hits",
        "idol_hint_hits",
        "game_style_hint_hits",
        "hint_count",
    ]

    base_available_columns = [column for column in base_columns + optional_base_columns if column in candidates_df.columns]
    round1_source_columns = [column for column in round1_rename_map if column in candidates_df.columns]
    merged_df = candidates_df.loc[:, base_available_columns + round1_source_columns].copy()
    merged_df = merged_df.rename(columns=round1_rename_map)
    merged_df["manual_included"] = False

    full_lookup = full_df.set_index("name", drop=False)
    candidate_names = set(merged_df["name"].astype(str).tolist())
    manual_include_names = _load_manual_include_names()
    manual_added_rows: list[dict] = []
    manual_missing_names: list[str] = []

    for name in manual_include_names:
        if name in candidate_names:
            continue
        if name not in full_lookup.index:
            manual_missing_names.append(name)
            continue
        source = full_lookup.loc[name]
        row: dict[str, object] = {}
        for column in base_columns + optional_base_columns:
            row[column] = source[column] if column in full_lookup.columns else ""
        for original, renamed in round1_rename_map.items():
            row[renamed] = source[original] if original in full_lookup.columns else ""
        row["manual_included"] = True
        manual_added_rows.append(row)

    if manual_added_rows:
        merged_df = pd.concat([merged_df, pd.DataFrame(manual_added_rows)], ignore_index=True, sort=False)

    merged_df = merged_df.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    numeric_columns = [
        "rule_score",
        "rank_full_round1",
        "prior_second_char_count",
        "sum_name_suitability",
        "foreign_hint_hits",
        "idol_hint_hits",
        "game_style_hint_hits",
        "hint_count",
        "r1_final_score",
        "r1_risk",
        "r1_plausibility",
        "r1_commonness",
        "r1_creativity",
        "r1_phonetic",
        "r1_idol_fit",
        "r1_foreign_name_fit",
        "r1_game_style_fit",
    ]
    bool_columns = [
        "round2_candidate",
        "manual_included",
        "manual_rescue_candidate",
        "already_scored",
        "has_foreign_hint",
        "has_idol_hint",
        "has_game_style_hint",
        "both_good",
        "has_soft_penalty",
    ]
    merged_df = _coerce_numeric(merged_df, [column for column in numeric_columns if column in merged_df.columns])
    merged_df = _coerce_bool(merged_df, [column for column in bool_columns if column in merged_df.columns])

    preferred_order = (
        base_columns
        + ["manual_included"]
        + optional_base_columns
        + list(round1_rename_map.values())
    )
    ordered_columns = [column for column in preferred_order if column in merged_df.columns]
    remaining_columns = [column for column in merged_df.columns if column not in ordered_columns]
    listwise_input_df = merged_df.loc[:, ordered_columns + remaining_columns].copy()
    LISTWISE_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    listwise_input_df.to_csv(LISTWISE_INPUT_PATH, index=False, encoding="utf-8-sig")

    _write_manual_missing_report(manual_missing_names)
    meta = {
        "created_at": _utc_now_iso(),
        "source_files": [
            ROUND2_CANDIDATES_PATH.relative_to(PROJECT_ROOT).as_posix(),
            FULL_ROUND1_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix(),
            MANUAL_LISTWISE_INCLUDE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        ],
        "input_count": int(len(listwise_input_df)),
        "expected_candidate_count": 5829,
        "original_round2_candidate_count": int(len(candidates_df)),
        "manual_include_count": int(len(manual_include_names)),
        "manual_include_added_count": int(len(manual_added_rows)),
        "manual_include_missing_count": int(len(manual_missing_names)),
        "final_input_count": int(len(listwise_input_df)),
        "batch_planning_config": {
            "repeats": DEFAULT_LISTWISE_REPEATS,
            "candidates_per_batch": DEFAULT_CANDIDATES_PER_BATCH,
            "anchors_per_batch": DEFAULT_ANCHORS_PER_BATCH,
            "seed": DEFAULT_LISTWISE_SEED,
        },
        "expected_api_calls": int(ceil(len(listwise_input_df) * DEFAULT_LISTWISE_REPEATS / DEFAULT_CANDIDATES_PER_BATCH)),
        "prompt_hash": _hash_text(build_round2_listwise_system_prompt()),
        "prompt_exposes_round1_scores": False,
    }
    _write_json(LISTWISE_INPUT_META_PATH, meta)

    print(f"Listwise input count: {len(listwise_input_df)}")
    print(f"Manual include requested: {len(manual_include_names)}")
    print(f"Manual include added: {len(manual_added_rows)}")
    print(f"Manual include missing: {len(manual_missing_names)}")
    print(f"Expected listwise batches (default plan): {meta['expected_api_calls']}")
    print(f"Saved {LISTWISE_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_INPUT_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_MANUAL_MISSING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _pick_anchor_names(
    anchor_type: str,
    full_df: pd.DataFrame,
    seen: set[str],
    *,
    target_size: int = TARGET_ANCHORS_PER_TYPE,
) -> list[str]:
    selected: list[str] = []

    def add_name(name: str) -> None:
        if name and name not in seen and name in set(full_df["name"].astype(str).tolist()):
            seen.add(name)
            selected.append(name)

    for suggestion in ANCHOR_SUGGESTIONS.get(anchor_type, []):
        add_name(suggestion)
        if len(selected) >= target_size:
            return selected

    sorted_df = full_df.copy()
    if anchor_type == "strong_anchor":
        sorted_df = sorted_df.sort_values(["final_score", "risk", "phonetic"], ascending=[False, True, False])
        mask = (sorted_df["final_score"] >= 80) & (sorted_df["risk"] <= 3)
    elif anchor_type == "mid_high_anchor":
        sorted_df = sorted_df.sort_values(["final_score", "risk"], ascending=[False, True])
        mask = (sorted_df["final_score"] >= 70) & (sorted_df["final_score"] < 85) & (sorted_df["risk"] <= 4)
    elif anchor_type == "mid_anchor":
        sorted_df = sorted_df.sort_values(["final_score", "risk"], ascending=[False, True])
        mask = (sorted_df["final_score"] >= 55) & (sorted_df["final_score"] < 70) & (sorted_df["risk"] <= 5)
    elif anchor_type == "weak_anchor":
        sorted_df = sorted_df.sort_values(["final_score", "risk"], ascending=[True, True])
        mask = (sorted_df["final_score"] >= 45) & (sorted_df["final_score"] <= 55) & (sorted_df["risk"] <= 6)
    else:
        sorted_df = sorted_df.sort_values(["risk", "final_score"], ascending=[False, True])
        mask = (sorted_df["final_score"] <= 10) | (sorted_df["risk"] >= 8)

    for name in sorted_df.loc[mask, "name"].astype(str).tolist():
        add_name(name)
        if len(selected) >= target_size:
            return selected

    for name in sorted_df["name"].astype(str).tolist():
        add_name(name)
        if len(selected) >= target_size:
            return selected

    if len(selected) < target_size:
        raise ValueError(f"Unable to build enough anchors for {anchor_type}: got {len(selected)}, need {target_size}")
    return selected


def _build_anchor_pools(full_df: pd.DataFrame) -> pd.DataFrame:
    score_df = full_df.copy()
    score_df = _coerce_numeric(score_df, ["final_score", "risk", "phonetic"])
    seen: set[str] = set()
    rows: list[dict] = []
    full_lookup = score_df.set_index("name", drop=False)

    for anchor_type in ANCHOR_TYPE_ORDER:
        for name in _pick_anchor_names(anchor_type, score_df, seen):
            source = full_lookup.loc[name]
            rows.append(
                {
                    "name": name,
                    "anchor_type": anchor_type,
                    "r1_final_score": float(source["final_score"]),
                    "r1_risk": float(source["risk"]),
                    "reason": str(source.get("reason", "")),
                }
            )

    anchors_df = pd.DataFrame(rows)
    LISTWISE_ANCHORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    anchors_df.to_csv(LISTWISE_ANCHORS_PATH, index=False, encoding="utf-8-sig")
    return anchors_df


def _assign_candidate_repeats(
    candidate_names: list[str],
    *,
    repeats: int,
    candidates_per_batch: int,
    seed: int,
) -> dict[int, list[dict]]:
    total_batches = int(ceil(len(candidate_names) * repeats / candidates_per_batch))
    batch_rows: dict[int, list[dict]] = {batch_id: [] for batch_id in range(1, total_batches + 1)}
    seen_batches_by_name: dict[str, set[int]] = {name: set() for name in candidate_names}
    batch_loads: dict[int, int] = {batch_id: 0 for batch_id in range(1, total_batches + 1)}
    rng = random.Random(seed)

    for repeat_index in range(1, repeats + 1):
        shuffled_names = candidate_names[:]
        rng.shuffle(shuffled_names)
        for ordinal, name in enumerate(shuffled_names):
            candidate_batch_ids = [batch_id for batch_id in batch_rows if batch_id not in seen_batches_by_name[name]]
            candidate_batch_ids.sort(key=lambda batch_id: (batch_loads[batch_id], (batch_id + ordinal + repeat_index) % total_batches))
            chosen_batch = candidate_batch_ids[0]
            batch_rows[chosen_batch].append(
                {
                    "name": name,
                    "is_anchor": False,
                    "anchor_type": "",
                    "repeat_index": repeat_index,
                    "source": "candidate",
                }
            )
            batch_loads[chosen_batch] += 1
            seen_batches_by_name[name].add(chosen_batch)

    return batch_rows


def _select_anchor_for_batch(
    anchor_type: str,
    anchor_names: list[str],
    batch_id: int,
    disallowed_names: set[str],
) -> str:
    if not anchor_names:
        raise ValueError(f"No anchors available for {anchor_type}")
    start_index = (batch_id - 1) % len(anchor_names)
    for offset in range(len(anchor_names)):
        name = anchor_names[(start_index + offset) % len(anchor_names)]
        if name not in disallowed_names:
            return name
    raise ValueError(f"Unable to pick a non-duplicate {anchor_type} for batch {batch_id}")


def build_name_round2_listwise_batches(
    *,
    repeats: int = DEFAULT_LISTWISE_REPEATS,
    candidates_per_batch: int = DEFAULT_CANDIDATES_PER_BATCH,
    anchors_per_batch: int = DEFAULT_ANCHORS_PER_BATCH,
    seed: int = DEFAULT_LISTWISE_SEED,
) -> None:
    ensure_dirs()
    if not LISTWISE_INPUT_PATH.exists():
        raise FileNotFoundError(
            "Missing listwise input. Run `python -m src.main build-name-round2-listwise-input` first."
        )
    if anchors_per_batch != len(ANCHOR_TYPE_ORDER):
        raise ValueError(f"anchors_per_batch must be {len(ANCHOR_TYPE_ORDER)} to cover all anchor types")
    if repeats < 1 or candidates_per_batch < 1:
        raise ValueError("repeats and candidates_per_batch must be >= 1")

    input_df = _load_csv(LISTWISE_INPUT_PATH)
    full_df = _load_csv(FULL_ROUND1_SCORES_PATH)
    anchors_df = _build_anchor_pools(full_df)
    anchors_by_type = {
        anchor_type: anchors_df.loc[anchors_df["anchor_type"] == anchor_type, "name"].astype(str).tolist()
        for anchor_type in ANCHOR_TYPE_ORDER
    }

    candidate_names = input_df["name"].astype(str).tolist()
    candidate_rows_by_batch = _assign_candidate_repeats(
        candidate_names,
        repeats=repeats,
        candidates_per_batch=candidates_per_batch,
        seed=seed,
    )
    total_batches = len(candidate_rows_by_batch)

    batch_plan_rows: list[dict] = []
    for batch_id in range(1, total_batches + 1):
        candidate_rows = candidate_rows_by_batch[batch_id]
        disallowed_names = {row["name"] for row in candidate_rows}
        anchor_rows: list[dict] = []
        for anchor_type in ANCHOR_TYPE_ORDER:
            anchor_name = _select_anchor_for_batch(anchor_type, anchors_by_type[anchor_type], batch_id, disallowed_names)
            anchor_rows.append(
                {
                    "name": anchor_name,
                    "is_anchor": True,
                    "anchor_type": anchor_type,
                    "repeat_index": 0,
                    "source": "anchor",
                }
            )
            disallowed_names.add(anchor_name)

        combined_rows = candidate_rows + anchor_rows
        random.Random(seed + batch_id * 7919).shuffle(combined_rows)
        for position, row in enumerate(combined_rows, start=1):
            batch_plan_rows.append(
                {
                    "batch_id": batch_id,
                    "position": position,
                    "name": row["name"],
                    "is_anchor": row["is_anchor"],
                    "anchor_type": row["anchor_type"] or "",
                    "repeat_index": row["repeat_index"],
                    "source": row["source"],
                }
            )

    batch_plan_df = pd.DataFrame(batch_plan_rows).sort_values(["batch_id", "position"]).reset_index(drop=True)
    LISTWISE_BATCH_PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch_plan_df.to_csv(LISTWISE_BATCH_PLAN_PATH, index=False, encoding="utf-8-sig")

    batch_meta = {
        "created_at": _utc_now_iso(),
        "candidate_count": int(len(candidate_names)),
        "repeats": int(repeats),
        "candidates_per_batch": int(candidates_per_batch),
        "anchors_per_batch": int(anchors_per_batch),
        "total_batches": int(total_batches),
        "expected_api_calls": int(total_batches),
        "seed": int(seed),
        "anchor_policy": "each batch uses 1 strong + 1 mid_high + 1 mid + 1 weak + 1 bad anchor",
        "anchor_counts": {anchor_type: int(len(names)) for anchor_type, names in anchors_by_type.items()},
        "anchor_names": anchors_by_type,
        "prompt_hash": _hash_text(build_round2_listwise_system_prompt()),
        "prompt_exposes_round1_scores": False,
    }
    _write_json(LISTWISE_BATCH_META_PATH, batch_meta)

    print(f"Listwise candidate count: {len(candidate_names)}")
    print(f"Repeats: {repeats}")
    print(f"Candidates per batch: {candidates_per_batch}")
    print(f"Anchors per batch: {anchors_per_batch}")
    print(f"Total batches: {total_batches}")
    print(f"Expected API calls: {total_batches}")
    print(f"Saved {LISTWISE_ANCHORS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_BATCH_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_BATCH_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _prompt_leak_check(system_prompt: str, user_prompt: str) -> tuple[bool, list[str]]:
    text = f"{system_prompt}\n{user_prompt}"
    hits = [term for term in PROMPT_LEAK_TERMS if term in text]
    if '"risk":' in text:
        hits.append('"risk":')
    deduped: list[str] = []
    for hit in hits:
        if hit not in deduped:
            deduped.append(hit)
    return len(deduped) == 0, deduped


def _load_batch_artifacts() -> tuple[pd.DataFrame, dict]:
    if not LISTWISE_BATCH_PLAN_PATH.exists() or not LISTWISE_BATCH_META_PATH.exists():
        raise FileNotFoundError(
            "Missing listwise batch artifacts. Run `python -m src.main build-name-round2-listwise-batches` first."
        )
    return _load_csv(LISTWISE_BATCH_PLAN_PATH), _load_json(LISTWISE_BATCH_META_PATH)


def _build_batch_specs(batch_plan_df: pd.DataFrame) -> list[BatchSpec]:
    specs: list[BatchSpec] = []
    for batch_id, group in batch_plan_df.groupby("batch_id", sort=True):
        ordered = group.sort_values("position").reset_index(drop=True)
        rows = ordered.to_dict(orient="records")
        specs.append(
            BatchSpec(
                batch_index=int(batch_id),
                rows=rows,
                candidate_count=int((~ordered["is_anchor"].apply(_boolish)).sum()),
                anchor_count=int(ordered["is_anchor"].apply(_boolish).sum()),
            )
        )
    return specs


def _hash_batch_rows(rows: list[dict]) -> str:
    normalized_rows = [
        {
            "position": int(row["position"]),
            "name": str(row["name"]),
            "is_anchor": _boolish(row["is_anchor"]),
            "anchor_type": str(row.get("anchor_type", "") or ""),
            "repeat_index": int(row.get("repeat_index", 0) or 0),
            "source": str(row.get("source", "") or ""),
        }
        for row in rows
    ]
    return _hash_text(json.dumps(normalized_rows, ensure_ascii=False, sort_keys=True))


def _batch_path(batch_index: int) -> Path:
    return LISTWISE_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _preserve_incompatible_batch(batch_path: Path) -> None:
    if not batch_path.exists():
        return
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = batch_path.with_name(f"{batch_path.stem}.incompatible_{suffix}{batch_path.suffix}")
    if not backup_path.exists():
        batch_path.rename(backup_path)


def _load_batch_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_batch_payload(
    batch_path: Path,
    batch: BatchSpec,
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
    prompt_hash: str,
) -> dict:
    payload = {
        "batch_index": batch.batch_index,
        "batch_rows": batch.rows,
        "batch_row_hash": _hash_batch_rows(batch.rows),
        "model": response_payload["model"],
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "created_at": _utc_now_iso(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _compatible_batch(batch_payload: dict, batch: BatchSpec, prompt_hash: str) -> bool:
    return (
        isinstance(batch_payload.get("batch_rows"), list)
        and batch_payload.get("batch_row_hash") == _hash_batch_rows(batch.rows)
        and batch_payload.get("prompt_hash") == prompt_hash
    )


def _build_prompt_items(batch: BatchSpec) -> list[dict]:
    return [
        {
            "name": str(row["name"]),
            "is_anchor": _boolish(row["is_anchor"]),
            "anchor_type": str(row["anchor_type"]) if _boolish(row["is_anchor"]) and row.get("anchor_type") else None,
        }
        for row in batch.rows
    ]


def _validate_payload(batch: BatchSpec, response_json: dict) -> tuple[list[dict], list[str], list[str], list[str]]:
    items, warnings, missing_names, unexpected_names = validate_round2_listwise_batch_response(
        batch_index=batch.batch_index,
        batch_names=batch.names,
        response_json=response_json,
    )
    item_map = {item["name"]: item for item in items}
    merged_rows: list[dict] = []
    for row in batch.rows:
        name = str(row["name"])
        if name not in item_map:
            continue
        merged_row = {
            "batch_id": batch.batch_index,
            "position": int(row["position"]),
            "name": name,
            "is_anchor": _boolish(row["is_anchor"]),
            "anchor_type": str(row.get("anchor_type", "") or ""),
            "repeat_index": int(row.get("repeat_index", 0) or 0),
            "source": str(row.get("source", "") or ""),
        }
        merged_row.update(item_map[name])
        merged_rows.append(merged_row)
    return merged_rows, warnings, missing_names, unexpected_names


def _save_missing_names(batch: BatchSpec, missing_names: list[str]) -> None:
    for missing_name in missing_names:
        _append_jsonl(
            LISTWISE_MISSING_PATH,
            {
                "run_label": "round2_listwise",
                "batch_index": batch.batch_index,
                "name": missing_name,
                "warning": f"Missing listwise item for name: {missing_name}",
            },
        )


def _save_failed_batch(batch: BatchSpec, error_message: str, *, run_id: str | None = None) -> None:
    payload = {
        "run_label": "round2_listwise",
        "batch_index": batch.batch_index,
        "names": batch.names,
        "error": error_message,
    }
    if run_id is not None:
        payload["run_id"] = run_id
    _append_jsonl(LISTWISE_FAILED_PATH, payload)


def _append_timing(payload: dict) -> None:
    _append_jsonl(LISTWISE_BATCH_DIR / "timing.jsonl", payload)


def _scan_existing_batches(
    batches: list[BatchSpec],
    prompt_hash: str,
    *,
    record_cache_hits: bool,
    run_id: str | None,
    concurrency: int,
    parallel: bool,
) -> CacheScanResult:
    validated_rows: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    pending_batches: list[BatchSpec] = []
    signature_mismatch_batches: list[int] = []

    for batch in batches:
        batch_path = _batch_path(batch.batch_index)
        if not batch_path.exists():
            pending_batches.append(batch)
            continue

        started_at = _utc_now_iso()
        timer_start = time.perf_counter()
        try:
            payload = _load_batch_payload(batch_path)
            if not _compatible_batch(payload, batch, prompt_hash):
                signature_mismatch_batches.append(batch.batch_index)
                pending_batches.append(batch)
                continue

            rows, warnings, missing_names, unexpected_names = _validate_payload(batch, payload.get("response_json", {}))
            for warning in warnings:
                print(f"Warning: {warning}")
            missing_name_count += len(missing_names)
            unexpected_name_count += len(unexpected_names)
            if missing_names:
                pending_batches.append(batch)
                continue
            validated_rows.extend(rows)
            completed_batches.add(batch.batch_index)

            if record_cache_hits:
                _append_timing(
                    {
                        "run_id": run_id,
                        "batch_id": batch.batch_index,
                        "input_count": len(batch.rows),
                        "candidate_count": batch.candidate_count,
                        "anchor_count": batch.anchor_count,
                        "cache_hit": True,
                        "api_called": False,
                        "parallel": parallel,
                        "concurrency": concurrency,
                        "attempt_count": 0,
                        "retry_count": 0,
                        "rate_limited": False,
                        "rate_limited_count": 0,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                        "success": True,
                        "missing_count": len(missing_names),
                        "extra_count": len(unexpected_names),
                        "failed": False,
                    }
                )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            pending_batches.append(batch)
            if record_cache_hits:
                _save_failed_batch(batch, str(exc), run_id=run_id)
                _append_timing(
                    {
                        "run_id": run_id,
                        "batch_id": batch.batch_index,
                        "input_count": len(batch.rows),
                        "candidate_count": batch.candidate_count,
                        "anchor_count": batch.anchor_count,
                        "cache_hit": True,
                        "api_called": False,
                        "parallel": parallel,
                        "concurrency": concurrency,
                        "attempt_count": 0,
                        "retry_count": 0,
                        "rate_limited": False,
                        "rate_limited_count": 0,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )

    return CacheScanResult(
        validated_rows=validated_rows,
        missing_name_count=missing_name_count,
        unexpected_name_count=unexpected_name_count,
        failed_batch_count=failed_batch_count,
        completed_batches=completed_batches,
        pending_batches=pending_batches,
        signature_mismatch_batches=signature_mismatch_batches,
    )


def _write_outputs(validated_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "batch_id",
        "position",
        "name",
        "is_anchor",
        "anchor_type",
        "repeat_index",
        "source",
        "tier",
        "within_tier_rank",
        "relative_comment",
        "above_anchor_types",
        "below_anchor_types",
        "risk_note",
    ]
    if validated_rows:
        raw_df = pd.DataFrame(validated_rows)
        raw_df = raw_df.loc[:, [column for column in columns if column in raw_df.columns]]
        raw_df["batch_id"] = pd.to_numeric(raw_df["batch_id"], errors="raise")
        raw_df["position"] = pd.to_numeric(raw_df["position"], errors="raise")
        raw_df["repeat_index"] = pd.to_numeric(raw_df["repeat_index"], errors="raise")
        raw_df["within_tier_rank"] = pd.to_numeric(raw_df["within_tier_rank"], errors="raise")
        raw_df["is_anchor"] = raw_df["is_anchor"].apply(_boolish)
        for column in ("above_anchor_types", "below_anchor_types"):
            if column in raw_df.columns:
                raw_df[column] = raw_df[column].apply(
                    lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else str(value)
                )
        raw_df = raw_df.sort_values(["batch_id", "position", "name"]).reset_index(drop=True)
    else:
        raw_df = pd.DataFrame(columns=columns)

    LISTWISE_RAW_ITEMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(LISTWISE_RAW_ITEMS_PATH, index=False, encoding="utf-8-sig")
    raw_df.to_csv(LISTWISE_PARTIAL_PATH, index=False, encoding="utf-8-sig")
    return raw_df, raw_df.copy()


def _latest_run_summary() -> dict | None:
    records = [record for record in _load_jsonl(LISTWISE_BATCH_DIR / "timing.jsonl") if record.get("run_id")]
    if not records:
        return None
    latest_run_id = max(record["run_id"] for record in records)
    latest_records = [record for record in records if record.get("run_id") == latest_run_id]
    if not latest_records:
        return None

    api_records = [record for record in latest_records if record.get("api_called")]
    success_api_records = [record for record in api_records if record.get("success") and not record.get("failed")]
    started = [_parse_iso_timestamp(record["started_at"]) for record in latest_records if record.get("started_at")]
    ended = [_parse_iso_timestamp(record["ended_at"]) for record in latest_records if record.get("ended_at")]
    started = [item for item in started if item is not None]
    ended = [item for item in ended if item is not None]
    wall_clock_seconds = (max(ended) - min(started)).total_seconds() if started and ended else None
    throughput_batches_per_min = (
        len(success_api_records) / wall_clock_seconds * 60.0 if wall_clock_seconds and wall_clock_seconds > 0 else None
    )
    throughput_items_per_min = (
        sum(int(record.get("input_count", 0)) for record in success_api_records) / wall_clock_seconds * 60.0
        if wall_clock_seconds and wall_clock_seconds > 0
        else None
    )
    return {
        "run_id": latest_run_id,
        "new_api_batch_count": len(success_api_records),
        "failed_batch_count": sum(1 for record in latest_records if record.get("failed")),
        "cache_hit_count": sum(1 for record in latest_records if record.get("cache_hit")),
        "rate_limited_count": sum(int(record.get("rate_limited_count", 0)) for record in latest_records),
        "retry_count": sum(int(record.get("retry_count", 0)) for record in latest_records),
        "wall_clock_seconds": wall_clock_seconds,
        "throughput_batches_per_min": throughput_batches_per_min,
        "throughput_items_per_min": throughput_items_per_min,
        "parallel": any(bool(record.get("parallel")) for record in latest_records),
        "concurrency": max(int(record.get("concurrency", 1) or 1) for record in latest_records),
    }


def _timing_stats() -> tuple[float | None, float | None, float | None]:
    elapsed = [
        float(record["elapsed_seconds"])
        for record in _load_jsonl(LISTWISE_BATCH_DIR / "timing.jsonl")
        if record.get("api_called") and record.get("success") and not record.get("failed")
    ]
    if not elapsed:
        return None, None, None
    ordered = sorted(elapsed)
    p90_index = max(0, ceil(len(ordered) * 0.9) - 1)
    return float(statistics.mean(ordered)), float(statistics.median(ordered)), float(ordered[p90_index])


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.2f} s"
    if seconds < 3600:
        return f"{seconds / 60:.2f} min"
    return f"{seconds / 3600:.2f} h"


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _write_timing_report(
    meta: dict,
    *,
    completed_batch_count: int,
    completed_item_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
    failed_batch_count: int,
    signature_mismatch_count: int,
    leak_check_status: str,
) -> dict:
    total_batches = int(meta.get("total_batches", 0))
    remaining_batches = max(total_batches - completed_batch_count, 0)
    avg_seconds, median_seconds, p90_seconds = _timing_stats()
    latest_run = _latest_run_summary()
    throughput_batches_per_min = latest_run["throughput_batches_per_min"] if latest_run else None
    estimated_remaining_seconds = (
        remaining_batches / throughput_batches_per_min * 60.0
        if throughput_batches_per_min and throughput_batches_per_min > 0
        else (avg_seconds * remaining_batches if avg_seconds is not None else None)
    )

    lines = [
        "# Round2 Listwise Timing Report",
        "",
        f"- listwise candidate total: {meta.get('candidate_count', 0)}",
        f"- repeats: {meta.get('repeats', 0)}",
        f"- total batches: {total_batches}",
        f"- completed batches: {completed_batch_count}",
        f"- remaining batches: {remaining_batches}",
        f"- completed raw items: {completed_item_count}",
        f"- failed batches in latest scan/run: {failed_batch_count}",
        f"- missing items in latest scan/run: {missing_name_count}",
        f"- input-outside items in latest scan/run: {unexpected_name_count}",
        f"- signature mismatch batches: {signature_mismatch_count}",
        f"- prompt leak check: {leak_check_status}",
        "",
        "## Latest Run",
        "",
        f"- latest run id: {latest_run['run_id'] if latest_run else 'n/a'}",
        f"- latest concurrency: {latest_run['concurrency'] if latest_run else 'n/a'}",
        f"- latest wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'] if latest_run else None)}",
        f"- latest 429 count: {latest_run['rate_limited_count'] if latest_run else 0}",
        f"- latest retry count: {latest_run['retry_count'] if latest_run else 0}",
        f"- latest batches/min: {_format_rate(latest_run['throughput_batches_per_min'] if latest_run else None)}",
        f"- latest raw-items/min: {_format_rate(latest_run['throughput_items_per_min'] if latest_run else None)}",
        "",
        "## Batch Timing",
        "",
        f"- average API batch time: {_format_duration(avg_seconds)}",
        f"- median API batch time: {_format_duration(median_seconds)}",
        f"- p90 API batch time: {_format_duration(p90_seconds)}",
        f"- estimated remaining time: {_format_duration(estimated_remaining_seconds)}",
        "",
        "## Limitation",
        "",
        LISTWISE_LIMITATION_NOTE,
        "",
    ]
    LISTWISE_TIMING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LISTWISE_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return {
        "average_seconds": avg_seconds,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "estimated_remaining_seconds": estimated_remaining_seconds,
        "latest_run": latest_run,
    }


def _write_execution_plan(
    meta: dict,
    *,
    concurrency: int,
    serial: bool,
    pending_batches: list[BatchSpec],
    leak_check_status: str,
) -> None:
    preview = ", ".join(str(batch.batch_index) for batch in pending_batches[:10]) or "none"
    lines = [
        "# Round2 Listwise Execution Plan",
        "",
        f"- created_at: {meta.get('created_at', '')}",
        f"- listwise candidate count: {meta.get('candidate_count', 0)}",
        f"- repeats: {meta.get('repeats', 0)}",
        f"- candidates per batch: {meta.get('candidates_per_batch', 0)}",
        f"- anchors per batch: {meta.get('anchors_per_batch', 0)}",
        f"- total batch: {meta.get('total_batches', 0)}",
        f"- expected api calls: {meta.get('expected_api_calls', 0)}",
        f"- cache dir: {LISTWISE_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        f"- mode: {'serial' if serial else 'parallel'}",
        f"- concurrency: {1 if serial else concurrency}",
        f"- recommended concurrency: {LISTWISE_RECOMMENDED_CONCURRENCY}",
        f"- prompt leak check: {leak_check_status}",
        "- prompt_exposes_round1_scores=false",
        f"- next pending batch ids: {preview}",
        "",
        "## Commands",
        "",
        "- `python -m src.main build-name-round2-listwise-input`",
        "- `python -m src.main build-name-round2-listwise-batches --repeats 2 --candidates-per-batch 15 --anchors-per-batch 5 --seed 42`",
        "- `python -m src.main score-names-round2-listwise --dry-run --concurrency 5 --max-new-batches 5`",
        "- `python -m src.main score-names-round2-listwise --status`",
        "- `python -m src.main score-names-round2-listwise --concurrency 5 --max-new-batches 50`",
        "",
        "## Resume",
        "",
        "- Compatible cached batches are reused automatically.",
        "- `--max-new-batches N` only limits new API batches and does not count cache hits.",
        "- Failed or missing batches can be retried safely on the next run.",
        "- Existing successful current-signature batches are never re-called unless their cache is absent or incompatible.",
        "",
        "## Risks",
        "",
        "- This is a new anchored listwise mode and does not replace pointwise Round2.",
        "- Codex should not call the real listwise API in this stage; only the user should run live batch commands.",
        "- Do not use `--overwrite`; resume from cache instead.",
        "",
        "## Limitation",
        "",
        LISTWISE_LIMITATION_NOTE,
        "",
    ]
    LISTWISE_EXECUTION_PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    LISTWISE_EXECUTION_PLAN_PATH.write_text("\n".join(lines), encoding="utf-8")


def _record_batch_timing(
    *,
    run_id: str,
    batch: BatchSpec,
    result: BatchRunResult,
    concurrency: int,
    parallel: bool,
) -> None:
    _append_timing(
        {
            "run_id": run_id,
            "batch_id": batch.batch_index,
            "input_count": len(batch.rows),
            "candidate_count": batch.candidate_count,
            "anchor_count": batch.anchor_count,
            "cache_hit": result.cache_hit,
            "api_called": result.api_called,
            "parallel": parallel,
            "concurrency": concurrency,
            "attempt_count": result.attempt_count,
            "retry_count": result.retry_count,
            "rate_limited": result.rate_limited_count > 0,
            "rate_limited_count": result.rate_limited_count,
            "started_at": result.started_at,
            "ended_at": result.ended_at,
            "elapsed_seconds": round(result.elapsed_seconds, 4),
            "success": result.success,
            "missing_count": len(result.missing_names),
            "extra_count": len(result.unexpected_names),
            "failed": result.failed,
        }
    )


def _backoff_seconds(attempt_count: int) -> float:
    jitter = random.uniform(0.0, FULL_ROUND1_REQUEST_JITTER_SECONDS)
    return min(FULL_ROUND1_RETRY_MAX_SECONDS, FULL_ROUND1_RETRY_BASE_SECONDS * (2 ** max(0, attempt_count - 1))) + jitter


def _build_failure_result(
    batch: BatchSpec,
    error_message: str,
    *,
    attempt_count: int,
    retry_count: int,
    rate_limited_count: int,
    started_at: str,
    timer_start: float,
) -> BatchRunResult:
    return BatchRunResult(
        batch_index=batch.batch_index,
        rows=[],
        missing_names=[],
        unexpected_names=[],
        warnings=[],
        success=False,
        failed=True,
        error_message=error_message,
        attempt_count=attempt_count,
        retry_count=retry_count,
        rate_limited_count=rate_limited_count,
        elapsed_seconds=time.perf_counter() - timer_start,
        started_at=started_at,
        ended_at=_utc_now_iso(),
        api_called=attempt_count > 0,
        cache_hit=False,
    )


def _run_single_batch_serial(batch: BatchSpec, system_prompt: str, prompt_hash: str) -> BatchRunResult:
    started_at = _utc_now_iso()
    timer_start = time.perf_counter()
    user_prompt = build_round2_listwise_user_prompt(_build_prompt_items(batch))
    attempt_count = 0
    retry_count = 0
    rate_limited_count = 0

    while attempt_count < FULL_ROUND1_MAX_RETRIES:
        attempt_count += 1
        try:
            batch_path = _batch_path(batch.batch_index)
            if batch_path.exists():
                payload = _load_batch_payload(batch_path)
                if _compatible_batch(payload, batch, prompt_hash):
                    rows, warnings, missing_names, unexpected_names = _validate_payload(batch, payload.get("response_json", {}))
                    if missing_names:
                        _preserve_incompatible_batch(batch_path)
                    else:
                        return BatchRunResult(
                            batch_index=batch.batch_index,
                            rows=rows,
                            missing_names=missing_names,
                            unexpected_names=unexpected_names,
                            warnings=warnings,
                            success=True,
                            failed=False,
                            error_message="",
                            attempt_count=attempt_count,
                            retry_count=retry_count,
                            rate_limited_count=rate_limited_count,
                            elapsed_seconds=time.perf_counter() - timer_start,
                            started_at=started_at,
                            ended_at=_utc_now_iso(),
                            api_called=False,
                            cache_hit=True,
                        )
                _preserve_incompatible_batch(batch_path)

            response_payload = call_deepseek_json_once(system_prompt, user_prompt)
            payload = _save_batch_payload(batch_path, batch, system_prompt, user_prompt, response_payload, prompt_hash)
            rows, warnings, missing_names, unexpected_names = _validate_payload(batch, payload.get("response_json", {}))
            return BatchRunResult(
                batch_index=batch.batch_index,
                rows=rows,
                missing_names=missing_names,
                unexpected_names=unexpected_names,
                warnings=warnings,
                success=True,
                failed=False,
                error_message="",
                attempt_count=attempt_count,
                retry_count=retry_count,
                rate_limited_count=rate_limited_count,
                elapsed_seconds=time.perf_counter() - timer_start,
                started_at=started_at,
                ended_at=_utc_now_iso(),
                api_called=True,
                cache_hit=False,
            )
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            if isinstance(exc, DeepSeekClientError) and exc.rate_limited:
                rate_limited_count += 1
            should_retry = (
                (isinstance(exc, DeepSeekClientError) and exc.retriable)
                or isinstance(exc, OSError)
            ) and attempt_count < FULL_ROUND1_MAX_RETRIES
            if should_retry:
                retry_count += 1
                time.sleep(_backoff_seconds(attempt_count))
                continue
            return _build_failure_result(
                batch,
                str(exc),
                attempt_count=attempt_count,
                retry_count=retry_count,
                rate_limited_count=rate_limited_count,
                started_at=started_at,
                timer_start=timer_start,
            )

    return _build_failure_result(
        batch,
        "Exceeded retry budget without a terminal result.",
        attempt_count=attempt_count,
        retry_count=retry_count,
        rate_limited_count=rate_limited_count,
        started_at=started_at,
        timer_start=timer_start,
    )


async def _run_single_batch_async(
    batch: BatchSpec,
    system_prompt: str,
    prompt_hash: str,
    *,
    semaphore: asyncio.Semaphore,
) -> BatchRunResult:
    started_at = _utc_now_iso()
    timer_start = time.perf_counter()
    user_prompt = build_round2_listwise_user_prompt(_build_prompt_items(batch))
    attempt_count = 0
    retry_count = 0
    rate_limited_count = 0

    async with semaphore:
        while attempt_count < FULL_ROUND1_MAX_RETRIES:
            attempt_count += 1
            try:
                batch_path = _batch_path(batch.batch_index)
                if batch_path.exists():
                    payload = _load_batch_payload(batch_path)
                    if _compatible_batch(payload, batch, prompt_hash):
                        rows, warnings, missing_names, unexpected_names = _validate_payload(
                            batch,
                            payload.get("response_json", {}),
                        )
                        if missing_names:
                            _preserve_incompatible_batch(batch_path)
                        else:
                            return BatchRunResult(
                                batch_index=batch.batch_index,
                                rows=rows,
                                missing_names=missing_names,
                                unexpected_names=unexpected_names,
                                warnings=warnings,
                                success=True,
                                failed=False,
                                error_message="",
                                attempt_count=attempt_count,
                                retry_count=retry_count,
                                rate_limited_count=rate_limited_count,
                                elapsed_seconds=time.perf_counter() - timer_start,
                                started_at=started_at,
                                ended_at=_utc_now_iso(),
                                api_called=False,
                                cache_hit=True,
                            )
                    _preserve_incompatible_batch(batch_path)

                response_payload = await call_deepseek_json_async(system_prompt, user_prompt)
                payload = _save_batch_payload(batch_path, batch, system_prompt, user_prompt, response_payload, prompt_hash)
                rows, warnings, missing_names, unexpected_names = _validate_payload(batch, payload.get("response_json", {}))
                return BatchRunResult(
                    batch_index=batch.batch_index,
                    rows=rows,
                    missing_names=missing_names,
                    unexpected_names=unexpected_names,
                    warnings=warnings,
                    success=True,
                    failed=False,
                    error_message="",
                    attempt_count=attempt_count,
                    retry_count=retry_count,
                    rate_limited_count=rate_limited_count,
                    elapsed_seconds=time.perf_counter() - timer_start,
                    started_at=started_at,
                    ended_at=_utc_now_iso(),
                    api_called=True,
                    cache_hit=False,
                )
            except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
                if isinstance(exc, DeepSeekClientError) and exc.rate_limited:
                    rate_limited_count += 1
                should_retry = (
                    (isinstance(exc, DeepSeekClientError) and exc.retriable)
                    or isinstance(exc, OSError)
                ) and attempt_count < FULL_ROUND1_MAX_RETRIES
                if should_retry:
                    retry_count += 1
                    await asyncio.sleep(_backoff_seconds(attempt_count))
                    continue
                return _build_failure_result(
                    batch,
                    str(exc),
                    attempt_count=attempt_count,
                    retry_count=retry_count,
                    rate_limited_count=rate_limited_count,
                    started_at=started_at,
                    timer_start=timer_start,
                )

    return _build_failure_result(
        batch,
        "Exceeded retry budget without a terminal result.",
        attempt_count=attempt_count,
        retry_count=retry_count,
        rate_limited_count=rate_limited_count,
        started_at=started_at,
        timer_start=timer_start,
    )


async def _run_parallel_batches(
    target_batches: list[BatchSpec],
    system_prompt: str,
    prompt_hash: str,
    *,
    concurrency: int,
) -> list[BatchRunResult]:
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(_run_single_batch_async(batch, system_prompt, prompt_hash, semaphore=semaphore))
        for batch in target_batches
    ]
    return await asyncio.gather(*tasks)


def _select_batches_for_run(pending_batches: list[BatchSpec], max_new_batches: int | None) -> list[BatchSpec]:
    if max_new_batches is None:
        return pending_batches
    return pending_batches[: max(0, max_new_batches)]


def _rebuild_outputs_from_cache(
    *,
    batches: list[BatchSpec],
    meta: dict,
    prompt_hash: str,
    concurrency: int,
    parallel: bool,
    leak_check_status: str,
) -> tuple[CacheScanResult, pd.DataFrame, pd.DataFrame, dict]:
    scan = _scan_existing_batches(
        batches,
        prompt_hash,
        record_cache_hits=False,
        run_id=None,
        concurrency=concurrency,
        parallel=parallel,
    )
    raw_df, partial_df = _write_outputs(scan.validated_rows)
    timing_stats = _write_timing_report(
        meta,
        completed_batch_count=len(scan.completed_batches),
        completed_item_count=len(raw_df),
        missing_name_count=scan.missing_name_count,
        unexpected_name_count=scan.unexpected_name_count,
        failed_batch_count=scan.failed_batch_count,
        signature_mismatch_count=len(scan.signature_mismatch_batches),
        leak_check_status=leak_check_status,
    )
    return scan, raw_df, partial_df, timing_stats


def get_round2_listwise_status_summary() -> dict:
    batch_plan_df, meta = _load_batch_artifacts()
    batches = _build_batch_specs(batch_plan_df)
    system_prompt = build_round2_listwise_system_prompt()
    first_user_prompt = build_round2_listwise_user_prompt(_build_prompt_items(batches[0])) if batches else ""
    leak_passed, leak_hits = _prompt_leak_check(system_prompt, first_user_prompt)
    leak_check_status = "PASS" if leak_passed else f"FAIL ({', '.join(leak_hits)})"
    prompt_hash = _hash_text(system_prompt)
    scan, raw_df, _, timing_stats = _rebuild_outputs_from_cache(
        batches=batches,
        meta=meta,
        prompt_hash=prompt_hash,
        concurrency=1,
        parallel=False,
        leak_check_status=leak_check_status,
    )
    latest_run = timing_stats["latest_run"]
    return {
        "candidate_count": int(meta.get("candidate_count", 0)),
        "repeats": int(meta.get("repeats", 0)),
        "total_batches": len(batches),
        "completed_batches": len(scan.completed_batches),
        "remaining_batches": len(scan.pending_batches),
        "completed_raw_items": int(len(raw_df)),
        "failed_batches": scan.failed_batch_count,
        "missing_items": scan.missing_name_count,
        "unexpected_items": scan.unexpected_name_count,
        "signature_mismatch_batches": len(scan.signature_mismatch_batches),
        "prompt_leak_check": leak_check_status,
        "average_seconds": timing_stats["average_seconds"],
        "estimated_remaining_seconds": timing_stats["estimated_remaining_seconds"],
        "latest_run": latest_run,
    }


def score_name_round2_listwise(
    *,
    dry_run: bool = False,
    max_new_batches: int | None = None,
    status: bool = False,
    concurrency: int | None = None,
    serial: bool = False,
) -> None:
    ensure_dirs()
    LISTWISE_BATCH_DIR.mkdir(parents=True, exist_ok=True)

    batch_plan_df, meta = _load_batch_artifacts()
    batches = _build_batch_specs(batch_plan_df)
    system_prompt = build_round2_listwise_system_prompt()
    first_user_prompt = build_round2_listwise_user_prompt(_build_prompt_items(batches[0])) if batches else ""
    leak_passed, leak_hits = _prompt_leak_check(system_prompt, first_user_prompt)
    leak_check_status = "PASS" if leak_passed else f"FAIL ({', '.join(leak_hits)})"
    if not leak_passed:
        raise ValueError(f"Prompt leak check failed: {', '.join(leak_hits)}")

    prompt_hash = _hash_text(system_prompt)
    meta["prompt_hash"] = prompt_hash
    meta["prompt_exposes_round1_scores"] = False
    meta["prompt_leak_check"] = "PASS"
    _write_json(LISTWISE_BATCH_META_PATH, meta)

    resolved_concurrency = 1 if serial else max(1, int(concurrency or LISTWISE_RECOMMENDED_CONCURRENCY))
    parallel = not serial and resolved_concurrency > 1

    initial_scan = _scan_existing_batches(
        batches,
        prompt_hash,
        record_cache_hits=False,
        run_id=None,
        concurrency=resolved_concurrency,
        parallel=parallel,
    )
    target_batches = _select_batches_for_run(initial_scan.pending_batches, max_new_batches)
    _write_execution_plan(
        meta,
        concurrency=resolved_concurrency,
        serial=serial,
        pending_batches=initial_scan.pending_batches,
        leak_check_status=leak_check_status,
    )

    print(f"Listwise candidate count: {meta.get('candidate_count', 0)}")
    print(f"Repeats: {meta.get('repeats', 0)}")
    print(f"Total batch: {len(batches)}")
    print(f"Batch cache dir: {LISTWISE_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Mode: {'serial' if serial else 'parallel'}")
    print(f"Concurrency: {resolved_concurrency}")
    print(f"Prompt leak check: {leak_check_status}")

    if dry_run:
        print("Dry run only. No DeepSeek requests will be sent.")
        print(f"Pending new batches available: {len(initial_scan.pending_batches)}")
        print(f"This run would add up to: {len(target_batches)} new API batches")
        print(f"Signature mismatch batches: {len(initial_scan.signature_mismatch_batches)}")
        print(f"First pending batch ids: {[batch.batch_index for batch in initial_scan.pending_batches[:10]]}")
        print("System prompt:")
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(first_user_prompt)
        print(f"Saved {LISTWISE_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        scan, raw_df, _, timing_stats = _rebuild_outputs_from_cache(
            batches=batches,
            meta=meta,
            prompt_hash=prompt_hash,
            concurrency=resolved_concurrency,
            parallel=parallel,
            leak_check_status=leak_check_status,
        )
        latest_run = timing_stats["latest_run"]
        print("Status only. No DeepSeek requests sent.")
        print(f"Completed listwise batches: {len(scan.completed_batches)}")
        print(f"Remaining listwise batches: {len(scan.pending_batches)}")
        print(f"Completed raw items: {len(raw_df)}")
        print(f"Failed batches (latest scan): {scan.failed_batch_count}")
        print(f"Missing items (latest scan): {scan.missing_name_count}")
        print(f"Input-outside items (latest scan): {scan.unexpected_name_count}")
        print(f"Signature mismatch batches: {len(scan.signature_mismatch_batches)}")
        print(f"Prompt leak check: {leak_check_status}")
        if latest_run:
            print(f"Latest run concurrency: {latest_run['concurrency']}")
            print(f"Latest wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'])}")
        if timing_stats["average_seconds"] is not None:
            print(f"Average API batch time: {timing_stats['average_seconds']:.2f} s")
        if timing_stats["estimated_remaining_seconds"] is not None:
            print(f"ETA: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
        print("Next suggested command: python -m src.main score-names-round2-listwise --concurrency 5 --max-new-batches 50")
        print(f"Saved {LISTWISE_RAW_ITEMS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {LISTWISE_PARTIAL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {LISTWISE_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    _reset_jsonl(LISTWISE_MISSING_PATH)
    _reset_jsonl(LISTWISE_FAILED_PATH)
    run_id = _utc_now_iso()
    run_results: list[BatchRunResult] = []

    if target_batches:
        if serial or resolved_concurrency == 1:
            for batch in target_batches:
                result = _run_single_batch_serial(batch, system_prompt, prompt_hash)
                run_results.append(result)
                _record_batch_timing(run_id=run_id, batch=batch, result=result, concurrency=1, parallel=False)
                if result.success:
                    for warning in result.warnings:
                        print(f"Warning: {warning}")
                    _save_missing_names(batch, result.missing_names)
                    print(f"Scored batch: {batch.batch_index:06d}")
                else:
                    _save_failed_batch(batch, result.error_message, run_id=run_id)
                    print(f"Failed batch {batch.batch_index:06d}: {result.error_message}")
        else:
            parallel_results = asyncio.run(
                _run_parallel_batches(target_batches, system_prompt, prompt_hash, concurrency=resolved_concurrency)
            )
            ordered_results = sorted(parallel_results, key=lambda item: item.batch_index)
            result_map = {result.batch_index: result for result in ordered_results}
            for batch in target_batches:
                result = result_map[batch.batch_index]
                run_results.append(result)
                _record_batch_timing(
                    run_id=run_id,
                    batch=batch,
                    result=result,
                    concurrency=resolved_concurrency,
                    parallel=True,
                )
                if result.success:
                    for warning in result.warnings:
                        print(f"Warning: {warning}")
                    _save_missing_names(batch, result.missing_names)
                    print(f"Scored batch: {batch.batch_index:06d}")
                else:
                    _save_failed_batch(batch, result.error_message, run_id=run_id)
                    print(f"Failed batch {batch.batch_index:06d}: {result.error_message}")

    scan, raw_df, _, timing_stats = _rebuild_outputs_from_cache(
        batches=batches,
        meta=meta,
        prompt_hash=prompt_hash,
        concurrency=resolved_concurrency,
        parallel=parallel,
        leak_check_status=leak_check_status,
    )
    latest_run = timing_stats["latest_run"]
    print(f"Pending new batches before this run: {len(initial_scan.pending_batches)}")
    print(f"New API batches this run: {sum(1 for result in run_results if result.success and result.api_called)}")
    print(f"Completed listwise batches: {len(scan.completed_batches)}")
    print(f"Remaining listwise batches: {len(scan.pending_batches)}")
    print(f"Failed batches this run: {sum(1 for result in run_results if result.failed)}")
    print(f"429 count this run: {sum(result.rate_limited_count for result in run_results)}")
    print(f"Retry count this run: {sum(result.retry_count for result in run_results)}")
    print(f"Missing items: {scan.missing_name_count}")
    print(f"Input-outside items: {scan.unexpected_name_count}")
    if latest_run:
        print(f"Wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'])}")
        print(f"Batches/min: {_format_rate(latest_run['throughput_batches_per_min'])}")
        print(f"Raw-items/min: {_format_rate(latest_run['throughput_items_per_min'])}")
    print(f"Saved {LISTWISE_RAW_ITEMS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_PARTIAL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
