from __future__ import annotations

import json
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from pathlib import Path

import pandas as pd

from .config import (
    BATCH_SIZE,
    DEEPSEEK_MODEL,
    FILTERED_DIR,
    PROJECT_ROOT,
    REPORT_DIR,
    REQUEST_SLEEP_SECONDS,
    SCORED_DIR,
    ensure_dirs,
)
from .deepseek_client import DeepSeekClientError, call_deepseek_json
from .manual_overrides import load_manual_overrides
from .name_candidate_features import annotate_name_candidate_features, build_name_candidate_features, load_rule_filtered_candidates
from .name_score_prompts import build_name_score_system_prompt, build_name_score_user_prompt
from .name_score_validation import validate_name_score_batch_response


NAME_SAMPLE_PATH = FILTERED_DIR / "ln_name_score_sample.csv"
NAME_SAMPLE_V2_TEMPLATE = "ln_name_score_sample_v2_{size}.csv"
NAME_SAMPLE_V3_TEMPLATE = "ln_name_score_sample_v3_{size}.csv"
NAME_SAMPLE_V3_META_TEMPLATE = "ln_name_score_sample_v3_{size}_meta.json"

NAME_SCORES_SAMPLE_PATH = SCORED_DIR / "ln_name_scores_sample.csv"
NAME_SCORES_SAMPLE_V2_TEMPLATE = "ln_name_scores_sample_v2_{size}.csv"
NAME_SCORES_SAMPLE_V3_TEMPLATE = "ln_name_scores_sample_v3_{size}.csv"
NAME_SCORES_COMBINED_PATH = SCORED_DIR / "ln_name_scores_combined_samples.csv"

NAME_SCORE_BATCH_ROOT = SCORED_DIR / "name_score_batches"
NAME_SCORE_MISSING_PATH = SCORED_DIR / "name_score_missing.jsonl"
NAME_SCORE_FAILED_BATCHES_PATH = SCORED_DIR / "name_score_failed_batches.jsonl"
NAME_SCORE_V2_MISSING_PATH = SCORED_DIR / "name_score_v2_missing.jsonl"
NAME_SCORE_V2_FAILED_BATCHES_PATH = SCORED_DIR / "name_score_v2_failed_batches.jsonl"
NAME_SCORE_V3_MISSING_PATH = SCORED_DIR / "name_score_v3_missing.jsonl"
NAME_SCORE_V3_FAILED_BATCHES_PATH = SCORED_DIR / "name_score_v3_failed_batches.jsonl"

NAME_SCORE_REPORT_PATH = REPORT_DIR / "name_score_sample_report.md"
NAME_SCORE_REPORT_V2_TEMPLATE = "name_score_sample_v2_{size}_report.md"
NAME_SCORE_REPORT_V3_TEMPLATE = "name_score_sample_v3_{size}_report.md"
NAME_SCORE_COMBINED_REPORT_PATH = REPORT_DIR / "name_score_combined_samples_report.md"
FULL_ROUND1_INPUT_PATH = FILTERED_DIR / "ln_name_full_round1_input.csv"
FULL_ROUND1_REMAINING_PATH = FILTERED_DIR / "ln_name_full_round1_remaining.csv"
FULL_ROUND1_REUSED_PATH = FILTERED_DIR / "ln_name_full_round1_reused.csv"
FULL_ROUND1_META_PATH = FILTERED_DIR / "ln_name_full_round1_meta.json"
FULL_ROUND1_BATCH_DIR = NAME_SCORE_BATCH_ROOT / "full_round1"
FULL_ROUND1_NEW_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1_new.csv"
FULL_ROUND1_PARTIAL_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1_partial.csv"
FULL_ROUND1_MISSING_PATH = SCORED_DIR / "name_score_full_round1_missing.jsonl"
FULL_ROUND1_FAILED_PATH = SCORED_DIR / "name_score_full_round1_failed_batches.jsonl"
FULL_ROUND1_TIMING_PATH = FULL_ROUND1_BATCH_DIR / "timing.jsonl"
FULL_ROUND1_TIMING_REPORT_PATH = REPORT_DIR / "name_score_full_round1_timing_report.md"
FULL_ROUND1_EXECUTION_PLAN_PATH = REPORT_DIR / "name_score_full_round1_execution_plan.md"

TOP_BUCKET_SIZE = 40
BOTH_GOOD_BUCKET_SIZE = 30
SOFT_PENALTY_BUCKET_SIZE = 30
FOREIGN_STYLE_BUCKET_SIZE = 20

V2_BUCKET_TARGETS: list[tuple[str, int]] = [
    ("high_score_both_good_foreign", 50),
    ("high_score_both_good_game_style", 50),
    ("high_score_both_good_idol", 40),
    ("foreign_style_with_soft_penalty", 40),
    ("diverse_second_char_control", 30),
    ("ordinary_high_rule_score_control", 20),
    ("random_retained_control", 10),
]
V3_BUCKET_TARGETS: list[tuple[str, int]] = [
    ("both_good_foreign_high_score", 90),
    ("both_good_game_style_high_score", 90),
    ("both_good_idol_high_score", 70),
    ("soft_penalty_foreign_or_game_style", 80),
    ("manual_override_combinations", 60),
    ("diverse_second_char_high_rule_score", 50),
    ("underexplored_second_char", 30),
    ("ordinary_control_high_rule_score", 20),
    ("random_retained_control", 10),
]

V2_FIRST_CHAR_CAP = 8
V2_SECOND_CHAR_CAP = 8
V2_DIVERSE_SECOND_CAP = 3
V3_FIRST_CHAR_CAP = 16
V3_SECOND_CHAR_CAP = 16
V3_DIVERSE_SECOND_CAP = 3
V3_UNDEREXPLORED_SECOND_CAP = 2
TOP30_SECOND_CONCENTRATION = 8
TOP50_SECOND_CONCENTRATION = 10

LIMITATION_NOTE = (
    "本评分仅基于 LLM 对中文游戏角色显示名的语感判断，"
    "不能代表官方名称，也不能证明候选真实存在。"
)


@dataclass(frozen=True)
class ScoreRunSpec:
    sample_path: Path
    scores_path: Path
    report_path: Path
    missing_path: Path
    failed_path: Path
    batch_dir: Path
    sample_label: str
    report_title: str
    report_variant: str


def _sample_v2_path(size: int) -> Path:
    return FILTERED_DIR / NAME_SAMPLE_V2_TEMPLATE.format(size=size)


def _sample_v3_path(size: int) -> Path:
    return FILTERED_DIR / NAME_SAMPLE_V3_TEMPLATE.format(size=size)


def _sample_v3_meta_path(size: int) -> Path:
    return FILTERED_DIR / NAME_SAMPLE_V3_META_TEMPLATE.format(size=size)


def _score_v2_path(size: int) -> Path:
    return SCORED_DIR / NAME_SCORES_SAMPLE_V2_TEMPLATE.format(size=size)


def _score_v3_path(size: int) -> Path:
    return SCORED_DIR / NAME_SCORES_SAMPLE_V3_TEMPLATE.format(size=size)


def _report_v2_path(size: int) -> Path:
    return REPORT_DIR / NAME_SCORE_REPORT_V2_TEMPLATE.format(size=size)


def _report_v3_path(size: int) -> Path:
    return REPORT_DIR / NAME_SCORE_REPORT_V3_TEMPLATE.format(size=size)


def _load_candidates_with_features() -> pd.DataFrame:
    build_name_candidate_features()
    candidates_df = load_rule_filtered_candidates()
    annotated_df = annotate_name_candidate_features(candidates_df)
    for column in ("rule_score", "first_name_suitability", "second_name_suitability"):
        annotated_df[column] = pd.to_numeric(annotated_df[column], errors="raise")
    annotated_df["sum_name_suitability"] = annotated_df["first_name_suitability"] + annotated_df["second_name_suitability"]
    return annotated_df


def _load_sample_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def _load_optional_csv(path: Path, source_sample: str | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    if source_sample is not None and not df.empty:
        df = df.copy()
        df["source_sample"] = source_sample
    return df


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _reset_jsonl_outputs(*paths: Path) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def _chunk_list(items: list[str], batch_size: int) -> list[list[str]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def _sample_indices(indices: list[int], sample_size: int, rng: random.Random) -> list[int]:
    if sample_size <= 0 or not indices:
        return []
    if sample_size >= len(indices):
        shuffled = indices[:]
        rng.shuffle(shuffled)
        return shuffled
    return rng.sample(indices, sample_size)


def _ordered_rows(
    df: pd.DataFrame,
    rng: random.Random,
    *,
    random_pick: bool,
    sort_columns: list[str] | None,
) -> list[dict]:
    if df.empty:
        return []
    if random_pick:
        indices = list(df.index)
        rng.shuffle(indices)
        return df.loc[indices].to_dict(orient="records")
    if sort_columns:
        return df.sort_values(sort_columns, ascending=[False] * len(sort_columns)).to_dict(orient="records")
    return df.to_dict(orient="records")


def _row_allowed(
    row: dict,
    selected_names: set[str],
    first_char_counts: Counter,
    second_char_counts: Counter,
    *,
    max_first_char: int | None,
    max_second_char: int | None,
    bucket_second_counts: Counter | None = None,
    bucket_second_cap: int | None = None,
) -> bool:
    if row["name"] in selected_names:
        return False
    if max_first_char is not None and first_char_counts[row["first_char"]] >= max_first_char:
        return False
    if max_second_char is not None and second_char_counts[row["second_char"]] >= max_second_char:
        return False
    if bucket_second_counts is not None and bucket_second_cap is not None:
        if bucket_second_counts[row["second_char"]] >= bucket_second_cap:
            return False
    return True


def _pick_rows(
    df: pd.DataFrame,
    bucket_name: str,
    target_size: int,
    rng: random.Random,
    selected_names: set[str],
    first_char_counts: Counter,
    second_char_counts: Counter,
    *,
    max_first_char: int,
    max_second_char: int,
    random_pick: bool = False,
    sort_columns: list[str] | None = None,
    bucket_second_cap: int | None = None,
) -> tuple[list[dict], list[str]]:
    remaining_df = df.loc[~df["name"].isin(selected_names)].copy()
    ordered_rows = _ordered_rows(remaining_df, rng, random_pick=random_pick, sort_columns=sort_columns)
    bucket_second_counts: Counter = Counter()
    chosen_rows: list[dict] = []
    notes: list[str] = []

    def try_fill(local_max_first: int | None, local_max_second: int | None, local_bucket_cap: int | None) -> None:
        for row in ordered_rows:
            if len(chosen_rows) >= target_size:
                break
            if not _row_allowed(
                row,
                selected_names,
                first_char_counts,
                second_char_counts,
                max_first_char=local_max_first,
                max_second_char=local_max_second,
                bucket_second_counts=bucket_second_counts,
                bucket_second_cap=local_bucket_cap,
            ):
                continue
            selected_names.add(row["name"])
            first_char_counts[row["first_char"]] += 1
            second_char_counts[row["second_char"]] += 1
            bucket_second_counts[row["second_char"]] += 1
            row_copy = dict(row)
            row_copy["sample_bucket"] = bucket_name
            chosen_rows.append(row_copy)

    try_fill(max_first_char, max_second_char, bucket_second_cap)
    if len(chosen_rows) < target_size:
        before_relax = len(chosen_rows)
        try_fill(None, None, None)
        if len(chosen_rows) > before_relax:
            notes.append(f"{bucket_name} relaxed diversity limits to fill {len(chosen_rows) - before_relax} additional rows.")
    if len(chosen_rows) < target_size:
        notes.append(f"{bucket_name} filled {len(chosen_rows)} / {target_size}.")
    return chosen_rows, notes


def _select_bucket_rows_v1(
    df: pd.DataFrame,
    selected_names: set[str],
    bucket_size: int,
    bucket_name: str,
    rng: random.Random,
    *,
    random_pick: bool = False,
    sort_columns: list[str] | None = None,
) -> list[dict]:
    remaining_df = df.loc[~df["name"].isin(selected_names)].copy()
    if remaining_df.empty or bucket_size <= 0:
        return []
    if random_pick:
        picked_indices = _sample_indices(list(remaining_df.index), bucket_size, rng)
        picked_df = remaining_df.loc[picked_indices]
    elif sort_columns:
        picked_df = remaining_df.sort_values(sort_columns, ascending=[False] * len(sort_columns)).head(bucket_size)
    else:
        picked_df = remaining_df.head(bucket_size)
    rows: list[dict] = []
    for row in picked_df.to_dict(orient="records"):
        row_copy = dict(row)
        row_copy["sample_bucket"] = bucket_name
        selected_names.add(row["name"])
        rows.append(row_copy)
    return rows


def _fill_remaining_rows_v1(df: pd.DataFrame, selected_names: set[str], needed_size: int, rng: random.Random) -> list[dict]:
    remaining_df = df.loc[~df["name"].isin(selected_names)].copy()
    if remaining_df.empty or needed_size <= 0:
        return []
    picked_indices = _sample_indices(list(remaining_df.index), needed_size, rng)
    picked_df = remaining_df.loc[picked_indices]
    rows: list[dict] = []
    for row in picked_df.to_dict(orient="records"):
        row_copy = dict(row)
        row_copy["sample_bucket"] = "fallback"
        selected_names.add(row["name"])
        rows.append(row_copy)
    return rows


def build_name_score_sample(size: int, seed: int) -> None:
    ensure_dirs()
    if size <= 0:
        raise ValueError("--size must be a positive integer")
    candidates_df = _load_candidates_with_features().copy()
    candidates_df["contains_foreign_style_hint"] = candidates_df["has_foreign_hint"]
    rng = random.Random(seed)
    selected_names: set[str] = set()
    sampled_rows: list[dict] = []
    sampled_rows.extend(_select_bucket_rows_v1(candidates_df, selected_names, min(TOP_BUCKET_SIZE, size), "top_rule_score", rng, sort_columns=["rule_score", "sum_name_suitability"]))
    sampled_rows.extend(_select_bucket_rows_v1(candidates_df.loc[candidates_df["both_good"]], selected_names, min(BOTH_GOOD_BUCKET_SIZE, max(size - len(sampled_rows), 0)), "both_good_random", rng, random_pick=True))
    sampled_rows.extend(_select_bucket_rows_v1(candidates_df.loc[candidates_df["has_soft_penalty"]], selected_names, min(SOFT_PENALTY_BUCKET_SIZE, max(size - len(sampled_rows), 0)), "soft_penalty_random", rng, random_pick=True))
    sampled_rows.extend(_select_bucket_rows_v1(candidates_df.loc[candidates_df["contains_foreign_style_hint"]], selected_names, min(FOREIGN_STYLE_BUCKET_SIZE, max(size - len(sampled_rows), 0)), "foreign_style_hint", rng, random_pick=True))
    sampled_rows.extend(_fill_remaining_rows_v1(candidates_df, selected_names, size - len(sampled_rows), rng))
    sample_df = pd.DataFrame(sampled_rows).drop_duplicates(subset=["name"]).reset_index(drop=True)
    if sample_df.empty:
        raise ValueError("Sample selection produced no rows.")
    sample_df = sample_df.loc[:, ["name", "first_char", "second_char", "first_effective_category", "second_effective_category", "rule_score", "sample_bucket"]]
    sample_df.to_csv(NAME_SAMPLE_PATH, index=False, encoding="utf-8-sig")
    bucket_counts = Counter(sample_df["sample_bucket"])
    print(f"Requested sample size: {size}")
    print(f"Actual sample size: {len(sample_df)}")
    print(f"Seed: {seed}")
    print(f"Bucket top_rule_score: {bucket_counts.get('top_rule_score', 0)}")
    print(f"Bucket both_good_random: {bucket_counts.get('both_good_random', 0)}")
    print(f"Bucket soft_penalty_random: {bucket_counts.get('soft_penalty_random', 0)}")
    print(f"Bucket foreign_style_hint: {bucket_counts.get('foreign_style_hint', 0)}")
    print(f"Bucket fallback: {bucket_counts.get('fallback', 0)}")
    print(f"Saved {NAME_SAMPLE_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def build_name_score_sample_v2(size: int, seed: int) -> None:
    ensure_dirs()
    if size <= 0:
        raise ValueError("--size must be a positive integer")
    candidates_df = _load_candidates_with_features()
    rng = random.Random(seed)
    selected_names: set[str] = set()
    first_char_counts: Counter = Counter()
    second_char_counts: Counter = Counter()
    sampled_rows: list[dict] = []
    notes: list[str] = []
    target_map = dict(V2_BUCKET_TARGETS)
    bucket_definitions: list[tuple[str, pd.DataFrame, list[str] | None, bool, int | None]] = [
        ("high_score_both_good_foreign", candidates_df.loc[candidates_df["both_good"] & candidates_df["has_foreign_hint"]], ["rule_score", "foreign_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("high_score_both_good_game_style", candidates_df.loc[candidates_df["both_good"] & candidates_df["has_game_style_hint"]], ["rule_score", "game_style_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("high_score_both_good_idol", candidates_df.loc[candidates_df["both_good"] & candidates_df["has_idol_hint"]], ["rule_score", "idol_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("foreign_style_with_soft_penalty", candidates_df.loc[candidates_df["has_foreign_hint"] & candidates_df["has_soft_penalty"]], ["rule_score", "foreign_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("diverse_second_char_control", candidates_df.loc[candidates_df["both_good"]], ["rule_score", "sum_name_suitability", "hint_count"], False, V2_DIVERSE_SECOND_CAP),
        ("ordinary_high_rule_score_control", candidates_df.loc[~candidates_df["has_foreign_hint"] & ~candidates_df["has_idol_hint"] & ~candidates_df["has_game_style_hint"]], ["rule_score", "sum_name_suitability"], False, None),
        ("random_retained_control", candidates_df, None, True, None),
    ]
    for bucket_name, bucket_df, sort_columns, random_pick, bucket_second_cap in bucket_definitions:
        target_size = min(target_map[bucket_name], max(size - len(sampled_rows), 0))
        if target_size <= 0:
            continue
        chosen_rows, bucket_notes = _pick_rows(bucket_df, bucket_name, target_size, rng, selected_names, first_char_counts, second_char_counts, max_first_char=V2_FIRST_CHAR_CAP, max_second_char=V2_SECOND_CHAR_CAP, random_pick=random_pick, sort_columns=sort_columns, bucket_second_cap=bucket_second_cap)
        sampled_rows.extend(chosen_rows)
        notes.extend(bucket_notes)
    remaining = size - len(sampled_rows)
    if remaining > 0:
        fallback_rows, bucket_notes = _pick_rows(candidates_df, "fallback", remaining, rng, selected_names, first_char_counts, second_char_counts, max_first_char=V2_FIRST_CHAR_CAP, max_second_char=V2_SECOND_CHAR_CAP, sort_columns=["rule_score", "sum_name_suitability", "hint_count"])
        sampled_rows.extend(fallback_rows)
        notes.extend(bucket_notes)
    sample_df = pd.DataFrame(sampled_rows).drop_duplicates(subset=["name"]).reset_index(drop=True)
    if sample_df.empty:
        raise ValueError("Sample v2 selection produced no rows.")
    sample_path = _sample_v2_path(size)
    sample_df = sample_df.loc[:, ["name", "first_char", "second_char", "first_effective_category", "second_effective_category", "rule_score", "has_foreign_hint", "has_idol_hint", "has_game_style_hint", "sample_bucket"]]
    sample_df.to_csv(sample_path, index=False, encoding="utf-8-sig")
    bucket_counts = Counter(sample_df["sample_bucket"])
    print(f"Requested sample v2 size: {size}")
    print(f"Actual sample v2 size: {len(sample_df)}")
    print(f"Seed: {seed}")
    for bucket_name, _ in V2_BUCKET_TARGETS:
        print(f"Bucket {bucket_name}: {bucket_counts.get(bucket_name, 0)}")
    if bucket_counts.get("fallback", 0):
        print(f"Bucket fallback: {bucket_counts.get('fallback', 0)}")
    if notes:
        print("Diversity notes:")
        for note in notes:
            print(f"- {note}")
    else:
        print("Diversity notes: none")
    print(f"Saved {sample_path.relative_to(PROJECT_ROOT).as_posix()}")


def _load_prior_scored_df() -> pd.DataFrame:
    frames = [
        _load_optional_csv(NAME_SCORES_SAMPLE_PATH, source_sample="sample_120"),
        _load_optional_csv(_score_v2_path(240), source_sample="sample_v2_240"),
    ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _save_v3_meta(size: int, payload: dict) -> None:
    _sample_v3_meta_path(size).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_v3_meta(size: int) -> dict:
    path = _sample_v3_meta_path(size)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_name_score_sample_v3(size: int, seed: int) -> None:
    ensure_dirs()
    if size <= 0:
        raise ValueError("--size must be a positive integer")
    candidates_df = _load_candidates_with_features().copy()
    prior_scored_df = _load_prior_scored_df()
    prior_names = set(prior_scored_df["name"].tolist()) if not prior_scored_df.empty else set()
    prior_second_counts = Counter(prior_scored_df["second_char"].tolist()) if not prior_scored_df.empty else Counter()
    prior_first_counts = Counter(prior_scored_df["first_char"].tolist()) if not prior_scored_df.empty else Counter()
    overrides = load_manual_overrides()
    manual_override_chars = set(overrides.good_chars) | set(overrides.soft_penalty_chars) | set(overrides.stop_chars)
    candidates_df["already_scored"] = candidates_df["name"].isin(prior_names)
    candidates_df["manual_override_candidate"] = candidates_df.apply(
        lambda row: row["first_char"] in manual_override_chars or row["second_char"] in manual_override_chars,
        axis=1,
    )
    candidates_df["prior_second_char_count"] = candidates_df["second_char"].map(lambda char: prior_second_counts.get(char, 0))
    candidates_df["prior_first_char_count"] = candidates_df["first_char"].map(lambda char: prior_first_counts.get(char, 0))
    unscored_df = candidates_df.loc[~candidates_df["already_scored"]].copy()
    scored_df = candidates_df.loc[candidates_df["already_scored"]].copy()
    underexplored_df = unscored_df.loc[unscored_df["prior_second_char_count"] <= 1]
    if len(underexplored_df) < 30:
        underexplored_df = unscored_df
    rng = random.Random(seed)
    selected_names: set[str] = set()
    first_char_counts: Counter = Counter()
    second_char_counts: Counter = Counter()
    sampled_rows: list[dict] = []
    notes: list[str] = []
    target_map = dict(V3_BUCKET_TARGETS)
    bucket_definitions: list[tuple[str, pd.DataFrame, list[str] | None, bool, int | None]] = [
        ("both_good_foreign_high_score", unscored_df.loc[unscored_df["both_good"] & unscored_df["has_foreign_hint"]], ["rule_score", "foreign_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("both_good_game_style_high_score", unscored_df.loc[unscored_df["both_good"] & unscored_df["has_game_style_hint"]], ["rule_score", "game_style_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("both_good_idol_high_score", unscored_df.loc[unscored_df["both_good"] & unscored_df["has_idol_hint"]], ["rule_score", "idol_hint_hits", "sum_name_suitability", "hint_count"], False, None),
        ("soft_penalty_foreign_or_game_style", unscored_df.loc[unscored_df["has_soft_penalty"] & (unscored_df["has_foreign_hint"] | unscored_df["has_game_style_hint"])], ["rule_score", "hint_count", "sum_name_suitability"], False, None),
        ("manual_override_combinations", unscored_df.loc[unscored_df["manual_override_candidate"]], ["rule_score", "sum_name_suitability", "hint_count"], False, None),
        ("diverse_second_char_high_rule_score", unscored_df, ["rule_score", "sum_name_suitability", "hint_count"], False, V3_DIVERSE_SECOND_CAP),
        ("underexplored_second_char", underexplored_df, ["prior_second_char_count", "rule_score", "sum_name_suitability", "hint_count"], False, V3_UNDEREXPLORED_SECOND_CAP),
        ("ordinary_control_high_rule_score", unscored_df.loc[~unscored_df["has_foreign_hint"] & ~unscored_df["has_idol_hint"] & ~unscored_df["has_game_style_hint"]], ["rule_score", "sum_name_suitability"], False, None),
        ("random_retained_control", unscored_df, None, True, None),
    ]
    for bucket_name, bucket_df, sort_columns, random_pick, bucket_second_cap in bucket_definitions:
        target_size = min(target_map[bucket_name], max(size - len(sampled_rows), 0))
        if target_size <= 0:
            continue
        chosen_rows, bucket_notes = _pick_rows(bucket_df, bucket_name, target_size, rng, selected_names, first_char_counts, second_char_counts, max_first_char=V3_FIRST_CHAR_CAP, max_second_char=V3_SECOND_CHAR_CAP, random_pick=random_pick, sort_columns=sort_columns, bucket_second_cap=bucket_second_cap)
        sampled_rows.extend(chosen_rows)
        notes.extend(bucket_notes)
    remaining = size - len(sampled_rows)
    if remaining > 0:
        fallback_rows, bucket_notes = _pick_rows(unscored_df, "fallback_unscored", remaining, rng, selected_names, first_char_counts, second_char_counts, max_first_char=V3_FIRST_CHAR_CAP, max_second_char=V3_SECOND_CHAR_CAP, sort_columns=["rule_score", "sum_name_suitability", "hint_count"])
        sampled_rows.extend(fallback_rows)
        notes.extend(bucket_notes)
    remaining = size - len(sampled_rows)
    if remaining > 0:
        backfill_rows, bucket_notes = _pick_rows(scored_df, "fallback_previously_scored", remaining, rng, selected_names, first_char_counts, second_char_counts, max_first_char=V3_FIRST_CHAR_CAP, max_second_char=V3_SECOND_CHAR_CAP, sort_columns=["rule_score", "sum_name_suitability", "hint_count"])
        sampled_rows.extend(backfill_rows)
        notes.append("Included previously scored names only because unscored candidates were insufficient.")
        notes.extend(bucket_notes)
    sample_df = pd.DataFrame(sampled_rows).drop_duplicates(subset=["name"]).reset_index(drop=True)
    if sample_df.empty:
        raise ValueError("Sample v3 selection produced no rows.")
    sample_df["already_scored"] = sample_df["already_scored"].astype(bool)
    sample_df = sample_df.loc[:, ["name", "first_char", "second_char", "first_effective_category", "second_effective_category", "rule_score", "has_foreign_hint", "has_idol_hint", "has_game_style_hint", "both_good", "has_soft_penalty", "manual_override_candidate", "prior_second_char_count", "sample_bucket", "already_scored"]]
    sample_path = _sample_v3_path(size)
    sample_df.to_csv(sample_path, index=False, encoding="utf-8-sig")
    bucket_counts = Counter(sample_df["sample_bucket"])
    _save_v3_meta(size, {
        "requested_size": size,
        "actual_size": int(len(sample_df)),
        "seed": seed,
        "bucket_counts": dict(bucket_counts),
        "notes": notes,
        "excluded_previously_scored_count": int(candidates_df["already_scored"].sum()),
        "previously_scored_included_count": int(sample_df["already_scored"].sum()),
        "top_100_second_char_top_20": Counter(sample_df.sort_values(["rule_score", "name"], ascending=[False, True]).head(100)["second_char"]).most_common(20),
    })
    print(f"Requested sample v3 size: {size}")
    print(f"Actual sample v3 size: {len(sample_df)}")
    print(f"Seed: {seed}")
    print(f"Excluded previously scored names by default: {int(candidates_df['already_scored'].sum())}")
    print(f"Previously scored names reused: {int(sample_df['already_scored'].sum())}")
    for bucket_name, _ in V3_BUCKET_TARGETS:
        print(f"Bucket {bucket_name}: {bucket_counts.get(bucket_name, 0)}")
    if bucket_counts.get("fallback_unscored", 0):
        print(f"Bucket fallback_unscored: {bucket_counts.get('fallback_unscored', 0)}")
    if bucket_counts.get("fallback_previously_scored", 0):
        print(f"Bucket fallback_previously_scored: {bucket_counts.get('fallback_previously_scored', 0)}")
    if notes:
        print("Diversity / fill notes:")
        for note in notes:
            print(f"- {note}")
    else:
        print("Diversity / fill notes: none")
    print(f"Saved {sample_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {_sample_v3_meta_path(size).relative_to(PROJECT_ROOT).as_posix()}")


def _load_batch_payload(batch_path: Path) -> dict:
    return json.loads(batch_path.read_text(encoding="utf-8"))


def _is_compatible_cached_batch(batch_payload: dict, batch_names: list[str]) -> bool:
    cached_names = batch_payload.get("names")
    return isinstance(cached_names, list) and cached_names == batch_names


def _save_batch_payload(
    batch_path: Path,
    batch_index: int,
    sample_size: int,
    sample_label: str,
    names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "sample_size": sample_size,
        "sample_label": sample_label,
        "names": names,
        "model": response_payload["model"],
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _build_scored_rows(sample_df: pd.DataFrame, validated_items: list[dict]) -> pd.DataFrame:
    validated_map = {item["name"]: item for item in validated_items}
    rows: list[dict] = []
    for row in sample_df.to_dict(orient="records"):
        score_item = validated_map.get(row["name"])
        if score_item is None:
            continue
        merged = dict(row)
        merged.update(score_item)
        rows.append(merged)
    return pd.DataFrame(rows)


def _format_score_distribution(scores_df: pd.DataFrame) -> list[str]:
    if scores_df.empty:
        return ["- no scored rows"]
    bins = {
        "90-100": int(scores_df["final_score"].between(90, 100).sum()),
        "80-89": int(scores_df["final_score"].between(80, 89.999999).sum()),
        "70-79": int(scores_df["final_score"].between(70, 79.999999).sum()),
        "60-69": int(scores_df["final_score"].between(60, 69.999999).sum()),
        "<60": int((scores_df["final_score"] < 60).sum()),
    }
    return [f"- {label}: {count}" for label, count in bins.items()]


def _sorted_scores_df(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    return scores_df.sort_values(["final_score", "foreign_name_fit", "idol_fit", "game_style_fit", "phonetic", "rule_score"], ascending=[False, False, False, False, False, False])


def _top_table_lines(df: pd.DataFrame, title: str, sort_columns: list[str], limit: int) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| name | final_score | foreign_name_fit | idol_fit | game_style_fit | risk | reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    if df.empty:
        lines.append("| - | - | - | - | - | - | - |")
        lines.append("")
        return lines
    top_df = df.sort_values(sort_columns, ascending=[False] * len(sort_columns)).head(limit)
    for row in top_df.to_dict(orient="records"):
        lines.append(f"| {row['name']} | {row['final_score']} | {row['foreign_name_fit']} | {row['idol_fit']} | {row['game_style_fit']} | {row['risk']} | {row['reason']} |")
    lines.append("")
    return lines


def _distribution_table_lines(title: str, counter: Counter, limit: int = 20) -> list[str]:
    lines = [f"## {title}", "", "| char | count |", "| --- | --- |"]
    if not counter:
        lines.append("| - | - |")
        lines.append("")
        return lines
    for char, count in counter.most_common(limit):
        lines.append(f"| {char} | {count} |")
    lines.append("")
    return lines


def _top_names(scores_df: pd.DataFrame, limit: int) -> list[str]:
    if scores_df.empty:
        return []
    return _sorted_scores_df(scores_df)["name"].head(limit).tolist()


def _render_distribution(counter: Counter, limit: int = 10) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{char}:{count}" for char, count in counter.most_common(limit))


def _save_v1_report(spec: ScoreRunSpec, sample_df: pd.DataFrame, scores_df: pd.DataFrame, missing_count: int, failed_batch_count: int, unexpected_name_count: int) -> None:
    bucket_counts = Counter(sample_df["sample_bucket"])
    lines = [
        f"# {spec.report_title}",
        "",
        f"- sample size: {len(sample_df)}",
        f"- batch count: {len(_chunk_list(sample_df['name'].tolist(), BATCH_SIZE))}",
        f"- scored rows: {len(scores_df)}",
        f"- failed batches: {failed_batch_count}",
        f"- missing names: {missing_count}",
        f"- input-outside names: {unexpected_name_count}",
        "",
        "## Bucket Counts",
        "",
        f"- top_rule_score: {bucket_counts.get('top_rule_score', 0)}",
        f"- both_good_random: {bucket_counts.get('both_good_random', 0)}",
        f"- soft_penalty_random: {bucket_counts.get('soft_penalty_random', 0)}",
        f"- foreign_style_hint: {bucket_counts.get('foreign_style_hint', 0)}",
        f"- fallback: {bucket_counts.get('fallback', 0)}",
        "",
        "## Score Distribution",
        "",
    ]
    lines.extend(_format_score_distribution(scores_df))
    lines.append("")
    lines.extend(_top_table_lines(scores_df, "Top 30", ["final_score", "rule_score"], 30))
    lines.extend(_top_table_lines(scores_df, "Foreign Name Fit Top 20", ["foreign_name_fit", "final_score", "rule_score"], 20))
    lines.extend(_top_table_lines(scores_df, "Idol Fit Top 20", ["idol_fit", "final_score", "rule_score"], 20))
    lines.extend(_top_table_lines(scores_df, "Game Style Fit Top 20", ["game_style_fit", "final_score", "rule_score"], 20))
    lines.extend(["## Limitation", "", LIMITATION_NOTE, ""])
    spec.report_path.write_text("\n".join(lines), encoding="utf-8")


def _save_v2_report(spec: ScoreRunSpec, sample_df: pd.DataFrame, scores_df: pd.DataFrame, missing_count: int, failed_batch_count: int, unexpected_name_count: int) -> None:
    bucket_counts = Counter(sample_df["sample_bucket"])
    first_distribution = Counter(sample_df["first_char"])
    second_distribution = Counter(sample_df["second_char"])
    top_30_df = _sorted_scores_df(scores_df).head(30)
    top_30_second_distribution = Counter(top_30_df["second_char"])
    sample_120_df = _load_optional_csv(NAME_SCORES_SAMPLE_PATH)
    lines = [
        f"# {spec.report_title}",
        "",
        f"- sample size: {len(sample_df)}",
        f"- batch count: {len(_chunk_list(sample_df['name'].tolist(), BATCH_SIZE))}",
        f"- scored rows: {len(scores_df)}",
        f"- failed batches: {failed_batch_count}",
        f"- missing names: {missing_count}",
        f"- input-outside names: {unexpected_name_count}",
        "",
        "## Bucket Counts",
        "",
    ]
    for bucket_name, _ in V2_BUCKET_TARGETS:
        lines.append(f"- {bucket_name}: {bucket_counts.get(bucket_name, 0)}")
    if bucket_counts.get("fallback", 0):
        lines.append(f"- fallback: {bucket_counts.get('fallback', 0)}")
    lines.extend(["", "## Score Distribution", ""])
    lines.extend(_format_score_distribution(scores_df))
    lines.append("")
    lines.extend(_top_table_lines(scores_df, "Top 30", ["final_score", "foreign_name_fit", "idol_fit", "game_style_fit", "rule_score"], 30))
    lines.extend(_top_table_lines(scores_df, "Foreign Name Fit Top 20", ["foreign_name_fit", "final_score", "idol_fit", "game_style_fit"], 20))
    lines.extend(_top_table_lines(scores_df, "Idol Fit Top 20", ["idol_fit", "final_score", "foreign_name_fit", "game_style_fit"], 20))
    lines.extend(_top_table_lines(scores_df, "Game Style Fit Top 20", ["game_style_fit", "final_score", "foreign_name_fit", "idol_fit"], 20))
    lines.extend(_distribution_table_lines("First-Char Distribution", first_distribution))
    lines.extend(_distribution_table_lines("Second-Char Distribution", second_distribution))
    lines.extend(_distribution_table_lines("Top 30 Second-Char Distribution", top_30_second_distribution))
    dominant_char, dominant_count = ("", 0)
    if top_30_second_distribution:
        dominant_char, dominant_count = top_30_second_distribution.most_common(1)[0]
    if not sample_120_df.empty:
        lines.extend([
            "## Compare With Sample 120 Top 20",
            "",
            f"- overlap count: {len([name for name in _top_names(scores_df, 20) if name in _top_names(sample_120_df, 20)])}",
            f"- sample_120 top-20 second-char distribution: {_render_distribution(Counter(_sorted_scores_df(sample_120_df).head(20)['second_char']))}",
            f"- sample_v2 top-20 second-char distribution: {_render_distribution(Counter(_sorted_scores_df(scores_df).head(20)['second_char']))}",
            "",
        ])
    lines.extend([
        "## Second-Char Concentration",
        "",
        f"- most common second char in top 30: {dominant_char} ({dominant_count})" if dominant_char else "- no top-30 second-char distribution available",
        f"- still concentrated: {'yes' if dominant_count >= TOP30_SECOND_CONCENTRATION else 'no'}",
        "",
        "## Limitation",
        "",
        LIMITATION_NOTE,
        "",
    ])
    spec.report_path.write_text("\n".join(lines), encoding="utf-8")


def _save_v3_report(spec: ScoreRunSpec, sample_df: pd.DataFrame, scores_df: pd.DataFrame, missing_count: int, failed_batch_count: int, unexpected_name_count: int) -> None:
    bucket_counts = Counter(sample_df["sample_bucket"])
    first_distribution = Counter(sample_df["first_char"])
    second_distribution = Counter(sample_df["second_char"])
    top_50_df = _sorted_scores_df(scores_df).head(50)
    top_50_second_distribution = Counter(top_50_df["second_char"])
    dominant_char, dominant_count = ("", 0)
    if top_50_second_distribution:
        dominant_char, dominant_count = top_50_second_distribution.most_common(1)[0]
    manual_override_df = scores_df.loc[scores_df["sample_bucket"] == "manual_override_combinations"].copy()
    meta = _load_v3_meta(int(spec.sample_label.split("_")[-1]))
    lines = [
        f"# {spec.report_title}",
        "",
        f"- sample size: {len(sample_df)}",
        f"- batch count: {len(_chunk_list(sample_df['name'].tolist(), BATCH_SIZE))}",
        f"- scored rows: {len(scores_df)}",
        f"- failed batches: {failed_batch_count}",
        f"- missing names: {missing_count}",
        f"- input-outside names: {unexpected_name_count}",
        f"- already_scored reused in sample: {int(sample_df['already_scored'].astype(str).str.lower().isin({'true','1'}).sum())}",
        "",
        "## Bucket Counts",
        "",
    ]
    for bucket_name, _ in V3_BUCKET_TARGETS:
        lines.append(f"- {bucket_name}: {bucket_counts.get(bucket_name, 0)}")
    if bucket_counts.get("fallback_unscored", 0):
        lines.append(f"- fallback_unscored: {bucket_counts.get('fallback_unscored', 0)}")
    if bucket_counts.get("fallback_previously_scored", 0):
        lines.append(f"- fallback_previously_scored: {bucket_counts.get('fallback_previously_scored', 0)}")
    lines.extend(["", "## Score Distribution", ""])
    lines.extend(_format_score_distribution(scores_df))
    lines.append("")
    lines.extend(_top_table_lines(scores_df, "Top 50", ["final_score", "foreign_name_fit", "idol_fit", "game_style_fit", "rule_score"], 50))
    lines.extend(_top_table_lines(scores_df, "Foreign Name Fit Top 30", ["foreign_name_fit", "final_score", "idol_fit", "game_style_fit"], 30))
    lines.extend(_top_table_lines(scores_df, "Idol Fit Top 30", ["idol_fit", "final_score", "foreign_name_fit", "game_style_fit"], 30))
    lines.extend(_top_table_lines(scores_df, "Game Style Fit Top 30", ["game_style_fit", "final_score", "foreign_name_fit", "idol_fit"], 30))
    lines.extend(_distribution_table_lines("First-Char Distribution", first_distribution))
    lines.extend(_distribution_table_lines("Second-Char Distribution", second_distribution))
    lines.extend(_distribution_table_lines("Top 50 Second-Char Distribution", top_50_second_distribution))
    lines.extend([
        "## Manual Override Combinations",
        "",
        f"- sampled rows: {len(sample_df.loc[sample_df['sample_bucket'] == 'manual_override_combinations'])}",
        f"- scored rows: {len(manual_override_df)}",
        f"- average final_score: {manual_override_df['final_score'].astype(float).mean():.2f}" if not manual_override_df.empty else "- average final_score: n/a",
        "",
    ])
    lines.extend(_top_table_lines(manual_override_df, "Manual Override Top 20", ["final_score", "foreign_name_fit", "idol_fit", "game_style_fit"], 20))
    lines.extend([
        "## Second-Char Concentration",
        "",
        f"- most common second char in top 50: {dominant_char} ({dominant_count})" if dominant_char else "- no top-50 second-char distribution available",
        f"- still concentrated: {'yes' if dominant_count >= TOP50_SECOND_CONCENTRATION else 'no'}",
        "",
    ])
    if meta:
        lines.extend([
            "## Build Notes",
            "",
            f"- excluded previously scored names before sampling: {meta.get('excluded_previously_scored_count', 0)}",
            f"- previously scored names included after backfill: {meta.get('previously_scored_included_count', 0)}",
        ])
        notes = meta.get("notes", [])
        if notes:
            lines.append("- sampling notes:")
            for note in notes:
                lines.append(f"  - {note}")
        else:
            lines.append("- sampling notes: none")
        lines.append("")
    lines.extend(["## Limitation", "", LIMITATION_NOTE, ""])
    spec.report_path.write_text("\n".join(lines), encoding="utf-8")


def _v1_score_spec(size: int) -> ScoreRunSpec:
    return ScoreRunSpec(NAME_SAMPLE_PATH, NAME_SCORES_SAMPLE_PATH, NAME_SCORE_REPORT_PATH, NAME_SCORE_MISSING_PATH, NAME_SCORE_FAILED_BATCHES_PATH, NAME_SCORE_BATCH_ROOT / f"sample_{size}", f"sample_{size}", "Name Score Sample Report", "v1")


def _v2_score_spec(size: int) -> ScoreRunSpec:
    return ScoreRunSpec(_sample_v2_path(size), _score_v2_path(size), _report_v2_path(size), NAME_SCORE_V2_MISSING_PATH, NAME_SCORE_V2_FAILED_BATCHES_PATH, NAME_SCORE_BATCH_ROOT / f"sample_v2_{size}", f"sample_v2_{size}", f"Name Score Sample V2 Report ({size})", "v2")


def _v3_score_spec(size: int) -> ScoreRunSpec:
    return ScoreRunSpec(_sample_v3_path(size), _score_v3_path(size), _report_v3_path(size), NAME_SCORE_V3_MISSING_PATH, NAME_SCORE_V3_FAILED_BATCHES_PATH, NAME_SCORE_BATCH_ROOT / f"sample_v3_{size}", f"sample_v3_{size}", f"Name Score Sample V3 Report ({size})", "v3")


def _write_report(spec: ScoreRunSpec, sample_df: pd.DataFrame, scores_df: pd.DataFrame, missing_count: int, failed_batch_count: int, unexpected_name_count: int) -> None:
    if spec.report_variant == "v1":
        _save_v1_report(spec, sample_df, scores_df, missing_count, failed_batch_count, unexpected_name_count)
    elif spec.report_variant == "v2":
        _save_v2_report(spec, sample_df, scores_df, missing_count, failed_batch_count, unexpected_name_count)
    elif spec.report_variant == "v3":
        _save_v3_report(spec, sample_df, scores_df, missing_count, failed_batch_count, unexpected_name_count)
    else:
        raise ValueError(f"Unsupported report variant: {spec.report_variant}")


def _score_name_sample_with_spec(spec: ScoreRunSpec, size: int, dry_run: bool, overwrite: bool) -> None:
    ensure_dirs()
    sample_df = _load_sample_df(spec.sample_path)
    if sample_df.empty:
        raise ValueError("Sample file is empty. Build the sample first.")
    sample_names = sample_df["name"].tolist()
    batches = _chunk_list(sample_names, BATCH_SIZE)
    system_prompt = build_name_score_system_prompt()
    spec.batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Sample file: {spec.sample_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Sample size: {len(sample_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Batch count: {len(batches)}")
    print(f"Batch cache dir: {spec.batch_dir.relative_to(PROJECT_ROOT).as_posix()}")
    if dry_run:
        print("Dry run only. No DeepSeek requests will be sent.")
        print("System prompt:")
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(batches[0]))
        return
    _reset_jsonl_outputs(spec.missing_path, spec.failed_path)
    all_validated_items: list[dict] = []
    failed_batch_count = 0
    missing_name_count = 0
    unexpected_name_count = 0
    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = spec.batch_dir / f"batch_{batch_index:06d}.json"
        user_prompt = build_name_score_user_prompt(batch_names)
        try:
            if batch_path.exists() and not overwrite:
                batch_payload = _load_batch_payload(batch_path)
                if _is_compatible_cached_batch(batch_payload, batch_names):
                    print(f"Using cached batch: {batch_path.relative_to(PROJECT_ROOT).as_posix()}")
                else:
                    print(f"Cached batch mismatch. Refreshing {batch_path.relative_to(PROJECT_ROOT).as_posix()}.")
                    response_payload = call_deepseek_json(system_prompt, user_prompt)
                    batch_payload = _save_batch_payload(batch_path, batch_index, size, spec.sample_label, batch_names, system_prompt, user_prompt, response_payload)
                    if REQUEST_SLEEP_SECONDS > 0:
                        time.sleep(REQUEST_SLEEP_SECONDS)
            else:
                response_payload = call_deepseek_json(system_prompt, user_prompt)
                batch_payload = _save_batch_payload(batch_path, batch_index, size, spec.sample_label, batch_names, system_prompt, user_prompt, response_payload)
                if REQUEST_SLEEP_SECONDS > 0:
                    time.sleep(REQUEST_SLEEP_SECONDS)
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            error_message = str(exc)
            print(f"Failed batch {batch_index:06d}: {error_message}")
            _append_jsonl(spec.failed_path, {"sample_label": spec.sample_label, "sample_size": size, "batch_index": batch_index, "names": batch_names, "error": error_message})
            continue
        try:
            validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(batch_index=batch_index, batch_names=batch_names, response_json=batch_payload.get("response_json", {}))
        except ValueError as exc:
            failed_batch_count += 1
            error_message = str(exc)
            print(f"Invalid batch JSON {batch_index:06d}: {error_message}")
            _append_jsonl(spec.failed_path, {"sample_label": spec.sample_label, "sample_size": size, "batch_index": batch_index, "names": batch_names, "error": error_message})
            continue
        for warning in warnings:
            print(f"Warning: {warning}")
        for missing_name in missing_names:
            missing_name_count += 1
            _append_jsonl(spec.missing_path, {"sample_label": spec.sample_label, "sample_size": size, "batch_index": batch_index, "name": missing_name, "warning": f"Missing score for name: {missing_name}"})
        unexpected_name_count += len(unexpected_names)
        all_validated_items.extend(validated_items)
    scores_df = _build_scored_rows(sample_df, all_validated_items)
    if not scores_df.empty:
        for field_name in ("rule_score", "plausibility", "commonness", "creativity", "phonetic", "idol_fit", "foreign_name_fit", "game_style_fit", "risk", "final_score"):
            scores_df[field_name] = pd.to_numeric(scores_df[field_name], errors="raise")
        order_map = {name: index for index, name in enumerate(sample_names)}
        scores_df["__order"] = scores_df["name"].map(order_map)
        scores_df = scores_df.sort_values("__order").drop(columns="__order").reset_index(drop=True)
    spec.scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(spec.scores_path, index=False, encoding="utf-8-sig")
    _write_report(spec, sample_df, scores_df, missing_name_count, failed_batch_count, unexpected_name_count)
    print(f"Scored names: {len(scores_df)}")
    print(f"Failed batches: {failed_batch_count}")
    print(f"Missing names: {missing_name_count}")
    print(f"Unexpected input-outside names: {unexpected_name_count}")
    print(f"Saved {spec.scores_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {spec.report_path.relative_to(PROJECT_ROOT).as_posix()}")


def score_name_sample(size: int, dry_run: bool, overwrite: bool) -> None:
    if size <= 0:
        raise ValueError("--size must be a positive integer")
    _score_name_sample_with_spec(_v1_score_spec(size), size, dry_run, overwrite)


def score_name_sample_v2(size: int, dry_run: bool, overwrite: bool) -> None:
    if size <= 0:
        raise ValueError("--size must be a positive integer")
    _score_name_sample_with_spec(_v2_score_spec(size), size, dry_run, overwrite)


def score_name_sample_v3(size: int, dry_run: bool, overwrite: bool) -> None:
    if size <= 0:
        raise ValueError("--size must be a positive integer")
    _score_name_sample_with_spec(_v3_score_spec(size), size, dry_run, overwrite)


def _combined_top_table_lines(df: pd.DataFrame, title: str, sort_columns: list[str], limit: int) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| name | source_sample | final_score | foreign_name_fit | idol_fit | game_style_fit | phonetic | risk |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if df.empty:
        lines.append("| - | - | - | - | - | - | - | - |")
        lines.append("")
        return lines
    top_df = df.sort_values(sort_columns, ascending=[False] * len(sort_columns)).head(limit)
    for row in top_df.to_dict(orient="records"):
        lines.append(f"| {row['name']} | {row['source_sample']} | {row['final_score']} | {row['foreign_name_fit']} | {row['idol_fit']} | {row['game_style_fit']} | {row['phonetic']} | {row['risk']} |")
    lines.append("")
    return lines


def report_name_scores_combined() -> None:
    ensure_dirs()
    frames = [
        _load_optional_csv(NAME_SCORES_SAMPLE_PATH, source_sample="sample_120"),
        _load_optional_csv(_score_v2_path(240), source_sample="sample_v2_240"),
        _load_optional_csv(_score_v3_path(500), source_sample="sample_v3_500"),
    ]
    frames = [frame for frame in frames if not frame.empty]
    if len(frames) < 3:
        raise FileNotFoundError("Missing one or more sample score files. Expected sample_120, sample_v2_240, and sample_v3_500.")
    combined_raw_df = pd.concat(frames, ignore_index=True)
    combined_raw_df["source_priority"] = combined_raw_df["source_sample"].map({"sample_120": 1, "sample_v2_240": 2, "sample_v3_500": 3})
    duplicate_count = int(combined_raw_df.duplicated(subset=["name"]).sum())
    combined_df = combined_raw_df.sort_values(["name", "source_priority", "final_score"], ascending=[True, False, False]).drop_duplicates(subset=["name"], keep="first").drop(columns=["source_priority"]).reset_index(drop=True)
    combined_df.to_csv(NAME_SCORES_COMBINED_PATH, index=False, encoding="utf-8-sig")
    remaining_to_full = max(len(load_rule_filtered_candidates()) - len(combined_df), 0)
    top_100_df = _sorted_scores_df(combined_df).head(100)
    top_100_second_distribution = Counter(top_100_df["second_char"])
    high_score_low_risk_df = combined_df.loc[(combined_df["final_score"].astype(float) >= 80) & (combined_df["risk"].astype(float) <= 3)]
    high_game_style_df = combined_df.loc[(combined_df["game_style_fit"].astype(float) >= 8) & (combined_df["final_score"].astype(float) >= 75)]
    high_foreign_df = combined_df.loc[(combined_df["foreign_name_fit"].astype(float) >= 8) & (combined_df["final_score"].astype(float) >= 75)]
    high_idol_df = combined_df.loc[(combined_df["idol_fit"].astype(float) >= 8) & (combined_df["final_score"].astype(float) >= 75)]
    lines = [
        "# Name Score Combined Samples Report",
        "",
        f"- total scored unique names: {len(combined_df)}",
        f"- duplicate names across sample files: {duplicate_count}",
        "- duplicate handling strategy: keep the latest sample result (v3 > v2 > v1), then higher final_score on ties.",
        f"- remaining retained candidates not yet scored: {remaining_to_full}",
        "",
        "## Score Distribution",
        "",
    ]
    lines.extend(_format_score_distribution(combined_df))
    lines.append("")
    lines.extend(_combined_top_table_lines(combined_df, "Combined Top 100", ["final_score", "foreign_name_fit", "idol_fit", "game_style_fit", "phonetic", "rule_score"], 100))
    lines.extend(_combined_top_table_lines(combined_df, "Final Score Top 50", ["final_score", "foreign_name_fit", "idol_fit", "game_style_fit", "phonetic"], 50))
    lines.extend(_combined_top_table_lines(combined_df, "Foreign Name Fit Top 50", ["foreign_name_fit", "final_score", "idol_fit", "game_style_fit", "phonetic"], 50))
    lines.extend(_combined_top_table_lines(combined_df, "Idol Fit Top 50", ["idol_fit", "final_score", "foreign_name_fit", "game_style_fit", "phonetic"], 50))
    lines.extend(_combined_top_table_lines(combined_df, "Game Style Fit Top 50", ["game_style_fit", "final_score", "foreign_name_fit", "idol_fit", "phonetic"], 50))
    lines.extend(_combined_top_table_lines(combined_df, "Phonetic Top 50", ["phonetic", "final_score", "foreign_name_fit", "idol_fit", "game_style_fit"], 50))
    lines.extend(_combined_top_table_lines(high_score_low_risk_df, "High Score Low Risk", ["final_score", "phonetic", "foreign_name_fit", "idol_fit"], 100))
    lines.extend(_combined_top_table_lines(high_game_style_df, "High Game Style Fit", ["game_style_fit", "final_score", "foreign_name_fit", "idol_fit"], 100))
    lines.extend(_combined_top_table_lines(high_foreign_df, "High Foreign Name Fit", ["foreign_name_fit", "final_score", "idol_fit", "phonetic"], 100))
    lines.extend(_combined_top_table_lines(high_idol_df, "High Idol Fit", ["idol_fit", "final_score", "foreign_name_fit", "phonetic"], 100))
    lines.extend(_distribution_table_lines("Top 100 Second-Char Distribution", top_100_second_distribution, limit=30))
    lines.extend(["## Limitation", "", LIMITATION_NOTE, ""])
    NAME_SCORE_COMBINED_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Combined unique scored names: {len(combined_df)}")
    print(f"Duplicate names across sample files: {duplicate_count}")
    print(f"Remaining retained candidates not yet scored: {remaining_to_full}")
    print(f"Saved {NAME_SCORES_COMBINED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {NAME_SCORE_COMBINED_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _hash_names(names: list[str]) -> str:
    return _hash_text("\n".join(names))


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _reset_jsonl_output(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(json.loads(stripped))
    return records


def _coerce_score_columns(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    coerced_df = scores_df.copy()
    numeric_columns = (
        "rule_score",
        "plausibility",
        "commonness",
        "creativity",
        "phonetic",
        "idol_fit",
        "foreign_name_fit",
        "game_style_fit",
        "risk",
        "final_score",
    )
    for column in numeric_columns:
        if column in coerced_df.columns:
            coerced_df[column] = pd.to_numeric(coerced_df[column], errors="raise")
    return coerced_df


def _sort_by_input_order(scores_df: pd.DataFrame, ordered_names: list[str]) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    order_map = {name: index for index, name in enumerate(ordered_names)}
    sorted_df = scores_df.copy()
    sorted_df["__order"] = sorted_df["name"].map(order_map).fillna(len(order_map))
    return sorted_df.sort_values(["__order", "name"]).drop(columns="__order").reset_index(drop=True)


def _build_full_round1_execution_plan(meta: dict) -> None:
    lines = [
        "# Full Round1 Execution Plan",
        "",
        f"- generated_at: {meta.get('generated_at', '')}",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining names: {meta.get('remaining_count', 0)}",
        f"- batch size: {meta.get('batch_size', BATCH_SIZE)}",
        f"- full batch total: {meta.get('estimated_batch_count', 0)}",
        f"- model: {meta.get('model', DEEPSEEK_MODEL)}",
        f"- prompt hash: {meta.get('prompt_hash', '')}",
        f"- cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        "",
        "## Commands",
        "",
        "- dry-run: `python -m src.main score-names-full-round1 --dry-run`",
        "- smoke test 3 batches: `python -m src.main score-names-full-round1 --max-new-batches 3`",
        "- smoke test 10 more batches: `python -m src.main score-names-full-round1 --max-new-batches 10`",
        "- status only: `python -m src.main score-names-full-round1 --status`",
        "- full run after confirmation: `python -m src.main score-names-full-round1`",
        "",
        "## Resume",
        "",
        "- Existing compatible cached batches in `outputs/scored/name_score_batches/full_round1/` will be reused.",
        "- `--max-new-batches N` only limits newly called API batches and does not count cache hits.",
        "- You can rerun the same command after an interruption to continue from the remaining uncached batches.",
        "",
        "## Reuse Notes",
        "",
        f"- reused_without_full_signature_check: {meta.get('reused_without_full_signature_check', False)}",
        f"- reuse note: {meta.get('reuse_note', '') or 'none'}",
        "",
        "## Limitation",
        "",
        "Full round1 is for systematic elimination and ranking only. It cannot represent any official name decision.",
        "",
    ]
    FULL_ROUND1_EXECUTION_PLAN_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_name_full_round1() -> None:
    ensure_dirs()
    retained_df = _load_candidates_with_features().copy()
    if retained_df.empty:
        raise ValueError("Retained candidate pool is empty. Run rule-filter first.")

    combined_df = _load_optional_csv(NAME_SCORES_COMBINED_PATH)
    if combined_df.empty:
        raise FileNotFoundError(
            f"Missing required file: {NAME_SCORES_COMBINED_PATH}. "
            "Run `python -m src.main report-name-scores-combined` first."
        )

    combined_df = combined_df.drop_duplicates(subset=["name"], keep="first").copy()
    retained_name_set = set(retained_df["name"].tolist())
    reused_df = combined_df.loc[combined_df["name"].isin(retained_name_set)].copy().reset_index(drop=True)
    remaining_df = retained_df.loc[~retained_df["name"].isin(set(reused_df["name"].tolist()))].copy().reset_index(drop=True)
    retained_df = retained_df.reset_index(drop=True)

    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    reused_without_signature_check = not {"model", "prompt_hash"}.issubset(reused_df.columns)
    meta = {
        "generated_at": _utc_now_iso(),
        "retained_count": int(len(retained_df)),
        "reused_count": int(len(reused_df)),
        "remaining_count": int(len(remaining_df)),
        "batch_size": BATCH_SIZE,
        "estimated_batch_count": int(ceil(len(remaining_df) / BATCH_SIZE)) if len(remaining_df) else 0,
        "model": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "reused_without_full_signature_check": reused_without_signature_check,
        "reuse_note": "REUSED_WITHOUT_FULL_SIGNATURE_CHECK" if reused_without_signature_check else "",
        "reused_source_samples": (
            dict(Counter(reused_df["source_sample"].tolist()))
            if "source_sample" in reused_df.columns
            else {}
        ),
    }

    retained_df.to_csv(FULL_ROUND1_INPUT_PATH, index=False, encoding="utf-8-sig")
    remaining_df.to_csv(FULL_ROUND1_REMAINING_PATH, index=False, encoding="utf-8-sig")
    reused_df.to_csv(FULL_ROUND1_REUSED_PATH, index=False, encoding="utf-8-sig")
    _write_json(FULL_ROUND1_META_PATH, meta)
    _build_full_round1_executionPlan_PLACEHOLDER = None
    _build_full_round1_execution_plan(meta)

    print(f"Retained total: {len(retained_df)}")
    print(f"Reused scored names: {len(reused_df)}")
    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Estimated full batches: {meta['estimated_batch_count']}")
    if reused_without_signature_check:
        print("Reuse note: REUSED_WITHOUT_FULL_SIGNATURE_CHECK")
    print(f"Saved {FULL_ROUND1_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REUSED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _full_round1_batch_path(batch_index: int) -> Path:
    return FULL_ROUND1_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _save_full_round1_batch_payload(
    batch_path: Path,
    batch_index: int,
    names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
    prompt_hash: str,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "run_label": "full_round1",
        "created_at": _utc_now_iso(),
        "names": names,
        "name_hash": _hash_names(names),
        "model": response_payload["model"],
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _is_compatible_full_round1_batch(batch_payload: dict, batch_names: list[str], prompt_hash: str) -> bool:
    return (
        isinstance(batch_payload.get("names"), list)
        and batch_payload.get("names") == batch_names
        and batch_payload.get("name_hash") == _hash_names(batch_names)
        and batch_payload.get("prompt_hash") == prompt_hash
    )


def _append_timing_record(payload: dict) -> None:
    _append_jsonl(FULL_ROUND1_TIMING_PATH, payload)


def _latest_timing_records() -> dict[int, dict]:
    latest: dict[int, dict] = {}
    for record in _load_jsonl(FULL_ROUND1_TIMING_PATH):
        batch_id = record.get("batch_id")
        if isinstance(batch_id, int):
            latest[batch_id] = record
    return latest


def _scenario_lines(batch_count: int) -> list[str]:
    lines = [
        "## Scenario Estimates",
        "",
        "| seconds_per_batch | estimated_total |",
        "| --- | --- |",
    ]
    for seconds in (5, 10, 20, 30, 60):
        total_seconds = batch_count * seconds
        lines.append(f"| {seconds} | {total_seconds / 3600:.2f} h |")
    lines.append("")
    return lines


def _timing_stats_from_records(records: list[dict]) -> tuple[float | None, float | None, float | None]:
    elapsed = [float(record["elapsed_seconds"]) for record in records if record.get("api_called") and record.get("success")]
    if not elapsed:
        return None, None, None
    sorted_elapsed = sorted(elapsed)
    p90_index = max(0, ceil(len(sorted_elapsed) * 0.9) - 1)
    return (
        float(statistics.mean(sorted_elapsed)),
        float(statistics.median(sorted_elapsed)),
        float(sorted_elapsed[p90_index]),
    )


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.2f} s"
    return f"{seconds / 3600:.2f} h"


def _write_full_round1_timing_report(
    *,
    meta: dict,
    completed_batch_count: int,
    new_api_batch_count: int,
    cache_hit_count: int,
    failed_batch_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
) -> dict:
    batch_total = int(meta.get("estimated_batch_count", 0))
    remaining_batch_count = max(batch_total - completed_batch_count, 0)
    latest_records = list(_latest_timing_records().values())
    avg_seconds, median_seconds, p90_seconds = _timing_stats_from_records(latest_records)
    estimated_total_seconds = avg_seconds * batch_total if avg_seconds is not None else None
    estimated_remaining_seconds = avg_seconds * remaining_batch_count if avg_seconds is not None else None
    lines = [
        "# Full Round1 Timing Report",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining total: {meta.get('remaining_count', 0)}",
        f"- full batch total: {batch_total}",
        f"- completed full batches: {completed_batch_count}",
        f"- remaining full batches: {remaining_batch_count}",
        f"- newly called API batches in latest run: {new_api_batch_count}",
        f"- cache-hit batches in latest run: {cache_hit_count}",
        f"- failed batches in latest run: {failed_batch_count}",
        f"- missing names in latest run: {missing_name_count}",
        f"- input-outside names in latest run: {unexpected_name_count}",
        f"- average API batch time: {_format_duration(avg_seconds)}",
        f"- median API batch time: {_format_duration(median_seconds)}",
        f"- p90 API batch time: {_format_duration(p90_seconds)}",
        f"- estimated full total time: {_format_duration(estimated_total_seconds)}",
        f"- estimated remaining time: {_format_duration(estimated_remaining_seconds)}",
        "",
    ]
    lines.extend(_scenario_lines(batch_total))
    recommendation = "not enough timing data yet"
    if avg_seconds is not None:
        recommendation = "safe to launch full if you can tolerate the estimated runtime and API spend"
        if estimated_total_seconds is not None and estimated_total_seconds > 24 * 3600:
            recommendation = "consider a larger smoke test or a staged launch because the ETA is long"
    lines.extend(
        [
            "## Recommendation",
            "",
            f"- {recommendation}",
            "",
            "## Limitation",
            "",
            "This timing estimate is based on current smoke-test behavior and may shift with network conditions or model-side variance.",
            "",
        ]
    )
    FULL_ROUND1_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return {
        "average_seconds": avg_seconds,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "estimated_total_seconds": estimated_total_seconds,
        "estimated_remaining_seconds": estimated_remaining_seconds,
    }


def _load_full_round1_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if not FULL_ROUND1_INPUT_PATH.exists() or not FULL_ROUND1_REMAINING_PATH.exists() or not FULL_ROUND1_META_PATH.exists():
        raise FileNotFoundError(
            "Missing full round1 input files. Run `python -m src.main build-name-full-round1` first."
        )
    full_input_df = _load_sample_df(FULL_ROUND1_INPUT_PATH)
    remaining_df = _load_sample_df(FULL_ROUND1_REMAINING_PATH)
    reused_df = _load_optional_csv(FULL_ROUND1_REUSED_PATH)
    meta = _load_json(FULL_ROUND1_META_PATH)
    return full_input_df, remaining_df, reused_df, meta


def _collect_full_round1_cached_scores(
    remaining_df: pd.DataFrame,
    *,
    prompt_hash: str,
    record_cache_hits: bool,
) -> tuple[list[dict], int, int, int, set[int]]:
    all_validated_items: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    remaining_names = remaining_df["name"].tolist()
    batches = _chunk_list(remaining_names, BATCH_SIZE)
    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _full_round1_batch_path(batch_index)
        if not batch_path.exists():
            continue
        started_at = _utc_now_iso()
        timer_start = time.perf_counter()
        try:
            batch_payload = _load_batch_payload(batch_path)
            if not _is_compatible_full_round1_batch(batch_payload, batch_names, prompt_hash):
                continue
            validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=batch_payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            all_validated_items.extend(validated_items)
            completed_batches.add(batch_index)
            if record_cache_hits:
                elapsed_seconds = time.perf_counter() - timer_start
                _append_timing_record(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(elapsed_seconds, 4),
                        "success": True,
                        "missing_count": len(missing_names),
                        "extra_count": len(unexpected_names),
                        "failed": False,
                    }
                )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            if record_cache_hits:
                elapsed_seconds = time.perf_counter() - timer_start
                _append_timing_record(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(elapsed_seconds, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": str(exc),
                },
            )
    return all_validated_items, missing_name_count, unexpected_name_count, failed_batch_count, completed_batches


def _write_full_round1_score_outputs(
    *,
    full_input_df: pd.DataFrame,
    remaining_df: pd.DataFrame,
    reused_df: pd.DataFrame,
    validated_items: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    new_scores_df = _build_scored_rows(remaining_df, validated_items)
    new_scores_df = _coerce_score_columns(new_scores_df)
    new_scores_df = _sort_by_input_order(new_scores_df, remaining_df["name"].tolist())
    reused_scores_df = _coerce_score_columns(reused_df)
    partial_df = pd.concat([reused_scores_df, new_scores_df], ignore_index=True, sort=False)
    partial_df = _sort_by_input_order(partial_df, full_input_df["name"].tolist())
    FULL_ROUND1_NEW_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_scores_df.to_csv(FULL_ROUND1_NEW_SCORES_PATH, index=False, encoding="utf-8-sig")
    partial_df.to_csv(FULL_ROUND1_PARTIAL_SCORES_PATH, index=False, encoding="utf-8-sig")
    return new_scores_df, partial_df


def score_name_full_round1(
    *,
    dry_run: bool = False,
    max_new_batches: int | None = None,
    status: bool = False,
) -> None:
    ensure_dirs()
    FULL_ROUND1_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    full_input_df, remaining_df, reused_df, meta = _load_full_round1_inputs()
    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    remaining_names = remaining_df["name"].tolist()
    batches = _chunk_list(remaining_names, BATCH_SIZE)

    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Full batch total: {len(batches)}")
    print(f"Batch cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")

    if dry_run:
        _build_full_round1_execution_plan(meta)
        print("Dry run only. No DeepSeek requests will be sent.")
        print("System prompt:")
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(batches[0]))
        print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        _reset_jsonl_output(FULL_ROUND1_MISSING_PATH)
        _reset_jsonl_output(FULL_ROUND1_FAILED_PATH)
        validated_items, missing_name_count, unexpected_name_count, failed_batch_count, completed_batches = _collect_full_round1_cached_scores(
            remaining_df,
            prompt_hash=prompt_hash,
            record_cache_hits=False,
        )
        new_scores_df, partial_df = _write_full_round1_score_outputs(
            full_input_df=full_input_df,
            remaining_df=remaining_df,
            reused_df=reused_df,
            validated_items=validated_items,
        )
        timing_stats = _write_full_round1_timing_report(
            meta=meta,
            completed_batch_count=len(completed_batches),
            new_api_batch_count=0,
            cache_hit_count=0,
            failed_batch_count=failed_batch_count,
            missing_name_count=missing_name_count,
            unexpected_name_count=unexpected_name_count,
        )
        print("Status only. No DeepSeek requests sent.")
        print(f"Completed full batches: {len(completed_batches)}")
        print(f"Remaining full batches: {max(len(batches) - len(completed_batches), 0)}")
        if timing_stats["estimated_remaining_seconds"] is not None:
            print(f"Estimated remaining time: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
            print(f"Estimated full total time: {_format_duration(timing_stats['estimated_total_seconds'])}")
        print(f"New full scores available: {len(new_scores_df)}")
        print(f"Partial combined scores available: {len(partial_df)}")
        print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    _reset_jsonl_output(FULL_ROUND1_MISSING_PATH)
    _reset_jsonl_output(FULL_ROUND1_FAILED_PATH)
    all_validated_items: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    new_api_batch_count = 0
    cache_hit_count = 0

    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _full_round1_batch_path(batch_index)
        user_prompt = build_name_score_user_prompt(batch_names)
        started_at = _utc_now_iso()
        timer_start = time.perf_counter()
        used_cache = False

        if batch_path.exists():
            try:
                cached_payload = _load_batch_payload(batch_path)
                if _is_compatible_full_round1_batch(cached_payload, batch_names, prompt_hash):
                    validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                        batch_index=batch_index,
                        batch_names=batch_names,
                        response_json=cached_payload.get("response_json", {}),
                    )
                    for warning in warnings:
                        print(f"Warning: {warning}")
                    for missing_name in missing_names:
                        missing_name_count += 1
                        _append_jsonl(
                            FULL_ROUND1_MISSING_PATH,
                            {
                                "run_label": "full_round1",
                                "batch_index": batch_index,
                                "name": missing_name,
                                "warning": f"Missing score for name: {missing_name}",
                            },
                        )
                    unexpected_name_count += len(unexpected_names)
                    all_validated_items.extend(validated_items)
                    completed_batches.add(batch_index)
                    cache_hit_count += 1
                    used_cache = True
                    elapsed_seconds = time.perf_counter() - timer_start
                    _append_timing_record(
                        {
                            "batch_id": batch_index,
                            "input_count": len(batch_names),
                            "cache_hit": True,
                            "api_called": False,
                            "started_at": started_at,
                            "ended_at": _utc_now_iso(),
                            "elapsed_seconds": round(elapsed_seconds, 4),
                            "success": True,
                            "missing_count": len(missing_names),
                            "extra_count": len(unexpected_names),
                            "failed": False,
                        }
                    )
                    print(f"Using cached batch: {batch_path.relative_to(PROJECT_ROOT).as_posix()}")
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                failed_batch_count += 1
                elapsed_seconds = time.perf_counter() - timer_start
                _append_timing_record(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(elapsed_seconds, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )
                _append_jsonl(
                    FULL_ROUND1_FAILED_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "names": batch_names,
                        "error": str(exc),
                    },
                )

        if used_cache:
            continue

        if max_new_batches is not None and new_api_batch_count >= max_new_batches:
            continue

        try:
            response_payload = call_deepseek_json(system_prompt, user_prompt)
            batch_payload = _save_full_round1_batch_payload(
                batch_path,
                batch_index,
                batch_names,
                system_prompt,
                user_prompt,
                response_payload,
                prompt_hash,
            )
            validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=batch_payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            all_validated_items.extend(validated_items)
            completed_batches.add(batch_index)
            new_api_batch_count += 1
            elapsed_seconds = time.perf_counter() - timer_start
            _append_timing_record(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": False,
                    "api_called": True,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_seconds": round(elapsed_seconds, 4),
                    "success": True,
                    "missing_count": len(missing_names),
                    "extra_count": len(unexpected_names),
                    "failed": False,
                }
            )
            print(f"Scored batch: {batch_index:06d}")
            if REQUEST_SLEEP_SECONDS > 0:
                time.sleep(REQUEST_SLEEP_SECONDS)
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            elapsed_seconds = time.perf_counter() - timer_start
            _append_timing_record(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": False,
                    "api_called": True,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_seconds": round(elapsed_seconds, 4),
                    "success": False,
                    "missing_count": 0,
                    "extra_count": 0,
                    "failed": True,
                }
            )
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": str(exc),
                },
            )
            print(f"Failed batch {batch_index:06d}: {exc}")

    new_scores_df, partial_df = _write_full_round1_score_outputs(
        full_input_df=full_input_df,
        remaining_df=remaining_df,
        reused_df=reused_df,
        validated_items=all_validated_items,
    )
    timing_stats = _write_full_round1_timing_report(
        meta=meta,
        completed_batch_count=len(completed_batches),
        new_api_batch_count=new_api_batch_count,
        cache_hit_count=cache_hit_count,
        failed_batch_count=failed_batch_count,
        missing_name_count=missing_name_count,
        unexpected_name_count=unexpected_name_count,
    )

    print(f"New API batches this run: {new_api_batch_count}")
    print(f"Cache-hit batches this run: {cache_hit_count}")
    print(f"Completed full batches: {len(completed_batches)}")
    print(f"Remaining full batches: {max(len(batches) - len(completed_batches), 0)}")
    print(f"New full scores written: {len(new_scores_df)}")
    print(f"Partial combined scores written: {len(partial_df)}")
    print(f"Failed batches: {failed_batch_count}")
    print(f"Missing names: {missing_name_count}")
    print(f"Input-outside names: {unexpected_name_count}")
    if timing_stats["average_seconds"] is not None:
        print(f"Average seconds per API batch: {timing_stats['average_seconds']:.2f}")
        print(f"Median seconds per API batch: {timing_stats['median_seconds']:.2f}")
        print(f"P90 seconds per API batch: {timing_stats['p90_seconds']:.2f}")
        print(f"Estimated full total time: {_format_duration(timing_stats['estimated_total_seconds'])}")
        print(f"Estimated remaining time: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
    print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _hash_names(names: list[str]) -> str:
    return _hash_text("\n".join(names))


def _to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _reset_jsonl_output(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(json.loads(stripped))
    return records


def _coerce_score_columns(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    coerced_df = scores_df.copy()
    numeric_columns = (
        "rule_score",
        "plausibility",
        "commonness",
        "creativity",
        "phonetic",
        "idol_fit",
        "foreign_name_fit",
        "game_style_fit",
        "risk",
        "final_score",
    )
    for column in numeric_columns:
        if column in coerced_df.columns:
            coerced_df[column] = pd.to_numeric(coerced_df[column], errors="raise")
    return coerced_df


def _sort_by_input_order(scores_df: pd.DataFrame, ordered_names: list[str]) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    order_map = {name: index for index, name in enumerate(ordered_names)}
    sorted_df = scores_df.copy()
    sorted_df["__order"] = sorted_df["name"].map(order_map).fillna(len(order_map))
    return sorted_df.sort_values(["__order", "name"]).drop(columns="__order").reset_index(drop=True)


def _top_table_with_sample_lines(df: pd.DataFrame, title: str, sort_columns: list[str], limit: int) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| name | source_sample | final_score | foreign_name_fit | idol_fit | game_style_fit | phonetic | risk |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if df.empty:
        lines.append("| - | - | - | - | - | - | - | - |")
        lines.append("")
        return lines
    top_df = df.sort_values(sort_columns, ascending=[False] * len(sort_columns)).head(limit)
    for row in top_df.to_dict(orient="records"):
        lines.append(
            f"| {row['name']} | {row.get('source_sample', '')} | {row['final_score']} | "
            f"{row['foreign_name_fit']} | {row['idol_fit']} | {row['game_style_fit']} | "
            f"{row['phonetic']} | {row['risk']} |"
        )
    lines.append("")
    return lines


def _build_full_round1_execution_plan(meta: dict) -> None:
    lines = [
        "# Full Round1 Execution Plan",
        "",
        f"- generated_at: {meta.get('generated_at', '')}",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining names: {meta.get('remaining_count', 0)}",
        f"- batch size: {meta.get('batch_size', BATCH_SIZE)}",
        f"- full batch total: {meta.get('estimated_batch_count', 0)}",
        f"- model: {meta.get('model', DEEPSEEK_MODEL)}",
        f"- prompt hash: {meta.get('prompt_hash', '')}",
        f"- cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        "",
        "## Commands",
        "",
        "- dry-run: `python -m src.main score-names-full-round1 --dry-run`",
        "- smoke test 3 batches: `python -m src.main score-names-full-round1 --max-new-batches 3`",
        "- smoke test 10 more batches: `python -m src.main score-names-full-round1 --max-new-batches 10`",
        "- status only: `python -m src.main score-names-full-round1 --status`",
        "- full run after confirmation: `python -m src.main score-names-full-round1`",
        "",
        "## Resume",
        "",
        "- Existing compatible cached batches in `outputs/scored/name_score_batches/full_round1/` will be reused.",
        "- `--max-new-batches N` only limits newly called API batches and does not count cache hits.",
        "- You can rerun the same command after an interruption to continue from the remaining uncached batches.",
        "",
        "## Reuse Notes",
        "",
        f"- reused_without_full_signature_check: {meta.get('reused_without_full_signature_check', False)}",
        f"- reuse note: {meta.get('reuse_note', '') or 'none'}",
        "",
        "## Limitation",
        "",
        "Full round1 is for systematic elimination and ranking only. It cannot represent any official name decision.",
        "",
    ]
    FULL_ROUND1_EXECUTION_PLAN_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_name_full_round1() -> None:
    ensure_dirs()
    retained_df = _load_candidates_with_features().copy()
    if retained_df.empty:
        raise ValueError("Retained candidate pool is empty. Run rule-filter first.")
    combined_df = _load_optional_csv(NAME_SCORES_COMBINED_PATH)
    if combined_df.empty:
        raise FileNotFoundError(
            f"Missing required file: {NAME_SCORES_COMBINED_PATH}. "
            "Run `python -m src.main report-name-scores-combined` first."
        )

    combined_df = combined_df.drop_duplicates(subset=["name"], keep="first").copy()
    retained_name_set = set(retained_df["name"].tolist())
    reused_df = combined_df.loc[combined_df["name"].isin(retained_name_set)].copy()
    reused_name_set = set(reused_df["name"].tolist())
    remaining_df = retained_df.loc[~retained_df["name"].isin(reused_name_set)].copy()

    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    reused_without_signature_check = not {"model", "prompt_hash"}.issubset(reused_df.columns)
    meta = {
        "generated_at": _utc_now_iso(),
        "retained_count": int(len(retained_df)),
        "reused_count": int(len(reused_df)),
        "remaining_count": int(len(remaining_df)),
        "batch_size": BATCH_SIZE,
        "estimated_batch_count": int(ceil(len(remaining_df) / BATCH_SIZE)) if len(remaining_df) else 0,
        "model": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "reused_without_full_signature_check": reused_without_signature_check,
        "reuse_note": (
            "REUSED_WITHOUT_FULL_SIGNATURE_CHECK"
            if reused_without_signature_check
            else ""
        ),
        "reused_source_samples": Counter(reused_df["source_sample"].tolist()) if "source_sample" in reused_df.columns else {},
    }

    retained_df.to_csv(FULL_ROUND1_INPUT_PATH, index=False, encoding="utf-8-sig")
    remaining_df.to_csv(FULL_ROUND1_REMAINING_PATH, index=False, encoding="utf-8-sig")
    reused_df.to_csv(FULL_ROUND1_REUSED_PATH, index=False, encoding="utf-8-sig")
    _write_json(FULL_ROUND1_META_PATH, meta)
    _build_full_round1_execution_plan(meta)

    print(f"Retained total: {len(retained_df)}")
    print(f"Reused scored names: {len(reused_df)}")
    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Estimated full batches: {meta['estimated_batch_count']}")
    if reused_without_signature_check:
        print("Reuse note: REUSED_WITHOUT_FULL_SIGNATURE_CHECK")
    print(f"Saved {FULL_ROUND1_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REUSED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _full_round1_batch_path(batch_index: int) -> Path:
    return FULL_ROUND1_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _save_full_round1_batch_payload(
    batch_path: Path,
    batch_index: int,
    names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
    prompt_hash: str,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "run_label": "full_round1",
        "created_at": _utc_now_iso(),
        "names": names,
        "name_hash": _hash_names(names),
        "model": response_payload["model"],
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _is_compatible_full_round1_batch(batch_payload: dict, batch_names: list[str], prompt_hash: str) -> bool:
    return (
        isinstance(batch_payload.get("names"), list)
        and batch_payload.get("names") == batch_names
        and batch_payload.get("name_hash") == _hash_names(batch_names)
        and batch_payload.get("prompt_hash") == prompt_hash
    )


def _append_timing_record(payload: dict) -> None:
    _append_jsonl(FULL_ROUND1_TIMING_PATH, payload)


def _latest_timing_records() -> dict[int, dict]:
    latest: dict[int, dict] = {}
    for record in _load_jsonl(FULL_ROUND1_TIMING_PATH):
        batch_id = record.get("batch_id")
        if isinstance(batch_id, int):
            latest[batch_id] = record
    return latest


def _scenario_lines(batch_count: int) -> list[str]:
    lines = [
        "## Scenario Estimates",
        "",
        "| seconds_per_batch | estimated_total |",
        "| --- | --- |",
    ]
    for seconds in (5, 10, 20, 30, 60):
        total_seconds = batch_count * seconds
        lines.append(f"| {seconds} | {total_seconds / 3600:.2f} h |")
    lines.append("")
    return lines


def _timing_stats_from_records(records: list[dict]) -> tuple[float | None, float | None, float | None]:
    elapsed = [float(record["elapsed_seconds"]) for record in records if record.get("api_called") and record.get("success")]
    if not elapsed:
        return None, None, None
    sorted_elapsed = sorted(elapsed)
    p90_index = max(0, ceil(len(sorted_elapsed) * 0.9) - 1)
    return (
        float(statistics.mean(sorted_elapsed)),
        float(statistics.median(sorted_elapsed)),
        float(sorted_elapsed[p90_index]),
    )


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.2f} s"
    return f"{seconds / 3600:.2f} h"


def _write_full_round1_timing_report(
    *,
    meta: dict,
    completed_batch_count: int,
    new_api_batch_count: int,
    cache_hit_count: int,
    failed_batch_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
) -> None:
    batch_total = int(meta.get("estimated_batch_count", 0))
    remaining_batch_count = max(batch_total - completed_batch_count, 0)
    latest_records = list(_latest_timing_records().values())
    avg_seconds, median_seconds, p90_seconds = _timing_stats_from_records(latest_records)
    estimated_total_seconds = avg_seconds * batch_total if avg_seconds is not None else None
    estimated_remaining_seconds = avg_seconds * remaining_batch_count if avg_seconds is not None else None
    lines = [
        "# Full Round1 Timing Report",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining total: {meta.get('remaining_count', 0)}",
        f"- full batch total: {batch_total}",
        f"- completed full batches: {completed_batch_count}",
        f"- remaining full batches: {remaining_batch_count}",
        f"- newly called API batches in latest run: {new_api_batch_count}",
        f"- cache-hit batches in latest run: {cache_hit_count}",
        f"- failed batches in latest run: {failed_batch_count}",
        f"- missing names in latest run: {missing_name_count}",
        f"- input-outside names in latest run: {unexpected_name_count}",
        f"- average API batch time: {_format_duration(avg_seconds)}",
        f"- median API batch time: {_format_duration(median_seconds)}",
        f"- p90 API batch time: {_format_duration(p90_seconds)}",
        f"- estimated full total time: {_format_duration(estimated_total_seconds)}",
        f"- estimated remaining time: {_format_duration(estimated_remaining_seconds)}",
        "",
    ]
    lines.extend(_scenario_lines(batch_total))
    recommendation = "not enough timing data yet"
    if avg_seconds is not None:
        recommendation = "safe to launch full if you can tolerate the estimated runtime and API spend"
        if estimated_total_seconds is not None and estimated_total_seconds > 24 * 3600:
            recommendation = "consider a larger smoke test or running full in multiple sessions because ETA is long"
    lines.extend(
        [
            "## Recommendation",
            "",
            f"- {recommendation}",
            "",
            "## Limitation",
            "",
            "This timing estimate is based on current smoke-test behavior and may shift with network conditions or model-side variance.",
            "",
        ]
    )
    FULL_ROUND1_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _load_full_round1_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    remaining_df = _load_sample_df(FULL_ROUND1_REMAINING_PATH)
    reused_df = _load_optional_csv(FULL_ROUND1_REUSED_PATH)
    full_input_df = _load_sample_df(FULL_ROUND1_INPUT_PATH)
    meta = _load_json(FULL_ROUND1_META_PATH)
    if not meta:
        raise FileNotFoundError(
            f"Missing required file: {FULL_ROUND1_META_PATH}. "
            "Run `python -m src.main build-name-full-round1` first."
        )
    return full_input_df, remaining_df, reused_df, meta


def _collect_full_round1_cached_scores(
    remaining_df: pd.DataFrame,
    *,
    prompt_hash: str,
    record_cache_hits: bool,
) -> tuple[list[dict], int, int, int, set[int]]:
    all_validated_items: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    remaining_names = remaining_df["name"].tolist()
    batches = _chunk_list(remaining_names, BATCH_SIZE)
    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _full_round1_batch_path(batch_index)
        if not batch_path.exists():
            continue
        started_at = _utc_now_iso()
        timer_start = time.perf_counter()
        try:
            batch_payload = _load_batch_payload(batch_path)
            if not _is_compatible_full_round1_batch(batch_payload, batch_names, prompt_hash):
                continue
            validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=batch_payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            all_validated_items.extend(validated_items)
            completed_batches.add(batch_index)
            if record_cache_hits:
                elapsed_seconds = time.perf_counter() - timer_start
                _append_timing_record(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(elapsed_seconds, 4),
                        "success": True,
                        "missing_count": len(missing_names),
                        "extra_count": len(unexpected_names),
                        "failed": False,
                    }
                )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            if record_cache_hits:
                elapsed_seconds = time.perf_counter() - timer_start
                _append_timing_record(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(elapsed_seconds, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": str(exc),
                },
            )
    return all_validated_items, missing_name_count, unexpected_name_count, failed_batch_count, completed_batches


def _write_full_round1_score_outputs(
    *,
    full_input_df: pd.DataFrame,
    remaining_df: pd.DataFrame,
    reused_df: pd.DataFrame,
    validated_items: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    new_scores_df = _build_scored_rows(remaining_df, validated_items)
    new_scores_df = _coerce_score_columns(new_scores_df)
    new_scores_df = _sort_by_input_order(new_scores_df, remaining_df["name"].tolist())
    reused_scores_df = _coerce_score_columns(reused_df)
    partial_df = pd.concat([reused_scores_df, new_scores_df], ignore_index=True, sort=False)
    partial_df = _sort_by_input_order(partial_df, full_input_df["name"].tolist())
    FULL_ROUND1_NEW_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_scores_df.to_csv(FULL_ROUND1_NEW_SCORES_PATH, index=False, encoding="utf-8-sig")
    partial_df.to_csv(FULL_ROUND1_PARTIAL_SCORES_PATH, index=False, encoding="utf-8-sig")
    return new_scores_df, partial_df


def score_name_full_round1(
    *,
    dry_run: bool = False,
    max_new_batches: int | None = None,
    status: bool = False,
) -> None:
    ensure_dirs()
    FULL_ROUND1_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    full_input_df, remaining_df, reused_df, meta = _load_full_round1_inputs()
    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    remaining_names = remaining_df["name"].tolist()
    batches = _chunk_list(remaining_names, BATCH_SIZE)

    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Full batch total: {len(batches)}")
    print(f"Batch cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")

    if dry_run:
        _build_full_round1_execution_plan(meta)
        print("Dry run only. No DeepSeek requests will be sent.")
        print("System prompt:")
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(batches[0]))
        print(f"Execution plan: {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        validated_items, missing_name_count, unexpected_name_count, failed_batch_count, completed_batches = _collect_full_round1_cached_scores(
            remaining_df,
            prompt_hash=prompt_hash,
            record_cache_hits=False,
        )
        new_scores_df, partial_df = _write_full_round1_score_outputs(
            full_input_df=full_input_df,
            remaining_df=remaining_df,
            reused_df=reused_df,
            validated_items=validated_items,
        )
        _write_full_round1_timing_report(
            meta=meta,
            completed_batch_count=len(completed_batches),
            new_api_batch_count=0,
            cache_hit_count=0,
            failed_batch_count=failed_batch_count,
            missing_name_count=missing_name_count,
            unexpected_name_count=unexpected_name_count,
        )
        print(f"Completed full batches: {len(completed_batches)}")
        print(f"Remaining full batches: {max(len(batches) - len(completed_batches), 0)}")
        print(f"New full scores available: {len(new_scores_df)}")
        print(f"Partial combined scores available: {len(partial_df)}")
        print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    _reset_jsonl_output(FULL_ROUND1_MISSING_PATH)
    _reset_jsonl_output(FULL_ROUND1_FAILED_PATH)
    all_validated_items: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    new_api_batch_count = 0
    cache_hit_count = 0

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _full_round1_batch_path(batch_index)
        user_prompt = build_name_score_user_prompt(batch_names)
        started_at = _utc_now_iso()
        timer_start = time.perf_counter()

        if batch_path.exists():
            try:
                cached_payload = _load_batch_payload(batch_path)
                if _is_compatible_full_round1_batch(cached_payload, batch_names, prompt_hash):
                    validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                        batch_index=batch_index,
                        batch_names=batch_names,
                        response_json=cached_payload.get("response_json", {}),
                    )
                    for warning in warnings:
                        print(f"Warning: {warning}")
                    for missing_name in missing_names:
                        missing_name_count += 1
                        _append_jsonl(
                            FULL_ROUND1_MISSING_PATH,
                            {
                                "run_label": "full_round1",
                                "batch_index": batch_index,
                                "name": missing_name,
                                "warning": f"Missing score for name: {missing_name}",
                            },
                        )
                    unexpected_name_count += len(unexpected_names)
                    all_validated_items.extend(validated_items)
                    completed_batches.add(batch_index)
                    cache_hit_count += 1
                    elapsed_seconds = time.perf_counter() - timer_start
                    _append_timing_record(
                        {
                            "batch_id": batch_index,
                            "input_count": len(batch_names),
                            "cache_hit": True,
                            "api_called": False,
                            "started_at": started_at,
                            "ended_at": _utc_now_iso(),
                            "elapsed_seconds": round(elapsed_seconds, 4),
                            "success": True,
                            "missing_count": len(missing_names),
                            "extra_count": len(unexpected_names),
                            "failed": False,
                        }
                    )
                    print(f"Using cached batch: {batch_path.relative_to(PROJECT_ROOT).as_posix()}")
                    continue
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                failed_batch_count += 1
                elapsed_seconds = time.perf_counter() - timer_start
                _append_timing_record(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(elapsed_seconds, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )
                _append_jsonl(
                    FULL_ROUND1_FAILED_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "names": batch_names,
                        "error": str(exc),
                    },
                )

        if max_new_batches is not None and new_api_batch_count >= max_new_batches:
            continue

        try:
            response_payload = call_deepseek_json(system_prompt, user_prompt)
            batch_payload = _save_full_round1_batch_payload(
                batch_path,
                batch_index,
                batch_names,
                system_prompt,
                user_prompt,
                response_payload,
                prompt_hash,
            )
            validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=batch_payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            all_validated_items.extend(validated_items)
            completed_batches.add(batch_index)
            new_api_batch_count += 1
            elapsed_seconds = time.perf_counter() - timer_start
            _append_timing_record(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": False,
                    "api_called": True,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_seconds": round(elapsed_seconds, 4),
                    "success": True,
                    "missing_count": len(missing_names),
                    "extra_count": len(unexpected_names),
                    "failed": False,
                }
            )
            print(f"Scored batch: {batch_index:06d}")
            if REQUEST_SLEEP_SECONDS > 0:
                time.sleep(REQUEST_SLEEP_SECONDS)
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            elapsed_seconds = time.perf_counter() - timer_start
            _append_timing_record(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": False,
                    "api_called": True,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_seconds": round(elapsed_seconds, 4),
                    "success": False,
                    "missing_count": 0,
                    "extra_count": 0,
                    "failed": True,
                }
            )
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": str(exc),
                },
            )
            print(f"Failed batch {batch_index:06d}: {exc}")

    new_scores_df, partial_df = _write_full_round1_score_outputs(
        full_input_df=full_input_df,
        remaining_df=remaining_df,
        reused_df=reused_df,
        validated_items=all_validated_items,
    )
    _write_full_round1_timing_report(
        meta=meta,
        completed_batch_count=len(completed_batches),
        new_api_batch_count=new_api_batch_count,
        cache_hit_count=cache_hit_count,
        failed_batch_count=failed_batch_count,
        missing_name_count=missing_name_count,
        unexpected_name_count=unexpected_name_count,
    )

    print(f"New API batches this run: {new_api_batch_count}")
    print(f"Cache-hit batches this run: {cache_hit_count}")
    print(f"Completed full batches: {len(completed_batches)}")
    print(f"Remaining full batches: {max(len(batches) - len(completed_batches), 0)}")
    print(f"New full scores written: {len(new_scores_df)}")
    print(f"Partial combined scores written: {len(partial_df)}")
    print(f"Failed batches: {failed_batch_count}")
    print(f"Missing names: {missing_name_count}")
    print(f"Input-outside names: {unexpected_name_count}")
    print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _hash_names(names: list[str]) -> str:
    return _hash_text("\n".join(names))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _round1_prompt_hash() -> str:
    return _hash_text(build_name_score_system_prompt())


def _coerce_scored_numeric_fields(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    numeric_fields = (
        "rule_score",
        "plausibility",
        "commonness",
        "creativity",
        "phonetic",
        "idol_fit",
        "foreign_name_fit",
        "game_style_fit",
        "risk",
        "final_score",
    )
    coerced_df = scores_df.copy()
    for field_name in numeric_fields:
        if field_name in coerced_df.columns:
            coerced_df[field_name] = pd.to_numeric(coerced_df[field_name], errors="raise")
    return coerced_df


def _sort_by_input_order(df: pd.DataFrame, ordered_names: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    order_map = {name: index for index, name in enumerate(ordered_names)}
    sorted_df = df.copy()
    sorted_df["__order"] = sorted_df["name"].map(order_map)
    sorted_df = sorted_df.sort_values(["__order", "name"]).drop(columns="__order").reset_index(drop=True)
    return sorted_df


def _existing_sample_frames() -> list[pd.DataFrame]:
    frames = [
        _load_optional_csv(NAME_SCORES_SAMPLE_PATH, source_sample="sample_120"),
        _load_optional_csv(_score_v2_path(240), source_sample="sample_v2_240"),
        _load_optional_csv(_score_v3_path(500), source_sample="sample_v3_500"),
        _load_optional_csv(NAME_SCORES_COMBINED_PATH),
    ]
    return [frame for frame in frames if not frame.empty]


def _load_combined_scores_for_full() -> pd.DataFrame:
    if NAME_SCORES_COMBINED_PATH.exists():
        combined_df = pd.read_csv(NAME_SCORES_COMBINED_PATH, encoding="utf-8-sig", keep_default_na=False)
        if not combined_df.empty:
            return combined_df
    frames = _existing_sample_frames()
    if not frames:
        raise FileNotFoundError(
            "Missing scored sample outputs. Run `python -m src.main report-name-scores-combined` first."
        )
    combined_df = pd.concat(frames, ignore_index=True)
    if "source_sample" not in combined_df.columns:
        combined_df["source_sample"] = "unknown"
    combined_df["source_priority"] = combined_df["source_sample"].map(
        {"sample_120": 1, "sample_v2_240": 2, "sample_v3_500": 3}
    ).fillna(0)
    combined_df = (
        combined_df.sort_values(["name", "source_priority", "final_score"], ascending=[True, False, False])
        .drop_duplicates(subset=["name"], keep="first")
        .drop(columns=["source_priority"])
        .reset_index(drop=True)
    )
    return combined_df


def build_name_full_round1() -> None:
    ensure_dirs()
    retained_df = _load_candidates_with_features().copy()
    combined_df = _load_combined_scores_for_full().copy()
    retained_names = set(retained_df["name"].tolist())
    reused_df = combined_df.loc[combined_df["name"].isin(retained_names)].copy()
    reused_df = reused_df.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    reused_names = set(reused_df["name"].tolist())
    remaining_df = retained_df.loc[~retained_df["name"].isin(reused_names)].copy().reset_index(drop=True)
    retained_df = retained_df.reset_index(drop=True)
    prompt_hash = _round1_prompt_hash()
    reuse_flag = not {"model", "prompt_hash"}.issubset(set(reused_df.columns))
    meta = {
        "generated_at": _utc_now_iso(),
        "retained_count": int(len(retained_df)),
        "reused_count": int(len(reused_df)),
        "remaining_count": int(len(remaining_df)),
        "batch_size": BATCH_SIZE,
        "estimated_full_batch_count": int(ceil(len(remaining_df) / BATCH_SIZE)) if len(remaining_df) else 0,
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "reused_without_full_signature_check": reuse_flag,
        "reuse_notes": [
            "REUSED_WITHOUT_FULL_SIGNATURE_CHECK"
        ]
        if reuse_flag
        else [],
        "reused_source_samples": Counter(reused_df.get("source_sample", pd.Series(dtype=str)).tolist()),
    }
    retained_df.to_csv(FULL_ROUND1_INPUT_PATH, index=False, encoding="utf-8-sig")
    remaining_df.to_csv(FULL_ROUND1_REMAINING_PATH, index=False, encoding="utf-8-sig")
    reused_df.to_csv(FULL_ROUND1_REUSED_PATH, index=False, encoding="utf-8-sig")
    _save_json(FULL_ROUND1_META_PATH, meta)
    estimated_batches = meta["estimated_full_batch_count"]
    print(f"Retained names total: {len(retained_df)}")
    print(f"Reused scored names: {len(reused_df)}")
    print(f"Remaining names for full round1: {len(remaining_df)}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"Estimated full round1 batches: {estimated_batches}")
    if reuse_flag:
        print("Reuse signature check: reused sample scores without full prompt/model signature columns")
    print(f"Saved {FULL_ROUND1_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REUSED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _load_full_round1_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if not FULL_ROUND1_INPUT_PATH.exists() or not FULL_ROUND1_REMAINING_PATH.exists() or not FULL_ROUND1_META_PATH.exists():
        raise FileNotFoundError(
            "Missing full round1 input files. Run `python -m src.main build-name-full-round1` first."
        )
    input_df = pd.read_csv(FULL_ROUND1_INPUT_PATH, encoding="utf-8-sig", keep_default_na=False)
    remaining_df = pd.read_csv(FULL_ROUND1_REMAINING_PATH, encoding="utf-8-sig", keep_default_na=False)
    reused_df = _load_optional_csv(FULL_ROUND1_REUSED_PATH)
    meta = _load_json(FULL_ROUND1_META_PATH)
    return input_df, remaining_df, reused_df, meta


def _save_full_round1_batch_payload(
    batch_path: Path,
    batch_index: int,
    batch_names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "run_label": "full_round1",
        "names": batch_names,
        "name_hash": _hash_names(batch_names),
        "model": response_payload["model"],
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": _hash_text(system_prompt),
        "generated_at": _utc_now_iso(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _is_compatible_full_round1_batch(batch_payload: dict, batch_names: list[str], prompt_hash: str) -> bool:
    cached_names = batch_payload.get("names")
    cached_hash = batch_payload.get("name_hash")
    cached_prompt_hash = batch_payload.get("prompt_hash")
    return (
        isinstance(cached_names, list)
        and cached_names == batch_names
        and cached_hash == _hash_names(batch_names)
        and cached_prompt_hash == prompt_hash
    )


def _load_jsonl_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _append_timing_record(payload: dict) -> None:
    _append_jsonl(FULL_ROUND1_TIMING_PATH, payload)


def _latest_timing_by_batch() -> dict[int, dict]:
    latest: dict[int, dict] = {}
    for record in _load_jsonl_records(FULL_ROUND1_TIMING_PATH):
        batch_id = int(record.get("batch_id", 0))
        if batch_id <= 0:
            continue
        latest[batch_id] = record
    return latest


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _collect_full_round1_cached_scores(
    remaining_df: pd.DataFrame,
    batches: list[list[str]],
    prompt_hash: str,
    *,
    allow_refresh: bool,
    max_new_batches: int | None,
    missing_path: Path,
    failed_path: Path,
) -> tuple[list[dict], dict]:
    system_prompt = build_name_score_system_prompt()
    all_validated_items: list[dict] = []
    failed_batch_count = 0
    missing_name_count = 0
    unexpected_name_count = 0
    new_api_batches = 0
    cache_hit_batches = 0
    completed_batch_ids: set[int] = set()
    run_notes: list[str] = []

    FULL_ROUND1_BATCH_DIR.mkdir(parents=True, exist_ok=True)

    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = FULL_ROUND1_BATCH_DIR / f"batch_{batch_index:06d}.json"
        user_prompt = build_name_score_user_prompt(batch_names)
        start_perf = time.perf_counter()
        started_at = _utc_now_iso()
        batch_payload: dict | None = None
        cache_hit = False
        api_called = False
        missing_names: list[str] = []
        unexpected_names: list[str] = []
        warnings: list[str] = []
        success = False
        failed = False
        error_message = ""

        try:
            if batch_path.exists():
                candidate_payload = _load_batch_payload(batch_path)
                if _is_compatible_full_round1_batch(candidate_payload, batch_names, prompt_hash):
                    batch_payload = candidate_payload
                    cache_hit = True
                    cache_hit_batches += 1
                elif allow_refresh and (max_new_batches is None or new_api_batches < max_new_batches):
                    response_payload = call_deepseek_json(system_prompt, user_prompt)
                    api_called = True
                    new_api_batches += 1
                    batch_payload = _save_full_round1_batch_payload(
                        batch_path,
                        batch_index,
                        batch_names,
                        system_prompt,
                        user_prompt,
                        response_payload,
                    )
                    if REQUEST_SLEEP_SECONDS > 0:
                        time.sleep(REQUEST_SLEEP_SECONDS)
                else:
                    failed = True
                    error_message = "Cached batch signature mismatch and no new API budget available."
            elif allow_refresh and (max_new_batches is None or new_api_batches < max_new_batches):
                response_payload = call_deepseek_json(system_prompt, user_prompt)
                api_called = True
                new_api_batches += 1
                batch_payload = _save_full_round1_batch_payload(
                    batch_path,
                    batch_index,
                    batch_names,
                    system_prompt,
                    user_prompt,
                    response_payload,
                )
                if REQUEST_SLEEP_SECONDS > 0:
                    time.sleep(REQUEST_SLEEP_SECONDS)
            else:
                continue
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed = True
            error_message = str(exc)

        if batch_payload is not None:
            try:
                validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                    batch_index=batch_index,
                    batch_names=batch_names,
                    response_json=batch_payload.get("response_json", {}),
                )
                all_validated_items.extend(validated_items)
                missing_name_count += len(missing_names)
                unexpected_name_count += len(unexpected_names)
                success = True
                completed_batch_ids.add(batch_index)
                for missing_name in missing_names:
                    _append_jsonl(
                        missing_path,
                        {
                            "run_label": "full_round1",
                            "batch_index": batch_index,
                            "name": missing_name,
                            "warning": f"Missing score for name: {missing_name}",
                        },
                    )
                for warning in warnings:
                    run_notes.append(warning)
            except ValueError as exc:
                failed = True
                error_message = str(exc)

        if failed:
            failed_batch_count += 1
            _append_jsonl(
                failed_path,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": error_message,
                },
            )

        ended_at = _utc_now_iso()
        elapsed_seconds = round(time.perf_counter() - start_perf, 4)
        _append_timing_record(
            {
                "batch_id": batch_index,
                "input_count": len(batch_names),
                "cache_hit": cache_hit,
                "api_called": api_called,
                "started_at": started_at,
                "ended_at": ended_at,
                "elapsed_seconds": elapsed_seconds,
                "success": success,
                "missing_count": len(missing_names),
                "extra_count": len(unexpected_names),
                "failed": failed,
            }
        )

    summary = {
        "failed_batch_count": failed_batch_count,
        "missing_name_count": missing_name_count,
        "unexpected_name_count": unexpected_name_count,
        "new_api_batches": new_api_batches,
        "cache_hit_batches": cache_hit_batches,
        "completed_batch_count": len(completed_batch_ids),
        "run_notes": run_notes,
    }
    return all_validated_items, summary


def _build_full_round1_score_frames(
    input_df: pd.DataFrame,
    remaining_df: pd.DataFrame,
    reused_df: pd.DataFrame,
    validated_items: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    new_scores_df = _build_scored_rows(remaining_df, validated_items)
    new_scores_df = _coerce_scored_numeric_fields(new_scores_df)
    if reused_df.empty:
        partial_df = new_scores_df.copy()
    else:
        partial_df = pd.concat([reused_df, new_scores_df], ignore_index=True, sort=False)
    input_names = input_df["name"].tolist()
    new_scores_df = _sort_by_input_order(new_scores_df, input_names)
    partial_df = _sort_by_input_order(partial_df, input_names)
    return new_scores_df, partial_df


def _build_full_round1_execution_plan(meta: dict, remaining_count: int, total_batches: int) -> list[str]:
    return [
        "# Name Score Full Round1 Execution Plan",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining names: {remaining_count}",
        f"- batch size: {BATCH_SIZE}",
        f"- full batch total: {total_batches}",
        f"- cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        f"- requested model: {DEEPSEEK_MODEL}",
        f"- prompt hash: {_round1_prompt_hash()}",
        "",
        "## Commands",
        "",
        "```bash",
        "python -m src.main score-names-full-round1 --dry-run",
        "python -m src.main score-names-full-round1 --max-new-batches 3",
        "python -m src.main score-names-full-round1 --max-new-batches 10",
        "python -m src.main score-names-full-round1 --status",
        "```",
        "",
        "## Resume",
        "",
        "- Cached full_round1 batch files are reused when batch names and prompt hash match.",
        "- Re-running with --max-new-batches N only adds up to N new API batches.",
        "- --status does not call the API and can be used to estimate remaining work.",
        "",
        "## Risks",
        "",
        "- Full round1 is large and may take many hours depending on API latency.",
        "- Combined sample reuse may lack full prompt/model metadata, so reuse is tracked in meta.json.",
        "",
        "## Limitation",
        "",
        LIMITATION_NOTE,
        "",
    ]


def _render_eta(seconds: float) -> str:
    if seconds <= 0:
        return "0s"
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def _write_full_round1_timing_report(
    meta: dict,
    remaining_count: int,
    total_batches: int,
    *,
    current_run_new_api_batches: int,
    current_run_cache_hits: int,
) -> dict:
    latest_timing = _latest_timing_by_batch()
    completed_batch_ids = sorted(
        [
            batch_id
            for batch_id, record in latest_timing.items()
            if bool(record.get("success")) and not bool(record.get("failed"))
        ]
    )
    api_elapsed = [
        float(record.get("elapsed_seconds", 0.0))
        for record in latest_timing.values()
        if bool(record.get("api_called")) and bool(record.get("success")) and not bool(record.get("failed"))
    ]
    average_seconds = statistics.mean(api_elapsed) if api_elapsed else 0.0
    median_seconds = statistics.median(api_elapsed) if api_elapsed else 0.0
    p90_seconds = _percentile(api_elapsed, 0.9) if api_elapsed else 0.0
    completed_batches = len(completed_batch_ids)
    remaining_batches = max(total_batches - completed_batches, 0)
    eta_seconds = average_seconds * remaining_batches if average_seconds else 0.0
    full_total_seconds = average_seconds * total_batches if average_seconds else 0.0
    scenario_seconds = [5, 10, 20, 30, 60]
    lines = [
        "# Name Score Full Round1 Timing Report",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining total: {remaining_count}",
        f"- full batch total: {total_batches}",
        f"- completed full batches: {completed_batches}",
        f"- current remaining full batches: {remaining_batches}",
        f"- current run new API batches: {current_run_new_api_batches}",
        f"- current run cache hit batches: {current_run_cache_hits}",
        f"- average seconds per API batch: {average_seconds:.2f}" if api_elapsed else "- average seconds per API batch: n/a",
        f"- median seconds per API batch: {median_seconds:.2f}" if api_elapsed else "- median seconds per API batch: n/a",
        f"- p90 seconds per API batch: {p90_seconds:.2f}" if api_elapsed else "- p90 seconds per API batch: n/a",
        f"- estimated remaining time: {_render_eta(eta_seconds)}" if api_elapsed else "- estimated remaining time: n/a",
        f"- estimated full total time: {_render_eta(full_total_seconds)}" if api_elapsed else "- estimated full total time: n/a",
        "",
        "## Scenario Estimates",
        "",
    ]
    for scenario in scenario_seconds:
        lines.append(
            f"- {scenario} sec/batch: remaining {_render_eta(remaining_batches * scenario)}, total {_render_eta(total_batches * scenario)}"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            "- Ready for full launch." if api_elapsed and average_seconds <= 20 else "- Collect more timing samples before a full launch.",
            "",
            "## Limitation",
            "",
            LIMITATION_NOTE,
            "",
        ]
    )
    FULL_ROUND1_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return {
        "completed_batches": completed_batches,
        "remaining_batches": remaining_batches,
        "average_seconds": average_seconds,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "eta_seconds": eta_seconds,
        "full_total_seconds": full_total_seconds,
    }


def score_name_full_round1(
    *,
    dry_run: bool = False,
    max_new_batches: int | None = None,
    status: bool = False,
) -> None:
    ensure_dirs()
    input_df, remaining_df, reused_df, meta = _load_full_round1_inputs()
    remaining_names = remaining_df["name"].tolist()
    batches = _chunk_list(remaining_names, BATCH_SIZE)
    prompt_hash = _round1_prompt_hash()
    execution_lines = _build_full_round1_execution_plan(meta, len(remaining_df), len(batches))
    FULL_ROUND1_EXECUTION_PLAN_PATH.write_text("\n".join(execution_lines), encoding="utf-8")

    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Full batch total: {len(batches)}")
    print(f"Cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Estimated needed batches: {len(batches)}")

    if dry_run:
        print("Dry run only. No DeepSeek requests will be sent.")
        print("System prompt:")
        system_prompt = build_name_score_system_prompt()
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(batches[0]))
        print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        timing_summary = _write_full_round1_timing_report(
            meta,
            len(remaining_df),
            len(batches),
            current_run_new_api_batches=0,
            current_run_cache_hits=0,
        )
        print("Status only. No DeepSeek requests sent.")
        print(f"Completed full batches: {timing_summary['completed_batches']}")
        print(f"Remaining full batches: {timing_summary['remaining_batches']}")
        if timing_summary["average_seconds"] > 0:
            print(f"Estimated remaining time: {_render_eta(timing_summary['eta_seconds'])}")
            print(f"Estimated full total time: {_render_eta(timing_summary['full_total_seconds'])}")
        else:
            print("Estimated remaining time: n/a")
        print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    _reset_jsonl_outputs(FULL_ROUND1_MISSING_PATH, FULL_ROUND1_FAILED_PATH)
    allow_refresh = max_new_batches is None or max_new_batches > 0
    validated_items, summary = _collect_full_round1_cached_scores(
        remaining_df,
        batches,
        prompt_hash,
        allow_refresh=allow_refresh,
        max_new_batches=max_new_batches,
        missing_path=FULL_ROUND1_MISSING_PATH,
        failed_path=FULL_ROUND1_FAILED_PATH,
    )
    new_scores_df, partial_df = _build_full_round1_score_frames(input_df, remaining_df, reused_df, validated_items)
    FULL_ROUND1_NEW_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_scores_df.to_csv(FULL_ROUND1_NEW_SCORES_PATH, index=False, encoding="utf-8-sig")
    partial_df.to_csv(FULL_ROUND1_PARTIAL_SCORES_PATH, index=False, encoding="utf-8-sig")
    timing_summary = _write_full_round1_timing_report(
        meta,
        len(remaining_df),
        len(batches),
        current_run_new_api_batches=summary["new_api_batches"],
        current_run_cache_hits=summary["cache_hit_batches"],
    )
    print(f"New API batches this run: {summary['new_api_batches']}")
    print(f"Cache-hit batches this run: {summary['cache_hit_batches']}")
    print(f"Completed full batches so far: {timing_summary['completed_batches']}")
    print(f"Remaining full batches: {timing_summary['remaining_batches']}")
    print(f"Newly scored names stored in full_round1_new: {len(new_scores_df)}")
    print(f"Partial scored names including reused samples: {len(partial_df)}")
    print(f"Failed batches: {summary['failed_batch_count']}")
    print(f"Missing names: {summary['missing_name_count']}")
    print(f"Unexpected input-outside names: {summary['unexpected_name_count']}")
    if timing_summary["average_seconds"] > 0:
        print(f"Average seconds per API batch: {timing_summary['average_seconds']:.2f}")
        print(f"Median seconds per API batch: {timing_summary['median_seconds']:.2f}")
        print(f"P90 seconds per API batch: {timing_summary['p90_seconds']:.2f}")
        print(f"Estimated remaining time: {_render_eta(timing_summary['eta_seconds'])}")
        print(f"Estimated full total time: {_render_eta(timing_summary['full_total_seconds'])}")
    print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _hash_names(names: list[str]) -> str:
    return _hash_text("\n".join(names))


def _to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _full_round1_total_batches(remaining_count: int) -> int:
    return ceil(remaining_count / BATCH_SIZE) if remaining_count else 0


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def _normalize_score_columns(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    normalized_df = scores_df.copy()
    for field_name in (
        "rule_score",
        "plausibility",
        "commonness",
        "creativity",
        "phonetic",
        "idol_fit",
        "foreign_name_fit",
        "game_style_fit",
        "risk",
        "final_score",
    ):
        if field_name in normalized_df.columns:
            normalized_df[field_name] = pd.to_numeric(normalized_df[field_name], errors="raise")
    return normalized_df


def _load_full_round1_meta() -> dict:
    if not FULL_ROUND1_META_PATH.exists():
        return {}
    return json.loads(FULL_ROUND1_META_PATH.read_text(encoding="utf-8"))


def _current_name_prompt_hash() -> str:
    return _hash_text(build_name_score_system_prompt())


def _load_full_round1_reused_df() -> pd.DataFrame:
    return _load_optional_csv(FULL_ROUND1_REUSED_PATH)


def _load_full_round1_remaining_df() -> pd.DataFrame:
    if not FULL_ROUND1_REMAINING_PATH.exists():
        raise FileNotFoundError(
            f"Missing required file: {FULL_ROUND1_REMAINING_PATH}. "
            "Run `python -m src.main build-name-full-round1` first."
        )
    return _load_sample_df(FULL_ROUND1_REMAINING_PATH)


def _load_full_round1_input_df() -> pd.DataFrame:
    if not FULL_ROUND1_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing required file: {FULL_ROUND1_INPUT_PATH}. "
            "Run `python -m src.main build-name-full-round1` first."
        )
    return _load_sample_df(FULL_ROUND1_INPUT_PATH)


def build_name_full_round1() -> None:
    ensure_dirs()
    retained_df = _load_candidates_with_features().copy()
    combined_df = _load_optional_csv(NAME_SCORES_COMBINED_PATH)
    if combined_df.empty:
        raise FileNotFoundError(
            f"Missing required file: {NAME_SCORES_COMBINED_PATH}. "
            "Run `python -m src.main report-name-scores-combined` first."
        )

    combined_df = combined_df.drop_duplicates(subset=["name"], keep="first").copy()
    retained_names = set(retained_df["name"].tolist())
    reused_df = combined_df.loc[combined_df["name"].isin(retained_names)].copy()
    reused_names = set(reused_df["name"].tolist())
    remaining_df = retained_df.loc[~retained_df["name"].isin(reused_names)].copy()

    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    reuse_notes: list[str] = []
    signature_columns = {"model", "prompt_hash"}
    reused_without_signature_check = not signature_columns.issubset(set(reused_df.columns))
    if reused_without_signature_check:
        reuse_notes.append("REUSED_WITHOUT_FULL_SIGNATURE_CHECK")

    FULL_ROUND1_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    retained_df.to_csv(FULL_ROUND1_INPUT_PATH, index=False, encoding="utf-8-sig")
    reused_df.to_csv(FULL_ROUND1_REUSED_PATH, index=False, encoding="utf-8-sig")
    remaining_df.to_csv(FULL_ROUND1_REMAINING_PATH, index=False, encoding="utf-8-sig")

    meta = {
        "generated_at": _iso_now(),
        "retained_count": int(len(retained_df)),
        "reused_count": int(len(reused_df)),
        "remaining_count": int(len(remaining_df)),
        "batch_size": BATCH_SIZE,
        "estimated_full_batches": _full_round1_total_batches(len(remaining_df)),
        "model": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "reused_without_full_signature_check": reused_without_signature_check,
        "reuse_notes": reuse_notes,
        "reused_source_samples": Counter(reused_df["source_sample"]).copy() if "source_sample" in reused_df.columns else {},
        "input_name_hash": _hash_names(retained_df["name"].tolist()),
        "remaining_name_hash": _hash_names(remaining_df["name"].tolist()),
    }
    _write_json(FULL_ROUND1_META_PATH, meta)

    print(f"Retained LN candidates: {len(retained_df)}")
    print(f"Reused scored names: {len(reused_df)}")
    print(f"Remaining names to score: {len(remaining_df)}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"Estimated full round1 batches: {meta['estimated_full_batches']}")
    if reused_without_signature_check:
        print("Reuse note: REUSED_WITHOUT_FULL_SIGNATURE_CHECK")
    print(f"Saved {FULL_ROUND1_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REUSED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _full_round1_batch_path(batch_index: int) -> Path:
    return FULL_ROUND1_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _save_full_round1_batch_payload(
    batch_path: Path,
    batch_index: int,
    batch_names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
    prompt_hash: str,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "run_label": "full_round1",
        "generated_at": _iso_now(),
        "names": batch_names,
        "name_hash": _hash_names(batch_names),
        "model": response_payload["model"],
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _is_compatible_full_round1_batch(batch_payload: dict, batch_names: list[str], prompt_hash: str) -> bool:
    return (
        isinstance(batch_payload.get("names"), list)
        and batch_payload.get("names") == batch_names
        and batch_payload.get("name_hash") == _hash_names(batch_names)
        and batch_payload.get("prompt_hash") == prompt_hash
    )


def _record_full_round1_timing(payload: dict) -> None:
    _append_jsonl(FULL_ROUND1_TIMING_PATH, payload)


def _latest_timing_by_batch() -> dict[int, dict]:
    records = _read_jsonl(FULL_ROUND1_TIMING_PATH)
    latest: dict[int, dict] = {}
    for record in records:
        batch_id = int(record["batch_id"])
        latest[batch_id] = record
    return latest


def _estimate_duration_lines(remaining_batches: int, total_batches: int) -> list[str]:
    lines = ["## Scenario ETA", ""]
    for seconds_per_batch in (5, 10, 20, 30, 60):
        remaining_seconds = remaining_batches * seconds_per_batch
        total_seconds = total_batches * seconds_per_batch
        lines.append(
            f"- {seconds_per_batch} sec/batch: remaining ~{remaining_seconds / 3600:.2f}h, full total ~{total_seconds / 3600:.2f}h"
        )
    lines.append("")
    return lines


def _write_full_round1_execution_plan(meta: dict, first_batch_names: list[str] | None) -> None:
    lines = [
        "# Name Score Full Round1 Execution Plan",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining names: {meta.get('remaining_count', 0)}",
        f"- batch size: {meta.get('batch_size', BATCH_SIZE)}",
        f"- full batch total: {meta.get('estimated_full_batches', 0)}",
        f"- cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        f"- model: {meta.get('model', DEEPSEEK_MODEL)}",
        f"- prompt hash: {meta.get('prompt_hash', '')}",
        "",
        "## Commands",
        "",
        "- dry-run: `python -m src.main score-names-full-round1 --dry-run`",
        "- smoke test: `python -m src.main score-names-full-round1 --max-new-batches 3`",
        "- extended smoke test: `python -m src.main score-names-full-round1 --max-new-batches 10`",
        "- status: `python -m src.main score-names-full-round1 --status`",
        "- full run after confirmation: `python -m src.main score-names-full-round1`",
        "",
        "## Resume",
        "",
        "- cached full batches are reused automatically when the batch name list and prompt hash match.",
        "- `--max-new-batches N` only limits newly called API batches; cached batches do not consume that budget.",
        "- rerun the same command after interruptions to continue from the next uncached batch.",
        "",
        "## Risks",
        "",
        "- this command can consume substantial API quota once you remove `--max-new-batches`.",
        "- sample score reuse may not include full prompt-signature metadata for older rows.",
        "- invalid cached batches are ignored and can be refreshed on later API-backed runs.",
        "",
        "## Limitation",
        "",
        LIMITATION_NOTE,
        "",
    ]
    if meta.get("reused_without_full_signature_check"):
        lines.extend(
            [
                "## Reuse Note",
                "",
                "- REUSED_WITHOUT_FULL_SIGNATURE_CHECK",
                "",
            ]
        )
    if first_batch_names:
        lines.extend(
            [
                "## First Batch Preview",
                "",
                f"- first batch size: {len(first_batch_names)}",
                f"- first batch names: {', '.join(first_batch_names[:10])}{' ...' if len(first_batch_names) > 10 else ''}",
                "",
            ]
        )
    FULL_ROUND1_EXECUTION_PLAN_PATH.write_text("\n".join(lines), encoding="utf-8")


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * percentile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    return lower_value + (upper_value - lower_value) * fraction


def _write_full_round1_timing_report(
    meta: dict,
    *,
    completed_batch_count: int,
    current_run_new_api_batches: int,
    current_run_cache_hit_batches: int,
) -> None:
    latest_records = _latest_timing_by_batch()
    successful_api_elapsed = [
        float(record["elapsed_seconds"])
        for record in latest_records.values()
        if record.get("success") and record.get("api_called")
    ]
    cache_hit_count = sum(1 for record in latest_records.values() if record.get("cache_hit"))
    failed_count = sum(1 for record in latest_records.values() if record.get("failed"))
    total_batches = int(meta.get("estimated_full_batches", 0))
    remaining_batches = max(total_batches - completed_batch_count, 0)
    average_seconds = statistics.mean(successful_api_elapsed) if successful_api_elapsed else 0.0
    median_seconds = statistics.median(successful_api_elapsed) if successful_api_elapsed else 0.0
    p90_seconds = _percentile(successful_api_elapsed, 0.9) if successful_api_elapsed else 0.0
    observed_total_seconds = average_seconds * total_batches if average_seconds else 0.0
    observed_remaining_seconds = average_seconds * remaining_batches if average_seconds else 0.0

    lines = [
        "# Name Score Full Round1 Timing Report",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining total: {meta.get('remaining_count', 0)}",
        f"- full batch total: {total_batches}",
        f"- completed full batches: {completed_batch_count}",
        f"- current run new API batches: {current_run_new_api_batches}",
        f"- current run cache-hit batches: {current_run_cache_hit_batches}",
        f"- cumulative cache-hit batches: {cache_hit_count}",
        f"- cumulative failed batches: {failed_count}",
        f"- average seconds per API batch: {average_seconds:.2f}" if successful_api_elapsed else "- average seconds per API batch: n/a",
        f"- median seconds per API batch: {median_seconds:.2f}" if successful_api_elapsed else "- median seconds per API batch: n/a",
        f"- p90 seconds per API batch: {p90_seconds:.2f}" if successful_api_elapsed else "- p90 seconds per API batch: n/a",
        f"- remaining batches: {remaining_batches}",
        f"- estimated remaining time (observed avg): {observed_remaining_seconds / 3600:.2f}h" if successful_api_elapsed else "- estimated remaining time (observed avg): n/a",
        f"- estimated full time (observed avg): {observed_total_seconds / 3600:.2f}h" if successful_api_elapsed else "- estimated full time (observed avg): n/a",
        "",
        "## Recommendation",
        "",
        "- recommended to start full now." if successful_api_elapsed and average_seconds <= 20 and failed_count == 0 else "- keep using capped smoke runs or schedule a long unattended run before launching full.",
        "",
    ]
    lines.extend(_estimate_duration_lines(remaining_batches, total_batches))
    FULL_ROUND1_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _collect_validated_full_round1_items(
    remaining_df: pd.DataFrame,
    *,
    allow_api_calls: bool,
    max_new_batches: int | None,
) -> tuple[list[dict], int, int, int, int, int]:
    sample_names = remaining_df["name"].tolist()
    batches = _chunk_list(sample_names, BATCH_SIZE)
    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    FULL_ROUND1_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    new_api_batches = 0
    cache_hit_batches = 0
    failed_batch_count = 0
    missing_name_count = 0
    unexpected_name_count = 0
    all_validated_items: list[dict] = []

    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _full_round1_batch_path(batch_index)
        user_prompt = build_name_score_user_prompt(batch_names)
        batch_payload: dict | None = None
        started_at = _iso_now()
        started_perf = time.perf_counter()
        cache_hit = False
        api_called = False
        missing_names: list[str] = []
        unexpected_names: list[str] = []
        try:
            if batch_path.exists():
                candidate_payload = _load_batch_payload(batch_path)
                if _is_compatible_full_round1_batch(candidate_payload, batch_names, prompt_hash):
                    batch_payload = candidate_payload
                    cache_hit = True
                    cache_hit_batches += 1
                elif allow_api_calls and (max_new_batches is None or new_api_batches < max_new_batches):
                    response_payload = call_deepseek_json(system_prompt, user_prompt)
                    batch_payload = _save_full_round1_batch_payload(
                        batch_path,
                        batch_index,
                        batch_names,
                        system_prompt,
                        user_prompt,
                        response_payload,
                        prompt_hash,
                    )
                    api_called = True
                    new_api_batches += 1
                    if REQUEST_SLEEP_SECONDS > 0:
                        time.sleep(REQUEST_SLEEP_SECONDS)
                else:
                    continue
            else:
                if not allow_api_calls or (max_new_batches is not None and new_api_batches >= max_new_batches):
                    continue
                response_payload = call_deepseek_json(system_prompt, user_prompt)
                batch_payload = _save_full_round1_batch_payload(
                    batch_path,
                    batch_index,
                    batch_names,
                    system_prompt,
                    user_prompt,
                    response_payload,
                    prompt_hash,
                )
                api_called = True
                new_api_batches += 1
                if REQUEST_SLEEP_SECONDS > 0:
                    time.sleep(REQUEST_SLEEP_SECONDS)

            if batch_payload is None:
                continue

            validated_items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=batch_payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            all_validated_items.extend(validated_items)
            ended_at = _iso_now()
            elapsed_seconds = time.perf_counter() - started_perf
            _record_full_round1_timing(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": cache_hit,
                    "api_called": api_called,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "elapsed_seconds": round(elapsed_seconds, 4),
                    "success": True,
                    "missing_count": len(missing_names),
                    "extra_count": len(unexpected_names),
                    "failed": False,
                }
            )
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            ended_at = _iso_now()
            elapsed_seconds = time.perf_counter() - started_perf
            error_message = str(exc)
            print(f"Failed full batch {batch_index:06d}: {error_message}")
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": error_message,
                },
            )
            _record_full_round1_timing(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": cache_hit,
                    "api_called": api_called,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "elapsed_seconds": round(elapsed_seconds, 4),
                    "success": False,
                    "missing_count": len(missing_names),
                    "extra_count": len(unexpected_names),
                    "failed": True,
                }
            )
    return (
        all_validated_items,
        new_api_batches,
        cache_hit_batches,
        failed_batch_count,
        missing_name_count,
        unexpected_name_count,
    )


def _build_full_round1_outputs(new_scores_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reused_df = _load_full_round1_reused_df()
    input_df = _load_full_round1_input_df()
    order_map = {name: index for index, name in enumerate(input_df["name"].tolist())}

    normalized_new_scores_df = _normalize_score_columns(new_scores_df)
    normalized_reused_df = _normalize_score_columns(reused_df)

    if not normalized_new_scores_df.empty:
        normalized_new_scores_df["__order"] = normalized_new_scores_df["name"].map(order_map)
        normalized_new_scores_df = normalized_new_scores_df.sort_values("__order").drop(columns="__order").reset_index(drop=True)
    normalized_new_scores_df.to_csv(FULL_ROUND1_NEW_SCORES_PATH, index=False, encoding="utf-8-sig")

    combined_frames = [frame for frame in (normalized_reused_df, normalized_new_scores_df) if not frame.empty]
    partial_df = pd.concat(combined_frames, ignore_index=True, sort=False) if combined_frames else pd.DataFrame()
    if not partial_df.empty:
        partial_df["__order"] = partial_df["name"].map(order_map)
        partial_df = partial_df.sort_values("__order").drop(columns="__order").reset_index(drop=True)
    partial_df.to_csv(FULL_ROUND1_PARTIAL_SCORES_PATH, index=False, encoding="utf-8-sig")
    return normalized_new_scores_df, partial_df


def _current_completed_full_round1_batches(remaining_count: int) -> int:
    total_batches = _full_round1_total_batches(remaining_count)
    if total_batches == 0:
        return 0
    meta = _load_full_round1_meta()
    prompt_hash = meta.get("prompt_hash", _current_name_prompt_hash())
    remaining_df = _load_full_round1_remaining_df()
    batches = _chunk_list(remaining_df["name"].tolist(), BATCH_SIZE)
    completed = 0
    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _full_round1_batch_path(batch_index)
        if not batch_path.exists():
            continue
        try:
            payload = _load_batch_payload(batch_path)
        except (OSError, json.JSONDecodeError):
            continue
        if _is_compatible_full_round1_batch(payload, batch_names, prompt_hash):
            completed += 1
    return completed


def score_name_full_round1(*, dry_run: bool = False, max_new_batches: int | None = None, status: bool = False) -> None:
    ensure_dirs()
    meta = _load_full_round1_meta()
    if not meta:
        raise FileNotFoundError(
            f"Missing required file: {FULL_ROUND1_META_PATH}. "
            "Run `python -m src.main build-name-full-round1` first."
        )
    remaining_df = _load_full_round1_remaining_df()
    reused_count = int(meta.get("reused_count", 0))
    remaining_count = len(remaining_df)
    total_batches = _full_round1_total_batches(remaining_count)
    sample_names = remaining_df["name"].tolist()
    batches = _chunk_list(sample_names, BATCH_SIZE)
    system_prompt = build_name_score_system_prompt()

    print(f"Remaining file: {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Remaining names: {remaining_count}")
    print(f"Reused sample scores: {reused_count}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Full batch total: {total_batches}")
    print(f"Batch cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")

    _write_full_round1_execution_plan(meta, batches[0] if batches else None)

    if dry_run:
        print("Dry run only. No DeepSeek requests will be sent.")
        print("System prompt:")
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(batches[0]))
        return

    if status:
        new_scores_df = pd.DataFrame()
        if FULL_ROUND1_NEW_SCORES_PATH.exists():
            new_scores_df = _load_optional_csv(FULL_ROUND1_NEW_SCORES_PATH)
        completed_batches = _current_completed_full_round1_batches(remaining_count)
        _build_full_round1_outputs(new_scores_df)
        _write_full_round1_timing_report(
            meta,
            completed_batch_count=completed_batches,
            current_run_new_api_batches=0,
            current_run_cache_hit_batches=0,
        )
        remaining_batches = max(total_batches - completed_batches, 0)
        print("Status only. No DeepSeek requests sent.")
        print(f"Completed full batches: {completed_batches}")
        print(f"Remaining full batches: {remaining_batches}")
        print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    _reset_jsonl_outputs(FULL_ROUND1_MISSING_PATH, FULL_ROUND1_FAILED_PATH)
    allow_api_calls = max_new_batches is None or max_new_batches >= 0
    (
        validated_items,
        new_api_batches,
        cache_hit_batches,
        failed_batch_count,
        missing_name_count,
        unexpected_name_count,
    ) = _collect_validated_full_round1_items(
        remaining_df,
        allow_api_calls=allow_api_calls,
        max_new_batches=max_new_batches,
    )
    new_scores_df = _build_scored_rows(remaining_df, validated_items)
    new_scores_df, partial_df = _build_full_round1_outputs(new_scores_df)
    completed_batches = _current_completed_full_round1_batches(remaining_count)
    _write_full_round1_timing_report(
        meta,
        completed_batch_count=completed_batches,
        current_run_new_api_batches=new_api_batches,
        current_run_cache_hit_batches=cache_hit_batches,
    )

    print(f"New API batches this run: {new_api_batches}")
    print(f"Cache-hit batches this run: {cache_hit_batches}")
    print(f"Completed full batches: {completed_batches}")
    print(f"Failed batches: {failed_batch_count}")
    print(f"Missing names: {missing_name_count}")
    print(f"Unexpected input-outside names: {unexpected_name_count}")
    print(f"New full scores rows: {len(new_scores_df)}")
    print(f"Partial full scores rows: {len(partial_df)}")
    print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
