from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import BATCH_SIZE, FILTERED_DIR, PROJECT_ROOT, REPORT_DIR, REQUEST_SLEEP_SECONDS, SCORED_DIR, ensure_dirs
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
    ("manual_rescue_combinations", 60),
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
    manual_good_chars = set(load_manual_overrides().good_chars)
    candidates_df["already_scored"] = candidates_df["name"].isin(prior_names)
    candidates_df["manual_rescue_candidate"] = candidates_df.apply(lambda row: row["first_char"] in manual_good_chars or row["second_char"] in manual_good_chars, axis=1)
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
        ("manual_rescue_combinations", unscored_df.loc[unscored_df["manual_rescue_candidate"]], ["rule_score", "sum_name_suitability", "hint_count"], False, None),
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
    sample_df = sample_df.loc[:, ["name", "first_char", "second_char", "first_effective_category", "second_effective_category", "rule_score", "has_foreign_hint", "has_idol_hint", "has_game_style_hint", "both_good", "has_soft_penalty", "manual_rescue_candidate", "prior_second_char_count", "sample_bucket", "already_scored"]]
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
    manual_rescue_df = scores_df.loc[scores_df["sample_bucket"] == "manual_rescue_combinations"].copy()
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
        "## Manual Rescue Combinations",
        "",
        f"- sampled rows: {len(sample_df.loc[sample_df['sample_bucket'] == 'manual_rescue_combinations'])}",
        f"- scored rows: {len(manual_rescue_df)}",
        f"- average final_score: {manual_rescue_df['final_score'].astype(float).mean():.2f}" if not manual_rescue_df.empty else "- average final_score: n/a",
        "",
    ])
    lines.extend(_top_table_lines(manual_rescue_df, "Manual Rescue Top 20", ["final_score", "foreign_name_fit", "idol_fit", "game_style_fit"], 20))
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
