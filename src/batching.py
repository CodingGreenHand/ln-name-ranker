from __future__ import annotations

from math import ceil
import random

import pandas as pd


SUPPORTED_BATCH_STRATEGIES = ("sequential", "shuffled", "stratified")
DEFAULT_BATCH_STRATEGY = "stratified"
DEFAULT_BATCH_SEED = 42


def normalize_batch_strategy(value: str | None) -> str:
    normalized = str(value or DEFAULT_BATCH_STRATEGY).strip().lower() or DEFAULT_BATCH_STRATEGY
    if normalized not in SUPPORTED_BATCH_STRATEGIES:
        raise ValueError(
            f"Unsupported batch strategy: {value}. "
            f"Expected one of: {', '.join(SUPPORTED_BATCH_STRATEGIES)}"
        )
    return normalized


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _chunk_names(names: list[str], batch_size: int) -> list[list[str]]:
    return [names[index : index + batch_size] for index in range(0, len(names), batch_size)]


def _sorted_stratified_names(df: pd.DataFrame, seed: int) -> list[str]:
    working_df = df.copy()
    rng = random.Random(seed)

    sort_columns: list[str] = []
    ascending: list[bool] = []

    numeric_desc_columns = (
        "r1_final_score",
        "round2_score",
        "final_score",
        "rule_score",
        "sum_name_suitability",
        "hint_count",
        "foreign_hint_hits",
        "idol_hint_hits",
        "game_style_hint_hits",
    )
    for column in numeric_desc_columns:
        if column in working_df.columns:
            working_df[column] = pd.to_numeric(working_df[column], errors="coerce").fillna(-1.0)
            sort_columns.append(column)
            ascending.append(False)

    if "risk" in working_df.columns:
        working_df["risk"] = pd.to_numeric(working_df["risk"], errors="coerce").fillna(99.0)
        sort_columns.append("risk")
        ascending.append(True)
    if "r1_risk" in working_df.columns:
        working_df["r1_risk"] = pd.to_numeric(working_df["r1_risk"], errors="coerce").fillna(99.0)
        sort_columns.append("r1_risk")
        ascending.append(True)

    bool_desc_columns = (
        "has_foreign_hint",
        "has_idol_hint",
        "has_game_style_hint",
        "both_good",
        "round2_candidate",
    )
    for column in bool_desc_columns:
        if column in working_df.columns:
            working_df[column] = _coerce_bool_series(working_df[column]).astype(int)
            sort_columns.append(column)
            ascending.append(False)

    if "has_soft_penalty" in working_df.columns:
        working_df["has_soft_penalty"] = _coerce_bool_series(working_df["has_soft_penalty"]).astype(int)
        sort_columns.append("has_soft_penalty")
        ascending.append(True)

    for column in ("first_effective_category", "second_effective_category", "first_char", "second_char", "name"):
        if column in working_df.columns:
            working_df[column] = working_df[column].astype(str)
            sort_columns.append(column)
            ascending.append(True)

    working_df["__tie_breaker"] = [rng.random() for _ in range(len(working_df))]
    sort_columns.append("__tie_breaker")
    ascending.append(True)

    if not sort_columns:
        return working_df["name"].astype(str).tolist()

    sorted_df = working_df.sort_values(sort_columns, ascending=ascending).reset_index(drop=True)
    return sorted_df["name"].astype(str).tolist()


def build_batched_name_lists(
    df: pd.DataFrame,
    *,
    batch_size: int,
    strategy: str,
    seed: int,
) -> list[list[str]]:
    normalized_strategy = normalize_batch_strategy(strategy)
    names = df["name"].astype(str).tolist()
    if not names:
        return []
    if normalized_strategy == "sequential":
        return _chunk_names(names, batch_size)
    if normalized_strategy == "shuffled":
        shuffled_names = names[:]
        random.Random(seed).shuffle(shuffled_names)
        return _chunk_names(shuffled_names, batch_size)

    batch_count = max(1, ceil(len(names) / batch_size))
    sorted_names = _sorted_stratified_names(df, seed)
    buckets: list[list[str]] = [[] for _ in range(batch_count)]
    for position, name in enumerate(sorted_names):
        cycle = position // batch_count
        slot = position % batch_count
        if cycle % 2 == 1:
            slot = batch_count - 1 - slot
        buckets[slot].append(name)
    return buckets
