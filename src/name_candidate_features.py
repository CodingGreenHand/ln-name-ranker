from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import FILTERED_DIR


RULE_FILTERED_PATH = FILTERED_DIR / "ln_candidates_rule_filtered.csv"
FEATURE_OUTPUT_PATH = FILTERED_DIR / "ln_name_candidate_features.csv"

FOREIGN_HINT_CHARS = {
    "\u8389",
    "\u5a1c",
    "\u59ae",
    "\u5c3c",
    "\u8bfa",
    "\u9732",
    "\u6d1b",
    "\u83b1",
    "\u857e",
    "\u7433",
    "\u73b2",
    "\u4e3d",
    "\u7483",
    "\u5948",
    "\u9713",
    "\u841d",
    "\u7f57",
}

IDOL_HINT_CHARS = {
    "\u8389",
    "\u5a1c",
    "\u59ae",
    "\u857e",
    "\u7433",
    "\u73b2",
    "\u7075",
    "\u4e3d",
    "\u7483",
    "\u6f9c",
    "\u84dd",
    "\u9732",
    "\u9713",
    "\u97f3",
    "\u5b81",
    "\u8bfa",
    "\u6696",
    "\u661f",
    "\u6708",
    "\u6b4c",
    "\u821e",
    "\u5f69",
    "\u7eee",
    "\u68a6",
}

GAME_STYLE_HINT_CHARS = {
    "\u7483",
    "\u6f9c",
    "\u51db",
    "\u7075",
    "\u9732",
    "\u6d1b",
    "\u8bfa",
    "\u51dd",
    "\u9713",
    "\u84dd",
    "\u5c9a",
    "\u83b2",
    "\u7409",
    "\u6ce0",
    "\u51cc",
    "\u5b81",
    "\u5948",
    "\u5a1c",
    "\u59ae",
    "\u7eeb",
    "\u9ece",
}


def load_rule_filtered_candidates(path: Path | None = None) -> pd.DataFrame:
    resolved_path = path or RULE_FILTERED_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Missing required file: {resolved_path}. "
            "Run `python -m src.main rule-filter --use-llm-char-filter` first."
        )
    return pd.read_csv(resolved_path, encoding="utf-8-sig", keep_default_na=False)


def annotate_name_candidate_features(candidates_df: pd.DataFrame) -> pd.DataFrame:
    annotated_df = candidates_df.copy()
    annotated_df["rule_score"] = pd.to_numeric(annotated_df["rule_score"], errors="raise")
    annotated_df["first_name_suitability"] = pd.to_numeric(
        annotated_df["first_name_suitability"],
        errors="raise",
    )
    annotated_df["second_name_suitability"] = pd.to_numeric(
        annotated_df["second_name_suitability"],
        errors="raise",
    )
    annotated_df["sum_name_suitability"] = (
        annotated_df["first_name_suitability"] + annotated_df["second_name_suitability"]
    )
    annotated_df["has_foreign_hint"] = annotated_df.apply(
        lambda row: row["first_char"] in FOREIGN_HINT_CHARS or row["second_char"] in FOREIGN_HINT_CHARS,
        axis=1,
    )
    annotated_df["has_idol_hint"] = annotated_df.apply(
        lambda row: row["first_char"] in IDOL_HINT_CHARS or row["second_char"] in IDOL_HINT_CHARS,
        axis=1,
    )
    annotated_df["has_game_style_hint"] = annotated_df.apply(
        lambda row: row["first_char"] in GAME_STYLE_HINT_CHARS or row["second_char"] in GAME_STYLE_HINT_CHARS,
        axis=1,
    )
    annotated_df["both_good"] = (
        (annotated_df["first_effective_category"] == "good")
        & (annotated_df["second_effective_category"] == "good")
    )
    annotated_df["has_soft_penalty"] = (
        (annotated_df["first_effective_category"] == "soft_penalty")
        | (annotated_df["second_effective_category"] == "soft_penalty")
    )
    annotated_df["foreign_hint_hits"] = annotated_df.apply(
        lambda row: int(row["first_char"] in FOREIGN_HINT_CHARS) + int(row["second_char"] in FOREIGN_HINT_CHARS),
        axis=1,
    )
    annotated_df["idol_hint_hits"] = annotated_df.apply(
        lambda row: int(row["first_char"] in IDOL_HINT_CHARS) + int(row["second_char"] in IDOL_HINT_CHARS),
        axis=1,
    )
    annotated_df["game_style_hint_hits"] = annotated_df.apply(
        lambda row: int(row["first_char"] in GAME_STYLE_HINT_CHARS) + int(row["second_char"] in GAME_STYLE_HINT_CHARS),
        axis=1,
    )
    annotated_df["hint_count"] = (
        annotated_df["has_foreign_hint"].astype(int)
        + annotated_df["has_idol_hint"].astype(int)
        + annotated_df["has_game_style_hint"].astype(int)
    )
    return annotated_df


def build_name_candidate_features_df() -> pd.DataFrame:
    return annotate_name_candidate_features(load_rule_filtered_candidates())


def build_name_candidate_features() -> pd.DataFrame:
    annotated_df = build_name_candidate_features_df()
    output_columns = [
        "name",
        "first_char",
        "second_char",
        "has_foreign_hint",
        "has_idol_hint",
        "has_game_style_hint",
        "both_good",
        "has_soft_penalty",
        "rule_score",
        "first_effective_category",
        "second_effective_category",
    ]
    feature_df = annotated_df.loc[:, output_columns].copy()
    FEATURE_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(FEATURE_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    return feature_df
