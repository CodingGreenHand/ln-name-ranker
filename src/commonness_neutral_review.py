from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, REPORT_DIR, SCORED_DIR


FULL_ROUND1_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1.csv"
ROUND2_SCORES_PATH = SCORED_DIR / "ln_name_scores_round2.csv"
ROUND2_RANKED_PATH = SCORED_DIR / "ln_name_round2_ranked.csv"
ROUND2_SHORTLIST_PATH = SCORED_DIR / "ln_name_round2_shortlist.csv"

COMMONNESS_NEUTRAL_RANKED_PATH = SCORED_DIR / "ln_name_commonness_neutral_ranked.csv"
COMMONNESS_NEUTRAL_SHORTLIST_PATH = SCORED_DIR / "ln_name_commonness_neutral_shortlist.csv"
COMMONNESS_NEUTRAL_CLASSIC_PATH = SCORED_DIR / "ln_name_commonness_neutral_classic_names.csv"
COMMONNESS_NEUTRAL_REPORT_PATH = REPORT_DIR / "commonness_neutral_report.md"

NA_VARIANT_SECOND_CHARS = {"娜", "纳", "那", "奈", "乃"}
TRACKED_NAMES = [
    "露娜",
    "莉娜",
    "玲奈",
    "路娜",
    "卢娜",
    "璐娜",
    "琉娜",
    "琉奈",
    "绫乃",
    "莱娜",
    "蕾娜",
    "洛娜",
    "罗娜",
    "雷娜",
]


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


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
            coerced_df[column] = (
                coerced_df[column].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            )
    return coerced_df


def _commonness_neutral_score(row: pd.Series) -> float:
    score = (
        0.35 * float(row["round2_score"])
        + 0.15 * float(row["official_name_fit"]) * 10
        + 0.12 * float(row["round2_phonetic"]) * 10
        + 0.10 * float(row["visual_form"]) * 10
        + 0.10 * float(row["round2_foreign_name_fit"]) * 10
        + 0.08 * float(row["round2_idol_fit"]) * 10
        + 0.08 * float(row["round2_game_style_fit"]) * 10
        + 0.02 * float(row["distinctiveness"]) * 10
        - 0.15 * float(row["round2_risk"]) * 10
        - 0.10 * float(row["weirdness_penalty"]) * 10
    )
    return float(max(0.0, min(100.0, round(score, 4))))


def _sort_commonness_neutral(df: pd.DataFrame) -> pd.DataFrame:
    ranked_df = df.sort_values(
        [
            "commonness_neutral_score",
            "round2_risk",
            "round2_phonetic",
            "round2_foreign_name_fit",
            "official_name_fit",
            "name",
        ],
        ascending=[False, True, False, False, False, True],
    ).reset_index(drop=True)
    ranked_df.insert(0, "commonness_neutral_rank", ranked_df.index + 1)
    return ranked_df


def _is_commonness_neutral_shortlist(row: pd.Series) -> bool:
    primary_rule = (
        float(row["commonness_neutral_score"]) >= 78
        and float(row["round2_risk"]) <= 3
        and float(row["weirdness_penalty"]) <= 4
        and float(row["official_name_fit"]) >= 7
        and float(row["round2_phonetic"]) >= 7
    )
    classic_rule = (
        float(row["round2_foreign_name_fit"]) >= 9
        and float(row["round2_phonetic"]) >= 8
        and float(row["round2_risk"]) <= 3
        and float(row["weirdness_penalty"]) <= 4
        and float(row["commonness_neutral_score"]) >= 75
    )
    return bool(primary_rule or classic_rule)


def _is_classic_name_candidate(row: pd.Series) -> bool:
    return bool(
        float(row["round2_foreign_name_fit"]) >= 8
        and float(row["round2_phonetic"]) >= 8
        and float(row["official_name_fit"]) >= 7
        and float(row["round2_risk"]) <= 3
        and float(row["weirdness_penalty"]) <= 4
    )


def _build_flags(row: pd.Series, original_shortlist_names: set[str]) -> str:
    flags: list[str] = []
    name = str(row["name"])

    if float(row["round2_foreign_name_fit"]) >= 8 and float(row["round2_phonetic"]) >= 8:
        flags.append("classic_translation_like")
    if (
        float(row["ordinary_name_penalty"]) >= 5
        and float(row["round2_risk"]) <= 3
        and float(row["round2_phonetic"]) >= 8
        and float(row["official_name_fit"]) >= 7
    ):
        flags.append("common_but_natural")
    if float(row["ordinary_name_penalty"]) >= 6 and float(row["commonness_neutral_score"]) >= 78:
        flags.append("ordinary_but_plausible")
    if (
        bool(row["commonness_neutral_shortlist"])
        and name not in original_shortlist_names
    ):
        flags.append("rescued_by_commonness_neutral")
    if float(row["round2_risk"]) >= 4 or float(row["weirdness_penalty"]) >= 5:
        flags.append("still_risky")
    if bool(row.get("has_soft_penalty", False)) or (
        str(row.get("first_effective_category", "")) == "soft_penalty"
        or str(row.get("second_effective_category", "")) == "soft_penalty"
    ):
        flags.append("rare_char_risk")
    if str(row["second_char"]) in NA_VARIANT_SECOND_CHARS:
        flags.append("na_variant")
    if (
        "rescued_by_commonness_neutral" in flags
        or "still_risky" in flags
        or "rare_char_risk" in flags
    ):
        flags.append("manual_check_needed")
    return "|".join(flags)


def _markdown_table(df: pd.DataFrame, columns: list[str], limit: int) -> list[str]:
    if df.empty:
        return ["none"]
    view = df.loc[:, columns].head(limit).fillna("")
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]
    return [header, divider, *rows]


def _counter_lines(counter: Counter[str], limit: int) -> list[str]:
    if not counter:
        return ["none"]
    return [f"- {key}: {value}" for key, value in counter.most_common(limit)]


def _tracked_name_rows(
    ranked_df: pd.DataFrame,
    original_shortlist_names: set[str],
    commonness_shortlist_names: set[str],
) -> pd.DataFrame:
    rank_map = {name: index + 1 for index, name in enumerate(ranked_df["name"].tolist())}
    original_rank_map = {}
    if "rank_round2" in ranked_df.columns:
        original_rank_map = {
            str(row["name"]): int(row["rank_round2"])
            for row in ranked_df.loc[:, ["name", "rank_round2"]].to_dict(orient="records")
        }

    rows: list[dict] = []
    for name in TRACKED_NAMES:
        matched_df = ranked_df.loc[ranked_df["name"] == name]
        if matched_df.empty:
            rows.append(
                {
                    "name": name,
                    "status": "not_in_round2",
                    "original_round2_rank": "",
                    "commonness_neutral_rank": "",
                    "round2_score": "",
                    "commonness_neutral_score": "",
                    "decision": "",
                    "round2_final_tier": "",
                }
            )
            continue

        row = matched_df.iloc[0]
        status = "in_round2"
        if name in commonness_shortlist_names and name not in original_shortlist_names:
            status = "rescued_by_commonness_neutral"
        elif name in original_shortlist_names:
            status = "in_original_shortlist"

        rows.append(
            {
                "name": name,
                "status": status,
                "original_round2_rank": original_rank_map.get(name, ""),
                "commonness_neutral_rank": rank_map.get(name, ""),
                "round2_score": float(row["round2_score"]),
                "commonness_neutral_score": float(row["commonness_neutral_score"]),
                "decision": row["decision"],
                "round2_final_tier": row["round2_final_tier"],
            }
        )
    return pd.DataFrame(rows)


def build_commonness_neutral_report() -> None:
    full_round1_df = _load_csv(FULL_ROUND1_SCORES_PATH)
    round2_df = _load_csv(ROUND2_SCORES_PATH)
    round2_ranked_df = _load_csv(ROUND2_RANKED_PATH)
    round2_shortlist_df = _load_csv(ROUND2_SHORTLIST_PATH)

    required_columns = [
        "name",
        "second_char",
        "rank_round2",
        "round2_score",
        "round2_risk",
        "official_name_fit",
        "distinctiveness",
        "round2_phonetic",
        "visual_form",
        "round2_idol_fit",
        "round2_foreign_name_fit",
        "round2_game_style_fit",
        "ordinary_name_penalty",
        "weirdness_penalty",
        "decision",
        "round2_reason",
        "round2_final_tier",
    ]
    missing_columns = [column for column in required_columns if column not in round2_ranked_df.columns]
    if missing_columns:
        raise ValueError(f"Round2 ranked file is missing required columns: {missing_columns}")

    round2_df = _coerce_numeric(
        round2_df,
        [
            "rank_round2",
            "round2_score",
            "round2_risk",
            "official_name_fit",
            "distinctiveness",
            "round2_phonetic",
            "visual_form",
            "round2_idol_fit",
            "round2_foreign_name_fit",
            "round2_game_style_fit",
            "ordinary_name_penalty",
            "weirdness_penalty",
        ],
    )
    round2_df = _coerce_bool(
        round2_df,
        [
            "round2_shortlist",
            "round2_rejected",
            "has_foreign_hint",
            "has_idol_hint",
            "has_game_style_hint",
            "both_good",
            "has_soft_penalty",
            "manual_rescue_candidate",
            "already_scored",
        ],
    )

    full_round1_name_set = set(full_round1_df["name"].tolist())
    missing_from_full = sorted(set(round2_df["name"].tolist()) - full_round1_name_set)
    if missing_from_full:
        raise ValueError(
            "Round2 names missing from full round1 final scores: "
            + ", ".join(missing_from_full[:20])
        )

    original_shortlist_names = set(round2_shortlist_df["name"].tolist())
    round2_df = round2_df.copy()
    round2_df["commonness_neutral_score"] = round2_df.apply(_commonness_neutral_score, axis=1)
    round2_df["commonness_neutral_shortlist"] = round2_df.apply(
        _is_commonness_neutral_shortlist,
        axis=1,
    )
    round2_df["commonness_neutral_flags"] = round2_df.apply(
        lambda row: _build_flags(row, original_shortlist_names),
        axis=1,
    )

    ranked_df = _sort_commonness_neutral(round2_df)
    ranked_df["commonness_neutral_shortlist"] = ranked_df["commonness_neutral_shortlist"].astype(bool)

    commonness_shortlist_df = ranked_df.loc[ranked_df["commonness_neutral_shortlist"]].copy()
    commonness_shortlist_names = set(commonness_shortlist_df["name"].tolist())
    ranked_df["commonness_neutral_flags"] = ranked_df.apply(
        lambda row: _build_flags(row, original_shortlist_names),
        axis=1,
    )
    commonness_shortlist_df = ranked_df.loc[ranked_df["commonness_neutral_shortlist"]].copy()

    classic_df = ranked_df.loc[ranked_df.apply(_is_classic_name_candidate, axis=1)].copy()
    classic_df = classic_df.sort_values(
        [
            "commonness_neutral_score",
            "round2_risk",
            "round2_phonetic",
            "round2_foreign_name_fit",
            "official_name_fit",
            "name",
        ],
        ascending=[False, True, False, False, False, True],
    ).reset_index(drop=True)

    tracked_df = _tracked_name_rows(ranked_df, original_shortlist_names, commonness_shortlist_names)

    rescued_df = ranked_df.loc[
        ranked_df["commonness_neutral_flags"].str.contains("rescued_by_commonness_neutral", regex=False)
    ].copy()
    rescued_manual_df = rescued_df.loc[
        rescued_df["commonness_neutral_flags"].str.contains("manual_check_needed", regex=False)
    ].copy()

    ranked_df.to_csv(COMMONNESS_NEUTRAL_RANKED_PATH, index=False, encoding="utf-8-sig")
    commonness_shortlist_df.to_csv(
        COMMONNESS_NEUTRAL_SHORTLIST_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    classic_df.to_csv(COMMONNESS_NEUTRAL_CLASSIC_PATH, index=False, encoding="utf-8-sig")

    original_top_50 = set(round2_ranked_df.head(50)["name"].tolist())
    neutral_top_50 = set(ranked_df.head(50)["name"].tolist())
    entered_top_50 = sorted(neutral_top_50 - original_top_50)
    left_top_50 = sorted(original_top_50 - neutral_top_50)
    second_char_counter = Counter(ranked_df.head(100)["second_char"].tolist())

    lines: list[str] = [
        "# Commonness-neutral Report",
        "",
        "## Summary",
        "",
        f"- round2 total candidates: {len(round2_df)}",
        f"- original round2 shortlist count: {len(round2_shortlist_df)}",
        f"- commonness-neutral shortlist count: {len(commonness_shortlist_df)}",
        f"- rescued by commonness-neutral count: {len(rescued_df)}",
        "",
        "## Usage",
        "",
        "- this ranking removes ordinary-name/commonness punishment from the final review pass.",
        "- it still keeps `risk` and `weirdness_penalty` as negative signals.",
        "- use it as a supplementary manual-review list, not as a replacement for the original round2 ranking.",
        "",
        "## Tracked Classic Names",
        "",
    ]
    lines.extend(
        _markdown_table(
            tracked_df,
            [
                "name",
                "status",
                "original_round2_rank",
                "commonness_neutral_rank",
                "round2_score",
                "commonness_neutral_score",
                "decision",
                "round2_final_tier",
            ],
            len(tracked_df),
        )
    )
    lines.extend(["", "## Commonness-neutral Top 100", ""])
    lines.extend(
        _markdown_table(
            ranked_df,
            [
                "commonness_neutral_rank",
                "name",
                "commonness_neutral_score",
                "round2_score",
                "decision",
                "round2_risk",
                "ordinary_name_penalty",
                "commonness_neutral_flags",
            ],
            100,
        )
    )
    lines.extend(["", "## Commonness-neutral Shortlist Top 100", ""])
    lines.extend(
        _markdown_table(
            commonness_shortlist_df,
            [
                "commonness_neutral_rank",
                "name",
                "commonness_neutral_score",
                "round2_score",
                "round2_risk",
                "official_name_fit",
                "round2_phonetic",
                "commonness_neutral_flags",
            ],
            100,
        )
    )
    lines.extend(["", "## Classic Translation-like Top 50", ""])
    lines.extend(
        _markdown_table(
            ranked_df.loc[
                ranked_df["commonness_neutral_flags"].str.contains("classic_translation_like", regex=False)
            ],
            [
                "commonness_neutral_rank",
                "name",
                "commonness_neutral_score",
                "round2_foreign_name_fit",
                "round2_phonetic",
                "round2_risk",
                "commonness_neutral_flags",
            ],
            50,
        )
    )
    lines.extend(["", "## Common but Natural Top 50", ""])
    lines.extend(
        _markdown_table(
            ranked_df.loc[
                ranked_df["commonness_neutral_flags"].str.contains("common_but_natural", regex=False)
            ],
            [
                "commonness_neutral_rank",
                "name",
                "commonness_neutral_score",
                "ordinary_name_penalty",
                "round2_phonetic",
                "official_name_fit",
                "commonness_neutral_flags",
            ],
            50,
        )
    )
    lines.extend(["", "## Classic-friendly Name Table", ""])
    lines.extend(
        _markdown_table(
            classic_df,
            [
                "commonness_neutral_rank",
                "name",
                "commonness_neutral_score",
                "round2_foreign_name_fit",
                "round2_phonetic",
                "official_name_fit",
                "round2_risk",
                "commonness_neutral_flags",
            ],
            100,
        )
    )
    lines.extend(
        [
            "",
            "## Top 50 Difference vs Original Round2",
            "",
            f"- entered commonness-neutral top 50: {len(entered_top_50)}",
            f"- left original top 50: {len(left_top_50)}",
            f"- entered examples: {', '.join(entered_top_50[:30]) if entered_top_50 else 'none'}",
            f"- left examples: {', '.join(left_top_50[:30]) if left_top_50 else 'none'}",
            "",
            "## Rescued but Still Need Manual Review",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            rescued_manual_df,
            [
                "commonness_neutral_rank",
                "name",
                "commonness_neutral_score",
                "round2_risk",
                "weirdness_penalty",
                "commonness_neutral_flags",
                "round2_reason",
            ],
            100,
        )
    )
    lines.extend(["", "## Top 100 Second-char Distribution", ""])
    lines.extend(_counter_lines(second_char_counter, 30))
    lines.extend(
        [
            "",
            "## Guidance",
            "",
            "- use the original round2 ranking as the stricter primary list.",
            "- use this commonness-neutral ranking to rescue classic, common, but still natural translation-style names.",
            "- names with `manual_check_needed`, `still_risky`, or `rare_char_risk` should still be manually reviewed.",
            "",
            "## Limitation",
            "",
            "本报告是不考虑 commonness / ordinary-name 惩罚的替代排序，用于补充人工复核；它不能代表官方名称，也不能证明候选真实存在或不存在。",
            "",
        ]
    )
    COMMONNESS_NEUTRAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"Round2 total candidates: {len(round2_df)}")
    print(f"Original Round2 shortlist count: {len(round2_shortlist_df)}")
    print(f"Commonness-neutral shortlist count: {len(commonness_shortlist_df)}")
    print(f"Rescued by commonness-neutral count: {len(rescued_df)}")
    print(f"Saved {COMMONNESS_NEUTRAL_RANKED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {COMMONNESS_NEUTRAL_SHORTLIST_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {COMMONNESS_NEUTRAL_CLASSIC_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {COMMONNESS_NEUTRAL_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
