from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import FILTERED_DIR, RAW_DIR, REPORT_DIR, ensure_dirs
from .manual_overrides import ManualOverrides, load_manual_overrides, resolve_effective_category


RAW_CANDIDATES_PATH = RAW_DIR / "ln_candidates_raw.csv"
LLM_CHAR_SCORES_PATH = FILTERED_DIR / "llm_char_scores.csv"
RULE_FILTERED_PATH = FILTERED_DIR / "ln_candidates_rule_filtered.csv"
RULE_REMOVED_PATH = FILTERED_DIR / "ln_candidates_rule_removed.csv"
RULE_FILTER_REPORT_PATH = REPORT_DIR / "rule_filter_report.md"


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def build_effective_scores_df(
    scores_df: pd.DataFrame,
    overrides: ManualOverrides,
) -> pd.DataFrame:
    effective_rows: list[dict] = []

    for row in scores_df.to_dict(orient="records"):
        effective_category, override_source, has_conflict = resolve_effective_category(
            char=row["char"],
            final_category=row["final_category"],
            overrides=overrides,
        )
        effective_row = dict(row)
        effective_row["effective_category"] = effective_category
        effective_row["override_source"] = override_source or ""
        effective_row["override_conflict"] = has_conflict
        effective_rows.append(effective_row)

    return pd.DataFrame(effective_rows)


def _build_char_score_map(scores_df: pd.DataFrame) -> dict[str, dict]:
    return {
        row["char"]: row
        for row in scores_df.to_dict(orient="records")
    }


def _build_rule_reason(
    first_override_source: str,
    second_override_source: str,
) -> str:
    parts = ["LLM 单字预筛"]

    if first_override_source:
        parts.append(f"第一字使用 {first_override_source}")
    if second_override_source:
        parts.append(f"第二字使用 {second_override_source}")

    return "；".join(parts)


def _build_rule_row(candidate_row: dict, char_score_map: dict[str, dict]) -> dict:
    first_char = candidate_row["first_char"]
    second_char = candidate_row["second_char"]

    if first_char not in char_score_map or second_char not in char_score_map:
        missing_chars = [char for char in (first_char, second_char) if char not in char_score_map]
        raise KeyError(f"Missing character scores for: {', '.join(missing_chars)}")

    first_score = char_score_map[first_char]
    second_score = char_score_map[second_char]

    first_final_category = first_score["final_category"]
    second_final_category = second_score["final_category"]
    first_effective_category = first_score["effective_category"]
    second_effective_category = second_score["effective_category"]
    first_override_source = first_score["override_source"]
    second_override_source = second_score["override_source"]

    score = 100
    removed = False
    reason = _build_rule_reason(first_override_source, second_override_source)

    if first_effective_category == "stop" or second_effective_category == "stop":
        removed = True
        score = 0
        reason = f"{reason}；包含 stop 单字"
    else:
        if first_effective_category == "soft_penalty":
            score -= 20
        if second_effective_category == "soft_penalty":
            score -= 20

    return {
        "name": candidate_row["name"],
        "first_char": first_char,
        "second_char": second_char,
        "first_final_category": first_final_category,
        "second_final_category": second_final_category,
        "first_effective_category": first_effective_category,
        "second_effective_category": second_effective_category,
        "first_name_suitability": first_score["name_suitability"],
        "second_name_suitability": second_score["name_suitability"],
        "first_risk": first_score["risk"],
        "second_risk": second_score["risk"],
        "first_override_source": first_override_source,
        "second_override_source": second_override_source,
        "rule_score": score,
        "rule_reason": reason,
        "removed": removed,
    }


def _save_rule_filter_report(
    filtered_df: pd.DataFrame,
    removed_df: pd.DataFrame,
    raw_count: int,
    overrides: ManualOverrides,
) -> None:
    kept_count = len(filtered_df)
    removed_count = len(removed_df)
    keep_ratio = kept_count / raw_count if raw_count else 0.0

    first_stop_count = int((removed_df["first_effective_category"] == "stop").sum()) if not removed_df.empty else 0
    second_stop_count = int((removed_df["second_effective_category"] == "stop").sum()) if not removed_df.empty else 0
    both_stop_count = (
        int(
            (
                (removed_df["first_effective_category"] == "stop")
                & (removed_df["second_effective_category"] == "stop")
            ).sum()
        )
        if not removed_df.empty
        else 0
    )

    kept_soft_penalty_count = (
        int(
            (
                (filtered_df["first_effective_category"] == "soft_penalty")
                | (filtered_df["second_effective_category"] == "soft_penalty")
            ).sum()
        )
        if not filtered_df.empty
        else 0
    )
    kept_both_good_count = (
        int(
            (
                (filtered_df["first_effective_category"] == "good")
                & (filtered_df["second_effective_category"] == "good")
            ).sum()
        )
        if not filtered_df.empty
        else 0
    )

    override_candidate_count = (
        int(
            (
                filtered_df["first_override_source"].astype(bool)
                | filtered_df["second_override_source"].astype(bool)
            ).sum()
            + (
                removed_df["first_override_source"].astype(bool)
                | removed_df["second_override_source"].astype(bool)
            ).sum()
        )
        if (not filtered_df.empty or not removed_df.empty)
        else 0
    )

    top_examples = filtered_df.sort_values(
        by=["rule_score", "first_name_suitability", "second_name_suitability"],
        ascending=[False, False, False],
    ).head(10)

    lines = [
        "# Rule Filter Report",
        "",
        f"- 原始 LN 候选数：{raw_count}",
        f"- 保留候选数：{kept_count}",
        f"- 移除候选数：{removed_count}",
        f"- 保留比例：{keep_ratio:.2%}",
        f"- removed 中第一字为 stop 的数量：{first_stop_count}",
        f"- removed 中第二字为 stop 的数量：{second_stop_count}",
        f"- removed 中两个字都是 stop 的数量：{both_stop_count}",
        f"- 保留候选中包含 soft_penalty 的数量：{kept_soft_penalty_count}",
        f"- 保留候选中两个字都是 good 的数量：{kept_both_good_count}",
        f"- 使用 manual override 的候选数量：{override_candidate_count}",
        f"- manual override 冲突字数量：{len(overrides.conflicts)}",
        "",
        "## Top Rule Score 样例",
        "",
        "| name | first_effective_category | second_effective_category | rule_score | rule_reason |",
        "| --- | --- | --- | --- | --- |",
    ]

    for row in top_examples.to_dict(orient="records"):
        lines.append(
            f"| {row['name']} | {row['first_effective_category']} | {row['second_effective_category']} | "
            f"{row['rule_score']} | {row['rule_reason']} |"
        )

    lines.extend(
        [
            "",
            "## 限制说明",
            "",
            "本过滤仅表示单字层面的名字适用性预筛，不能判断二字组合是否自然，也不能代表官方命名可能性。",
            "",
        ]
    )

    if overrides.conflicts:
        lines.extend(
            [
                "## Manual Override 冲突",
                "",
                "| 字 | 冲突来源 |",
                "| --- | --- |",
            ]
        )
        for ch, sources in sorted(overrides.conflicts.items()):
            lines.append(f"| {ch} | {', '.join(sources)} |")
        lines.append("")

    RULE_FILTER_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_rule_filter(use_llm_char_filter: bool) -> None:
    ensure_dirs()
    if not use_llm_char_filter:
        raise ValueError("`rule-filter` currently requires `--use-llm-char-filter`.")

    candidates_df = _load_csv(RAW_CANDIDATES_PATH)
    scores_df = _load_csv(LLM_CHAR_SCORES_PATH)
    overrides = load_manual_overrides()
    effective_scores_df = build_effective_scores_df(scores_df, overrides)
    char_score_map = _build_char_score_map(effective_scores_df)

    rule_rows = [
        _build_rule_row(candidate_row, char_score_map)
        for candidate_row in candidates_df.to_dict(orient="records")
    ]
    rule_df = pd.DataFrame(rule_rows)

    filtered_df = rule_df.loc[rule_df["removed"] == False].copy()  # noqa: E712
    removed_df = rule_df.loc[rule_df["removed"] == True].copy()  # noqa: E712

    filtered_df = filtered_df.drop(columns=["removed"])
    removed_df = removed_df.drop(columns=["removed"])

    filtered_df.to_csv(RULE_FILTERED_PATH, index=False, encoding="utf-8-sig")
    removed_df.to_csv(RULE_REMOVED_PATH, index=False, encoding="utf-8-sig")
    _save_rule_filter_report(filtered_df, removed_df, raw_count=len(candidates_df), overrides=overrides)

    print(f"Raw LN candidates: {len(candidates_df)}")
    print(f"Kept LN candidates: {len(filtered_df)}")
    print(f"Removed LN candidates: {len(removed_df)}")
    print(f"Manual good chars: {len(overrides.good_chars)}")
    print(f"Manual soft_penalty chars: {len(overrides.soft_penalty_chars)}")
    print(f"Manual stop chars: {len(overrides.stop_chars)}")
    print(f"Manual conflict chars: {len(overrides.conflicts)}")
    print(f"Saved {RULE_FILTERED_PATH.relative_to(Path.cwd()).as_posix()}")
    print(f"Saved {RULE_REMOVED_PATH.relative_to(Path.cwd()).as_posix()}")
    print(f"Saved {RULE_FILTER_REPORT_PATH.relative_to(Path.cwd()).as_posix()}")
