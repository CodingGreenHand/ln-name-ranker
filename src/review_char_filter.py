from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    FILTERED_DIR,
    MANUAL_GOOD_CHARS_PATH,
    MANUAL_SOFT_PENALTY_CHARS_PATH,
    MANUAL_STOP_CHARS_PATH,
    REPORT_DIR,
    ensure_dirs,
)
from .manual_overrides import load_manual_overrides
from .rule_filter import LLM_CHAR_SCORES_PATH


POSSIBLE_RESCUE_REPORT_PATH = REPORT_DIR / "possible_rescue_chars.md"
RESCUE_KEYWORDS = ("生僻", "译名", "音译", "二次元", "风格", "可作")


def _load_scores_df() -> pd.DataFrame:
    if not LLM_CHAR_SCORES_PATH.exists():
        raise FileNotFoundError(
            f"Missing required file: {LLM_CHAR_SCORES_PATH}. Run `python -m src.main bootstrap-char-filter --full` first."
        )
    return pd.read_csv(LLM_CHAR_SCORES_PATH, encoding="utf-8-sig", keep_default_na=False)


def _is_true_like(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _contains_rescue_keyword(row: dict) -> bool:
    combined_text = f"{row.get('reason', '')} {row.get('risk_tags', '')}"
    return any(keyword in combined_text for keyword in RESCUE_KEYWORDS)


def _suggest_action(row: dict) -> str:
    if float(row["name_suitability"]) >= 6 or float(row["idol_fit"]) >= 7:
        return "可考虑加入 manual_good_chars.txt"
    if _is_true_like(row["uncertain"]) or float(row["name_suitability"]) >= 4 or float(row["idol_fit"]) >= 5:
        return "可考虑加入 manual_soft_penalty_chars.txt"
    return "保持 stop"


def find_possible_rescue_chars(scores_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in scores_df.to_dict(orient="records"):
        if row["final_category"] != "stop":
            continue

        name_suitability = float(row["name_suitability"])
        idol_fit = float(row["idol_fit"])
        should_keep = (
            idol_fit >= 5
            or name_suitability >= 4
            or _is_true_like(row["uncertain"])
            or _contains_rescue_keyword(row)
        )
        if not should_keep:
            continue

        rescue_row = dict(row)
        rescue_row["suggested_action"] = _suggest_action(row)
        rows.append(rescue_row)

    return pd.DataFrame(
        rows,
        columns=[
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
            "suggested_action",
        ],
    )


def _save_possible_rescue_report(
    rescue_df: pd.DataFrame,
    stop_count: int,
    uncertain_count: int,
    manual_counts: dict[str, int],
    conflict_count: int,
) -> None:
    lines = [
        "# Possible Rescue Characters",
        "",
        f"- stop 字数量：{stop_count}",
        f"- uncertain 字数量：{uncertain_count}",
        f"- 疑似可救回单字总数：{len(rescue_df)}",
        f"- manual_good 数量：{manual_counts['good']}",
        f"- manual_soft_penalty 数量：{manual_counts['soft_penalty']}",
        f"- manual_stop 数量：{manual_counts['stop']}",
        f"- manual 冲突字数量：{conflict_count}",
        "",
        "| 字 | source_initials | pinyin_candidates | name_suitability | idol_fit | risk | category | final_category | risk_tags | reason | 建议操作 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for row in rescue_df.to_dict(orient="records"):
        lines.append(
            f"| {row['char']} | {row['source_initials']} | {row['pinyin_candidates']} | "
            f"{row['name_suitability']} | {row['idol_fit']} | {row['risk']} | "
            f"{row['category']} | {row['final_category']} | {row['risk_tags']} | "
            f"{row['reason']} | {row['suggested_action']} |"
        )

    if rescue_df.empty:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - |")

    POSSIBLE_RESCUE_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_review_char_filter() -> None:
    ensure_dirs()
    scores_df = _load_scores_df()
    overrides = load_manual_overrides()
    rescue_df = find_possible_rescue_chars(scores_df)

    stop_count = int((scores_df["final_category"] == "stop").sum())
    uncertain_count = int(scores_df["uncertain"].map(_is_true_like).sum())
    manual_counts = {
        "good": len(overrides.good_chars),
        "soft_penalty": len(overrides.soft_penalty_chars),
        "stop": len(overrides.stop_chars),
    }

    _save_possible_rescue_report(
        rescue_df=rescue_df,
        stop_count=stop_count,
        uncertain_count=uncertain_count,
        manual_counts=manual_counts,
        conflict_count=len(overrides.conflicts),
    )

    print(f"Stop chars: {stop_count}")
    print(f"Uncertain chars: {uncertain_count}")
    print(f"Possible rescue chars: {len(rescue_df)}")
    print(f"Manual good chars: {manual_counts['good']}")
    print(f"Manual soft_penalty chars: {manual_counts['soft_penalty']}")
    print(f"Manual stop chars: {manual_counts['stop']}")
    print(f"Manual conflict chars: {len(overrides.conflicts)}")
    print(f"Saved {POSSIBLE_RESCUE_REPORT_PATH.relative_to(Path.cwd()).as_posix()}")


__all__ = ["find_possible_rescue_chars", "run_review_char_filter"]
