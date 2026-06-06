from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, REPORT_DIR, SCORED_DIR
from .round2_listwise_scorer import (
    LISTWISE_BATCH_META_PATH,
    LISTWISE_INCOMPLETE_MESSAGE,
    LISTWISE_INPUT_PATH,
    LISTWISE_LIMITATION_NOTE,
    LISTWISE_RAW_ITEMS_PATH,
    LISTWISE_TIMING_REPORT_PATH,
    get_round2_listwise_status_summary,
)


LISTWISE_AGGREGATED_PATH = SCORED_DIR / "ln_name_round2_listwise_aggregated.csv"
LISTWISE_RANKED_PATH = SCORED_DIR / "ln_name_round2_listwise_ranked.csv"
LISTWISE_SHORTLIST_PATH = SCORED_DIR / "ln_name_round2_listwise_shortlist.csv"
LISTWISE_REJECTED_PATH = SCORED_DIR / "ln_name_round2_listwise_rejected.csv"
LISTWISE_REPORT_PATH = REPORT_DIR / "name_round2_listwise_report.md"

TIER_SCORE_MAP = {
    "S": 100.0,
    "A": 85.0,
    "B": 70.0,
    "C": 55.0,
    "D": 35.0,
    "E": 10.0,
}
TIER_ORDER = ["S", "A", "B", "C", "D", "E"]


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_json_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [part.strip() for part in text.split("|") if part.strip()]
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [str(parsed).strip()]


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


def _tier_rank(tier: str) -> int:
    try:
        return TIER_ORDER.index(tier)
    except ValueError:
        return len(TIER_ORDER)


def _anchor_adjustment(row: pd.Series) -> float:
    above = set(_parse_json_list(row.get("above_anchor_types", "")))
    below = set(_parse_json_list(row.get("below_anchor_types", "")))
    adjustment = 0.0
    if "mid_high_anchor" in above:
        adjustment += 5.0
    if "strong_anchor" in above:
        adjustment += 8.0
    if "mid_anchor" in below:
        adjustment -= 5.0
    if "weak_anchor" in below or "bad_anchor" in below:
        adjustment -= 8.0
    return adjustment


def _relative_confidence(scores: list[float]) -> float:
    if not scores:
        return 0.0
    if len(scores) == 1:
        return 60.0
    spread = max(scores) - min(scores)
    confidence = 100.0 - spread
    return float(max(0.0, min(100.0, round(confidence, 4))))


def _within_tier_percentile(within_tier_rank: int, tier_size: int) -> float:
    if tier_size <= 1:
        return 1.0
    percentile = 1.0 - ((within_tier_rank - 1) / (tier_size - 1))
    return float(max(0.0, min(1.0, round(percentile, 6))))


def _listwise_decision(avg_tier_score: float, best_tier: str, worst_tier: str, tiers: list[str]) -> str:
    if avg_tier_score >= 85 and best_tier in {"S", "A"} and worst_tier in {"S", "A", "B"}:
        return "strong_keep"
    if avg_tier_score >= 75 or (any(tier in {"S", "A"} for tier in tiers) and worst_tier != "E"):
        return "keep"
    if avg_tier_score >= 60 or any(tier == "A" for tier in tiers):
        return "maybe"
    if avg_tier_score >= 45:
        return "weak"
    return "reject"


def _build_aggregated_df(input_df: pd.DataFrame, raw_df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    working_df = raw_df.copy()
    working_df["within_tier_rank"] = pd.to_numeric(working_df["within_tier_rank"], errors="raise")
    working_df["tier_size_in_batch"] = (
        working_df.groupby(["batch_id", "tier"])["name"].transform("size").astype(int)
    )
    working_df["within_tier_percentile"] = working_df.apply(
        lambda row: _within_tier_percentile(int(row["within_tier_rank"]), int(row["tier_size_in_batch"])),
        axis=1,
    )

    candidate_df = working_df.loc[working_df["source"].astype(str) == "candidate"].copy()
    if candidate_df.empty:
        raise ValueError("No candidate observations found in listwise raw items.")

    candidate_df["tier"] = candidate_df["tier"].astype(str)
    candidate_df["tier_score"] = candidate_df["tier"].map(TIER_SCORE_MAP).astype(float)
    candidate_df["within_tier_rank"] = pd.to_numeric(candidate_df["within_tier_rank"], errors="raise")
    candidate_df["anchor_adjustment"] = candidate_df.apply(_anchor_adjustment, axis=1)

    aggregated_rows: list[dict] = []
    for name, group in candidate_df.groupby("name", sort=False):
        tier_list = group["tier"].astype(str).tolist()
        tier_scores = group["tier_score"].astype(float).tolist()
        avg_tier_score = float(round(sum(tier_scores) / len(tier_scores), 4))
        avg_within_tier_percentile = float(round(group["within_tier_percentile"].mean(), 6))
        avg_anchor_adjustment = float(round(group["anchor_adjustment"].mean(), 4))
        anchor_adjusted_score = float(max(0.0, min(100.0, round(avg_tier_score + avg_anchor_adjustment, 4))))
        best_tier = min(tier_list, key=_tier_rank)
        worst_tier = max(tier_list, key=_tier_rank)
        decision = _listwise_decision(avg_tier_score, best_tier, worst_tier, tier_list)
        reasons = [str(value).strip() for value in group["relative_comment"].tolist() if str(value).strip()]
        risk_notes = [str(value).strip() for value in group["risk_note"].tolist() if str(value).strip()]
        risk_counter = Counter(risk_notes)
        tier_counter = Counter(tier_list)
        best_rank = int(group["within_tier_rank"].min())
        worst_rank = int(group["within_tier_rank"].max())
        observation_count = int(len(group))
        expected_repeats = int(meta.get("repeats", observation_count))
        aggregated_rows.append(
            {
                "name": name,
                "listwise_observations": observation_count,
                "expected_repeats": expected_repeats,
                "observation_coverage": round(observation_count / expected_repeats, 4) if expected_repeats else 0.0,
                "tier_counts": json.dumps({tier: tier_counter.get(tier, 0) for tier in TIER_ORDER}, ensure_ascii=False),
                "avg_tier_score": avg_tier_score,
                "avg_within_tier_percentile": avg_within_tier_percentile,
                "best_within_tier_percentile": float(round(group["within_tier_percentile"].max(), 6)),
                "worst_within_tier_percentile": float(round(group["within_tier_percentile"].min(), 6)),
                "anchor_adjustment_avg": avg_anchor_adjustment,
                "anchor_adjusted_score": anchor_adjusted_score,
                "relative_confidence": _relative_confidence(tier_scores),
                "best_tier": best_tier,
                "worst_tier": worst_tier,
                "best_within_tier_rank": best_rank,
                "worst_within_tier_rank": worst_rank,
                "risk_notes": json.dumps(dict(risk_counter), ensure_ascii=False),
                "risk_note_majority": risk_counter.most_common(1)[0][0] if risk_counter else "",
                "relative_comments": json.dumps(reasons, ensure_ascii=False),
                "sample_comments": " | ".join(reasons[:3]),
                "listwise_decision": decision,
            }
        )

    aggregated_df = pd.DataFrame(aggregated_rows)
    merged_df = input_df.merge(aggregated_df, on="name", how="left", sort=False)
    missing_names = merged_df.loc[merged_df["listwise_observations"].isna(), "name"].tolist()
    if missing_names:
        preview = ", ".join(missing_names[:10])
        raise ValueError(f"Missing aggregated listwise rows for {len(missing_names)} names: {preview}")
    return merged_df


def _sort_ranked(df: pd.DataFrame) -> pd.DataFrame:
    ranked_df = df.copy()
    numeric_columns = [
        "avg_tier_score",
        "avg_within_tier_percentile",
        "best_within_tier_percentile",
        "worst_within_tier_percentile",
        "anchor_adjusted_score",
        "relative_confidence",
        "listwise_observations",
        "r1_final_score",
        "r1_risk",
        "rule_score",
    ]
    for column in numeric_columns:
        if column in ranked_df.columns:
            ranked_df[column] = pd.to_numeric(ranked_df[column], errors="raise")
    ranked_df["__best_tier_rank"] = ranked_df["best_tier"].astype(str).map(_tier_rank)
    ranked_df["__worst_tier_rank"] = ranked_df["worst_tier"].astype(str).map(_tier_rank)
    ranked_df = ranked_df.sort_values(
        [
            "avg_tier_score",
            "avg_within_tier_percentile",
            "__best_tier_rank",
            "__worst_tier_rank",
            "relative_confidence",
            "anchor_adjusted_score",
            "r1_final_score",
            "r1_risk",
            "rule_score",
            "name",
        ],
        ascending=[False, False, True, True, False, False, False, True, False, True],
    ).drop(columns=["__best_tier_rank", "__worst_tier_rank"]).reset_index(drop=True)
    ranked_df.insert(0, "rank_round2_listwise", ranked_df.index + 1)
    return ranked_df


def _build_report(ranked_df: pd.DataFrame, *, meta: dict, status_summary: dict) -> None:
    shortlist_df = ranked_df.loc[ranked_df["listwise_decision"].isin({"strong_keep", "keep"})].copy()
    rejected_df = ranked_df.loc[ranked_df["listwise_decision"] == "reject"].copy()
    decision_counter = Counter(ranked_df["listwise_decision"].astype(str).tolist())
    best_tier_counter = Counter(ranked_df["best_tier"].astype(str).tolist())
    worst_tier_counter = Counter(ranked_df["worst_tier"].astype(str).tolist())
    second_char_counter = Counter(ranked_df.head(100)["second_char"].astype(str).tolist())
    first_char_counter = Counter(ranked_df.head(100)["first_char"].astype(str).tolist())
    manual_counter = Counter(ranked_df["manual_included"].astype(str).tolist())
    timing_excerpt = ""
    if LISTWISE_TIMING_REPORT_PATH.exists():
        timing_excerpt = LISTWISE_TIMING_REPORT_PATH.read_text(encoding="utf-8")

    lines: list[str] = [
        "# Round2 Listwise Report",
        "",
        "## Summary",
        "",
        f"- candidate count: {len(ranked_df)}",
        f"- repeats: {meta.get('repeats', 0)}",
        f"- total batches: {meta.get('total_batches', 0)}",
        f"- completed batches: {status_summary['completed_batches']}",
        f"- remaining batches: {status_summary['remaining_batches']}",
        f"- completed raw items: {status_summary['completed_raw_items']}",
        f"- failed batches: {status_summary['failed_batches']}",
        f"- missing items: {status_summary['missing_items']}",
        f"- unexpected items: {status_summary['unexpected_items']}",
        f"- shortlist count: {len(shortlist_df)}",
        f"- rejected count: {len(rejected_df)}",
        "",
        "## Decision Counts",
        "",
    ]
    lines.extend(_counter_lines(decision_counter, 10))
    lines.extend(["", "## Best Tier Distribution", ""])
    lines.extend(_counter_lines(best_tier_counter, 10))
    lines.extend(["", "## Worst Tier Distribution", ""])
    lines.extend(_counter_lines(worst_tier_counter, 10))
    lines.extend(["", "## Top 100", ""])
    lines.extend(
        _markdown_table(
            ranked_df,
            [
                "rank_round2_listwise",
                "name",
                "listwise_decision",
                "avg_tier_score",
                "avg_within_tier_percentile",
                "best_tier",
                "worst_tier",
                "relative_confidence",
            ],
            100,
        )
    )
    lines.extend(["", "## Shortlist Top 100", ""])
    lines.extend(
        _markdown_table(
            shortlist_df,
            [
                "rank_round2_listwise",
                "name",
                "listwise_decision",
                "avg_tier_score",
                "avg_within_tier_percentile",
                "best_tier",
                "worst_tier",
                "relative_confidence",
            ],
            100,
        )
    )
    lines.extend(["", "## Rejected Top 100", ""])
    lines.extend(
        _markdown_table(
            rejected_df,
            [
                "rank_round2_listwise",
                "name",
                "listwise_decision",
                "avg_tier_score",
                "avg_within_tier_percentile",
                "best_tier",
                "worst_tier",
                "relative_confidence",
            ],
            100,
        )
    )
    lines.extend(["", "## Top 100 Second Char Distribution", ""])
    lines.extend(_counter_lines(second_char_counter, 30))
    lines.extend(["", "## Top 100 First Char Distribution", ""])
    lines.extend(_counter_lines(first_char_counter, 30))
    lines.extend(["", "## Manual Included Distribution", ""])
    lines.extend(_counter_lines(manual_counter, 10))
    if timing_excerpt:
        lines.extend(["", "## Timing Snapshot", ""])
        lines.extend(timing_excerpt.splitlines()[:40])
    lines.extend(["", "## Limitation", "", LISTWISE_LIMITATION_NOTE, ""])
    LISTWISE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LISTWISE_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def aggregate_name_round2_listwise() -> None:
    status_summary = get_round2_listwise_status_summary()
    if status_summary["remaining_batches"] > 0:
        print(LISTWISE_INCOMPLETE_MESSAGE)
        return

    input_df = _load_csv(LISTWISE_INPUT_PATH)
    raw_df = _load_csv(LISTWISE_RAW_ITEMS_PATH)
    meta = _load_json(LISTWISE_BATCH_META_PATH)

    aggregated_df = _build_aggregated_df(input_df, raw_df, meta)
    ranked_df = _sort_ranked(aggregated_df)
    shortlist_df = ranked_df.loc[ranked_df["listwise_decision"].isin({"strong_keep", "keep"})].copy()
    rejected_df = ranked_df.loc[ranked_df["listwise_decision"] == "reject"].copy()

    LISTWISE_AGGREGATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    aggregated_df.to_csv(LISTWISE_AGGREGATED_PATH, index=False, encoding="utf-8-sig")
    ranked_df.to_csv(LISTWISE_RANKED_PATH, index=False, encoding="utf-8-sig")
    shortlist_df.to_csv(LISTWISE_SHORTLIST_PATH, index=False, encoding="utf-8-sig")
    rejected_df.to_csv(LISTWISE_REJECTED_PATH, index=False, encoding="utf-8-sig")
    _build_report(ranked_df, meta=meta, status_summary=status_summary)

    print(f"Aggregated listwise candidates: {len(aggregated_df)}")
    print(f"Shortlist candidates: {len(shortlist_df)}")
    print(f"Rejected candidates: {len(rejected_df)}")
    print(f"Saved {LISTWISE_AGGREGATED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_RANKED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_SHORTLIST_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_REJECTED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
