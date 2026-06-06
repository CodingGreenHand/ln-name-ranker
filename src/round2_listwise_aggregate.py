from __future__ import annotations

import json
import statistics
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


LISTWISE_AGGREGATED_V2_PATH = SCORED_DIR / "ln_name_round2_listwise_aggregated_v2.csv"
LISTWISE_RANKED_V2_PATH = SCORED_DIR / "ln_name_round2_listwise_ranked_v2.csv"
LISTWISE_SHORTLIST_V2_PATH = SCORED_DIR / "ln_name_round2_listwise_shortlist_v2.csv"
LISTWISE_MAYBE_V2_PATH = SCORED_DIR / "ln_name_round2_listwise_maybe_v2.csv"
LISTWISE_WEAK_V2_PATH = SCORED_DIR / "ln_name_round2_listwise_weak_v2.csv"
LISTWISE_REJECTED_V2_PATH = SCORED_DIR / "ln_name_round2_listwise_rejected_v2.csv"
LISTWISE_REPORT_V2_PATH = REPORT_DIR / "name_round2_listwise_report_v2.md"

TIER_BASE_MAP = {
    "S": 100.0,
    "A": 85.0,
    "B": 70.0,
    "C": 55.0,
    "D": 35.0,
    "E": 10.0,
}
TIER_ORDER = ["S", "A", "B", "C", "D", "E"]
RISK_NOTE_PENALTY_MAP = {
    "none": 0.0,
    "ordinary": 2.0,
    "awkward": 5.0,
    "weird": 6.0,
    "rare_char": 5.0,
    "negative": 8.0,
    "other": 3.0,
}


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


def _clip(value: float, lower: float, upper: float) -> float:
    return float(max(lower, min(upper, value)))


def _tier_rank(tier: str) -> int:
    try:
        return TIER_ORDER.index(tier)
    except ValueError:
        return len(TIER_ORDER)


def _within_tier_bonus(within_tier_rank: int, tier_size: int) -> float:
    if tier_size <= 1:
        return 0.0
    bonus = 4.0 - (8.0 * (within_tier_rank - 1) / (tier_size - 1))
    return float(round(_clip(bonus, -4.0, 4.0), 6))


def _anchor_bonus(row: pd.Series) -> float:
    above = set(_parse_json_list(row.get("above_anchor_types", "")))
    below = set(_parse_json_list(row.get("below_anchor_types", "")))
    bonus = 0.0
    if "strong_anchor" in above:
        bonus += 6.0
    if "mid_high_anchor" in above:
        bonus += 4.0
    if "mid_anchor" in above:
        bonus += 2.0
    if "mid_anchor" in below:
        bonus -= 3.0
    if "weak_anchor" in below:
        bonus -= 6.0
    if "bad_anchor" in below:
        bonus -= 8.0
    return float(round(_clip(bonus, -8.0, 8.0), 6))


def _risk_note_penalty(risk_note: str) -> float:
    return float(RISK_NOTE_PENALTY_MAP.get(str(risk_note).strip(), 3.0))


def _relative_confidence(std_value: float) -> float:
    return float(round(_clip(1.0 - (std_value / 35.0), 0.0, 1.0), 6))


def _final_listwise_score(mean_value: float, median_value: float, std_value: float) -> float:
    final_score = (
        0.60 * mean_value
        + 0.25 * median_value
        + 0.15 * (mean_value - 0.5 * std_value)
        - min(8.0, 0.25 * std_value)
    )
    return float(round(_clip(final_score, 0.0, 100.0), 6))


def _listwise_decision(final_score: float, worst_tier: str, best_tier: str, confidence: float) -> str:
    if final_score >= 85.0 and worst_tier in {"S", "A", "B"} and confidence >= 0.65:
        return "strong_keep"
    if final_score >= 75.0 and worst_tier != "E":
        return "keep"
    if final_score >= 60.0 or best_tier in {"S", "A"}:
        return "maybe"
    if final_score >= 45.0:
        return "weak"
    return "reject"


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


def _prepare_observations(raw_df: pd.DataFrame) -> pd.DataFrame:
    working_df = raw_df.copy()
    working_df["within_tier_rank"] = pd.to_numeric(working_df["within_tier_rank"], errors="raise")
    working_df["tier_size_in_batch"] = (
        working_df.groupby(["batch_id", "tier"])["name"].transform("size").astype(int)
    )
    working_df["tier_base"] = working_df["tier"].map(TIER_BASE_MAP).astype(float)
    working_df["within_tier_bonus"] = working_df.apply(
        lambda row: _within_tier_bonus(int(row["within_tier_rank"]), int(row["tier_size_in_batch"])),
        axis=1,
    )
    working_df["anchor_bonus"] = working_df.apply(_anchor_bonus, axis=1)
    working_df["risk_note_penalty"] = working_df["risk_note"].astype(str).map(_risk_note_penalty)
    working_df["observation_score"] = (
        working_df["tier_base"]
        + working_df["within_tier_bonus"]
        + working_df["anchor_bonus"]
        - working_df["risk_note_penalty"]
    ).apply(lambda value: float(round(value, 6)))
    return working_df


def _aggregate_candidates(input_df: pd.DataFrame, observation_df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    candidate_df = observation_df.loc[observation_df["source"].astype(str) == "candidate"].copy()
    if candidate_df.empty:
        raise ValueError("No candidate observations found in listwise raw items.")

    aggregated_rows: list[dict] = []
    for name, group in candidate_df.groupby("name", sort=False):
        scores = group["observation_score"].astype(float).tolist()
        mean_score = float(round(statistics.mean(scores), 6))
        median_score = float(round(statistics.median(scores), 6))
        std_score = float(round(statistics.pstdev(scores) if len(scores) > 1 else 0.0, 6))
        best_tier = min(group["tier"].astype(str).tolist(), key=_tier_rank)
        worst_tier = max(group["tier"].astype(str).tolist(), key=_tier_rank)
        confidence = _relative_confidence(std_score)
        final_score = _final_listwise_score(mean_score, median_score, std_score)
        decision = _listwise_decision(final_score, worst_tier, best_tier, confidence)
        tier_counter = Counter(group["tier"].astype(str).tolist())
        risk_counter = Counter(group["risk_note"].astype(str).tolist())
        reasons = [str(value).strip() for value in group["relative_comment"].tolist() if str(value).strip()]
        aggregated_rows.append(
            {
                "name": name,
                "listwise_observations": int(len(group)),
                "expected_repeats": int(meta.get("repeats", len(group))),
                "observation_coverage": round(len(group) / int(meta.get("repeats", len(group))), 4)
                if int(meta.get("repeats", len(group)))
                else 0.0,
                "tier_counts": json.dumps({tier: tier_counter.get(tier, 0) for tier in TIER_ORDER}, ensure_ascii=False),
                "best_tier": best_tier,
                "worst_tier": worst_tier,
                "best_within_tier_rank": int(group["within_tier_rank"].min()),
                "worst_within_tier_rank": int(group["within_tier_rank"].max()),
                "mean_observation_score": mean_score,
                "median_observation_score": median_score,
                "std_observation_score": std_score,
                "relative_confidence": confidence,
                "final_listwise_score": final_score,
                "risk_notes": json.dumps(dict(risk_counter), ensure_ascii=False),
                "risk_note_majority": risk_counter.most_common(1)[0][0] if risk_counter else "",
                "avg_tier_base": float(round(group["tier_base"].mean(), 6)),
                "avg_within_tier_bonus": float(round(group["within_tier_bonus"].mean(), 6)),
                "avg_anchor_bonus": float(round(group["anchor_bonus"].mean(), 6)),
                "avg_risk_note_penalty": float(round(group["risk_note_penalty"].mean(), 6)),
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
        raise ValueError(f"Missing aggregated rows for {len(missing_names)} names: {preview}")
    return merged_df


def _sort_ranked(df: pd.DataFrame) -> pd.DataFrame:
    ranked_df = df.copy()
    numeric_columns = [
        "final_listwise_score",
        "mean_observation_score",
        "median_observation_score",
        "std_observation_score",
        "relative_confidence",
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
            "final_listwise_score",
            "relative_confidence",
            "mean_observation_score",
            "median_observation_score",
            "__best_tier_rank",
            "__worst_tier_rank",
            "r1_final_score",
            "r1_risk",
            "rule_score",
            "name",
        ],
        ascending=[False, False, False, False, True, True, False, True, False, True],
    ).drop(columns=["__best_tier_rank", "__worst_tier_rank"]).reset_index(drop=True)
    ranked_df.insert(0, "rank_round2_listwise_v2", ranked_df.index + 1)
    return ranked_df


def _build_report(ranked_df: pd.DataFrame, *, meta: dict, status_summary: dict) -> None:
    shortlist_df = ranked_df.loc[ranked_df["listwise_decision"].isin({"strong_keep", "keep"})].copy()
    maybe_df = ranked_df.loc[ranked_df["listwise_decision"] == "maybe"].copy()
    weak_df = ranked_df.loc[ranked_df["listwise_decision"] == "weak"].copy()
    rejected_df = ranked_df.loc[ranked_df["listwise_decision"] == "reject"].copy()
    decision_counter = Counter(ranked_df["listwise_decision"].astype(str).tolist())
    best_tier_counter = Counter(ranked_df["best_tier"].astype(str).tolist())
    worst_tier_counter = Counter(ranked_df["worst_tier"].astype(str).tolist())
    second_char_counter = Counter(ranked_df.head(100)["second_char"].astype(str).tolist())
    first_char_counter = Counter(ranked_df.head(100)["first_char"].astype(str).tolist())
    timing_excerpt = LISTWISE_TIMING_REPORT_PATH.read_text(encoding="utf-8") if LISTWISE_TIMING_REPORT_PATH.exists() else ""

    lines: list[str] = [
        "# Round2 Listwise Report V2",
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
        f"- maybe count: {len(maybe_df)}",
        f"- weak count: {len(weak_df)}",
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
                "rank_round2_listwise_v2",
                "name",
                "final_listwise_score",
                "mean_observation_score",
                "median_observation_score",
                "std_observation_score",
                "relative_confidence",
                "best_tier",
                "worst_tier",
                "listwise_decision",
            ],
            100,
        )
    )
    lines.extend(["", "## Shortlist Top 100", ""])
    lines.extend(
        _markdown_table(
            shortlist_df,
            [
                "rank_round2_listwise_v2",
                "name",
                "final_listwise_score",
                "mean_observation_score",
                "median_observation_score",
                "std_observation_score",
                "relative_confidence",
                "best_tier",
                "worst_tier",
                "listwise_decision",
            ],
            100,
        )
    )
    lines.extend(["", "## Maybe Top 100", ""])
    lines.extend(
        _markdown_table(
            maybe_df,
            [
                "rank_round2_listwise_v2",
                "name",
                "final_listwise_score",
                "mean_observation_score",
                "median_observation_score",
                "std_observation_score",
                "relative_confidence",
                "best_tier",
                "worst_tier",
                "listwise_decision",
            ],
            100,
        )
    )
    lines.extend(["", "## Weak Top 100", ""])
    lines.extend(
        _markdown_table(
            weak_df,
            [
                "rank_round2_listwise_v2",
                "name",
                "final_listwise_score",
                "mean_observation_score",
                "median_observation_score",
                "std_observation_score",
                "relative_confidence",
                "best_tier",
                "worst_tier",
                "listwise_decision",
            ],
            100,
        )
    )
    lines.extend(["", "## Rejected Top 100", ""])
    lines.extend(
        _markdown_table(
            rejected_df,
            [
                "rank_round2_listwise_v2",
                "name",
                "final_listwise_score",
                "mean_observation_score",
                "median_observation_score",
                "std_observation_score",
                "relative_confidence",
                "best_tier",
                "worst_tier",
                "listwise_decision",
            ],
            100,
        )
    )
    lines.extend(["", "## Top 100 Second Char Distribution", ""])
    lines.extend(_counter_lines(second_char_counter, 30))
    lines.extend(["", "## Top 100 First Char Distribution", ""])
    lines.extend(_counter_lines(first_char_counter, 30))
    if timing_excerpt:
        lines.extend(["", "## Timing Snapshot", ""])
        lines.extend(timing_excerpt.splitlines()[:40])
    lines.extend(["", "## Limitation", "", LISTWISE_LIMITATION_NOTE, ""])
    LISTWISE_REPORT_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    LISTWISE_REPORT_V2_PATH.write_text("\n".join(lines), encoding="utf-8")


def aggregate_name_round2_listwise() -> None:
    status_summary = get_round2_listwise_status_summary()
    if status_summary["remaining_batches"] > 0:
        print(LISTWISE_INCOMPLETE_MESSAGE)
        return

    input_df = _load_csv(LISTWISE_INPUT_PATH)
    raw_df = _load_csv(LISTWISE_RAW_ITEMS_PATH)
    meta = _load_json(LISTWISE_BATCH_META_PATH)

    observation_df = _prepare_observations(raw_df)
    aggregated_df = _aggregate_candidates(input_df, observation_df, meta)
    ranked_df = _sort_ranked(aggregated_df)
    shortlist_df = ranked_df.loc[ranked_df["listwise_decision"].isin({"strong_keep", "keep"})].copy()
    maybe_df = ranked_df.loc[ranked_df["listwise_decision"] == "maybe"].copy()
    weak_df = ranked_df.loc[ranked_df["listwise_decision"] == "weak"].copy()
    rejected_df = ranked_df.loc[ranked_df["listwise_decision"] == "reject"].copy()

    LISTWISE_AGGREGATED_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    aggregated_df.to_csv(LISTWISE_AGGREGATED_V2_PATH, index=False, encoding="utf-8-sig")
    ranked_df.to_csv(LISTWISE_RANKED_V2_PATH, index=False, encoding="utf-8-sig")
    shortlist_df.to_csv(LISTWISE_SHORTLIST_V2_PATH, index=False, encoding="utf-8-sig")
    maybe_df.to_csv(LISTWISE_MAYBE_V2_PATH, index=False, encoding="utf-8-sig")
    weak_df.to_csv(LISTWISE_WEAK_V2_PATH, index=False, encoding="utf-8-sig")
    rejected_df.to_csv(LISTWISE_REJECTED_V2_PATH, index=False, encoding="utf-8-sig")
    _build_report(ranked_df, meta=meta, status_summary=status_summary)

    print(f"Aggregated listwise candidates (v2): {len(aggregated_df)}")
    print(f"Shortlist candidates (v2): {len(shortlist_df)}")
    print(f"Maybe candidates (v2): {len(maybe_df)}")
    print(f"Weak candidates (v2): {len(weak_df)}")
    print(f"Rejected candidates (v2): {len(rejected_df)}")
    print(f"Saved {LISTWISE_AGGREGATED_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_RANKED_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_SHORTLIST_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_MAYBE_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_WEAK_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_REJECTED_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {LISTWISE_REPORT_V2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
