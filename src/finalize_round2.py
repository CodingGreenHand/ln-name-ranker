from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, REPORT_DIR, SCORED_DIR
from .round2_prompts import build_round2_system_prompt
from .round2_scorer import (
    ROUND2_EXECUTION_PLAN_PATH,
    ROUND2_FAILED_PATH,
    ROUND2_INPUT_PATH,
    ROUND2_META_PATH,
    ROUND2_MISSING_PATH,
    ROUND2_NEW_SCORES_PATH,
    ROUND2_TIMING_PATH,
    _build_batches,
    _format_duration,
    _hash_text,
    _latest_run_summary,
    _load_inputs,
    _load_jsonl,
    _resolve_batch_config,
    _scan_existing_batches,
)


ROUND2_FINAL_PATH = SCORED_DIR / "ln_name_scores_round2.csv"
ROUND2_RANKED_PATH = SCORED_DIR / "ln_name_round2_ranked.csv"
ROUND2_SHORTLIST_PATH = SCORED_DIR / "ln_name_round2_shortlist.csv"
ROUND2_REJECTED_PATH = SCORED_DIR / "ln_name_round2_rejected.csv"
ROUND2_REPORT_PATH = REPORT_DIR / "name_round2_report.md"

ROUND2_LIMITATION_NOTE = (
    "本报告只是基于 LLM 对中文游戏角色显示名的二轮语感精排结果进行排序与筛除，"
    "不能代表官方名称，也不能证明候选真实存在或不存在。"
)


def _load_optional_jsonl_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def _status_summary() -> dict:
    round2_input_df, meta = _load_inputs()
    resolved_batch_strategy, resolved_batch_seed = _resolve_batch_config(
        meta,
        batch_strategy=None,
        batch_seed=None,
    )
    prompt_hash = _hash_text(build_round2_system_prompt())
    scan_result = _scan_existing_batches(
        round2_input_df,
        _build_batches(
            round2_input_df,
            batch_strategy=resolved_batch_strategy,
            batch_seed=resolved_batch_seed,
        ),
        prompt_hash,
        batch_strategy=resolved_batch_strategy,
        batch_seed=resolved_batch_seed,
        record_cache_hits=False,
        run_id=None,
        concurrency=1,
        parallel=False,
    )
    scored_df = pd.read_csv(ROUND2_NEW_SCORES_PATH, encoding="utf-8-sig", keep_default_na=False)
    return {
        "input_count": len(round2_input_df),
        "batch_total": int(meta.get("expected_round2_batches", 0)),
        "completed_batch_count": len(scan_result.completed_batches),
        "remaining_batch_count": len(scan_result.pending_batches),
        "scored_count": len(scored_df),
        "failed_batch_count": scan_result.failed_batch_count,
        "missing_name_count": scan_result.missing_name_count,
        "unexpected_name_count": scan_result.unexpected_name_count,
        "signature_mismatch_count": len(scan_result.signature_mismatch_batches),
    }


def _overall_round2_timing_summary() -> dict:
    records = [record for record in _load_jsonl(ROUND2_TIMING_PATH) if record.get("api_called")]
    if not records:
        return {
            "first_started_at": None,
            "last_ended_at": None,
            "wall_clock_seconds": None,
            "api_batch_count": 0,
        }
    started = [
        datetime.fromisoformat(record["started_at"].replace("Z", "+00:00"))
        for record in records
        if record.get("started_at")
    ]
    ended = [
        datetime.fromisoformat(record["ended_at"].replace("Z", "+00:00"))
        for record in records
        if record.get("ended_at")
    ]
    return {
        "first_started_at": min(started).isoformat() if started else None,
        "last_ended_at": max(ended).isoformat() if ended else None,
        "wall_clock_seconds": (max(ended) - min(started)).total_seconds() if started and ended else None,
        "api_batch_count": len(records),
    }


def _normalize_round2_scores(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    rename_map = {
        "plausibility": "r1_plausibility_legacy",
        "commonness": "r1_commonness_legacy",
        "creativity": "r1_creativity_legacy",
        "phonetic_x": "r1_phonetic_legacy",
        "idol_fit_x": "r1_idol_fit_legacy",
        "foreign_name_fit_x": "r1_foreign_name_fit_legacy",
        "game_style_fit_x": "r1_game_style_fit_legacy",
        "risk_x": "r1_risk_legacy",
        "final_score": "r1_final_score_legacy",
        "reason_x": "r1_reason",
        "phonetic_y": "round2_phonetic",
        "idol_fit_y": "round2_idol_fit",
        "foreign_name_fit_y": "round2_foreign_name_fit",
        "game_style_fit_y": "round2_game_style_fit",
        "risk_y": "round2_risk",
        "reason_y": "round2_reason",
    }
    df = df.rename(columns=rename_map)

    numeric_columns = [
        "rule_score",
        "r1_final_score",
        "r1_risk",
        "r1_plausibility",
        "r1_commonness",
        "r1_creativity",
        "r1_phonetic",
        "r1_idol_fit",
        "r1_foreign_name_fit",
        "r1_game_style_fit",
        "round2_plausibility",
        "official_name_fit",
        "distinctiveness",
        "round2_phonetic",
        "visual_form",
        "round2_idol_fit",
        "round2_foreign_name_fit",
        "round2_game_style_fit",
        "ordinary_name_penalty",
        "weirdness_penalty",
        "round2_risk",
        "round2_score",
        "rank_full_round1",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="raise")

    bool_columns = [
        "round2_candidate",
        "has_foreign_hint",
        "has_idol_hint",
        "has_game_style_hint",
        "both_good",
        "has_soft_penalty",
        "manual_rescue_candidate",
        "already_scored",
    ]
    for column in bool_columns:
        if column in df.columns:
            df[column] = df[column].astype(str).str.lower().isin({"true", "1", "yes"})

    preferred_order = [
        "name",
        "first_char",
        "second_char",
        "rank_full_round1",
        "rule_score",
        "source_stage",
        "sample_bucket",
        "source_sample",
        "exclusion_tier",
        "round2_candidate",
        "decision",
        "round2_score",
        "round2_risk",
        "round2_plausibility",
        "official_name_fit",
        "distinctiveness",
        "round2_phonetic",
        "visual_form",
        "round2_idol_fit",
        "round2_foreign_name_fit",
        "round2_game_style_fit",
        "ordinary_name_penalty",
        "weirdness_penalty",
        "round2_reason",
        "r1_final_score",
        "r1_risk",
        "r1_plausibility",
        "r1_commonness",
        "r1_creativity",
        "r1_phonetic",
        "r1_idol_fit",
        "r1_foreign_name_fit",
        "r1_game_style_fit",
        "r1_reason",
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
        "manual_rescue_candidate",
        "prior_second_char_count",
        "already_scored",
    ]
    remaining_columns = [column for column in df.columns if column not in preferred_order]
    return df.loc[:, preferred_order + remaining_columns]


def _final_tier(row: pd.Series) -> str:
    score = float(row["round2_score"])
    risk = float(row["round2_risk"])
    official = float(row["official_name_fit"])
    weirdness = float(row["weirdness_penalty"])
    plausibility = float(row["round2_plausibility"])
    decision = str(row["decision"]).strip()

    if decision == "reject" or score < 55 or risk >= 6 or weirdness >= 8 or plausibility <= 4:
        return "rejected"
    if decision == "strong_keep" or (decision == "keep" and score >= 85 and risk <= 3 and official >= 8):
        return "shortlist"
    if decision == "keep" or (score >= 75 and risk <= 4 and official >= 7):
        return "keep"
    if decision == "maybe" or score >= 65:
        return "maybe"
    return "weak"


def _is_shortlist(row: pd.Series) -> bool:
    return str(row["round2_final_tier"]) == "shortlist"


def _is_rejected(row: pd.Series) -> bool:
    return str(row["round2_final_tier"]) == "rejected"


def _sort_ranked(df: pd.DataFrame) -> pd.DataFrame:
    ranked_df = df.copy()
    ranked_df = ranked_df.sort_values(
        [
            "round2_score",
            "round2_risk",
            "official_name_fit",
            "distinctiveness",
            "round2_game_style_fit",
            "round2_foreign_name_fit",
            "round2_idol_fit",
            "round2_phonetic",
            "visual_form",
            "name",
        ],
        ascending=[False, True, False, False, False, False, False, False, False, True],
    ).reset_index(drop=True)
    ranked_df.insert(0, "rank_round2", ranked_df.index + 1)
    return ranked_df


def _markdown_table(df: pd.DataFrame, columns: list[str], limit: int) -> list[str]:
    if df.empty:
        return ["无"]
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
        return ["无"]
    return [f"- {key}: {value}" for key, value in counter.most_common(limit)]


def _build_report(
    ranked_df: pd.DataFrame,
    *,
    input_count: int,
    failed_batch_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
) -> None:
    shortlist_df = ranked_df.loc[ranked_df["round2_shortlist"]].copy()
    rejected_df = ranked_df.loc[ranked_df["round2_rejected"]].copy()
    keep_df = ranked_df.loc[ranked_df["round2_final_tier"] == "keep"].copy()
    maybe_df = ranked_df.loc[ranked_df["round2_final_tier"] == "maybe"].copy()
    weak_df = ranked_df.loc[ranked_df["round2_final_tier"] == "weak"].copy()
    decision_counts = Counter(ranked_df["decision"].tolist())
    final_tier_counts = Counter(ranked_df["round2_final_tier"].tolist())
    top_100_second = Counter(ranked_df.head(100)["second_char"].tolist())
    top_100_first = Counter(ranked_df.head(100)["first_char"].tolist())
    shortlist_second = Counter(shortlist_df["second_char"].tolist())
    top_foreign_df = ranked_df.sort_values(
        ["round2_foreign_name_fit", "round2_score", "round2_risk", "name"],
        ascending=[False, False, True, True],
    )
    top_idol_df = ranked_df.sort_values(
        ["round2_idol_fit", "round2_score", "round2_risk", "name"],
        ascending=[False, False, True, True],
    )
    top_game_df = ranked_df.sort_values(
        ["round2_game_style_fit", "round2_score", "round2_risk", "name"],
        ascending=[False, False, True, True],
    )
    timing_latest = _latest_run_summary()
    timing_overall = _overall_round2_timing_summary()

    lines: list[str] = [
        "# Round2 Final Report",
        "",
        "## Summary",
        "",
        f"- round2 input total: {input_count}",
        f"- finalized total: {len(ranked_df)}",
        f"- failed batch count: {failed_batch_count}",
        f"- missing name count: {missing_name_count}",
        f"- input-outside name count: {unexpected_name_count}",
        f"- shortlist count: {len(shortlist_df)}",
        f"- rejected count: {len(rejected_df)}",
        f"- keep tier count: {len(keep_df)}",
        f"- maybe tier count: {len(maybe_df)}",
        f"- weak tier count: {len(weak_df)}",
        "",
        "## Final Tier Rules",
        "",
        "- `rejected`: `decision=reject`，或 `round2_score<55`，或 `round2_risk>=6`，或 `weirdness_penalty>=8`，或 `round2_plausibility<=4`",
        "- `shortlist`: `decision=strong_keep`，或 `decision=keep` 且 `round2_score>=85`、`round2_risk<=3`、`official_name_fit>=8`",
        "- `keep`: `decision=keep`，或 `round2_score>=75` 且 `round2_risk<=4` 且 `official_name_fit>=7`",
        "- `maybe`: `decision=maybe`，或 `round2_score>=65`",
        "- `weak`: 其他情况",
        "",
        "## Original Decision Distribution",
        "",
    ]
    lines.extend(_counter_lines(decision_counts, 10))
    lines.extend(["", "## Final Tier Distribution", ""])
    lines.extend(_counter_lines(final_tier_counts, 10))
    lines.extend(["", "## Top 50 Ranked", ""])
    lines.extend(
        _markdown_table(
            ranked_df,
            [
                "rank_round2",
                "name",
                "round2_score",
                "decision",
                "round2_final_tier",
                "round2_risk",
                "official_name_fit",
                "distinctiveness",
                "round2_reason",
            ],
            50,
        )
    )
    lines.extend(["", "## Final Shortlist Top 100", ""])
    lines.extend(
        _markdown_table(
            shortlist_df,
            [
                "rank_round2",
                "name",
                "round2_score",
                "decision",
                "round2_risk",
                "official_name_fit",
                "round2_foreign_name_fit",
                "round2_idol_fit",
                "round2_game_style_fit",
                "round2_reason",
            ],
            100,
        )
    )
    lines.extend(["", "## Rejected Sample Bottom 100", ""])
    bottom_df = ranked_df.sort_values(
        [
            "round2_score",
            "round2_risk",
            "official_name_fit",
            "distinctiveness",
            "name",
        ],
        ascending=[True, False, True, True, True],
    ).reset_index(drop=True)
    lines.extend(
        _markdown_table(
            bottom_df,
            [
                "name",
                "round2_score",
                "decision",
                "round2_final_tier",
                "round2_risk",
                "weirdness_penalty",
                "ordinary_name_penalty",
                "round2_reason",
            ],
            100,
        )
    )
    lines.extend(["", "## Foreign Name Fit Top 30", ""])
    lines.extend(
        _markdown_table(
            top_foreign_df,
            ["name", "round2_score", "round2_foreign_name_fit", "round2_risk", "decision", "round2_reason"],
            30,
        )
    )
    lines.extend(["", "## Idol Fit Top 30", ""])
    lines.extend(
        _markdown_table(
            top_idol_df,
            ["name", "round2_score", "round2_idol_fit", "round2_risk", "decision", "round2_reason"],
            30,
        )
    )
    lines.extend(["", "## Game Style Fit Top 30", ""])
    lines.extend(
        _markdown_table(
            top_game_df,
            ["name", "round2_score", "round2_game_style_fit", "round2_risk", "decision", "round2_reason"],
            30,
        )
    )
    lines.extend(["", "## Top 100 Second Char Distribution", ""])
    lines.extend(_counter_lines(top_100_second, 30))
    lines.extend(["", "## Top 100 First Char Distribution", ""])
    lines.extend(_counter_lines(top_100_first, 30))
    lines.extend(["", "## Shortlist Second Char Distribution", ""])
    lines.extend(_counter_lines(shortlist_second, 30))
    lines.extend(
        [
            "",
            "## Timing Summary",
            "",
            f"- latest run concurrency: {timing_latest['concurrency'] if timing_latest else 'n/a'}",
            f"- latest run new API batches: {timing_latest['new_api_batch_count'] if timing_latest else 'n/a'}",
            f"- latest run wall-clock elapsed: {_format_duration(timing_latest['wall_clock_seconds']) if timing_latest else 'n/a'}",
            (
                f"- latest run batches/min: {timing_latest['throughput_batches_per_min']:.2f}"
                if timing_latest and timing_latest["throughput_batches_per_min"] is not None
                else "- latest run batches/min: n/a"
            ),
            (
                f"- latest run names/min: {timing_latest['throughput_names_per_min']:.2f}"
                if timing_latest and timing_latest["throughput_names_per_min"] is not None
                else "- latest run names/min: n/a"
            ),
            f"- round2 overall wall-clock span: {_format_duration(timing_overall['wall_clock_seconds'])}",
            f"- round2 API batch records: {timing_overall['api_batch_count']}",
            "",
            "## Output Files",
            "",
            f"- final scores: {ROUND2_FINAL_PATH.relative_to(PROJECT_ROOT).as_posix()}",
            f"- ranked: {ROUND2_RANKED_PATH.relative_to(PROJECT_ROOT).as_posix()}",
            f"- shortlist: {ROUND2_SHORTLIST_PATH.relative_to(PROJECT_ROOT).as_posix()}",
            f"- rejected: {ROUND2_REJECTED_PATH.relative_to(PROJECT_ROOT).as_posix()}",
            "",
            "## Limitation",
            "",
            ROUND2_LIMITATION_NOTE,
            "",
        ]
    )
    ROUND2_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def finalize_name_round2() -> None:
    status = _status_summary()
    if status["remaining_batch_count"] != 0:
        raise RuntimeError(
            "Round2 is not complete yet. "
            f"Remaining batches: {status['remaining_batch_count']}."
        )
    if (
        status["failed_batch_count"] != 0
        or status["missing_name_count"] != 0
        or status["unexpected_name_count"] != 0
        or status["signature_mismatch_count"] != 0
    ):
        raise RuntimeError(
            "Round2 still has unresolved gaps. "
            f"failed={status['failed_batch_count']} "
            f"missing={status['missing_name_count']} "
            f"extra={status['unexpected_name_count']} "
            f"signature_mismatch={status['signature_mismatch_count']}"
        )

    input_df = pd.read_csv(ROUND2_INPUT_PATH, encoding="utf-8-sig", keep_default_na=False)
    scored_df = pd.read_csv(ROUND2_NEW_SCORES_PATH, encoding="utf-8-sig", keep_default_na=False)

    if len(scored_df) != len(input_df):
        raise RuntimeError(
            "Round2 scored row count does not match round2 input. "
            f"scored={len(scored_df)} input={len(input_df)}"
        )

    final_df = _normalize_round2_scores(scored_df)
    final_df["round2_final_tier"] = final_df.apply(_final_tier, axis=1)
    final_df["round2_shortlist"] = final_df.apply(_is_shortlist, axis=1)
    final_df["round2_rejected"] = final_df.apply(_is_rejected, axis=1)

    ranked_df = _sort_ranked(final_df)
    shortlist_df = ranked_df.loc[ranked_df["round2_shortlist"]].copy()
    rejected_df = ranked_df.loc[ranked_df["round2_rejected"]].copy()

    final_df.to_csv(ROUND2_FINAL_PATH, index=False, encoding="utf-8-sig")
    ranked_df.to_csv(ROUND2_RANKED_PATH, index=False, encoding="utf-8-sig")
    shortlist_df.to_csv(ROUND2_SHORTLIST_PATH, index=False, encoding="utf-8-sig")
    rejected_df.to_csv(ROUND2_REJECTED_PATH, index=False, encoding="utf-8-sig")

    _build_report(
        ranked_df,
        input_count=status["input_count"],
        failed_batch_count=status["failed_batch_count"],
        missing_name_count=status["missing_name_count"],
        unexpected_name_count=status["unexpected_name_count"],
    )

    print(f"Round2 finalized rows: {len(final_df)}")
    print(f"Round2 shortlist rows: {len(shortlist_df)}")
    print(f"Round2 rejected rows: {len(rejected_df)}")
    print(f"Round2 tier counts: {dict(Counter(ranked_df['round2_final_tier'].tolist()))}")
    print(f"Saved {ROUND2_FINAL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_RANKED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_SHORTLIST_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_REJECTED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
