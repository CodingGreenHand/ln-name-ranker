from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, REPORT_DIR, SCORED_DIR
from .full_round1 import (
    FULL_ROUND1_FAILED_PATH,
    FULL_ROUND1_INPUT_PATH,
    FULL_ROUND1_MISSING_PATH,
    FULL_ROUND1_NEW_SCORES_PATH,
    FULL_ROUND1_REUSED_PATH,
    FULL_ROUND1_TIMING_PATH,
    _build_batches,
    _format_duration,
    _hash_text,
    _latest_run_summary,
    _load_inputs,
    _load_jsonl,
    _resolve_batch_config,
    _scan_existing_batches,
)
from .name_score_prompts import build_name_score_system_prompt


FULL_ROUND1_FINAL_PATH = SCORED_DIR / "ln_name_scores_full_round1.csv"
FULL_ROUND1_RANKED_PATH = SCORED_DIR / "ln_name_full_round1_ranked.csv"
FULL_ROUND1_HIGH_POTENTIAL_PATH = SCORED_DIR / "ln_name_high_potential_full_round1.csv"
FULL_ROUND1_EXCLUDED_PATH = SCORED_DIR / "ln_name_excluded_full_round1.csv"
FULL_ROUND1_ROUND2_PATH = SCORED_DIR / "ln_name_round2_candidates.csv"
FULL_ROUND1_EXCLUSION_REPORT_PATH = REPORT_DIR / "name_exclusion_full_round1_report.md"


def _load_optional_jsonl_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def _status_summary() -> dict:
    full_input_df, remaining_df, reused_df, meta = _load_inputs()
    resolved_batch_strategy, resolved_batch_seed = _resolve_batch_config(
        meta,
        batch_strategy=None,
        batch_seed=None,
    )
    prompt_hash = _hash_text(build_name_score_system_prompt())
    scan_result = _scan_existing_batches(
        _build_batches(
            remaining_df,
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
    full_new_df = pd.read_csv(FULL_ROUND1_NEW_SCORES_PATH, encoding="utf-8-sig", keep_default_na=False)
    return {
        "retained_count": len(full_input_df),
        "reused_count": len(reused_df),
        "full_new_count": len(full_new_df),
        "full_batch_total": int(meta.get("estimated_batch_count", 0)),
        "completed_full_batch_count": len(scan_result.completed_batches),
        "remaining_full_batch_count": len(scan_result.pending_batches),
        "failed_batch_count": scan_result.failed_batch_count,
        "missing_name_count": scan_result.missing_name_count,
        "unexpected_name_count": scan_result.unexpected_name_count,
    }


def _dedupe_scores(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df.empty:
        return scores_df
    priority_map = {"full_round1_new": 2, "sample_reused": 1}
    deduped_df = scores_df.copy()
    deduped_df["__priority"] = deduped_df["source_stage"].map(priority_map).fillna(0)
    deduped_df["final_score"] = pd.to_numeric(deduped_df["final_score"], errors="coerce")
    deduped_df = (
        deduped_df.sort_values(["name", "__priority", "final_score"], ascending=[True, False, False])
        .drop_duplicates(subset=["name"], keep="first")
        .drop(columns="__priority")
        .reset_index(drop=True)
    )
    return deduped_df


def _coalesce_base_columns(base_df: pd.DataFrame, score_df: pd.DataFrame) -> pd.DataFrame:
    merged_df = base_df.merge(score_df, on="name", how="left", suffixes=("_base", ""))
    for column in list(merged_df.columns):
        if not column.endswith("_base"):
            continue
        base_column = column[:-5]
        if base_column in merged_df.columns:
            merged_df[base_column] = merged_df[base_column].where(merged_df[base_column].notna(), merged_df[column])
            merged_df = merged_df.drop(columns=column)
        else:
            merged_df = merged_df.rename(columns={column: base_column})
    return merged_df


def _sort_ranked(df: pd.DataFrame) -> pd.DataFrame:
    ranked_df = df.copy()
    numeric_columns = [
        "final_score",
        "risk",
        "game_style_fit",
        "idol_fit",
        "foreign_name_fit",
        "phonetic",
        "plausibility",
        "commonness",
        "creativity",
    ]
    for column in numeric_columns:
        if column in ranked_df.columns:
            ranked_df[column] = pd.to_numeric(ranked_df[column], errors="coerce")
    ranked_df = ranked_df.sort_values(
        ["final_score", "risk", "game_style_fit", "idol_fit", "foreign_name_fit", "phonetic", "name"],
        ascending=[False, True, False, False, False, False, True],
    ).reset_index(drop=True)
    ranked_df.insert(0, "rank_full_round1", ranked_df.index + 1)
    return ranked_df


def _classify_exclusion_tier(row: pd.Series) -> str:
    final_score = float(row["final_score"])
    risk = float(row["risk"])
    plausibility = float(row["plausibility"])
    phonetic = float(row["phonetic"])

    if final_score < 50 or risk >= 7 or plausibility <= 3 or phonetic <= 3:
        return "明显不可能"
    if final_score >= 80 and risk <= 3:
        return "重点候选"
    if 70 <= final_score < 80 and risk <= 4:
        return "有可能"
    if 60 <= final_score < 70 and risk <= 5:
        return "中性保留"
    if 50 <= final_score < 60 or risk == 6:
        return "低可能"
    return "中性保留"


def _is_round2_candidate(row: pd.Series) -> bool:
    final_score = float(row["final_score"])
    foreign_name_fit = float(row["foreign_name_fit"])
    idol_fit = float(row["idol_fit"])
    game_style_fit = float(row["game_style_fit"])
    return (
        final_score >= 75
        or (foreign_name_fit >= 8 and final_score >= 70)
        or (idol_fit >= 8 and final_score >= 70)
        or (game_style_fit >= 8 and final_score >= 70)
    )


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


def _overall_full_timing_summary() -> dict:
    records = [record for record in _load_jsonl(FULL_ROUND1_TIMING_PATH) if record.get("api_called")]
    if not records:
        return {
            "first_started_at": None,
            "last_ended_at": None,
            "wall_clock_seconds": None,
            "api_batch_count": 0,
        }
    started = [datetime.fromisoformat(record["started_at"].replace("Z", "+00:00")) for record in records if record.get("started_at")]
    ended = [datetime.fromisoformat(record["ended_at"].replace("Z", "+00:00")) for record in records if record.get("ended_at")]
    return {
        "first_started_at": min(started).isoformat() if started else None,
        "last_ended_at": max(ended).isoformat() if ended else None,
        "wall_clock_seconds": (max(ended) - min(started)).total_seconds() if started and ended else None,
        "api_batch_count": len(records),
    }


def _build_report(
    ranked_df: pd.DataFrame,
    *,
    retained_count: int,
    reused_count: int,
    full_new_count: int,
    failed_batch_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
) -> None:
    high_potential_df = ranked_df.loc[(ranked_df["final_score"] >= 80) & (ranked_df["risk"] <= 3)].copy()
    excluded_df = ranked_df.loc[
        (ranked_df["final_score"] < 50)
        | (ranked_df["risk"] >= 7)
        | (ranked_df["plausibility"] <= 3)
        | (ranked_df["phonetic"] <= 3)
    ].copy()
    round2_df = ranked_df.loc[ranked_df["round2_candidate"]].copy()
    high_foreign_df = ranked_df.loc[(ranked_df["foreign_name_fit"] >= 8) & (ranked_df["final_score"] >= 75)].copy()
    high_idol_df = ranked_df.loc[(ranked_df["idol_fit"] >= 8) & (ranked_df["final_score"] >= 75)].copy()
    high_game_df = ranked_df.loc[(ranked_df["game_style_fit"] >= 8) & (ranked_df["final_score"] >= 75)].copy()
    high_risk_high_score_df = ranked_df.loc[(ranked_df["final_score"] >= 80) & (ranked_df["risk"] >= 5)].copy()
    tier_counts = Counter(ranked_df["exclusion_tier"].tolist())
    second_char_counter = Counter(ranked_df.head(100)["second_char"].tolist())
    first_char_counter = Counter(ranked_df.head(100)["first_char"].tolist())
    source_stage_counter = Counter(ranked_df["source_stage"].tolist())
    timing_latest = _latest_run_summary()
    timing_overall = _overall_full_timing_summary()

    lines: list[str] = [
        "# Full Round1 Exclusion Report",
        "",
        "## Summary",
        "",
        f"- retained total: {retained_count}",
        f"- successful scored total: {len(ranked_df)}",
        f"- reused sample count: {reused_count}",
        f"- full round1 new count: {full_new_count}",
        f"- failed batch count: {failed_batch_count}",
        f"- missing name count: {missing_name_count}",
        f"- input-outside name count: {unexpected_name_count}",
        "",
        "## Exclusion Tiers",
        "",
    ]
    lines.extend([f"- {tier}: {tier_counts.get(tier, 0)}" for tier in ["明显不可能", "重点候选", "有可能", "中性保留", "低可能"]])
    lines.extend(
        [
            "",
            f"- 明显不可能数量和比例: {len(excluded_df)} / {len(ranked_df)} ({len(excluded_df) / len(ranked_df) * 100:.2f}%)",
            f"- 重点候选数量: {len(high_potential_df)}",
            f"- round2 candidates 数量: {len(round2_df)}",
            f"- high foreign fit 候选数量: {len(high_foreign_df)}",
            f"- high idol fit 候选数量: {len(high_idol_df)}",
            f"- high game style 候选数量: {len(high_game_df)}",
            "",
            "## Top 100",
            "",
        ]
    )
    lines.extend(_markdown_table(ranked_df, ["rank_full_round1", "name", "final_score", "risk", "reason"], 100))
    lines.extend(["", "## Bottom 100", ""])
    bottom_df = ranked_df.sort_values(
        ["final_score", "risk", "plausibility", "phonetic", "name"],
        ascending=[True, False, True, True, True],
    ).reset_index(drop=True)
    lines.extend(_markdown_table(bottom_df, ["name", "final_score", "risk", "reason"], 100))
    lines.extend(["", "## 高分低风险候选", ""])
    lines.extend(_markdown_table(high_potential_df, ["rank_full_round1", "name", "final_score", "risk", "foreign_name_fit", "idol_fit", "game_style_fit", "reason"], 100))
    lines.extend(["", "## 高风险但高分候选", ""])
    lines.extend(_markdown_table(high_risk_high_score_df, ["name", "final_score", "risk", "foreign_name_fit", "idol_fit", "game_style_fit", "reason"], 100))
    lines.extend(["", "## Top 100 Second Char Distribution", ""])
    lines.extend(_counter_lines(second_char_counter, 30))
    lines.extend(["", "## Top 100 First Char Distribution", ""])
    lines.extend(_counter_lines(first_char_counter, 30))
    lines.extend(["", "## Source Stage Distribution", ""])
    lines.extend(_counter_lines(source_stage_counter, 10))
    lines.extend(
        [
            "",
            "## Full Round1 Timing Summary",
            "",
            f"- latest run concurrency: {timing_latest['concurrency'] if timing_latest else 'n/a'}",
            f"- latest run new API batches: {timing_latest['new_api_batch_count'] if timing_latest else 'n/a'}",
            f"- latest run wall-clock elapsed: {_format_duration(timing_latest['wall_clock_seconds']) if timing_latest else 'n/a'}",
            f"- latest run batches/min: {timing_latest['throughput_batches_per_min']:.2f}" if timing_latest and timing_latest["throughput_batches_per_min"] is not None else "- latest run batches/min: n/a",
            f"- latest run names/min: {timing_latest['throughput_names_per_min']:.2f}" if timing_latest and timing_latest["throughput_names_per_min"] is not None else "- latest run names/min: n/a",
            f"- full round1 overall wall-clock span: {_format_duration(timing_overall['wall_clock_seconds'])}",
            f"- full round1 API batch records: {timing_overall['api_batch_count']}",
            "",
            "## Round2 Suggestion",
            "",
        ]
    )
    if len(round2_df) <= 2000:
        lines.append(f"- 建议进入 round2 精排，当前 round2 candidates 为 {len(round2_df)}，规模可控。")
    else:
        lines.append(f"- 建议先继续做规则收窄或人工复核，当前 round2 candidates 为 {len(round2_df)}，规模偏大。")
    lines.extend(
        [
            "",
            "## Limitation",
            "",
            "本报告只是基于 LLM 对中文游戏角色显示名的语感评分进行排除和排序，不能代表官方名称，也不能证明候选真实存在或不存在。",
            "",
        ]
    )
    FULL_ROUND1_EXCLUSION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def finalize_name_full_round1() -> None:
    status = _status_summary()
    if status["remaining_full_batch_count"] != 0:
        raise RuntimeError(
            "Full round1 is not complete yet. "
            f"Remaining batches: {status['remaining_full_batch_count']}."
        )
    if status["failed_batch_count"] != 0 or status["missing_name_count"] != 0 or status["unexpected_name_count"] != 0:
        raise RuntimeError(
            "Full round1 still has unresolved gaps. "
            f"failed={status['failed_batch_count']} missing={status['missing_name_count']} extra={status['unexpected_name_count']}"
        )

    full_input_df = pd.read_csv(FULL_ROUND1_INPUT_PATH, encoding="utf-8-sig", keep_default_na=False)
    reused_df = pd.read_csv(FULL_ROUND1_REUSED_PATH, encoding="utf-8-sig", keep_default_na=False)
    full_new_df = pd.read_csv(FULL_ROUND1_NEW_SCORES_PATH, encoding="utf-8-sig", keep_default_na=False)

    reused_df = reused_df.copy()
    full_new_df = full_new_df.copy()
    reused_df["source_stage"] = "sample_reused"
    full_new_df["source_stage"] = "full_round1_new"

    score_union_df = pd.concat([full_new_df, reused_df], ignore_index=True, sort=False)
    score_union_df = _dedupe_scores(score_union_df)
    final_scores_df = _coalesce_base_columns(full_input_df, score_union_df)

    if len(final_scores_df) != len(full_input_df):
        raise RuntimeError(
            "Final merged full round1 row count does not match input. "
            f"final={len(final_scores_df)} input={len(full_input_df)}"
        )

    final_scores_df["final_score"] = pd.to_numeric(final_scores_df["final_score"], errors="raise")
    final_scores_df["risk"] = pd.to_numeric(final_scores_df["risk"], errors="raise")
    final_scores_df["plausibility"] = pd.to_numeric(final_scores_df["plausibility"], errors="raise")
    final_scores_df["phonetic"] = pd.to_numeric(final_scores_df["phonetic"], errors="raise")
    final_scores_df["foreign_name_fit"] = pd.to_numeric(final_scores_df["foreign_name_fit"], errors="raise")
    final_scores_df["idol_fit"] = pd.to_numeric(final_scores_df["idol_fit"], errors="raise")
    final_scores_df["game_style_fit"] = pd.to_numeric(final_scores_df["game_style_fit"], errors="raise")

    final_scores_df["exclusion_tier"] = final_scores_df.apply(_classify_exclusion_tier, axis=1)
    final_scores_df["round2_candidate"] = final_scores_df.apply(_is_round2_candidate, axis=1)

    ranked_df = _sort_ranked(final_scores_df)
    high_potential_df = ranked_df.loc[(ranked_df["final_score"] >= 80) & (ranked_df["risk"] <= 3)].copy()
    excluded_df = ranked_df.loc[
        (ranked_df["final_score"] < 50)
        | (ranked_df["risk"] >= 7)
        | (ranked_df["plausibility"] <= 3)
        | (ranked_df["phonetic"] <= 3)
    ].copy()
    round2_df = ranked_df.loc[ranked_df["round2_candidate"]].copy()

    final_scores_df.to_csv(FULL_ROUND1_FINAL_PATH, index=False, encoding="utf-8-sig")
    ranked_df.to_csv(FULL_ROUND1_RANKED_PATH, index=False, encoding="utf-8-sig")
    high_potential_df.to_csv(FULL_ROUND1_HIGH_POTENTIAL_PATH, index=False, encoding="utf-8-sig")
    excluded_df.to_csv(FULL_ROUND1_EXCLUDED_PATH, index=False, encoding="utf-8-sig")
    round2_df.to_csv(FULL_ROUND1_ROUND2_PATH, index=False, encoding="utf-8-sig")

    _build_report(
        ranked_df,
        retained_count=status["retained_count"],
        reused_count=status["reused_count"],
        full_new_count=status["full_new_count"],
        failed_batch_count=status["failed_batch_count"],
        missing_name_count=status["missing_name_count"],
        unexpected_name_count=status["unexpected_name_count"],
    )

    tier_counts = Counter(ranked_df["exclusion_tier"].tolist())
    print(f"Full round1 finalized rows: {len(final_scores_df)}")
    print(f"High potential rows: {len(high_potential_df)}")
    print(f"Excluded rows: {len(excluded_df)}")
    print(f"Round2 candidate rows: {len(round2_df)}")
    print(f"Exclusion tiers: {dict(tier_counts)}")
    print(f"Saved {FULL_ROUND1_FINAL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_RANKED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_HIGH_POTENTIAL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXCLUDED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_ROUND2_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXCLUSION_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
