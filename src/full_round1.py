from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from pathlib import Path

import pandas as pd

from .config import (
    BATCH_SIZE,
    DEEPSEEK_MODEL,
    FILTERED_DIR,
    PROJECT_ROOT,
    REPORT_DIR,
    REQUEST_SLEEP_SECONDS,
    SCORED_DIR,
    ensure_dirs,
)
from .deepseek_client import DeepSeekClientError, call_deepseek_json
from .name_score_prompts import build_name_score_system_prompt, build_name_score_user_prompt
from .name_score_validation import validate_name_score_batch_response
from .name_scorer import (
    _append_jsonl,
    _build_scored_rows,
    _chunk_list,
    _load_batch_payload,
    _load_candidates_with_features,
    _load_optional_csv,
    _load_sample_df,
)


NAME_SCORES_COMBINED_PATH = SCORED_DIR / "ln_name_scores_combined_samples.csv"
FULL_ROUND1_INPUT_PATH = FILTERED_DIR / "ln_name_full_round1_input.csv"
FULL_ROUND1_REMAINING_PATH = FILTERED_DIR / "ln_name_full_round1_remaining.csv"
FULL_ROUND1_REUSED_PATH = FILTERED_DIR / "ln_name_full_round1_reused.csv"
FULL_ROUND1_META_PATH = FILTERED_DIR / "ln_name_full_round1_meta.json"
FULL_ROUND1_BATCH_DIR = SCORED_DIR / "name_score_batches" / "full_round1"
FULL_ROUND1_NEW_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1_new.csv"
FULL_ROUND1_PARTIAL_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1_partial.csv"
FULL_ROUND1_MISSING_PATH = SCORED_DIR / "name_score_full_round1_missing.jsonl"
FULL_ROUND1_FAILED_PATH = SCORED_DIR / "name_score_full_round1_failed_batches.jsonl"
FULL_ROUND1_TIMING_PATH = FULL_ROUND1_BATCH_DIR / "timing.jsonl"
FULL_ROUND1_TIMING_REPORT_PATH = REPORT_DIR / "name_score_full_round1_timing_report.md"
FULL_ROUND1_EXECUTION_PLAN_PATH = REPORT_DIR / "name_score_full_round1_execution_plan.md"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _hash_names(names: list[str]) -> str:
    return _hash_text("\n".join(names))


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _reset_jsonl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _coerce_score_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    numeric_columns = (
        "rule_score",
        "plausibility",
        "commonness",
        "creativity",
        "phonetic",
        "idol_fit",
        "foreign_name_fit",
        "game_style_fit",
        "risk",
        "final_score",
    )
    coerced_df = df.copy()
    for column in numeric_columns:
        if column in coerced_df.columns:
            coerced_df[column] = pd.to_numeric(coerced_df[column], errors="raise")
    return coerced_df


def _sort_by_order(df: pd.DataFrame, ordered_names: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    order_map = {name: index for index, name in enumerate(ordered_names)}
    ordered_df = df.copy()
    ordered_df["__order"] = ordered_df["name"].map(order_map).fillna(len(order_map))
    return ordered_df.sort_values(["__order", "name"]).drop(columns="__order").reset_index(drop=True)


def _batch_path(batch_index: int) -> Path:
    return FULL_ROUND1_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _execution_plan(meta: dict) -> None:
    lines = [
        "# Full Round1 Execution Plan",
        "",
        f"- generated_at: {meta.get('generated_at', '')}",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining names: {meta.get('remaining_count', 0)}",
        f"- batch size: {meta.get('batch_size', BATCH_SIZE)}",
        f"- full batch total: {meta.get('estimated_batch_count', 0)}",
        f"- model: {meta.get('model', DEEPSEEK_MODEL)}",
        f"- prompt hash: {meta.get('prompt_hash', '')}",
        f"- cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        "",
        "## Commands",
        "",
        "- `python -m src.main score-names-full-round1 --dry-run`",
        "- `python -m src.main score-names-full-round1 --max-new-batches 3`",
        "- `python -m src.main score-names-full-round1 --max-new-batches 10`",
        "- `python -m src.main score-names-full-round1 --status`",
        "",
        "## Resume",
        "",
        "- Compatible cached batches are reused automatically.",
        "- `--max-new-batches N` only limits new API batches and does not count cache hits.",
        "- Re-run the same command after interruption to continue from the next uncached batch.",
        "",
        "## Limitation",
        "",
        "Full round1 is for systematic elimination and ranking only. It cannot represent any official name decision.",
        "",
    ]
    if meta.get("reused_without_full_signature_check"):
        lines.extend(["## Reuse Note", "", "- REUSED_WITHOUT_FULL_SIGNATURE_CHECK", ""])
    FULL_ROUND1_EXECUTION_PLAN_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_name_full_round1() -> None:
    ensure_dirs()
    retained_df = _load_candidates_with_features().copy()
    if retained_df.empty:
        raise ValueError("Retained candidate pool is empty. Run rule-filter first.")

    combined_df = _load_optional_csv(NAME_SCORES_COMBINED_PATH)
    if combined_df.empty:
        raise FileNotFoundError(
            f"Missing required file: {NAME_SCORES_COMBINED_PATH}. "
            "Run `python -m src.main report-name-scores-combined` first."
        )

    combined_df = combined_df.drop_duplicates(subset=["name"], keep="first").copy()
    retained_name_set = set(retained_df["name"].tolist())
    reused_df = combined_df.loc[combined_df["name"].isin(retained_name_set)].copy().reset_index(drop=True)
    remaining_df = retained_df.loc[~retained_df["name"].isin(set(reused_df["name"].tolist()))].copy().reset_index(drop=True)
    retained_df = retained_df.reset_index(drop=True)

    meta = {
        "generated_at": _utc_now_iso(),
        "retained_count": int(len(retained_df)),
        "reused_count": int(len(reused_df)),
        "remaining_count": int(len(remaining_df)),
        "batch_size": BATCH_SIZE,
        "estimated_batch_count": int(ceil(len(remaining_df) / BATCH_SIZE)) if len(remaining_df) else 0,
        "model": DEEPSEEK_MODEL,
        "prompt_hash": _hash_text(build_name_score_system_prompt()),
        "reused_without_full_signature_check": not {"model", "prompt_hash"}.issubset(reused_df.columns),
        "reused_source_samples": (
            dict(Counter(reused_df["source_sample"].tolist()))
            if "source_sample" in reused_df.columns
            else {}
        ),
    }

    retained_df.to_csv(FULL_ROUND1_INPUT_PATH, index=False, encoding="utf-8-sig")
    remaining_df.to_csv(FULL_ROUND1_REMAINING_PATH, index=False, encoding="utf-8-sig")
    reused_df.to_csv(FULL_ROUND1_REUSED_PATH, index=False, encoding="utf-8-sig")
    _write_json(FULL_ROUND1_META_PATH, meta)
    _execution_plan(meta)

    print(f"Retained total: {len(retained_df)}")
    print(f"Reused scored names: {len(reused_df)}")
    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Estimated full batches: {meta['estimated_batch_count']}")
    if meta["reused_without_full_signature_check"]:
        print("Reuse note: REUSED_WITHOUT_FULL_SIGNATURE_CHECK")
    print(f"Saved {FULL_ROUND1_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REUSED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if not FULL_ROUND1_INPUT_PATH.exists() or not FULL_ROUND1_REMAINING_PATH.exists() or not FULL_ROUND1_META_PATH.exists():
        raise FileNotFoundError(
            "Missing full round1 input files. Run `python -m src.main build-name-full-round1` first."
        )
    return (
        _load_sample_df(FULL_ROUND1_INPUT_PATH),
        _load_sample_df(FULL_ROUND1_REMAINING_PATH),
        _load_optional_csv(FULL_ROUND1_REUSED_PATH),
        _load_json(FULL_ROUND1_META_PATH),
    )


def _save_batch_payload(
    batch_path: Path,
    batch_index: int,
    names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
    prompt_hash: str,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "names": names,
        "name_hash": _hash_names(names),
        "model": response_payload["model"],
        "model_requested": DEEPSEEK_MODEL,
        "prompt_hash": prompt_hash,
        "created_at": _utc_now_iso(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_text": response_payload["raw_text"],
        "response_json": response_payload["parsed_json"],
    }
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _compatible_batch(batch_payload: dict, names: list[str], prompt_hash: str) -> bool:
    return (
        isinstance(batch_payload.get("names"), list)
        and batch_payload.get("names") == names
        and batch_payload.get("name_hash") == _hash_names(names)
        and batch_payload.get("prompt_hash") == prompt_hash
    )


def _append_timing(payload: dict) -> None:
    _append_jsonl(FULL_ROUND1_TIMING_PATH, payload)


def _timing_stats() -> tuple[float | None, float | None, float | None]:
    elapsed = [
        float(record["elapsed_seconds"])
        for record in _load_jsonl(FULL_ROUND1_TIMING_PATH)
        if record.get("api_called") and record.get("success")
    ]
    if not elapsed:
        return None, None, None
    ordered = sorted(elapsed)
    p90_index = max(0, ceil(len(ordered) * 0.9) - 1)
    return float(statistics.mean(ordered)), float(statistics.median(ordered)), float(ordered[p90_index])


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.2f} s"
    return f"{seconds / 3600:.2f} h"


def _write_timing_report(
    meta: dict,
    *,
    completed_batch_count: int,
    new_api_batch_count: int,
    cache_hit_count: int,
    failed_batch_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
) -> dict:
    total_batches = int(meta.get("estimated_batch_count", 0))
    remaining_batches = max(total_batches - completed_batch_count, 0)
    avg_seconds, median_seconds, p90_seconds = _timing_stats()
    estimated_total_seconds = avg_seconds * total_batches if avg_seconds is not None else None
    estimated_remaining_seconds = avg_seconds * remaining_batches if avg_seconds is not None else None
    lines = [
        "# Full Round1 Timing Report",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining total: {meta.get('remaining_count', 0)}",
        f"- full batch total: {total_batches}",
        f"- completed full batches: {completed_batch_count}",
        f"- remaining full batches: {remaining_batches}",
        f"- newly called API batches in latest run: {new_api_batch_count}",
        f"- cache-hit batches in latest run: {cache_hit_count}",
        f"- failed batches in latest run: {failed_batch_count}",
        f"- missing names in latest run: {missing_name_count}",
        f"- input-outside names in latest run: {unexpected_name_count}",
        f"- average API batch time: {_format_duration(avg_seconds)}",
        f"- median API batch time: {_format_duration(median_seconds)}",
        f"- p90 API batch time: {_format_duration(p90_seconds)}",
        f"- estimated full total time: {_format_duration(estimated_total_seconds)}",
        f"- estimated remaining time: {_format_duration(estimated_remaining_seconds)}",
        "",
        "## Scenario Estimates",
        "",
        "| seconds_per_batch | estimated_total | estimated_remaining |",
        "| --- | --- | --- |",
    ]
    for seconds in (5, 10, 20, 30, 60):
        lines.append(
            f"| {seconds} | {total_batches * seconds / 3600:.2f} h | {remaining_batches * seconds / 3600:.2f} h |"
        )
    recommendation = "not enough timing data yet"
    if avg_seconds is not None:
        recommendation = "safe to launch full if you can tolerate the estimated runtime and API spend"
        if estimated_total_seconds is not None and estimated_total_seconds > 24 * 3600:
            recommendation = "consider a larger smoke test or staged launch because ETA is long"
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- {recommendation}",
            "",
            "## Limitation",
            "",
            "This timing estimate is based on current smoke-test behavior and may shift with network conditions or model-side variance.",
            "",
        ]
    )
    FULL_ROUND1_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return {
        "average_seconds": avg_seconds,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "estimated_total_seconds": estimated_total_seconds,
        "estimated_remaining_seconds": estimated_remaining_seconds,
    }


def _collect_cached_scores(
    remaining_df: pd.DataFrame,
    prompt_hash: str,
    *,
    record_cache_hits: bool,
) -> tuple[list[dict], int, int, int, set[int]]:
    validated_rows: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    batches = _chunk_list(remaining_df["name"].tolist(), BATCH_SIZE)

    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _batch_path(batch_index)
        if not batch_path.exists():
            continue
        started_at = _utc_now_iso()
        timer_start = time.perf_counter()
        try:
            payload = _load_batch_payload(batch_path)
            if not _compatible_batch(payload, batch_names, prompt_hash):
                continue
            items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            validated_rows.extend(items)
            completed_batches.add(batch_index)
            if record_cache_hits:
                _append_timing(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                        "success": True,
                        "missing_count": len(missing_names),
                        "extra_count": len(unexpected_names),
                        "failed": False,
                    }
                )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            if record_cache_hits:
                _append_timing(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": str(exc),
                },
            )

    return validated_rows, missing_name_count, unexpected_name_count, failed_batch_count, completed_batches


def _write_score_outputs(
    full_input_df: pd.DataFrame,
    remaining_df: pd.DataFrame,
    reused_df: pd.DataFrame,
    validated_rows: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    new_scores_df = _coerce_score_columns(_build_scored_rows(remaining_df, validated_rows))
    reused_scores_df = _coerce_score_columns(reused_df)
    new_scores_df = _sort_by_order(new_scores_df, remaining_df["name"].tolist())
    frames = [frame for frame in (reused_scores_df, new_scores_df) if not frame.empty]
    partial_df = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    partial_df = _sort_by_order(partial_df, full_input_df["name"].tolist())
    FULL_ROUND1_NEW_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_scores_df.to_csv(FULL_ROUND1_NEW_SCORES_PATH, index=False, encoding="utf-8-sig")
    partial_df.to_csv(FULL_ROUND1_PARTIAL_SCORES_PATH, index=False, encoding="utf-8-sig")
    return new_scores_df, partial_df


def score_name_full_round1(*, dry_run: bool = False, max_new_batches: int | None = None, status: bool = False) -> None:
    ensure_dirs()
    FULL_ROUND1_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    full_input_df, remaining_df, reused_df, meta = _load_inputs()
    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    batches = _chunk_list(remaining_df["name"].tolist(), BATCH_SIZE)

    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Full batch total: {len(batches)}")
    print(f"Batch cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")

    if dry_run:
        _execution_plan(meta)
        print("Dry run only. No DeepSeek requests will be sent.")
        print("System prompt:")
        print(system_prompt)
        if batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(batches[0]))
        print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        _reset_jsonl(FULL_ROUND1_MISSING_PATH)
        _reset_jsonl(FULL_ROUND1_FAILED_PATH)
        validated_rows, missing_name_count, unexpected_name_count, failed_batch_count, completed_batches = _collect_cached_scores(
            remaining_df,
            prompt_hash,
            record_cache_hits=False,
        )
        new_scores_df, partial_df = _write_score_outputs(full_input_df, remaining_df, reused_df, validated_rows)
        timing_stats = _write_timing_report(
            meta,
            completed_batch_count=len(completed_batches),
            new_api_batch_count=0,
            cache_hit_count=0,
            failed_batch_count=failed_batch_count,
            missing_name_count=missing_name_count,
            unexpected_name_count=unexpected_name_count,
        )
        print("Status only. No DeepSeek requests sent.")
        print(f"Completed full batches: {len(completed_batches)}")
        print(f"Remaining full batches: {max(len(batches) - len(completed_batches), 0)}")
        if timing_stats["estimated_remaining_seconds"] is not None:
            print(f"Estimated remaining time: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
            print(f"Estimated full total time: {_format_duration(timing_stats['estimated_total_seconds'])}")
        print(f"New full scores available: {len(new_scores_df)}")
        print(f"Partial combined scores available: {len(partial_df)}")
        print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    _reset_jsonl(FULL_ROUND1_MISSING_PATH)
    _reset_jsonl(FULL_ROUND1_FAILED_PATH)
    validated_rows: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    new_api_batch_count = 0
    cache_hit_count = 0

    for batch_index, batch_names in enumerate(batches, start=1):
        batch_path = _batch_path(batch_index)
        user_prompt = build_name_score_user_prompt(batch_names)
        started_at = _utc_now_iso()
        timer_start = time.perf_counter()

        if batch_path.exists():
            try:
                cached_payload = _load_batch_payload(batch_path)
                if _compatible_batch(cached_payload, batch_names, prompt_hash):
                    items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                        batch_index=batch_index,
                        batch_names=batch_names,
                        response_json=cached_payload.get("response_json", {}),
                    )
                    for warning in warnings:
                        print(f"Warning: {warning}")
                    for missing_name in missing_names:
                        missing_name_count += 1
                        _append_jsonl(
                            FULL_ROUND1_MISSING_PATH,
                            {
                                "run_label": "full_round1",
                                "batch_index": batch_index,
                                "name": missing_name,
                                "warning": f"Missing score for name: {missing_name}",
                            },
                        )
                    unexpected_name_count += len(unexpected_names)
                    validated_rows.extend(items)
                    completed_batches.add(batch_index)
                    cache_hit_count += 1
                    _append_timing(
                        {
                            "batch_id": batch_index,
                            "input_count": len(batch_names),
                            "cache_hit": True,
                            "api_called": False,
                            "started_at": started_at,
                            "ended_at": _utc_now_iso(),
                            "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                            "success": True,
                            "missing_count": len(missing_names),
                            "extra_count": len(unexpected_names),
                            "failed": False,
                        }
                    )
                    print(f"Using cached batch: {batch_path.relative_to(PROJECT_ROOT).as_posix()}")
                    continue
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                failed_batch_count += 1
                _append_timing(
                    {
                        "batch_id": batch_index,
                        "input_count": len(batch_names),
                        "cache_hit": True,
                        "api_called": False,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )
                _append_jsonl(
                    FULL_ROUND1_FAILED_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "names": batch_names,
                        "error": str(exc),
                    },
                )

        if max_new_batches is not None and new_api_batch_count >= max_new_batches:
            continue

        try:
            response_payload = call_deepseek_json(system_prompt, user_prompt)
            payload = _save_batch_payload(
                batch_path,
                batch_index,
                batch_names,
                system_prompt,
                user_prompt,
                response_payload,
                prompt_hash,
            )
            items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
                batch_index=batch_index,
                batch_names=batch_names,
                response_json=payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            for missing_name in missing_names:
                missing_name_count += 1
                _append_jsonl(
                    FULL_ROUND1_MISSING_PATH,
                    {
                        "run_label": "full_round1",
                        "batch_index": batch_index,
                        "name": missing_name,
                        "warning": f"Missing score for name: {missing_name}",
                    },
                )
            unexpected_name_count += len(unexpected_names)
            validated_rows.extend(items)
            completed_batches.add(batch_index)
            new_api_batch_count += 1
            _append_timing(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": False,
                    "api_called": True,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                    "success": True,
                    "missing_count": len(missing_names),
                    "extra_count": len(unexpected_names),
                    "failed": False,
                }
            )
            print(f"Scored batch: {batch_index:06d}")
            if REQUEST_SLEEP_SECONDS > 0:
                time.sleep(REQUEST_SLEEP_SECONDS)
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            failed_batch_count += 1
            _append_timing(
                {
                    "batch_id": batch_index,
                    "input_count": len(batch_names),
                    "cache_hit": False,
                    "api_called": True,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                    "success": False,
                    "missing_count": 0,
                    "extra_count": 0,
                    "failed": True,
                }
            )
            _append_jsonl(
                FULL_ROUND1_FAILED_PATH,
                {
                    "run_label": "full_round1",
                    "batch_index": batch_index,
                    "names": batch_names,
                    "error": str(exc),
                },
            )
            print(f"Failed batch {batch_index:06d}: {exc}")

    new_scores_df, partial_df = _write_score_outputs(full_input_df, remaining_df, reused_df, validated_rows)
    timing_stats = _write_timing_report(
        meta,
        completed_batch_count=len(completed_batches),
        new_api_batch_count=new_api_batch_count,
        cache_hit_count=cache_hit_count,
        failed_batch_count=failed_batch_count,
        missing_name_count=missing_name_count,
        unexpected_name_count=unexpected_name_count,
    )
    print(f"New API batches this run: {new_api_batch_count}")
    print(f"Cache-hit batches this run: {cache_hit_count}")
    print(f"Completed full batches: {len(completed_batches)}")
    print(f"Remaining full batches: {max(len(batches) - len(completed_batches), 0)}")
    print(f"Failed batches: {failed_batch_count}")
    print(f"Missing names: {missing_name_count}")
    print(f"Input-outside names: {unexpected_name_count}")
    if timing_stats["average_seconds"] is not None:
        print(f"Average API batch time: {timing_stats['average_seconds']:.2f} s")
        print(f"Median API batch time: {timing_stats['median_seconds']:.2f} s")
        print(f"P90 API batch time: {timing_stats['p90_seconds']:.2f} s")
        print(f"Estimated full total time: {_format_duration(timing_stats['estimated_total_seconds'])}")
        print(f"Estimated remaining time: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
    print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
