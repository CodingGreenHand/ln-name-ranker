from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from pathlib import Path

import pandas as pd

from .batching import (
    DEFAULT_BATCH_SEED,
    DEFAULT_BATCH_STRATEGY,
    build_batched_name_lists,
    normalize_batch_strategy,
)
from .config import (
    BATCH_SIZE,
    DEEPSEEK_MODEL,
    FILTERED_DIR,
    FULL_ROUND1_CONCURRENCY,
    FULL_ROUND1_MAX_RETRIES,
    FULL_ROUND1_REQUEST_JITTER_SECONDS,
    FULL_ROUND1_RETRY_BASE_SECONDS,
    FULL_ROUND1_RETRY_MAX_SECONDS,
    PROJECT_ROOT,
    REPORT_DIR,
    SCORED_DIR,
    ensure_dirs,
)
from .deepseek_client import DeepSeekClientError, call_deepseek_json_async, call_deepseek_json_once
from .name_score_prompts import build_name_score_system_prompt, build_name_score_user_prompt
from .name_score_validation import validate_name_score_batch_response
from .name_scorer import (
    _append_jsonl,
    _build_scored_rows,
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


@dataclass(frozen=True)
class BatchSpec:
    batch_index: int
    names: list[str]


@dataclass
class CacheScanResult:
    validated_rows: list[dict]
    missing_name_count: int
    unexpected_name_count: int
    failed_batch_count: int
    completed_batches: set[int]
    pending_batches: list[BatchSpec]
    signature_mismatch_batches: list[int]


@dataclass
class BatchRunResult:
    batch_index: int
    items: list[dict]
    missing_names: list[str]
    unexpected_names: list[str]
    warnings: list[str]
    success: bool
    failed: bool
    error_message: str
    attempt_count: int
    retry_count: int
    rate_limited_count: int
    elapsed_seconds: float
    started_at: str
    ended_at: str
    api_called: bool
    cache_hit: bool


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _hash_names(names: list[str]) -> str:
    return _hash_text("\n".join(names))


def _parse_iso_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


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


def _preserve_incompatible_batch(batch_path: Path) -> None:
    if not batch_path.exists():
        return
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = batch_path.with_name(f"{batch_path.stem}.incompatible_{suffix}{batch_path.suffix}")
    if backup_path.exists():
        return
    batch_path.rename(backup_path)


def _save_batch_payload(
    batch_path: Path,
    batch_index: int,
    names: list[str],
    system_prompt: str,
    user_prompt: str,
    response_payload: dict,
    prompt_hash: str,
    *,
    batch_strategy: str,
    batch_seed: int,
) -> dict:
    payload = {
        "batch_index": batch_index,
        "names": names,
        "name_hash": _hash_names(names),
        "batch_strategy": batch_strategy,
        "batch_seed": batch_seed,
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


def _compatible_batch(
    batch_payload: dict,
    names: list[str],
    prompt_hash: str,
    *,
    batch_strategy: str,
    batch_seed: int,
) -> bool:
    payload_strategy = normalize_batch_strategy(batch_payload.get("batch_strategy", "sequential"))
    if payload_strategy != batch_strategy:
        return False
    if batch_strategy != "sequential":
        payload_seed = batch_payload.get("batch_seed")
        if payload_seed is None:
            return False
        try:
            if int(payload_seed) != int(batch_seed):
                return False
        except (TypeError, ValueError):
            return False
    return (
        isinstance(batch_payload.get("names"), list)
        and batch_payload.get("names") == names
        and batch_payload.get("name_hash") == _hash_names(names)
        and batch_payload.get("prompt_hash") == prompt_hash
    )


def _append_timing(payload: dict) -> None:
    _append_jsonl(FULL_ROUND1_TIMING_PATH, payload)


def _resolve_batch_config(
    meta: dict,
    *,
    batch_strategy: str | None,
    batch_seed: int | None,
) -> tuple[str, int]:
    resolved_strategy = normalize_batch_strategy(
        batch_strategy
        or meta.get("batch_strategy")
        or meta.get("default_batch_strategy")
        or DEFAULT_BATCH_STRATEGY
    )
    resolved_seed = int(
        batch_seed
        if batch_seed is not None
        else meta.get("batch_seed", meta.get("default_batch_seed", DEFAULT_BATCH_SEED))
    )
    return resolved_strategy, resolved_seed


def _build_batches(remaining_df: pd.DataFrame, *, batch_strategy: str, batch_seed: int) -> list[BatchSpec]:
    batch_names = build_batched_name_lists(
        remaining_df,
        batch_size=BATCH_SIZE,
        strategy=batch_strategy,
        seed=batch_seed,
    )
    return [
        BatchSpec(batch_index=index, names=names)
        for index, names in enumerate(batch_names, start=1)
    ]


def _backoff_seconds(attempt: int) -> float:
    capped = min(FULL_ROUND1_RETRY_MAX_SECONDS, FULL_ROUND1_RETRY_BASE_SECONDS * (2 ** max(attempt - 1, 0)))
    return capped + random.uniform(0.0, FULL_ROUND1_REQUEST_JITTER_SECONDS)


def _save_missing_names(batch_index: int, missing_names: list[str]) -> None:
    for missing_name in missing_names:
        _append_jsonl(
            FULL_ROUND1_MISSING_PATH,
            {
                "run_label": "full_round1",
                "batch_index": batch_index,
                "name": missing_name,
                "warning": f"Missing score for name: {missing_name}",
            },
        )


def _save_failed_batch(batch_index: int, names: list[str], error_message: str, *, run_id: str | None = None) -> None:
    payload = {
        "run_label": "full_round1",
        "batch_index": batch_index,
        "names": names,
        "error": error_message,
    }
    if run_id is not None:
        payload["run_id"] = run_id
    _append_jsonl(FULL_ROUND1_FAILED_PATH, payload)


def _validate_payload(batch_index: int, batch_names: list[str], response_json: dict) -> tuple[list[dict], list[str], list[str], list[str]]:
    items, warnings, missing_names, unexpected_names = validate_name_score_batch_response(
        batch_index=batch_index,
        batch_names=batch_names,
        response_json=response_json,
    )
    return items, warnings, missing_names, unexpected_names


def _scan_existing_batches(
    batches: list[BatchSpec],
    prompt_hash: str,
    *,
    batch_strategy: str,
    batch_seed: int,
    record_cache_hits: bool,
    run_id: str | None,
    concurrency: int,
    parallel: bool,
) -> CacheScanResult:
    validated_rows: list[dict] = []
    missing_name_count = 0
    unexpected_name_count = 0
    failed_batch_count = 0
    completed_batches: set[int] = set()
    pending_batches: list[BatchSpec] = []
    signature_mismatch_batches: list[int] = []

    for batch in batches:
        batch_path = _batch_path(batch.batch_index)
        if not batch_path.exists():
            pending_batches.append(batch)
            continue

        started_at = _utc_now_iso()
        timer_start = time.perf_counter()
        try:
            payload = _load_batch_payload(batch_path)
            if not _compatible_batch(
                payload,
                batch.names,
                prompt_hash,
                batch_strategy=batch_strategy,
                batch_seed=batch_seed,
            ):
                signature_mismatch_batches.append(batch.batch_index)
                pending_batches.append(batch)
                continue

            items, warnings, missing_names, unexpected_names = _validate_payload(
                batch.batch_index,
                batch.names,
                payload.get("response_json", {}),
            )
            for warning in warnings:
                print(f"Warning: {warning}")
            _save_missing_names(batch.batch_index, missing_names)
            missing_name_count += len(missing_names)
            unexpected_name_count += len(unexpected_names)
            if missing_names:
                pending_batches.append(batch)
                continue
            validated_rows.extend(items)
            completed_batches.add(batch.batch_index)

            if record_cache_hits:
                _append_timing(
                    {
                        "run_id": run_id,
                        "batch_id": batch.batch_index,
                        "input_count": len(batch.names),
                        "cache_hit": True,
                        "api_called": False,
                        "parallel": parallel,
                        "concurrency": concurrency,
                        "attempt_count": 0,
                        "retry_count": 0,
                        "rate_limited": False,
                        "rate_limited_count": 0,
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
            pending_batches.append(batch)
            _save_failed_batch(batch.batch_index, batch.names, str(exc), run_id=run_id)
            if record_cache_hits:
                _append_timing(
                    {
                        "run_id": run_id,
                        "batch_id": batch.batch_index,
                        "input_count": len(batch.names),
                        "cache_hit": True,
                        "api_called": False,
                        "parallel": parallel,
                        "concurrency": concurrency,
                        "attempt_count": 0,
                        "retry_count": 0,
                        "rate_limited": False,
                        "rate_limited_count": 0,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "elapsed_seconds": round(time.perf_counter() - timer_start, 4),
                        "success": False,
                        "missing_count": 0,
                        "extra_count": 0,
                        "failed": True,
                    }
                )

    return CacheScanResult(
        validated_rows=validated_rows,
        missing_name_count=missing_name_count,
        unexpected_name_count=unexpected_name_count,
        failed_batch_count=failed_batch_count,
        completed_batches=completed_batches,
        pending_batches=pending_batches,
        signature_mismatch_batches=signature_mismatch_batches,
    )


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


def _latest_run_summary() -> dict | None:
    records = [record for record in _load_jsonl(FULL_ROUND1_TIMING_PATH) if record.get("run_id")]
    if not records:
        return None
    latest_run_id = max(record["run_id"] for record in records)
    latest_records = [record for record in records if record.get("run_id") == latest_run_id]
    if not latest_records:
        return None

    api_records = [record for record in latest_records if record.get("api_called")]
    success_api_records = [record for record in api_records if record.get("success") and not record.get("failed")]
    cache_hit_records = [record for record in latest_records if record.get("cache_hit")]
    started = [_parse_iso_timestamp(record["started_at"]) for record in latest_records if record.get("started_at")]
    ended = [_parse_iso_timestamp(record["ended_at"]) for record in latest_records if record.get("ended_at")]
    started = [item for item in started if item is not None]
    ended = [item for item in ended if item is not None]
    wall_clock_seconds = (max(ended) - min(started)).total_seconds() if started and ended else None
    scored_names = sum(int(record.get("input_count", 0)) for record in success_api_records)
    throughput_batches_per_min = (
        len(success_api_records) / wall_clock_seconds * 60.0 if wall_clock_seconds and wall_clock_seconds > 0 else None
    )
    throughput_names_per_min = (
        scored_names / wall_clock_seconds * 60.0 if wall_clock_seconds and wall_clock_seconds > 0 else None
    )

    return {
        "run_id": latest_run_id,
        "records": latest_records,
        "new_api_batch_count": len(success_api_records),
        "api_record_count": len(api_records),
        "cache_hit_count": len(cache_hit_records),
        "failed_batch_count": sum(1 for record in latest_records if record.get("failed")),
        "rate_limited_count": sum(int(record.get("rate_limited_count", 0)) for record in latest_records),
        "retry_count": sum(int(record.get("retry_count", 0)) for record in latest_records),
        "wall_clock_seconds": wall_clock_seconds,
        "throughput_batches_per_min": throughput_batches_per_min,
        "throughput_names_per_min": throughput_names_per_min,
        "parallel": any(bool(record.get("parallel")) for record in latest_records),
        "concurrency": max(int(record.get("concurrency", 1) or 1) for record in latest_records),
    }


def _serial_baseline_average() -> float | None:
    values = [
        float(record["elapsed_seconds"])
        for record in _load_jsonl(FULL_ROUND1_TIMING_PATH)
        if record.get("api_called")
        and record.get("success")
        and not record.get("failed")
        and int(record.get("concurrency", 1) or 1) == 1
    ]
    if not values:
        return None
    return float(statistics.mean(values))


def _timing_stats() -> tuple[float | None, float | None, float | None]:
    elapsed = [
        float(record["elapsed_seconds"])
        for record in _load_jsonl(FULL_ROUND1_TIMING_PATH)
        if record.get("api_called") and record.get("success") and not record.get("failed")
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
    if seconds < 3600:
        return f"{seconds / 60:.2f} min"
    return f"{seconds / 3600:.2f} h"


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _write_timing_report(
    meta: dict,
    *,
    completed_batch_count: int,
    completed_name_count: int,
    remaining_name_count: int,
    missing_name_count: int,
    unexpected_name_count: int,
    failed_batch_count: int,
    signature_mismatch_count: int,
) -> dict:
    total_batches = int(meta.get("estimated_batch_count", 0))
    total_names = int(meta.get("remaining_count", 0))
    remaining_batches = max(total_batches - completed_batch_count, 0)
    avg_seconds, median_seconds, p90_seconds = _timing_stats()
    latest_run = _latest_run_summary()
    serial_avg = _serial_baseline_average()

    throughput_batches_per_min = latest_run["throughput_batches_per_min"] if latest_run else None
    throughput_names_per_min = latest_run["throughput_names_per_min"] if latest_run else None
    estimated_remaining_seconds = (
        remaining_batches / throughput_batches_per_min * 60.0
        if throughput_batches_per_min and throughput_batches_per_min > 0
        else (avg_seconds * remaining_batches if avg_seconds is not None else None)
    )
    estimated_full_seconds = (
        total_batches / throughput_batches_per_min * 60.0
        if throughput_batches_per_min and throughput_batches_per_min > 0
        else (avg_seconds * total_batches if avg_seconds is not None else None)
    )

    speedup = None
    if latest_run and serial_avg and latest_run["new_api_batch_count"] > 0 and latest_run["wall_clock_seconds"]:
        estimated_serial_seconds = serial_avg * latest_run["new_api_batch_count"]
        if latest_run["wall_clock_seconds"] > 0:
            speedup = estimated_serial_seconds / latest_run["wall_clock_seconds"]

    latest_run_id = latest_run["run_id"] if latest_run else "n/a"
    recommendation = "not enough timing data yet"
    if latest_run:
        if latest_run["rate_limited_count"] > 0:
            recommendation = "rate limiting detected; reduce concurrency before larger full runs"
        elif latest_run["failed_batch_count"] > 0:
            recommendation = "fix failed batches or rerun a smaller smoke test before scaling up"
        elif latest_run["concurrency"] >= 5:
            recommendation = "only keep this concurrency if 429 stays at zero and throughput remains stable"
        else:
            recommendation = "current concurrency looks safe for a larger staged run"

    lines = [
        "# Full Round1 Timing Report",
        "",
        f"- retained total: {meta.get('retained_count', 0)}",
        f"- reused sample scores: {meta.get('reused_count', 0)}",
        f"- remaining total before full API scoring: {total_names}",
        f"- completed full batches: {completed_batch_count}",
        f"- remaining full batches: {remaining_batches}",
        f"- completed full names: {completed_name_count}",
        f"- remaining full names: {remaining_name_count}",
        f"- failed batches in latest scan/run: {failed_batch_count}",
        f"- missing names in latest scan/run: {missing_name_count}",
        f"- input-outside names in latest scan/run: {unexpected_name_count}",
        f"- signature mismatch batches: {signature_mismatch_count}",
        "",
        "## Latest Run",
        "",
        f"- latest run id: {latest_run_id}",
        f"- latest concurrency: {latest_run['concurrency'] if latest_run else 'n/a'}",
        f"- latest run mode: {'parallel' if latest_run and latest_run['parallel'] else 'serial'}",
        f"- latest new API batches: {latest_run['new_api_batch_count'] if latest_run else 0}",
        f"- latest cache-hit batches: {latest_run['cache_hit_count'] if latest_run else 0}",
        f"- latest wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'] if latest_run else None)}",
        f"- latest 429 count: {latest_run['rate_limited_count'] if latest_run else 0}",
        f"- latest retry count: {latest_run['retry_count'] if latest_run else 0}",
        f"- latest failed batch count: {latest_run['failed_batch_count'] if latest_run else 0}",
        f"- latest batches/min: {_format_rate(throughput_batches_per_min)}",
        f"- latest names/min: {_format_rate(throughput_names_per_min)}",
        f"- speedup vs serial smoke: {speedup:.2f}x" if speedup is not None else "- speedup vs serial smoke: n/a",
        "",
        "## Batch Timing",
        "",
        f"- average API batch time: {_format_duration(avg_seconds)}",
        f"- median API batch time: {_format_duration(median_seconds)}",
        f"- p90 API batch time: {_format_duration(p90_seconds)}",
        f"- estimated full total time: {_format_duration(estimated_full_seconds)}",
        f"- estimated remaining time: {_format_duration(estimated_remaining_seconds)}",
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
    FULL_ROUND1_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return {
        "average_seconds": avg_seconds,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "estimated_total_seconds": estimated_full_seconds,
        "estimated_remaining_seconds": estimated_remaining_seconds,
        "latest_run": latest_run,
        "speedup": speedup,
    }


def _execution_plan(meta: dict, *, concurrency: int, serial: bool, pending_batches: list[BatchSpec]) -> None:
    batch_strategy = meta.get("batch_strategy", meta.get("default_batch_strategy", DEFAULT_BATCH_STRATEGY))
    batch_seed = int(meta.get("batch_seed", meta.get("default_batch_seed", DEFAULT_BATCH_SEED)))
    batch_preview = ", ".join(str(batch.batch_index) for batch in pending_batches[:10]) or "none"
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
        f"- mode: {'serial' if serial else 'parallel'}",
        f"- concurrency: {1 if serial else concurrency}",
        f"- batch strategy: {batch_strategy}",
        f"- batch seed: {batch_seed}",
        f"- next pending batch ids: {batch_preview}",
        "",
        "## Commands",
        "",
        "- `python -m src.main score-names-full-round1 --dry-run --concurrency 3 --batch-strategy stratified --batch-seed 42 --max-new-batches 10`",
        "- `python -m src.main score-names-full-round1 --concurrency 3 --batch-strategy stratified --batch-seed 42 --max-new-batches 10`",
        "- `python -m src.main score-names-full-round1 --serial --batch-strategy sequential --max-new-batches 10`",
        "- `python -m src.main score-names-full-round1 --status`",
        "",
        "## Resume",
        "",
        "- Compatible cached batches are reused automatically.",
        "- `--max-new-batches N` only limits new API batches and does not count cache hits.",
        "- Failed or missing batches can be retried safely on the next run.",
        "- Existing successful current-signature batches are never re-called unless their cache is absent or incompatible.",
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
        "default_concurrency": FULL_ROUND1_CONCURRENCY,
        "default_batch_strategy": DEFAULT_BATCH_STRATEGY,
        "default_batch_seed": DEFAULT_BATCH_SEED,
        "batch_strategy": DEFAULT_BATCH_STRATEGY,
        "batch_seed": DEFAULT_BATCH_SEED,
    }

    retained_df.to_csv(FULL_ROUND1_INPUT_PATH, index=False, encoding="utf-8-sig")
    remaining_df.to_csv(FULL_ROUND1_REMAINING_PATH, index=False, encoding="utf-8-sig")
    reused_df.to_csv(FULL_ROUND1_REUSED_PATH, index=False, encoding="utf-8-sig")
    _write_json(FULL_ROUND1_META_PATH, meta)
    _execution_plan(
        meta,
        concurrency=FULL_ROUND1_CONCURRENCY,
        serial=False,
        pending_batches=_build_batches(
            remaining_df,
            batch_strategy=DEFAULT_BATCH_STRATEGY,
            batch_seed=DEFAULT_BATCH_SEED,
        ),
    )

    print(f"Retained total: {len(retained_df)}")
    print(f"Reused scored names: {len(reused_df)}")
    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Estimated full batches: {meta['estimated_batch_count']}")
    print(f"Default full concurrency: {FULL_ROUND1_CONCURRENCY}")
    print(f"Default batch strategy: {DEFAULT_BATCH_STRATEGY}")
    print(f"Default batch seed: {DEFAULT_BATCH_SEED}")
    if meta["reused_without_full_signature_check"]:
        print("Reuse note: REUSED_WITHOUT_FULL_SIGNATURE_CHECK")
    print(f"Saved {FULL_ROUND1_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REMAINING_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_REUSED_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _select_batches_for_run(pending_batches: list[BatchSpec], max_new_batches: int | None) -> list[BatchSpec]:
    if max_new_batches is None:
        return pending_batches
    return pending_batches[:max_new_batches]


def _record_batch_timing(
    *,
    run_id: str,
    batch: BatchSpec,
    result: BatchRunResult,
    concurrency: int,
    parallel: bool,
) -> None:
    _append_timing(
        {
            "run_id": run_id,
            "batch_id": batch.batch_index,
            "input_count": len(batch.names),
            "cache_hit": result.cache_hit,
            "api_called": result.api_called,
            "parallel": parallel,
            "concurrency": concurrency,
            "attempt_count": result.attempt_count,
            "retry_count": result.retry_count,
            "rate_limited": result.rate_limited_count > 0,
            "rate_limited_count": result.rate_limited_count,
            "started_at": result.started_at,
            "ended_at": result.ended_at,
            "elapsed_seconds": round(result.elapsed_seconds, 4),
            "success": result.success,
            "missing_count": len(result.missing_names),
            "extra_count": len(result.unexpected_names),
            "failed": result.failed,
        }
    )


def _build_failure_result(batch: BatchSpec, error_message: str, *, attempt_count: int, retry_count: int, rate_limited_count: int, started_at: str, timer_start: float) -> BatchRunResult:
    return BatchRunResult(
        batch_index=batch.batch_index,
        items=[],
        missing_names=[],
        unexpected_names=[],
        warnings=[],
        success=False,
        failed=True,
        error_message=error_message,
        attempt_count=attempt_count,
        retry_count=retry_count,
        rate_limited_count=rate_limited_count,
        elapsed_seconds=time.perf_counter() - timer_start,
        started_at=started_at,
        ended_at=_utc_now_iso(),
        api_called=True,
        cache_hit=False,
    )


def _run_single_batch_serial(
    batch: BatchSpec,
    system_prompt: str,
    prompt_hash: str,
    *,
    run_id: str,
    batch_strategy: str,
    batch_seed: int,
) -> BatchRunResult:
    started_at = _utc_now_iso()
    timer_start = time.perf_counter()
    attempt_count = 0
    retry_count = 0
    rate_limited_count = 0
    user_prompt = build_name_score_user_prompt(batch.names)
    batch_path = _batch_path(batch.batch_index)

    while attempt_count < FULL_ROUND1_MAX_RETRIES:
        attempt_count += 1
        if FULL_ROUND1_REQUEST_JITTER_SECONDS > 0:
            time.sleep(random.uniform(0.0, FULL_ROUND1_REQUEST_JITTER_SECONDS))
        try:
            if batch_path.exists():
                payload = _load_batch_payload(batch_path)
                if not _compatible_batch(
                    payload,
                    batch.names,
                    prompt_hash,
                    batch_strategy=batch_strategy,
                    batch_seed=batch_seed,
                ):
                    _preserve_incompatible_batch(batch_path)

            response_payload = call_deepseek_json_once(system_prompt, user_prompt)
            payload = _save_batch_payload(
                batch_path,
                batch.batch_index,
                batch.names,
                system_prompt,
                user_prompt,
                response_payload,
                prompt_hash,
                batch_strategy=batch_strategy,
                batch_seed=batch_seed,
            )
            items, warnings, missing_names, unexpected_names = _validate_payload(
                batch.batch_index,
                batch.names,
                payload.get("response_json", {}),
            )
            return BatchRunResult(
                batch_index=batch.batch_index,
                items=items,
                missing_names=missing_names,
                unexpected_names=unexpected_names,
                warnings=warnings,
                success=True,
                failed=False,
                error_message="",
                attempt_count=attempt_count,
                retry_count=retry_count,
                rate_limited_count=rate_limited_count,
                elapsed_seconds=time.perf_counter() - timer_start,
                started_at=started_at,
                ended_at=_utc_now_iso(),
                api_called=True,
                cache_hit=False,
            )
        except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
            if isinstance(exc, DeepSeekClientError) and exc.rate_limited:
                rate_limited_count += 1
            should_retry = isinstance(exc, DeepSeekClientError) and exc.retriable and attempt_count < FULL_ROUND1_MAX_RETRIES
            if should_retry:
                retry_count += 1
                time.sleep(_backoff_seconds(attempt_count))
                continue
            return _build_failure_result(
                batch,
                str(exc),
                attempt_count=attempt_count,
                retry_count=retry_count,
                rate_limited_count=rate_limited_count,
                started_at=started_at,
                timer_start=timer_start,
            )

    return _build_failure_result(
        batch,
        "Exceeded retry budget without a terminal result.",
        attempt_count=attempt_count,
        retry_count=retry_count,
        rate_limited_count=rate_limited_count,
        started_at=started_at,
        timer_start=timer_start,
    )


async def _run_single_batch_async(
    batch: BatchSpec,
    system_prompt: str,
    prompt_hash: str,
    *,
    semaphore: asyncio.Semaphore,
    batch_strategy: str,
    batch_seed: int,
) -> BatchRunResult:
    started_at = _utc_now_iso()
    timer_start = time.perf_counter()
    attempt_count = 0
    retry_count = 0
    rate_limited_count = 0
    user_prompt = build_name_score_user_prompt(batch.names)
    batch_path = _batch_path(batch.batch_index)

    async with semaphore:
        while attempt_count < FULL_ROUND1_MAX_RETRIES:
            attempt_count += 1
            if FULL_ROUND1_REQUEST_JITTER_SECONDS > 0:
                await asyncio.sleep(random.uniform(0.0, FULL_ROUND1_REQUEST_JITTER_SECONDS))
            try:
                if batch_path.exists():
                    payload = _load_batch_payload(batch_path)
                    if not _compatible_batch(
                        payload,
                        batch.names,
                        prompt_hash,
                        batch_strategy=batch_strategy,
                        batch_seed=batch_seed,
                    ):
                        _preserve_incompatible_batch(batch_path)

                response_payload = await call_deepseek_json_async(system_prompt, user_prompt)
                payload = _save_batch_payload(
                    batch_path,
                    batch.batch_index,
                    batch.names,
                    system_prompt,
                    user_prompt,
                    response_payload,
                    prompt_hash,
                    batch_strategy=batch_strategy,
                    batch_seed=batch_seed,
                )
                items, warnings, missing_names, unexpected_names = _validate_payload(
                    batch.batch_index,
                    batch.names,
                    payload.get("response_json", {}),
                )
                return BatchRunResult(
                    batch_index=batch.batch_index,
                    items=items,
                    missing_names=missing_names,
                    unexpected_names=unexpected_names,
                    warnings=warnings,
                    success=True,
                    failed=False,
                    error_message="",
                    attempt_count=attempt_count,
                    retry_count=retry_count,
                    rate_limited_count=rate_limited_count,
                    elapsed_seconds=time.perf_counter() - timer_start,
                    started_at=started_at,
                    ended_at=_utc_now_iso(),
                    api_called=True,
                    cache_hit=False,
                )
            except (DeepSeekClientError, OSError, json.JSONDecodeError, ValueError) as exc:
                if isinstance(exc, DeepSeekClientError) and exc.rate_limited:
                    rate_limited_count += 1
                should_retry = isinstance(exc, DeepSeekClientError) and exc.retriable and attempt_count < FULL_ROUND1_MAX_RETRIES
                if should_retry:
                    retry_count += 1
                    await asyncio.sleep(_backoff_seconds(attempt_count))
                    continue
                return _build_failure_result(
                    batch,
                    str(exc),
                    attempt_count=attempt_count,
                    retry_count=retry_count,
                    rate_limited_count=rate_limited_count,
                    started_at=started_at,
                    timer_start=timer_start,
                )

    return _build_failure_result(
        batch,
        "Exceeded retry budget without a terminal result.",
        attempt_count=attempt_count,
        retry_count=retry_count,
        rate_limited_count=rate_limited_count,
        started_at=started_at,
        timer_start=timer_start,
    )


async def _run_parallel_batches(
    target_batches: list[BatchSpec],
    system_prompt: str,
    prompt_hash: str,
    *,
    concurrency: int,
    batch_strategy: str,
    batch_seed: int,
) -> list[BatchRunResult]:
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(
            _run_single_batch_async(
                batch,
                system_prompt,
                prompt_hash,
                semaphore=semaphore,
                batch_strategy=batch_strategy,
                batch_seed=batch_seed,
            )
        )
        for batch in target_batches
    ]
    return await asyncio.gather(*tasks)


def _rebuild_outputs_from_cache(
    *,
    full_input_df: pd.DataFrame,
    remaining_df: pd.DataFrame,
    reused_df: pd.DataFrame,
    prompt_hash: str,
    batch_strategy: str,
    batch_seed: int,
    concurrency: int,
    parallel: bool,
) -> tuple[CacheScanResult, pd.DataFrame, pd.DataFrame, dict]:
    post_scan = _scan_existing_batches(
        _build_batches(remaining_df, batch_strategy=batch_strategy, batch_seed=batch_seed),
        prompt_hash,
        batch_strategy=batch_strategy,
        batch_seed=batch_seed,
        record_cache_hits=False,
        run_id=None,
        concurrency=concurrency,
        parallel=parallel,
    )
    new_scores_df, partial_df = _write_score_outputs(full_input_df, remaining_df, reused_df, post_scan.validated_rows)
    completed_name_count = len(new_scores_df) + len(reused_df)
    remaining_name_count = max(len(full_input_df) - completed_name_count, 0)
    timing_stats = _write_timing_report(
        _load_json(FULL_ROUND1_META_PATH),
        completed_batch_count=len(post_scan.completed_batches),
        completed_name_count=completed_name_count,
        remaining_name_count=remaining_name_count,
        missing_name_count=post_scan.missing_name_count,
        unexpected_name_count=post_scan.unexpected_name_count,
        failed_batch_count=post_scan.failed_batch_count,
        signature_mismatch_count=len(post_scan.signature_mismatch_batches),
    )
    return post_scan, new_scores_df, partial_df, timing_stats


def score_name_full_round1(
    *,
    dry_run: bool = False,
    max_new_batches: int | None = None,
    status: bool = False,
    concurrency: int | None = None,
    serial: bool = False,
    batch_strategy: str | None = None,
    batch_seed: int | None = None,
) -> None:
    ensure_dirs()
    FULL_ROUND1_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    full_input_df, remaining_df, reused_df, meta = _load_inputs()
    system_prompt = build_name_score_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    resolved_batch_strategy, resolved_batch_seed = _resolve_batch_config(
        meta,
        batch_strategy=batch_strategy,
        batch_seed=batch_seed,
    )
    meta = meta.copy()
    meta["batch_strategy"] = resolved_batch_strategy
    meta["batch_seed"] = resolved_batch_seed
    batches = _build_batches(
        remaining_df,
        batch_strategy=resolved_batch_strategy,
        batch_seed=resolved_batch_seed,
    )
    resolved_concurrency = 1 if serial else max(1, int(concurrency or FULL_ROUND1_CONCURRENCY))
    parallel = not serial and resolved_concurrency > 1

    print(f"Remaining names: {len(remaining_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Full batch total: {len(batches)}")
    print(f"Batch cache dir: {FULL_ROUND1_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Mode: {'serial' if serial else 'parallel'}")
    print(f"Concurrency: {resolved_concurrency}")
    print(f"Batch strategy: {resolved_batch_strategy}")
    print(f"Batch seed: {resolved_batch_seed}")

    initial_scan = _scan_existing_batches(
        batches,
        prompt_hash,
        batch_strategy=resolved_batch_strategy,
        batch_seed=resolved_batch_seed,
        record_cache_hits=False,
        run_id=None,
        concurrency=resolved_concurrency,
        parallel=parallel,
    )
    target_batches = _select_batches_for_run(initial_scan.pending_batches, max_new_batches)
    _execution_plan(meta, concurrency=resolved_concurrency, serial=serial, pending_batches=initial_scan.pending_batches)

    if dry_run:
        print("Dry run only. No DeepSeek requests will be sent.")
        print(f"Pending new batches available: {len(initial_scan.pending_batches)}")
        print(f"This run would add up to: {len(target_batches)} new API batches")
        print(f"Signature mismatch batches: {len(initial_scan.signature_mismatch_batches)}")
        print(f"Planned batch ids: {[batch.batch_index for batch in target_batches[:10]]}")
        print("Existing successful cache will not be overwritten.")
        print("System prompt:")
        print(system_prompt)
        if target_batches:
            print("First batch user prompt:")
            print(build_name_score_user_prompt(target_batches[0].names))
        print(f"Saved {FULL_ROUND1_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        post_scan, new_scores_df, partial_df, timing_stats = _rebuild_outputs_from_cache(
            full_input_df=full_input_df,
            remaining_df=remaining_df,
            reused_df=reused_df,
            prompt_hash=prompt_hash,
            batch_strategy=resolved_batch_strategy,
            batch_seed=resolved_batch_seed,
            concurrency=resolved_concurrency,
            parallel=parallel,
        )
        latest_run = timing_stats["latest_run"]
        completed_name_count = len(new_scores_df) + len(reused_df)
        remaining_name_count = max(len(full_input_df) - completed_name_count, 0)
        print("Status only. No DeepSeek requests sent.")
        print(f"Retained total: {len(full_input_df)}")
        print(f"Reused sample scores: {len(reused_df)}")
        print(f"Completed full batches: {len(post_scan.completed_batches)}")
        print(f"Remaining full batches: {len(post_scan.pending_batches)}")
        print(f"Completed full names: {completed_name_count}")
        print(f"Remaining full names: {remaining_name_count}")
        print(f"Failed batches (latest scan): {post_scan.failed_batch_count}")
        print(f"Missing names (latest scan): {post_scan.missing_name_count}")
        print(f"Signature mismatch batches: {len(post_scan.signature_mismatch_batches)}")
        if latest_run:
            print(f"Latest run concurrency: {latest_run['concurrency']}")
            print(f"Latest wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'])}")
            print(f"Latest batches/min: {_format_rate(latest_run['throughput_batches_per_min'])}")
            print(f"Latest names/min: {_format_rate(latest_run['throughput_names_per_min'])}")
        if timing_stats["estimated_remaining_seconds"] is not None:
            print(f"ETA: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
        print(
            "Next suggested command: "
            f"python -m src.main score-names-full-round1 --concurrency {FULL_ROUND1_CONCURRENCY} --max-new-batches 100"
        )
        print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    _reset_jsonl(FULL_ROUND1_MISSING_PATH)
    _reset_jsonl(FULL_ROUND1_FAILED_PATH)
    _write_json(FULL_ROUND1_META_PATH, meta)
    run_id = _utc_now_iso()
    run_results: list[BatchRunResult] = []

    if target_batches:
        if serial or resolved_concurrency == 1:
            for batch in target_batches:
                result = _run_single_batch_serial(
                    batch,
                    system_prompt,
                    prompt_hash,
                    run_id=run_id,
                    batch_strategy=resolved_batch_strategy,
                    batch_seed=resolved_batch_seed,
                )
                run_results.append(result)
                _record_batch_timing(run_id=run_id, batch=batch, result=result, concurrency=1, parallel=False)
                if result.success:
                    for warning in result.warnings:
                        print(f"Warning: {warning}")
                    _save_missing_names(batch.batch_index, result.missing_names)
                    print(f"Scored batch: {batch.batch_index:06d}")
                else:
                    _save_failed_batch(batch.batch_index, batch.names, result.error_message, run_id=run_id)
                    print(f"Failed batch {batch.batch_index:06d}: {result.error_message}")
        else:
            parallel_results = asyncio.run(
                _run_parallel_batches(
                    target_batches,
                    system_prompt,
                    prompt_hash,
                    concurrency=resolved_concurrency,
                    batch_strategy=resolved_batch_strategy,
                    batch_seed=resolved_batch_seed,
                )
            )
            ordered_results = sorted(parallel_results, key=lambda item: item.batch_index)
            result_map = {result.batch_index: result for result in ordered_results}
            for batch in target_batches:
                result = result_map[batch.batch_index]
                run_results.append(result)
                _record_batch_timing(
                    run_id=run_id,
                    batch=batch,
                    result=result,
                    concurrency=resolved_concurrency,
                    parallel=True,
                )
                if result.success:
                    for warning in result.warnings:
                        print(f"Warning: {warning}")
                    _save_missing_names(batch.batch_index, result.missing_names)
                    print(f"Scored batch: {batch.batch_index:06d}")
                else:
                    _save_failed_batch(batch.batch_index, batch.names, result.error_message, run_id=run_id)
                    print(f"Failed batch {batch.batch_index:06d}: {result.error_message}")

    post_scan, new_scores_df, partial_df, timing_stats = _rebuild_outputs_from_cache(
        full_input_df=full_input_df,
        remaining_df=remaining_df,
        reused_df=reused_df,
        prompt_hash=prompt_hash,
        batch_strategy=resolved_batch_strategy,
        batch_seed=resolved_batch_seed,
        concurrency=resolved_concurrency,
        parallel=parallel,
    )
    latest_run = timing_stats["latest_run"]
    new_api_batch_count = sum(1 for result in run_results if result.success)
    failed_run_batch_count = sum(1 for result in run_results if result.failed)
    rate_limited_count = sum(result.rate_limited_count for result in run_results)
    total_retry_count = sum(result.retry_count for result in run_results)

    print(f"Pending new batches before this run: {len(initial_scan.pending_batches)}")
    print(f"New API batches this run: {new_api_batch_count}")
    print(f"Cache-hit batches available before this run: {len(initial_scan.completed_batches)}")
    print(f"Completed full batches: {len(post_scan.completed_batches)}")
    print(f"Remaining full batches: {len(post_scan.pending_batches)}")
    print(f"Failed batches this run: {failed_run_batch_count}")
    print(f"429 count this run: {rate_limited_count}")
    print(f"Retry count this run: {total_retry_count}")
    print(f"Missing names: {post_scan.missing_name_count}")
    print(f"Input-outside names: {post_scan.unexpected_name_count}")
    if latest_run:
        print(f"Wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'])}")
        print(f"Batches/min: {_format_rate(latest_run['throughput_batches_per_min'])}")
        print(f"Names/min: {_format_rate(latest_run['throughput_names_per_min'])}")
    if timing_stats["average_seconds"] is not None:
        print(f"Average API batch time: {timing_stats['average_seconds']:.2f} s")
        print(f"Median API batch time: {timing_stats['median_seconds']:.2f} s")
        print(f"P90 API batch time: {timing_stats['p90_seconds']:.2f} s")
        print(f"Estimated full total time: {_format_duration(timing_stats['estimated_total_seconds'])}")
        print(f"Estimated remaining time: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
    print(f"Saved {FULL_ROUND1_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {FULL_ROUND1_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
