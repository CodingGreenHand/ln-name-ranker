from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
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
from .name_scorer import _append_jsonl
from .round2_prompts import build_round2_system_prompt, build_round2_user_prompt
from .round2_validation import validate_round2_batch_response


ROUND2_CANDIDATES_PATH = SCORED_DIR / "ln_name_round2_candidates.csv"
FULL_ROUND1_SCORES_PATH = SCORED_DIR / "ln_name_scores_full_round1.csv"
ROUND2_INPUT_PATH = FILTERED_DIR / "ln_name_round2_input.csv"
ROUND2_META_PATH = FILTERED_DIR / "ln_name_round2_meta.json"
ROUND2_BATCH_DIR = SCORED_DIR / "name_score_batches" / "round2"
ROUND2_NEW_SCORES_PATH = SCORED_DIR / "ln_name_scores_round2_new.csv"
ROUND2_PARTIAL_SCORES_PATH = SCORED_DIR / "ln_name_scores_round2_partial.csv"
ROUND2_MISSING_PATH = SCORED_DIR / "name_score_round2_missing.jsonl"
ROUND2_FAILED_PATH = SCORED_DIR / "name_score_round2_failed_batches.jsonl"
ROUND2_TIMING_PATH = ROUND2_BATCH_DIR / "timing.jsonl"
ROUND2_TIMING_REPORT_PATH = REPORT_DIR / "name_score_round2_timing_report.md"
ROUND2_EXECUTION_PLAN_PATH = REPORT_DIR / "name_score_round2_execution_plan.md"
ROUND2_RECOMMENDED_CONCURRENCY = max(5, FULL_ROUND1_CONCURRENCY)
ROUND2_LIMITATION_NOTE = (
    "Round2 只是对中文游戏角色显示名语感进行更严格的二轮精排，"
    "不能代表官方名称，也不能证明候选真实存在。"
)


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


def _load_sample_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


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
        "phonetic",
        "visual_form",
        "idol_fit",
        "foreign_name_fit",
        "game_style_fit",
        "ordinary_name_penalty",
        "weirdness_penalty",
        "risk",
        "round2_score",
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
    return ROUND2_BATCH_DIR / f"batch_{batch_index:06d}.json"


def _preserve_incompatible_batch(batch_path: Path) -> None:
    if not batch_path.exists():
        return
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = batch_path.with_name(f"{batch_path.stem}.incompatible_{suffix}{batch_path.suffix}")
    if backup_path.exists():
        return
    batch_path.rename(backup_path)


def _append_timing(payload: dict) -> None:
    _append_jsonl(ROUND2_TIMING_PATH, payload)


def _load_batch_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _build_batches(
    round2_input_df: pd.DataFrame,
    *,
    batch_strategy: str,
    batch_seed: int,
) -> list[BatchSpec]:
    batch_names = build_batched_name_lists(
        round2_input_df,
        batch_size=BATCH_SIZE,
        strategy=batch_strategy,
        seed=batch_seed,
    )
    return [BatchSpec(batch_index=index, names=names) for index, names in enumerate(batch_names, start=1)]


def _build_round1_context(round2_input_df: pd.DataFrame, names: list[str]) -> dict:
    subset = round2_input_df.loc[round2_input_df["name"].isin(names)].copy()
    context_fields = [
        "name",
        "r1_final_score",
        "r1_risk",
        "r1_plausibility",
        "r1_phonetic",
        "r1_idol_fit",
        "r1_foreign_name_fit",
        "r1_game_style_fit",
        "exclusion_tier",
    ]
    available_fields = [field for field in context_fields if field in subset.columns]
    return {"round1_reference": subset.loc[:, available_fields].to_dict(orient="records")}


def _build_scored_rows(round2_input_df: pd.DataFrame, validated_rows: list[dict]) -> pd.DataFrame:
    if not validated_rows:
        return pd.DataFrame(columns=list(round2_input_df.columns))
    scores_df = pd.DataFrame(validated_rows)
    merged_df = round2_input_df.merge(scores_df, on="name", how="inner", sort=False)
    return merged_df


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


def _validate_payload(batch_index: int, batch_names: list[str], response_json: dict) -> tuple[list[dict], list[str], list[str], list[str]]:
    items, warnings, missing_names, unexpected_names = validate_round2_batch_response(
        batch_index=batch_index,
        batch_names=batch_names,
        response_json=response_json,
    )
    return items, warnings, missing_names, unexpected_names


def _backoff_seconds(attempt: int) -> float:
    capped = min(FULL_ROUND1_RETRY_MAX_SECONDS, FULL_ROUND1_RETRY_BASE_SECONDS * (2 ** max(attempt - 1, 0)))
    return capped + random.uniform(0.0, FULL_ROUND1_REQUEST_JITTER_SECONDS)


def _save_missing_names(batch_index: int, missing_names: list[str]) -> None:
    for missing_name in missing_names:
        _append_jsonl(
            ROUND2_MISSING_PATH,
            {
                "run_label": "round2",
                "batch_index": batch_index,
                "name": missing_name,
                "warning": f"Missing round2 score for name: {missing_name}",
            },
        )


def _save_failed_batch(batch_index: int, names: list[str], error_message: str, *, run_id: str | None = None) -> None:
    payload = {
        "run_label": "round2",
        "batch_index": batch_index,
        "names": names,
        "error": error_message,
    }
    if run_id is not None:
        payload["run_id"] = run_id
    _append_jsonl(ROUND2_FAILED_PATH, payload)


def _scan_existing_batches(
    round2_input_df: pd.DataFrame,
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


def _write_score_outputs(round2_input_df: pd.DataFrame, validated_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    new_scores_df = _coerce_score_columns(_build_scored_rows(round2_input_df, validated_rows))
    new_scores_df = _sort_by_order(new_scores_df, round2_input_df["name"].tolist())
    partial_df = new_scores_df.copy()
    ROUND2_NEW_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_scores_df.to_csv(ROUND2_NEW_SCORES_PATH, index=False, encoding="utf-8-sig")
    partial_df.to_csv(ROUND2_PARTIAL_SCORES_PATH, index=False, encoding="utf-8-sig")
    return new_scores_df, partial_df


def _latest_run_summary() -> dict | None:
    records = [record for record in _load_jsonl(ROUND2_TIMING_PATH) if record.get("run_id")]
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


def _timing_stats() -> tuple[float | None, float | None, float | None]:
    elapsed = [
        float(record["elapsed_seconds"])
        for record in _load_jsonl(ROUND2_TIMING_PATH)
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
    total_batches = int(meta.get("expected_round2_batches", 0))
    total_names = int(meta.get("input_count", 0))
    remaining_batches = max(total_batches - completed_batch_count, 0)
    avg_seconds, median_seconds, p90_seconds = _timing_stats()
    latest_run = _latest_run_summary()

    throughput_batches_per_min = latest_run["throughput_batches_per_min"] if latest_run else None
    throughput_names_per_min = latest_run["throughput_names_per_min"] if latest_run else None
    estimated_remaining_seconds = (
        remaining_batches / throughput_batches_per_min * 60.0
        if throughput_batches_per_min and throughput_batches_per_min > 0
        else (avg_seconds * remaining_batches if avg_seconds is not None else None)
    )

    lines = [
        "# Round2 Timing Report",
        "",
        f"- round2 input total: {total_names}",
        f"- batch size: {meta.get('batch_size', BATCH_SIZE)}",
        f"- total batches: {total_batches}",
        f"- completed batches: {completed_batch_count}",
        f"- remaining batches: {remaining_batches}",
        f"- completed names: {completed_name_count}",
        f"- remaining names: {remaining_name_count}",
        f"- failed batches in latest scan/run: {failed_batch_count}",
        f"- missing names in latest scan/run: {missing_name_count}",
        f"- input-outside names in latest scan/run: {unexpected_name_count}",
        f"- signature mismatch batches: {signature_mismatch_count}",
        "",
        "## Latest Run",
        "",
        f"- latest run id: {latest_run['run_id'] if latest_run else 'n/a'}",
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
        "",
        "## Batch Timing",
        "",
        f"- average API batch time: {_format_duration(avg_seconds)}",
        f"- median API batch time: {_format_duration(median_seconds)}",
        f"- p90 API batch time: {_format_duration(p90_seconds)}",
        f"- estimated remaining time: {_format_duration(estimated_remaining_seconds)}",
        "",
        "## Limitation",
        "",
        ROUND2_LIMITATION_NOTE,
        "",
    ]
    ROUND2_TIMING_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return {
        "average_seconds": avg_seconds,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "estimated_remaining_seconds": estimated_remaining_seconds,
        "latest_run": latest_run,
    }


def _execution_plan(meta: dict, *, concurrency: int, serial: bool, pending_batches: list[BatchSpec]) -> None:
    batch_strategy = meta.get("batch_strategy", meta.get("default_batch_strategy", DEFAULT_BATCH_STRATEGY))
    batch_seed = int(meta.get("batch_seed", meta.get("default_batch_seed", DEFAULT_BATCH_SEED)))
    batch_preview = ", ".join(str(batch.batch_index) for batch in pending_batches[:10]) or "none"
    lines = [
        "# Round2 Execution Plan",
        "",
        f"- created_at: {meta.get('created_at', '')}",
        f"- round2 input total: {meta.get('input_count', 0)}",
        f"- batch size: {meta.get('batch_size', BATCH_SIZE)}",
        f"- total batch: {meta.get('expected_round2_batches', 0)}",
        f"- model: {meta.get('model', DEEPSEEK_MODEL)}",
        f"- prompt hash: {meta.get('prompt_hash', '')}",
        f"- cache dir: {ROUND2_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}",
        f"- mode: {'serial' if serial else 'parallel'}",
        f"- concurrency: {1 if serial else concurrency}",
        f"- batch strategy: {batch_strategy}",
        f"- batch seed: {batch_seed}",
        f"- recommended concurrency: {ROUND2_RECOMMENDED_CONCURRENCY}",
        f"- next pending batch ids: {batch_preview}",
        "",
        "## Commands",
        "",
        "- `python -m src.main build-name-round2-input`",
        "- `python -m src.main score-names-round2 --dry-run --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 5`",
        "- `python -m src.main score-names-round2 --status`",
        "- `python -m src.main score-names-round2 --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 20`",
        "",
        "## Resume",
        "",
        "- Compatible cached batches are reused automatically.",
        "- `--max-new-batches N` only limits new API batches and does not count cache hits.",
        "- Failed or missing batches can be retried safely on the next run.",
        "- Existing successful current-signature batches are never re-called unless their cache is absent or incompatible.",
        "",
        "## Risks",
        "",
        "- Codex should not call the real Round2 API in this stage; only the user should run live batch commands.",
        "- Avoid `--overwrite`; resume from cache instead.",
        "- Do not treat Round2 scores as official naming evidence.",
        "",
        "## Limitation",
        "",
        ROUND2_LIMITATION_NOTE,
        "",
    ]
    ROUND2_EXECUTION_PLAN_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_name_round2_input() -> None:
    ensure_dirs()
    candidates_df = _load_sample_df(ROUND2_CANDIDATES_PATH)
    full_scores_df = _load_sample_df(FULL_ROUND1_SCORES_PATH)
    if candidates_df.empty:
        raise ValueError("Round2 candidates file is empty.")
    if full_scores_df.empty:
        raise ValueError("Full round1 scores file is empty.")

    candidates_df = candidates_df.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    full_scores_df = full_scores_df.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    merged_df = candidates_df.merge(
        full_scores_df[
            [
                "name",
                "final_score",
                "risk",
                "plausibility",
                "commonness",
                "creativity",
                "phonetic",
                "idol_fit",
                "foreign_name_fit",
                "game_style_fit",
            ]
        ].rename(
            columns={
                "final_score": "r1_final_score",
                "risk": "r1_risk",
                "plausibility": "r1_plausibility",
                "commonness": "r1_commonness",
                "creativity": "r1_creativity",
                "phonetic": "r1_phonetic",
                "idol_fit": "r1_idol_fit",
                "foreign_name_fit": "r1_foreign_name_fit",
                "game_style_fit": "r1_game_style_fit",
            }
        ),
        on="name",
        how="left",
        sort=False,
    )
    required_prefixed = [
        "r1_final_score",
        "r1_risk",
        "r1_plausibility",
        "r1_commonness",
        "r1_creativity",
        "r1_phonetic",
        "r1_idol_fit",
        "r1_foreign_name_fit",
        "r1_game_style_fit",
    ]
    missing_round1 = merged_df.loc[merged_df[required_prefixed].isna().any(axis=1), "name"].tolist()
    if missing_round1:
        preview = ", ".join(missing_round1[:10])
        raise ValueError(f"Missing full round1 fields for {len(missing_round1)} round2 candidates: {preview}")

    preferred_order = [
        "name",
        "first_char",
        "second_char",
        "rule_score",
        "source_stage",
        "exclusion_tier",
        "round2_candidate",
        "r1_final_score",
        "r1_risk",
        "r1_plausibility",
        "r1_commonness",
        "r1_creativity",
        "r1_phonetic",
        "r1_idol_fit",
        "r1_foreign_name_fit",
        "r1_game_style_fit",
    ]
    remaining_columns = [column for column in merged_df.columns if column not in preferred_order]
    round2_input_df = merged_df.loc[:, preferred_order + remaining_columns].copy()

    meta = {
        "created_at": _utc_now_iso(),
        "input_count": int(len(round2_input_df)),
        "source_files": [
            ROUND2_CANDIDATES_PATH.relative_to(PROJECT_ROOT).as_posix(),
            FULL_ROUND1_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix(),
        ],
        "batch_size": BATCH_SIZE,
        "expected_round2_batches": int(ceil(len(round2_input_df) / BATCH_SIZE)) if len(round2_input_df) else 0,
        "model": DEEPSEEK_MODEL,
        "prompt_hash": _hash_text(build_round2_system_prompt()),
        "default_concurrency": FULL_ROUND1_CONCURRENCY,
        "recommended_concurrency": ROUND2_RECOMMENDED_CONCURRENCY,
        "default_batch_strategy": DEFAULT_BATCH_STRATEGY,
        "default_batch_seed": DEFAULT_BATCH_SEED,
        "batch_strategy": DEFAULT_BATCH_STRATEGY,
        "batch_seed": DEFAULT_BATCH_SEED,
    }

    round2_input_df.to_csv(ROUND2_INPUT_PATH, index=False, encoding="utf-8-sig")
    _write_json(ROUND2_META_PATH, meta)

    print(f"Round2 candidate count: {len(round2_input_df)}")
    if len(round2_input_df) != 1521:
        print("Warning: Round2 candidate count is not 1521.")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Expected round2 batches: {meta['expected_round2_batches']}")
    print(f"Default batch strategy: {DEFAULT_BATCH_STRATEGY}")
    print(f"Default batch seed: {DEFAULT_BATCH_SEED}")
    print(f"Saved {ROUND2_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_META_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def _load_inputs() -> tuple[pd.DataFrame, dict]:
    if not ROUND2_INPUT_PATH.exists() or not ROUND2_META_PATH.exists():
        raise FileNotFoundError(
            "Missing round2 input files. Run `python -m src.main build-name-round2-input` first."
        )
    return _load_sample_df(ROUND2_INPUT_PATH), _load_json(ROUND2_META_PATH)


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


def _build_failure_result(
    batch: BatchSpec,
    error_message: str,
    *,
    attempt_count: int,
    retry_count: int,
    rate_limited_count: int,
    started_at: str,
    timer_start: float,
) -> BatchRunResult:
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
    round2_input_df: pd.DataFrame,
    batch: BatchSpec,
    system_prompt: str,
    prompt_hash: str,
    *,
    batch_strategy: str,
    batch_seed: int,
) -> BatchRunResult:
    started_at = _utc_now_iso()
    timer_start = time.perf_counter()
    attempt_count = 0
    retry_count = 0
    rate_limited_count = 0
    round1_context = _build_round1_context(round2_input_df, batch.names)
    user_prompt = build_round2_user_prompt(batch.names, round1_context=round1_context)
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
    round2_input_df: pd.DataFrame,
    batch: BatchSpec,
    system_prompt: str,
    prompt_hash: str,
    *,
    batch_strategy: str,
    batch_seed: int,
    semaphore: asyncio.Semaphore,
) -> BatchRunResult:
    started_at = _utc_now_iso()
    timer_start = time.perf_counter()
    attempt_count = 0
    retry_count = 0
    rate_limited_count = 0
    round1_context = _build_round1_context(round2_input_df, batch.names)
    user_prompt = build_round2_user_prompt(batch.names, round1_context=round1_context)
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
    round2_input_df: pd.DataFrame,
    target_batches: list[BatchSpec],
    system_prompt: str,
    prompt_hash: str,
    *,
    batch_strategy: str,
    batch_seed: int,
    concurrency: int,
) -> list[BatchRunResult]:
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(
            _run_single_batch_async(
                round2_input_df,
                batch,
                system_prompt,
                prompt_hash,
                batch_strategy=batch_strategy,
                batch_seed=batch_seed,
                semaphore=semaphore,
            )
        )
        for batch in target_batches
    ]
    return await asyncio.gather(*tasks)


def _rebuild_outputs_from_cache(
    *,
    round2_input_df: pd.DataFrame,
    prompt_hash: str,
    batch_strategy: str,
    batch_seed: int,
    concurrency: int,
    parallel: bool,
) -> tuple[CacheScanResult, pd.DataFrame, pd.DataFrame, dict]:
    post_scan = _scan_existing_batches(
        round2_input_df,
        _build_batches(round2_input_df, batch_strategy=batch_strategy, batch_seed=batch_seed),
        prompt_hash,
        batch_strategy=batch_strategy,
        batch_seed=batch_seed,
        record_cache_hits=False,
        run_id=None,
        concurrency=concurrency,
        parallel=parallel,
    )
    new_scores_df, partial_df = _write_score_outputs(round2_input_df, post_scan.validated_rows)
    completed_name_count = len(new_scores_df)
    remaining_name_count = max(len(round2_input_df) - completed_name_count, 0)
    timing_stats = _write_timing_report(
        _load_json(ROUND2_META_PATH),
        completed_batch_count=len(post_scan.completed_batches),
        completed_name_count=completed_name_count,
        remaining_name_count=remaining_name_count,
        missing_name_count=post_scan.missing_name_count,
        unexpected_name_count=post_scan.unexpected_name_count,
        failed_batch_count=post_scan.failed_batch_count,
        signature_mismatch_count=len(post_scan.signature_mismatch_batches),
    )
    return post_scan, new_scores_df, partial_df, timing_stats


def score_name_round2(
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
    ROUND2_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    round2_input_df, meta = _load_inputs()
    resolved_batch_strategy, resolved_batch_seed = _resolve_batch_config(
        meta,
        batch_strategy=batch_strategy,
        batch_seed=batch_seed,
    )
    meta["batch_strategy"] = resolved_batch_strategy
    meta["batch_seed"] = resolved_batch_seed
    system_prompt = build_round2_system_prompt()
    prompt_hash = _hash_text(system_prompt)
    batches = _build_batches(
        round2_input_df,
        batch_strategy=resolved_batch_strategy,
        batch_seed=resolved_batch_seed,
    )
    resolved_concurrency = 1 if serial else max(1, int(concurrency or FULL_ROUND1_CONCURRENCY))
    parallel = not serial and resolved_concurrency > 1

    print(f"Round2 candidate count: {len(round2_input_df)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Round2 batch total: {len(batches)}")
    print(f"Batch cache dir: {ROUND2_BATCH_DIR.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Mode: {'serial' if serial else 'parallel'}")
    print(f"Concurrency: {resolved_concurrency}")
    print(f"Batch strategy: {resolved_batch_strategy}")
    print(f"Batch seed: {resolved_batch_seed}")

    initial_scan = _scan_existing_batches(
        round2_input_df,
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
    _write_json(ROUND2_META_PATH, meta)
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
            first_context = _build_round1_context(round2_input_df, target_batches[0].names)
            print(build_round2_user_prompt(target_batches[0].names, round1_context=first_context))
        print(f"Saved {ROUND2_EXECUTION_PLAN_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if status:
        post_scan, new_scores_df, partial_df, timing_stats = _rebuild_outputs_from_cache(
            round2_input_df=round2_input_df,
            prompt_hash=prompt_hash,
            batch_strategy=resolved_batch_strategy,
            batch_seed=resolved_batch_seed,
            concurrency=resolved_concurrency,
            parallel=parallel,
        )
        latest_run = timing_stats["latest_run"]
        completed_name_count = len(new_scores_df)
        remaining_name_count = max(len(round2_input_df) - completed_name_count, 0)
        print("Status only. No DeepSeek requests sent.")
        print(f"Completed round2 batches: {len(post_scan.completed_batches)}")
        print(f"Remaining round2 batches: {len(post_scan.pending_batches)}")
        print(f"Completed round2 names: {completed_name_count}")
        print(f"Remaining round2 names: {remaining_name_count}")
        print(f"Failed batches (latest scan): {post_scan.failed_batch_count}")
        print(f"Missing names (latest scan): {post_scan.missing_name_count}")
        print(f"Input-outside names (latest scan): {post_scan.unexpected_name_count}")
        print(f"Signature mismatch batches: {len(post_scan.signature_mismatch_batches)}")
        if latest_run:
            print(f"Latest run concurrency: {latest_run['concurrency']}")
            print(f"Latest wall-clock elapsed: {_format_duration(latest_run['wall_clock_seconds'])}")
            print(f"Latest batches/min: {_format_rate(latest_run['throughput_batches_per_min'])}")
            print(f"Latest names/min: {_format_rate(latest_run['throughput_names_per_min'])}")
        if timing_stats["average_seconds"] is not None:
            print(f"Average API batch time: {timing_stats['average_seconds']:.2f} s")
        if timing_stats["estimated_remaining_seconds"] is not None:
            print(f"ETA: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
        print(
            "Next suggested command: "
            "python -m src.main score-names-round2 --concurrency 5 --max-new-batches 20"
        )
        print(f"Saved {ROUND2_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {ROUND2_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        print(f"Saved {ROUND2_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return

    if max_new_batches is not None and max_new_batches < 0:
        raise ValueError("--max-new-batches must be >= 0")

    _reset_jsonl(ROUND2_MISSING_PATH)
    _reset_jsonl(ROUND2_FAILED_PATH)
    run_id = _utc_now_iso()
    run_results: list[BatchRunResult] = []

    if target_batches:
        if serial or resolved_concurrency == 1:
            for batch in target_batches:
                result = _run_single_batch_serial(
                    round2_input_df,
                    batch,
                    system_prompt,
                    prompt_hash,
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
                    round2_input_df,
                    target_batches,
                    system_prompt,
                    prompt_hash,
                    batch_strategy=resolved_batch_strategy,
                    batch_seed=resolved_batch_seed,
                    concurrency=resolved_concurrency,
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
        round2_input_df=round2_input_df,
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
    print(f"Completed round2 batches: {len(post_scan.completed_batches)}")
    print(f"Remaining round2 batches: {len(post_scan.pending_batches)}")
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
        print(f"Estimated remaining time: {_format_duration(timing_stats['estimated_remaining_seconds'])}")
    print(f"Saved {ROUND2_NEW_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_PARTIAL_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved {ROUND2_TIMING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


def finalize_name_round2() -> None:
    round2_input_df, meta = _load_inputs()
    resolved_batch_strategy, resolved_batch_seed = _resolve_batch_config(
        meta,
        batch_strategy=None,
        batch_seed=None,
    )
    prompt_hash = _hash_text(build_round2_system_prompt())
    scan = _scan_existing_batches(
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
        concurrency=FULL_ROUND1_CONCURRENCY,
        parallel=FULL_ROUND1_CONCURRENCY > 1,
    )
    if scan.pending_batches:
        print("Round2 is not complete. Run score-names-round2 until remaining batch is 0.")
        raise SystemExit(1)
    print(
        "Round2 batch cache is complete, but finalize output generation is intentionally deferred. "
        "Hand control back to Codex for the Round2 finalize/report stage."
    )
    raise SystemExit(1)
