from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RAW_DIR = OUTPUT_DIR / "raw"
FILTERED_DIR = OUTPUT_DIR / "filtered"
SCORED_DIR = OUTPUT_DIR / "scored"
REPORT_DIR = OUTPUT_DIR / "reports"
MANUAL_GOOD_CHARS_PATH = DATA_DIR / "manual_good_chars.txt"
MANUAL_SOFT_PENALTY_CHARS_PATH = DATA_DIR / "manual_soft_penalty_chars.txt"
MANUAL_STOP_CHARS_PATH = DATA_DIR / "manual_stop_chars.txt"
CHAR_FILTER_BATCH_DIR = SCORED_DIR / "char_filter_batches"
CHAR_FILTER_MISSING_PATH = SCORED_DIR / "char_filter_missing.jsonl"
CHAR_FILTER_FAILED_BATCHES_PATH = SCORED_DIR / "char_filter_failed_batches.jsonl"


def _get_env_int(name: str, default: int) -> int:
    value = os.getenv(name, str(default)).strip()
    try:
        return int(value)
    except ValueError:
        return default


def _get_env_float(name: str, default: float) -> float:
    value = os.getenv(name, str(default)).strip()
    try:
        return float(value)
    except ValueError:
        return default


DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip() or "deepseek-v4-flash"
BATCH_SIZE = max(1, _get_env_int("BATCH_SIZE", 50))
MAX_RETRIES = max(1, _get_env_int("MAX_RETRIES", 3))
REQUEST_SLEEP_SECONDS = max(0.0, _get_env_float("REQUEST_SLEEP_SECONDS", 0.5))
FULL_ROUND1_CONCURRENCY = max(1, _get_env_int("FULL_ROUND1_CONCURRENCY", 3))
FULL_ROUND1_MAX_RETRIES = max(1, _get_env_int("FULL_ROUND1_MAX_RETRIES", 5))
FULL_ROUND1_RETRY_BASE_SECONDS = max(0.0, _get_env_float("FULL_ROUND1_RETRY_BASE_SECONDS", 2.0))
FULL_ROUND1_RETRY_MAX_SECONDS = max(
    FULL_ROUND1_RETRY_BASE_SECONDS,
    _get_env_float("FULL_ROUND1_RETRY_MAX_SECONDS", 60.0),
)
FULL_ROUND1_REQUEST_JITTER_SECONDS = max(
    0.0,
    _get_env_float("FULL_ROUND1_REQUEST_JITTER_SECONDS", 0.5),
)
DEFAULT_NAME_BATCH_STRATEGY = "stratified"
DEFAULT_NAME_BATCH_SEED = 42


def ensure_dirs() -> None:
    """Create output directories required by the current pipeline."""
    for directory in (
        OUTPUT_DIR,
        RAW_DIR,
        FILTERED_DIR,
        SCORED_DIR,
        REPORT_DIR,
        CHAR_FILTER_BATCH_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
