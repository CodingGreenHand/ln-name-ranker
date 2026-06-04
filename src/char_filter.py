from __future__ import annotations

from pathlib import Path

import pandas as pd
from pypinyin import Style, pinyin


SUPPORTED_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030")


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def load_common_chars(path: str) -> list[str]:
    """Load a text file and keep only unique CJK characters in source order."""
    file_path = Path(path)
    last_error: UnicodeDecodeError | None = None
    text: str | None = None

    for encoding in SUPPORTED_ENCODINGS:
        try:
            text = file_path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc

    if text is None:
        if last_error is not None:
            raise last_error
        text = file_path.read_text()

    chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    return _dedupe_keep_order(chars)


def get_pinyin_info(ch: str) -> dict:
    """Return all pinyin and initial candidates for a single Chinese character."""
    pinyin_candidates = _dedupe_keep_order(
        pinyin(ch, style=Style.NORMAL, heteronym=True, errors="ignore", strict=False)[0]
    )
    initials = _dedupe_keep_order(
        pinyin(ch, style=Style.INITIALS, heteronym=True, errors="ignore", strict=False)[0]
    )

    return {
        "char": ch,
        "initials": initials,
        "pinyin_candidates": pinyin_candidates,
    }


def filter_chars_by_initial(chars: list[str], target_initial: str) -> pd.DataFrame:
    """Filter characters whose initial candidates include the target initial."""
    rows: list[dict[str, str]] = []
    normalized_target = target_initial.strip().lower()

    for ch in chars:
        info = get_pinyin_info(ch)
        normalized_initials = [initial.lower() for initial in info["initials"]]
        if normalized_target not in normalized_initials:
            continue

        rows.append(
            {
                "char": ch,
                "initials": ",".join(info["initials"]),
                "pinyin_candidates": ",".join(info["pinyin_candidates"]),
            }
        )

    return pd.DataFrame(rows, columns=["char", "initials", "pinyin_candidates"])


def save_filtered_chars(df: pd.DataFrame, output_path: str) -> None:
    """Persist filtered character rows using UTF-8 with BOM for spreadsheet compatibility."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
