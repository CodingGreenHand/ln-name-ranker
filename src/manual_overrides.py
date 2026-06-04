from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import (
    MANUAL_GOOD_CHARS_PATH,
    MANUAL_SOFT_PENALTY_CHARS_PATH,
    MANUAL_STOP_CHARS_PATH,
)


@dataclass
class ManualOverrides:
    good_chars: list[str]
    soft_penalty_chars: list[str]
    stop_chars: list[str]
    conflicts: dict[str, list[str]]


def _extract_cjk_chars(text: str) -> list[str]:
    seen: set[str] = set()
    chars: list[str] = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" and ch not in seen:
            seen.add(ch)
            chars.append(ch)
    return chars


def _ensure_manual_file(path: Path) -> None:
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Put override chars here. Only CJK chars will be extracted.\n",
        encoding="utf-8",
    )


def load_manual_override_chars(path: Path) -> list[str]:
    _ensure_manual_file(path)
    text = path.read_text(encoding="utf-8")
    return _extract_cjk_chars(text)


def ensure_manual_override_files() -> None:
    for path in (
        MANUAL_GOOD_CHARS_PATH,
        MANUAL_SOFT_PENALTY_CHARS_PATH,
        MANUAL_STOP_CHARS_PATH,
    ):
        _ensure_manual_file(path)


def load_manual_overrides() -> ManualOverrides:
    ensure_manual_override_files()

    good_chars = load_manual_override_chars(MANUAL_GOOD_CHARS_PATH)
    soft_penalty_chars = load_manual_override_chars(MANUAL_SOFT_PENALTY_CHARS_PATH)
    stop_chars = load_manual_override_chars(MANUAL_STOP_CHARS_PATH)

    memberships: dict[str, list[str]] = {}
    for source_name, chars in (
        ("manual_good", good_chars),
        ("manual_soft_penalty", soft_penalty_chars),
        ("manual_stop", stop_chars),
    ):
        for ch in chars:
            memberships.setdefault(ch, []).append(source_name)

    conflicts = {
        ch: sources
        for ch, sources in memberships.items()
        if len(sources) > 1
    }

    return ManualOverrides(
        good_chars=good_chars,
        soft_penalty_chars=soft_penalty_chars,
        stop_chars=stop_chars,
        conflicts=conflicts,
    )


def resolve_effective_category(
    char: str,
    final_category: str,
    overrides: ManualOverrides,
) -> tuple[str, str | None, bool]:
    if char in overrides.stop_chars:
        return "stop", "manual_stop", char in overrides.conflicts
    if char in overrides.good_chars:
        return "good", "manual_good", char in overrides.conflicts
    if char in overrides.soft_penalty_chars:
        return "soft_penalty", "manual_soft_penalty", char in overrides.conflicts
    return final_category, None, False
