from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_filtered_chars(csv_path: str) -> pd.DataFrame:
    """Load a filtered character CSV produced by the first-stage pipeline."""
    return pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def generate_ln_candidates(l_chars_df: pd.DataFrame, n_chars_df: pd.DataFrame) -> pd.DataFrame:
    """Build the cartesian product of L-initial and N-initial characters."""
    rows: list[dict[str, str]] = []

    l_records = l_chars_df.to_dict(orient="records")
    n_records = n_chars_df.to_dict(orient="records")

    for l_row in l_records:
        for n_row in n_records:
            rows.append(
                {
                    "name": f"{l_row['char']}{n_row['char']}",
                    "first_char": l_row["char"],
                    "second_char": n_row["char"],
                    "first_initials": l_row["initials"],
                    "second_initials": n_row["initials"],
                    "first_pinyin_candidates": l_row["pinyin_candidates"],
                    "second_pinyin_candidates": n_row["pinyin_candidates"],
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "name",
            "first_char",
            "second_char",
            "first_initials",
            "second_initials",
            "first_pinyin_candidates",
            "second_pinyin_candidates",
        ],
    )


def save_candidates(df: pd.DataFrame, output_path: str) -> None:
    """Persist LN candidate rows using UTF-8 with BOM for spreadsheet compatibility."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
