from __future__ import annotations

import argparse

from .candidate_generator import generate_ln_candidates, load_filtered_chars, save_candidates
from .char_filter import filter_chars_by_initial, load_common_chars, save_filtered_chars
from .config import DATA_DIR, RAW_DIR, ensure_dirs
from .llm_char_filter import run_bootstrap_char_filter
from .review_char_filter import run_review_char_filter
from .rule_filter import run_rule_filter


COMMON_CHARS_PATH = DATA_DIR / "common_chars.txt"
L_CHARS_PATH = RAW_DIR / "l_chars.csv"
N_CHARS_PATH = RAW_DIR / "n_chars.csv"
LN_CANDIDATES_PATH = RAW_DIR / "ln_candidates_raw.csv"


def run_generate() -> None:
    """Run the first-stage LN candidate generation pipeline."""
    ensure_dirs()

    common_chars = load_common_chars(str(COMMON_CHARS_PATH))
    l_chars_df = filter_chars_by_initial(common_chars, "l")
    n_chars_df = filter_chars_by_initial(common_chars, "n")

    save_filtered_chars(l_chars_df, str(L_CHARS_PATH))
    save_filtered_chars(n_chars_df, str(N_CHARS_PATH))

    l_loaded_df = load_filtered_chars(str(L_CHARS_PATH))
    n_loaded_df = load_filtered_chars(str(N_CHARS_PATH))
    candidates_df = generate_ln_candidates(l_loaded_df, n_loaded_df)

    expected_count = len(l_loaded_df) * len(n_loaded_df)
    actual_count = len(candidates_df)
    if actual_count != expected_count:
        raise ValueError(
            f"Generated candidate count mismatch: expected {expected_count}, got {actual_count}"
        )

    save_candidates(candidates_df, str(LN_CANDIDATES_PATH))

    print(f"Loaded common chars: {len(common_chars)}")
    print(f"L initial chars: {len(l_loaded_df)}")
    print(f"N initial chars: {len(n_loaded_df)}")
    print(f"Generated LN candidates: {actual_count}")
    print(f"Saved {L_CHARS_PATH.relative_to(RAW_DIR.parent.parent).as_posix()}")
    print(f"Saved {N_CHARS_PATH.relative_to(RAW_DIR.parent.parent).as_posix()}")
    print(f"Saved {LN_CANDIDATES_PATH.relative_to(RAW_DIR.parent.parent).as_posix()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LN Chinese name candidate generator")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("generate", help="Generate LN raw candidate names")
    bootstrap_parser = subparsers.add_parser(
        "bootstrap-char-filter",
        help="Run the DeepSeek single-character filtering bootstrap flow",
    )
    mode_group = bootstrap_parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--sample", type=int, help="Evaluate only the first N merged characters")
    mode_group.add_argument("--full", action="store_true", help="Evaluate all merged characters")
    bootstrap_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts and batch counts without calling DeepSeek",
    )
    bootstrap_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run batches even if cached JSON files already exist",
    )
    rule_filter_parser = subparsers.add_parser(
        "rule-filter",
        help="Apply deterministic candidate filtering using single-character LLM outputs",
    )
    rule_filter_parser.add_argument(
        "--use-llm-char-filter",
        action="store_true",
        help="Use outputs/filtered/llm_char_scores.csv as the rule-filter source",
    )
    subparsers.add_parser(
        "review-char-filter",
        help="Review existing single-character filter results and generate possible rescue report",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "generate":
        run_generate()
        return

    if args.command == "bootstrap-char-filter":
        run_bootstrap_char_filter(
            sample=args.sample,
            full=args.full,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
        return

    if args.command == "rule-filter":
        run_rule_filter(use_llm_char_filter=args.use_llm_char_filter)
        return

    if args.command == "review-char-filter":
        run_review_char_filter()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
