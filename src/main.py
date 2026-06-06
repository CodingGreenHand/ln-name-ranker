from __future__ import annotations

import argparse

from .candidate_generator import generate_ln_candidates, load_filtered_chars, save_candidates
from .char_filter import filter_chars_by_initial, load_common_chars, save_filtered_chars
from .config import DATA_DIR, RAW_DIR, ensure_dirs
from .commonness_neutral_review import build_commonness_neutral_report
from .finalize_full_round1 import finalize_name_full_round1
from .finalize_round2 import finalize_name_round2
from .full_round1 import build_name_full_round1, score_name_full_round1
from .llm_char_filter import run_bootstrap_char_filter
from .name_scorer import (
    build_name_score_sample,
    build_name_score_sample_v2,
    build_name_score_sample_v3,
    report_name_scores_combined,
    score_name_sample,
    score_name_sample_v2,
    score_name_sample_v3,
)
from .round2_scorer import build_name_round2_input, score_name_round2
from .round2_listwise_aggregate import aggregate_name_round2_listwise
from .round2_listwise_scorer import (
    build_name_round2_listwise_batches,
    build_name_round2_listwise_input,
    score_name_round2_listwise,
)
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
    name_sample_parser = subparsers.add_parser(
        "build-name-sample",
        help="Build a stratified name-level LLM scoring sample",
    )
    name_sample_parser.add_argument("--size", type=int, default=120, help="Target sample size")
    name_sample_parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")

    score_names_parser = subparsers.add_parser(
        "score-names-sample",
        help="Score the built name sample with DeepSeek",
    )
    score_names_parser.add_argument("--size", type=int, default=120, help="Sample size label for cache scope")
    score_names_parser.add_argument("--dry-run", action="store_true", help="Print prompts and batch info only")
    score_names_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run cached name-score batches",
    )
    name_sample_v2_parser = subparsers.add_parser(
        "build-name-sample-v2",
        help="Build a stratified v2 sample focused on foreign/idol/game-style names",
    )
    name_sample_v2_parser.add_argument("--size", type=int, default=240, help="Target v2 sample size")
    name_sample_v2_parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")

    score_names_v2_parser = subparsers.add_parser(
        "score-names-sample-v2",
        help="Score the built v2 name sample with DeepSeek",
    )
    score_names_v2_parser.add_argument("--size", type=int, default=240, help="V2 sample size label for cache scope")
    score_names_v2_parser.add_argument("--dry-run", action="store_true", help="Print prompts and batch info only")
    score_names_v2_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run cached v2 name-score batches",
    )

    name_sample_v3_parser = subparsers.add_parser(
        "build-name-sample-v3",
        help="Build a stratified v3 sample with manual-override-aware diversity controls",
    )
    name_sample_v3_parser.add_argument("--size", type=int, default=500, help="Target v3 sample size")
    name_sample_v3_parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")

    score_names_v3_parser = subparsers.add_parser(
        "score-names-sample-v3",
        help="Score the built v3 name sample with DeepSeek",
    )
    score_names_v3_parser.add_argument("--size", type=int, default=500, help="V3 sample size label for cache scope")
    score_names_v3_parser.add_argument("--dry-run", action="store_true", help="Print prompts and batch info only")
    score_names_v3_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run cached v3 name-score batches",
    )

    subparsers.add_parser(
        "report-name-scores-combined",
        help="Combine scored sample CSVs and generate a merged report",
    )
    subparsers.add_parser(
        "build-name-full-round1",
        help="Build retained/reused/remaining inputs for full round1 name scoring",
    )
    subparsers.add_parser(
        "finalize-name-full-round1",
        help="Finalize full round1 outputs and generate exclusion / round2 reports",
    )
    subparsers.add_parser(
        "build-name-round2-input",
        help="Build the round2 input table from finalized full round1 results",
    )
    score_full_parser = subparsers.add_parser(
        "score-names-full-round1",
        help="Run or inspect the full round1 name scoring workflow",
    )
    score_full_parser.add_argument("--dry-run", action="store_true", help="Print prompts and batch plan only")
    score_full_parser.add_argument(
        "--max-new-batches",
        type=int,
        default=None,
        help="Maximum number of newly called API batches for this run",
    )
    score_full_parser.add_argument("--status", action="store_true", help="Show current cached progress without calling the API")
    score_full_parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Maximum in-flight full round1 API batches when running in parallel mode",
    )
    score_full_parser.add_argument(
        "--serial",
        action="store_true",
        help="Force serial full round1 execution for debugging or comparison",
    )
    score_full_parser.add_argument(
        "--batch-strategy",
        choices=["sequential", "shuffled", "stratified"],
        default=None,
        help="How to group names into LLM batches",
    )
    score_full_parser.add_argument(
        "--batch-seed",
        type=int,
        default=None,
        help="Random seed used by shuffled/stratified batch grouping",
    )
    score_round2_parser = subparsers.add_parser(
        "score-names-round2",
        help="Run or inspect the round2 name scoring workflow",
    )
    score_round2_parser.add_argument("--dry-run", action="store_true", help="Print prompts and batch plan only")
    score_round2_parser.add_argument(
        "--max-new-batches",
        type=int,
        default=None,
        help="Maximum number of newly called API batches for this run",
    )
    score_round2_parser.add_argument("--status", action="store_true", help="Show current cached progress without calling the API")
    score_round2_parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Maximum in-flight round2 API batches when running in parallel mode",
    )
    score_round2_parser.add_argument(
        "--serial",
        action="store_true",
        help="Force serial round2 execution for debugging or comparison",
    )
    score_round2_parser.add_argument(
        "--batch-strategy",
        choices=["sequential", "shuffled", "stratified"],
        default=None,
        help="How to group names into LLM batches",
    )
    score_round2_parser.add_argument(
        "--batch-seed",
        type=int,
        default=None,
        help="Random seed used by shuffled/stratified batch grouping",
    )
    subparsers.add_parser(
        "finalize-name-round2",
        help="Finalize round2 outputs after all round2 batches are complete",
    )
    subparsers.add_parser(
        "build-commonness-neutral-report",
        help="Build a commonness-neutral supplementary ranking without calling the API",
    )
    subparsers.add_parser(
        "build-name-round2-listwise-input",
        help="Build the anchored listwise Round2 input table",
    )
    listwise_batch_parser = subparsers.add_parser(
        "build-name-round2-listwise-batches",
        help="Build the anchored listwise Round2 batch plan",
    )
    listwise_batch_parser.add_argument("--repeats", type=int, default=2, help="How many times each candidate appears")
    listwise_batch_parser.add_argument(
        "--candidates-per-batch",
        type=int,
        default=15,
        help="Number of real candidates per listwise batch",
    )
    listwise_batch_parser.add_argument(
        "--anchors-per-batch",
        type=int,
        default=5,
        help="Number of anchors per listwise batch",
    )
    listwise_batch_parser.add_argument("--seed", type=int, default=42, help="Random seed for batch planning")
    listwise_score_parser = subparsers.add_parser(
        "score-names-round2-listwise",
        help="Run or inspect the anchored listwise Round2 workflow",
    )
    listwise_score_parser.add_argument("--dry-run", action="store_true", help="Print prompts and batch plan only")
    listwise_score_parser.add_argument(
        "--max-new-batches",
        type=int,
        default=None,
        help="Maximum number of newly called API batches for this run",
    )
    listwise_score_parser.add_argument("--status", action="store_true", help="Show cached progress without calling the API")
    listwise_score_parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Maximum in-flight listwise API batches when running in parallel mode",
    )
    listwise_score_parser.add_argument(
        "--serial",
        action="store_true",
        help="Force serial listwise execution for debugging or comparison",
    )
    subparsers.add_parser(
        "aggregate-name-round2-listwise",
        help="Aggregate anchored listwise Round2 results after all listwise batches are complete",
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

    if args.command == "build-name-sample":
        build_name_score_sample(size=args.size, seed=args.seed)
        return

    if args.command == "score-names-sample":
        score_name_sample(size=args.size, dry_run=args.dry_run, overwrite=args.overwrite)
        return

    if args.command == "build-name-sample-v2":
        build_name_score_sample_v2(size=args.size, seed=args.seed)
        return

    if args.command == "score-names-sample-v2":
        score_name_sample_v2(size=args.size, dry_run=args.dry_run, overwrite=args.overwrite)
        return

    if args.command == "build-name-sample-v3":
        build_name_score_sample_v3(size=args.size, seed=args.seed)
        return

    if args.command == "score-names-sample-v3":
        score_name_sample_v3(size=args.size, dry_run=args.dry_run, overwrite=args.overwrite)
        return

    if args.command == "report-name-scores-combined":
        report_name_scores_combined()
        return

    if args.command == "build-name-full-round1":
        build_name_full_round1()
        return

    if args.command == "finalize-name-full-round1":
        finalize_name_full_round1()
        return

    if args.command == "build-name-round2-input":
        build_name_round2_input()
        return

    if args.command == "score-names-full-round1":
        score_name_full_round1(
            dry_run=args.dry_run,
            max_new_batches=args.max_new_batches,
            status=args.status,
            concurrency=args.concurrency,
            serial=args.serial,
            batch_strategy=args.batch_strategy,
            batch_seed=args.batch_seed,
        )
        return

    if args.command == "score-names-round2":
        score_name_round2(
            dry_run=args.dry_run,
            max_new_batches=args.max_new_batches,
            status=args.status,
            concurrency=args.concurrency,
            serial=args.serial,
            batch_strategy=args.batch_strategy,
            batch_seed=args.batch_seed,
        )
        return

    if args.command == "finalize-name-round2":
        finalize_name_round2()
        return

    if args.command == "build-commonness-neutral-report":
        build_commonness_neutral_report()
        return

    if args.command == "build-name-round2-listwise-input":
        build_name_round2_listwise_input()
        return

    if args.command == "build-name-round2-listwise-batches":
        build_name_round2_listwise_batches(
            repeats=args.repeats,
            candidates_per_batch=args.candidates_per_batch,
            anchors_per_batch=args.anchors_per_batch,
            seed=args.seed,
        )
        return

    if args.command == "score-names-round2-listwise":
        score_name_round2_listwise(
            dry_run=args.dry_run,
            max_new_batches=args.max_new_batches,
            status=args.status,
            concurrency=args.concurrency,
            serial=args.serial,
        )
        return

    if args.command == "aggregate-name-round2-listwise":
        aggregate_name_round2_listwise()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
