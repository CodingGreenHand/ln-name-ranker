# LN Name Ranker

## English Summary

`LN Name Ranker` is a multi-stage pipeline for generating, filtering, scoring, and reranking Chinese two-character `LN` name candidates for game-style character display names.

The project is designed for cases where:

- the target display name is likely two Chinese characters,
- the known initials are `L` + `N`,
- you want broad candidate coverage instead of only a few hand-picked guesses,
- and you also want a systematic way to exclude implausible, awkward, weak, or overly risky names.

The current recommended workflow is:

1. generate all raw `L` + `N` two-character candidates,
2. run single-character LLM prefiltering,
3. apply deterministic rule filtering with manual overrides,
4. run Full Round1 name-level scoring,
5. run Anchored Listwise Round2,
6. aggregate to the current `v2` listwise outputs.

Important:

- The recommended Round2 path is now `Anchored Listwise Round2 + v2 aggregation`.
- The older pointwise Round2 pipeline still exists in the repo for historical comparison, but it is no longer the recommended main path.
- The `commonness-neutral` ranking belongs to the legacy pointwise / v1 family, not to the current Round2 v2 workflow.
- All ranking outputs are LLM-based plausibility judgments, not official name confirmations.
- `outputs/` is ignored by Git, so reproducing the results requires running the pipeline locally.

## Quick Start

If you want the current recommended end-to-end path, use this sequence:

```bash
python -m src.main generate
python -m src.main bootstrap-char-filter --full
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
python -m src.main build-name-full-round1
python -m src.main score-names-full-round1 --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 100
python -m src.main score-names-full-round1 --status
python -m src.main finalize-name-full-round1
python -m src.main build-name-round2-listwise-input
python -m src.main build-name-round2-listwise-batches --repeats 2 --candidates-per-batch 15 --anchors-per-batch 5 --seed 42
python -m src.main score-names-round2-listwise --concurrency 5 --max-new-batches 50
python -m src.main score-names-round2-listwise --status
python -m src.main aggregate-name-round2-listwise
```

Notes:

- The API-scoring commands usually need to be repeated multiple times.
- Always check `--status` between long runs.
- Do not assume a single command will finish the whole full run.

## What This Project Does

This project does not try to directly "guess the official answer."

Instead, it aims to:

1. preserve as many plausible `LN` candidates as possible,
2. systematically remove obviously implausible names,
3. surface a smaller, more reviewable set of strong, borderline, weak, and rejected candidates,
4. support human review with multiple ranking views instead of a single hard cutoff.

Here, "name" means a Chinese game-style character display name. That may include:

- Sino-style two-character names,
- Chinese transliterations of foreign-style names,
- idol or stage names,
- anime / futuristic / fantasy-flavored display names.

## Current Recommended Workflow

The current recommended pipeline is:

1. Full Round1
2. Anchored Listwise Round2
3. v2 listwise aggregation

The old pointwise Round2 pipeline is kept for:

- historical reproducibility,
- method comparison,
- reading old reports and outputs.

It is not the recommended main path for new runs.

## Method Comparison

The repository currently contains two different Round2 approaches.

### Legacy pointwise Round2

Characteristics:

- scores each name more independently,
- is simpler to understand,
- is still useful for historical reproducibility,
- can be affected more strongly by batch composition effects.

Related supplementary post-processing:

- `commonness-neutral` belongs to this legacy / v1 family of outputs,
- it should be read as a supplement to pointwise Round2-style review,
- it is not part of the current listwise v2 Round2 path.

Typical use cases:

- reproducing earlier project results,
- comparing old and new ranking behavior,
- reading older reports already generated with the pointwise path.

### Current Anchored Listwise Round2 + v2 aggregation

Characteristics:

- evaluates names in relative groups instead of only isolated batches,
- uses anchors to provide a more stable frame of reference,
- avoids exposing Round1 scores directly to the Round2 prompt,
- is better aligned with the current goal of reducing batch effects,
- produces a richer review structure through `shortlist`, `maybe`, `weak`, and `rejected`.

Why it is now recommended:

- it is more robust against local batch distortion,
- it gives more useful intermediate review pools,
- it better supports manual comparison across near-miss candidates,
- it matches the current project direction and latest local outputs.

## Latest Local Snapshot

These numbers describe the current local workspace, not files that are guaranteed to be present in a fresh clone:

- Full Round1 total scored: `31209`
- Round2 candidates: `5829`
- Round2 listwise ranked v2: `5831`
- Round2 listwise shortlist v2: `433`
- Round2 listwise maybe v2: `1664`
- Round2 listwise weak v2: `1228`
- Round2 listwise rejected v2: `2506`
- Legacy commonness-neutral shortlist: `152`

Why `5831 > 5829`:

- the listwise input stage supports `data/manual_round2_listwise_include.txt`,
- so a small number of manually watched names may be added on top of the ordinary Round2 candidate pool.

## Repository Layout

```text
ln_name_ranker/
├─ data/
│  ├─ common_chars.txt
│  ├─ manual_good_chars.txt
│  ├─ manual_soft_penalty_chars.txt
│  ├─ manual_stop_chars.txt
│  └─ manual_round2_listwise_include.txt
├─ outputs/                           # local generated artifacts, ignored by Git
├─ scripts/
├─ src/
│  ├─ main.py
│  ├─ llm_char_filter.py
│  ├─ review_char_filter.py
│  ├─ rule_filter.py
│  ├─ name_scorer.py
│  ├─ full_round1.py
│  ├─ finalize_full_round1.py
│  ├─ round2_scorer.py                # legacy pointwise Round2
│  ├─ finalize_round2.py              # legacy pointwise Round2 finalize
│  ├─ round2_listwise_scorer.py       # current recommended Round2
│  ├─ round2_listwise_prompts.py
│  ├─ round2_listwise_validation.py
│  ├─ round2_listwise_aggregate.py    # current recommended v2 aggregation
│  └─ commonness_neutral_review.py
├─ .env.example
├─ LICENSE
├─ README.md
├─ requirements.txt
└─ RUN_SUMMARY.md
```

## Environment Setup

Requirements:

- Python 3.10+

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Copy the example environment file:

```bash
copy .env.example .env
```

Current `.env.example` fields:

```env
DEEPSEEK_API_KEY=replace_me
DEEPSEEK_MODEL=deepseek-v4-flash
BATCH_SIZE=50
MAX_RETRIES=3
REQUEST_SLEEP_SECONDS=0.5
FULL_ROUND1_CONCURRENCY=3
FULL_ROUND1_MAX_RETRIES=5
FULL_ROUND1_RETRY_BASE_SECONDS=2
FULL_ROUND1_RETRY_MAX_SECONDS=60
FULL_ROUND1_REQUEST_JITTER_SECONDS=0.5
```

Notes:

- Commands that do not call the API do not require `DEEPSEEK_API_KEY`.
- Real scoring commands use your local `.env`.
- Start with low concurrency such as `3` or `5`.
- If you hit `429`, lower concurrency or reduce `--max-new-batches`.

## Stage 1: Raw Candidate Generation

```bash
python -m src.main generate
```

Outputs:

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

## Stage 2: Single-Character LLM Prefilter

Recommended order:

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
python -m src.main bootstrap-char-filter --full
```

Typical outputs:

- `outputs/filtered/llm_char_scores.csv`
- `outputs/filtered/good_chars.csv`
- `outputs/filtered/soft_penalty_chars.csv`
- `outputs/filtered/stop_chars.csv`

## Stage 3: Review and Rule Filter

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

This stage applies:

- `data/manual_good_chars.txt`
- `data/manual_soft_penalty_chars.txt`
- `data/manual_stop_chars.txt`

If you change those manual override files, rerun this stage.

Key outputs:

- `outputs/filtered/ln_candidates_rule_filtered.csv`
- `outputs/reports/rule_filter_report.md`

## Stage 4: Optional Name-Level Sample Validation

If you are modifying prompts, batching, or validation logic, sample runs are still useful.

Sample 120:

```bash
python -m src.main build-name-sample --size 120 --seed 42
python -m src.main score-names-sample --size 120 --dry-run
python -m src.main score-names-sample --size 120
```

Sample v2 240:

```bash
python -m src.main build-name-sample-v2 --size 240 --seed 42
python -m src.main score-names-sample-v2 --size 240 --dry-run
python -m src.main score-names-sample-v2 --size 240
```

Sample v3 500:

```bash
python -m src.main build-name-sample-v3 --size 500 --seed 42
python -m src.main score-names-sample-v3 --size 500 --dry-run
python -m src.main score-names-sample-v3 --size 500
python -m src.main report-name-scores-combined
```

## Stage 5: Full Round1

Build inputs:

```bash
python -m src.main build-name-full-round1
```

Recommended dry-run:

```bash
python -m src.main score-names-full-round1 --dry-run --batch-strategy stratified --batch-seed 42
```

Recommended real run pattern:

```bash
python -m src.main score-names-full-round1 --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 100
python -m src.main score-names-full-round1 --status
```

Repeat until `remaining batch: 0`, then finalize:

```bash
python -m src.main finalize-name-full-round1
```

Key outputs:

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_full_round1_ranked.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

## Stage 6: Anchored Listwise Round2

This is the current recommended Round2 path.

Core properties:

- each batch uses `15` real candidates + `5` anchors by default,
- each real candidate appears `2` times by default,
- the prompt does not expose Round1 scores, Round1 tiers, or Round1 ranks,
- the method is designed to reduce pointwise batch effects by forcing relative comparison,
- it supports cache, resume, dry-run, status, and parallel API calls.

### Build listwise input

```bash
python -m src.main build-name-round2-listwise-input
```

Inputs:

- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/scored/ln_name_scores_full_round1.csv`

Outputs:

- `outputs/filtered/ln_name_round2_listwise_input.csv`
- `outputs/filtered/ln_name_round2_listwise_meta.json`

Manual include file:

- `data/manual_round2_listwise_include.txt`

That file is used to force in manually watched names even if they are not in the ordinary Round2 candidate set.

### Build the listwise batch plan

```bash
python -m src.main build-name-round2-listwise-batches --repeats 2 --candidates-per-batch 15 --anchors-per-batch 5 --seed 42
```

Outputs:

- `outputs/filtered/ln_name_round2_listwise_batch_plan.csv`
- `outputs/filtered/ln_name_round2_listwise_batch_meta.json`
- `outputs/filtered/ln_name_round2_listwise_anchors.csv`

### Dry-run and status

```bash
python -m src.main score-names-round2-listwise --dry-run --concurrency 5 --max-new-batches 5
python -m src.main score-names-round2-listwise --status
```

Dry-run checks:

- prompt leakage of Round1 signals,
- batch-plan integrity,
- expected batch counts,
- cache directory and suggested commands.

### Real listwise API runs

Recommended pattern:

```bash
python -m src.main score-names-round2-listwise --concurrency 5 --max-new-batches 50
python -m src.main score-names-round2-listwise --status
```

Repeat until:

```text
remaining batch: 0
```

Notes:

- Resume is supported.
- Finished batches are reused.
- Avoid unbounded high-concurrency runs.
- Do not try to bypass account-level limits with multiple keys.

## Stage 7: Aggregate to the Current v2 Outputs

```bash
python -m src.main aggregate-name-round2-listwise
```

This generates the current recommended Round2 results:

- `outputs/scored/ln_name_round2_listwise_aggregated_v2.csv`
- `outputs/scored/ln_name_round2_listwise_ranked_v2.csv`
- `outputs/scored/ln_name_round2_listwise_shortlist_v2.csv`
- `outputs/scored/ln_name_round2_listwise_maybe_v2.csv`
- `outputs/scored/ln_name_round2_listwise_weak_v2.csv`
- `outputs/scored/ln_name_round2_listwise_rejected_v2.csv`
- `outputs/reports/name_round2_listwise_report_v2.md`

These are the most important Round2 outputs in the current project state.

## Legacy Supplement: Commonness-Neutral Ranking

This step does not call the API. It is a deterministic post-processing layer built on the older pointwise Round2-style outputs.

Its status should be treated consistently with the legacy / v1 pipeline:

- it is not part of Round2 v2,
- it is not part of the current recommended listwise main path,
- it remains useful as a legacy supplementary review table.

Use it when:

- you want a friendlier view for classic and common translation-style names,
- you suspect some natural names were pushed down for being too ordinary,
- you want an additional legacy manual-review table instead of replacing the main listwise v2 ranking.

Prerequisite:

- you should already have the legacy pointwise Round2 outputs such as `ln_name_scores_round2.csv` and `ln_name_round2_ranked.csv`.

Run:

```bash
python -m src.main build-commonness-neutral-report
```

Outputs:

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

## Most Important Result Files

If you only want to inspect the key outputs, start here.

### Full Round1

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

### Current recommended Round2 outputs

- `outputs/scored/ln_name_round2_listwise_ranked_v2.csv`
- `outputs/scored/ln_name_round2_listwise_shortlist_v2.csv`
- `outputs/scored/ln_name_round2_listwise_maybe_v2.csv`
- `outputs/scored/ln_name_round2_listwise_weak_v2.csv`
- `outputs/scored/ln_name_round2_listwise_rejected_v2.csv`
- `outputs/reports/name_round2_listwise_report_v2.md`

### Legacy supplementary outputs

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

## Manual Review Suggestions

For human review, start with:

1. `shortlist_v2`
2. the top `100-300` rows of `maybe_v2`

If you also want the legacy pointwise-style supplementary view, then additionally inspect:

1. `ln_name_commonness_neutral_shortlist.csv`
2. `ln_name_commonness_neutral_classic_names.csv`

Useful review questions:

- Does the name feel like a formal game character display name?
- Is it naturally good, or just very ordinary?
- Does it feel like a character name or a random real-world name?
- Is there awkwardness, weirdness, negative tone, or poor phonetic flow?
- If it is common, does that hurt it, or does it instead make it feel like a mature established translation?

Suggested human labels:

- `strong_keep`
- `keep`
- `manual_maybe`
- `drop`

## Caching, Resume, and Cost Control

- Do not use `--overwrite` casually.
- Full Round1 and Listwise Round2 both support per-batch caching.
- Interrupted runs can be resumed.
- Successful batches should not be rescored.
- Run dry-runs and small smoke tests before large live runs.
- If you hit `429`, lower concurrency or reduce `--max-new-batches`.

## Legacy Pointwise Round2

The repo still contains the older pointwise Round2 commands:

- `python -m src.main build-name-round2-input`
- `python -m src.main score-names-round2 ...`
- `python -m src.main finalize-name-round2`
- `python -m src.main build-commonness-neutral-report`

Those commands are retained for:

- historical reproducibility,
- comparison against newer methods,
- reading old reports and older result files.

They are not the recommended main path anymore.

## Public Release Notes

For a public GitHub release, it is helpful to provide:

- `README.md`
- `LICENSE`
- `RUN_SUMMARY.md`
- optionally a separately shared results snapshot or release asset

The current repo already includes:

- `LICENSE`
- `RUN_SUMMARY.md`

## Limitations

- All name-level outputs are LLM-based judgments about plausibility and style.
- The outputs do not represent any official source.
- The outputs do not prove that a candidate truly exists or does not exist.
- Listwise v2 is a relative ranking tool, not a fact verifier.
- The commonness-neutral ranking is a legacy supplementary manual-review aid, not part of the current Round2 v2 main path.
