# Run Summary

Last updated: `2026-06-06`

## Status

This repository now treats the following as the current recommended main path:

1. Full Round1
2. Anchored Listwise Round2
3. v2 listwise aggregation

The older pointwise Round2 pipeline is still present in the codebase for historical comparison, but it is no longer the recommended default workflow.

`commonness-neutral` should be treated as a legacy supplementary artifact tied to the older pointwise / v1 family, not as part of the current listwise v2 Round2 path.

## Current Local Snapshot

- Full Round1 total scored: `31209`
- Round2 candidates: `5829`
- Round2 listwise ranked v2: `5831`
- Round2 listwise shortlist v2: `433`
- Round2 listwise maybe v2: `1664`
- Round2 listwise weak v2: `1228`
- Round2 listwise rejected v2: `2506`
- Legacy commonness-neutral shortlist: `152`

Why `5831 > 5829`:

- `manual_round2_listwise_include.txt` can add a small number of manually watched names into the listwise input.

## Most Important Outputs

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

## Recommended Reading Order

If you already have local outputs and want the fastest review path:

1. `outputs/scored/ln_name_round2_listwise_shortlist_v2.csv`
2. `outputs/scored/ln_name_round2_listwise_maybe_v2.csv`
3. `outputs/reports/name_round2_listwise_report_v2.md`

If you additionally want the legacy pointwise-style supplementary view:

1. `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
2. `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
3. `outputs/reports/commonness_neutral_report.md`

## Notes for GitHub Readers

- `outputs/` is ignored by Git and is not included in the repository by default.
- To inspect actual generated results, you need either:
  - a local run of the pipeline, or
  - a separately shared snapshot / release asset.
- All rankings are LLM-based plausibility judgments for Chinese game-style display names.
- They do not represent official naming data.
