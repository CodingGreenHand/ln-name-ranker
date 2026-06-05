# Run Summary

Last updated: `2026-06-05`

## Snapshot

This repository implements a multi-stage pipeline for generating, filtering, ranking, and excluding Chinese two-character `LN` name candidates for game-style character display names.

Current local pipeline status:

- Full Round1 finalized
- Round2 finalized
- Commonness-neutral supplementary ranking generated

## Latest Counts

- Full Round1 total scored: `31209`
- Full Round1 excluded: `23156`
- Full Round1 high potential: `416`
- Round2 candidates: `1521`
- Round2 total scored: `1521`
- Round2 shortlist: `175`
- Round2 rejected: `412`
- Commonness-neutral ranked: `1521`
- Commonness-neutral shortlist: `152`
- Commonness-neutral classic-name table: `177`

## Most Important Local Outputs

Primary review files:

- `outputs/scored/ln_name_round2_ranked.csv`
- `outputs/scored/ln_name_round2_shortlist.csv`
- `outputs/scored/ln_name_round2_rejected.csv`
- `outputs/reports/name_round2_report.md`

Commonness-neutral supplementary files:

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

Full Round1 reference files:

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

## Notes For GitHub Readers

- `outputs/` is ignored by Git and is not included in the repository by default.
- If you want to inspect the actual generated results, you need either:
  - a local run of the pipeline, or
  - a separately shared snapshot / release asset.
- The rankings are LLM-based plausibility judgments for Chinese game-style display names. They do not represent any official naming source.
