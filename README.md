# LN Name Ranker

## English Summary

`LN Name Ranker` is a multi-stage pipeline for generating, filtering, scoring, and excluding Chinese two-character `LN` name candidates for game-style character display names.

It is designed for cases where:

- the target name is likely a two-character Chinese display name,
- the known initials are `L` + `N`,
- you want broad candidate coverage instead of only a few hand-picked guesses,
- and you also want systematic exclusion of implausible, awkward, overly plain, or stylistically weak names.

The pipeline includes:

1. raw candidate generation,
2. single-character LLM pre-filtering,
3. deterministic rule filtering,
4. name-level sample validation,
5. Full Round1 scoring,
6. Round2 reranking,
7. and a commonness-neutral supplementary ranking for classic but common translation-style names.

Important:

- This repo contains the code and pipeline logic.
- It does not contain `outputs/` by default, because generated outputs are ignored by Git.
- To reproduce the results, you need to run the pipeline locally.
- All ranking outputs are LLM-based plausibility judgments, not official name confirmations.

## Latest Local Snapshot

- Full Round1 total scored: `31209`
- Full Round1 excluded: `23156`
- Round2 candidates: `1521`
- Round2 shortlist: `175`
- Commonness-neutral shortlist: `152`

See also:

- `RUN_SUMMARY.md`
- `outputs/scored/ln_name_round2_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/reports/name_round2_report.md`
- `outputs/reports/commonness_neutral_report.md`

## Anchored Listwise Round2

This repo also includes an independent `Anchored Listwise Round2` mode.

Key properties:

- it does not overwrite the existing pointwise Round2 pipeline or outputs
- it uses `15` real candidates + `5` anchors per batch by default
- each real candidate appears `2` times by default
- the prompt only exposes `name`, `is_anchor`, and `anchor_type`
- Round1 scores / Round1 tiers are kept in local CSV/meta files for planning and analysis, but are not exposed to the LLM prompt
- it is intended to reduce pointwise batch effects by forcing relative comparisons

Recommended setup commands:

```bash
python -m src.main build-name-round2-listwise-input
python -m src.main build-name-round2-listwise-batches --repeats 2 --candidates-per-batch 15 --anchors-per-batch 5 --seed 42
python -m src.main score-names-round2-listwise --dry-run --concurrency 5 --max-new-batches 5
python -m src.main score-names-round2-listwise --status
```

Then the user can manually run real listwise API batches:

```bash
python -m src.main score-names-round2-listwise --concurrency 5 --max-new-batches 50
python -m src.main score-names-round2-listwise --status
```

Repeat until:

```text
remaining batch: 0
```

Then hand the workspace back to Codex for aggregation:

```bash
python -m src.main aggregate-name-round2-listwise
```

Notes:

- This is a new mode and does not replace pointwise Round2.
- In setup phases, Codex should only run `--dry-run` or `--status`, not real API calls.
- Resume is supported through per-batch JSON cache files.
- Do not use `--overwrite`.
- Do not re-run Full Round1 just for this mode.
- Anchored listwise is a relative ranking tool, not an official answer.
- The prompt is designed not to expose Round1 scores, tiers, or prior ranking signals.
- Expected API call count is roughly `ceil(candidate_count * repeats / candidates_per_batch)` and changes if manual include names are added.

`LN Name Ranker` 是一个面向中文二字角色显示名候选挖掘的多阶段流水线。

它的目标不是直接“猜官方答案”，而是系统性地：

1. 生成所有 `L` + `N` 拼音首字母对应的中文二字候选。
2. 通过单字预筛和规则过滤排除明显不合适的名字。
3. 通过名字级 LLM 评分对 retained 候选继续排序和排除。
4. 导出更适合人工复核的 shortlist、rejected 表和补充榜单。

这里的“名字”不是狭义的真实姓名，而是中文游戏角色显示名，可能包括：

- 中国式二字名
- 外国风格中文译名
- 偶像艺名、舞台名或代号
- 二次元、近未来、幻想风格角色名

## What This Repo Contains

仓库里包含：

- 完整源码
- prompt 构造逻辑
- JSON 校验逻辑
- Full Round1 / Round2 scorer
- finalize / report 工具链
- 手动 override 输入文件

仓库里默认不包含：

- `outputs/` 下的大量中间结果和最终结果
- `.env`
- DeepSeek API key

原因是 `outputs/` 被 `.gitignore` 忽略，属于本地生成物。

这意味着：

- 你在 GitHub 网页上看到的结果文件路径，大概率默认并不存在于仓库中。
- 如果你想复现结果，需要按 README 里的步骤在本地重新生成。
- 如果你想分享作者本地已经生成的结果，建议单独作为 release asset、压缩包或数据快照发布，而不是依赖仓库正文。

## What Problem It Solves

这个项目适合这样的任务：

- 已知目标中文名大概率是二字名
- 已知拼音首字母缩写是 `LN`
- 希望尽量系统地保留“所有可能名字”，而不是只挑几个看起来最顺眼的候选
- 希望同时排除明显不可能、土味、怪异、读音不顺或角色感不足的名字

它不适合被理解为：

- 官方名称预测器
- 真值判定器
- 可以证明名字“真实存在/不存在”的工具

## Pipeline Overview

完整流程分为 7 层：

1. `generate`
作用：从 `data/common_chars.txt` 中生成所有 `L` / `N` 开头的字符组合与原始候选名。

2. `bootstrap-char-filter`
作用：对参与组合的单字做 LLM 预筛，区分 `good` / `soft_penalty` / `stop` / `uncertain`。

3. `review-char-filter`
作用：汇总单字预筛结果，并结合 manual override 给出复核与救回视图。

4. `rule-filter --use-llm-char-filter`
作用：基于单字分类和规则，对原始二字候选做第一轮大规模 deterministic 过滤。

5. 名字级 sample
作用：先用小样本验证名字级 prompt、JSON 解析、缓存、报告链路是否可靠。

6. Full Round1
作用：对 retained 候选做名字级全量第一轮评分和大规模排除。

7. Round2 + commonness-neutral
作用：对 Round1 高潜候选做更严格的二轮精排，再补充一套“不惩罚常见经典译名”的替代排序，方便人工复核。

## Repository Layout

```text
ln_name_ranker/
├─ data/
│  ├─ common_chars.txt
│  ├─ manual_good_chars.txt
│  ├─ manual_soft_penalty_chars.txt
│  └─ manual_stop_chars.txt
├─ scripts/
│  └─ test_char_filter_validation.py
├─ src/
│  ├─ main.py
│  ├─ llm_char_filter.py
│  ├─ review_char_filter.py
│  ├─ rule_filter.py
│  ├─ name_scorer.py
│  ├─ full_round1.py
│  ├─ round2_scorer.py
│  ├─ finalize_full_round1.py
│  ├─ finalize_round2.py
│  └─ commonness_neutral_review.py
├─ outputs/                    # 本地生成物，默认不提交到 Git
├─ .env.example
├─ requirements.txt
└─ README.md
```

## Environment

- Python 3.10+

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## Configuration

复制 `.env.example` 为 `.env`，再按需填写：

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

说明：

- `generate` 不依赖 `DEEPSEEK_API_KEY`
- 只有真实调用 DeepSeek 时才会使用 API key
- Full Round1 和 Round2 支持并发、缓存、resume
- 建议先从较低并发开始，遇到 `429` 时降低并发

## Reproduction Modes

建议把复现分成三种模式理解：

### 1. Code-only sanity check

适合第一次 clone 仓库，只想确认代码和 CLI 能跑通，不想立刻调用 API。

可执行：

```bash
python -m src.main generate
python -m src.main bootstrap-char-filter --dry-run --sample 20
python -m compileall src
```

### 2. Stage-by-stage reproduction

适合从零复现整个流程，并在每个阶段观察输出是否合理。

这是最推荐的复现方式。

### 3. Full reproduction

适合你已经确认 prompt、缓存和并发设置可接受，并愿意承担完整 API 调用成本。

## Reproduce From Scratch

下面是推荐的完整复现顺序。

### Step 1: Generate raw candidates

```bash
python -m src.main generate
```

生成结果会写到：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

### Step 2: Run single-char LLM bootstrap

先做 dry-run：

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
```

再做一个极小 sample：

```bash
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
```

确认 prompt / JSON 校验正常后，再做 full：

```bash
python -m src.main bootstrap-char-filter --full
```

这一步会生成单字级结果，例如：

- `outputs/filtered/llm_char_scores.csv`
- `outputs/filtered/good_chars.csv`
- `outputs/filtered/soft_penalty_chars.csv`
- `outputs/filtered/stop_chars.csv`

### Step 3: Review char filter and apply rule filter

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

这一步会生成：

- `outputs/reports/rule_filter_report.md`
- `outputs/filtered/ln_candidates_rule_filtered.csv`

如果你修改了：

- `data/manual_good_chars.txt`
- `data/manual_soft_penalty_chars.txt`
- `data/manual_stop_chars.txt`

需要重新执行这一步。

### Step 4: Validate name-level scoring with samples

基础 sample：

```bash
python -m src.main build-name-sample --size 120 --seed 42
python -m src.main score-names-sample --size 120 --dry-run
python -m src.main score-names-sample --size 120
```

sample v2：

```bash
python -m src.main build-name-sample-v2 --size 240 --seed 42
python -m src.main score-names-sample-v2 --size 240 --dry-run
python -m src.main score-names-sample-v2 --size 240
```

sample v3：

```bash
python -m src.main build-name-sample-v3 --size 500 --seed 42
python -m src.main score-names-sample-v3 --size 500 --dry-run
python -m src.main score-names-sample-v3 --size 500
```

合并 sample 报告：

```bash
python -m src.main report-name-scores-combined
```

这一步的目标不是全量评分，而是确认：

- prompt 是否稳定
- JSON 是否可解析
- 字段校验是否正常
- batch cache 是否可靠
- 报告是否可读

### Step 5: Build and run Full Round1

先构建 full 输入：

```bash
python -m src.main build-name-full-round1
```

先看 dry-run：

```bash
python -m src.main score-names-full-round1 --dry-run --batch-strategy stratified --batch-seed 42
```

推荐分段执行，不要一上来无上限全跑：

```bash
python -m src.main score-names-full-round1 --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 100
python -m src.main score-names-full-round1 --status
```

直到 `status` 显示剩余 batch 为 0，再 finalize：

```bash
python -m src.main finalize-name-full-round1
```

这一步的重要产物：

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_full_round1_ranked.csv`
- `outputs/scored/ln_name_high_potential_full_round1.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

### Step 6: Build and run Round2

构建 Round2 输入：

```bash
python -m src.main build-name-round2-input
```

先看 dry-run / status：

```bash
python -m src.main score-names-round2 --dry-run --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 5
python -m src.main score-names-round2 --status
```

再分段执行真实 API：

```bash
python -m src.main score-names-round2 --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 20
python -m src.main score-names-round2 --status
```

直到：

```text
remaining batch: 0
```

然后 finalize：

```bash
python -m src.main finalize-name-round2
```

这一步的重要产物：

- `outputs/scored/ln_name_scores_round2.csv`
- `outputs/scored/ln_name_round2_ranked.csv`
- `outputs/scored/ln_name_round2_shortlist.csv`
- `outputs/scored/ln_name_round2_rejected.csv`
- `outputs/reports/name_round2_report.md`

### Step 7: Build commonness-neutral supplementary ranking

```bash
python -m src.main build-commonness-neutral-report
```

这个命令：

- 不调用 API
- 不修改原始 Round2 分数
- 生成不考虑 commonness / ordinary-name 惩罚的替代排序
- 适合补回像 `露娜`、`莉娜` 这类经典但常见的名字

产物：

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

## If You Already Have Local Outputs

如果你不是从零复现，而是已经在本地跑过大部分流程，推荐阅读顺序是：

1. `outputs/scored/ln_name_round2_shortlist.csv`
2. `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
3. `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
4. `outputs/reports/name_round2_report.md`
5. `outputs/reports/commonness_neutral_report.md`

其中：

- `round2_shortlist` 是更严格的主榜
- `commonness_neutral_shortlist` 用于补回可能因“常见名惩罚”被压低的经典译名
- `classic_names` 适合集中看自然、经典、译名感较强的名字

## Important Result Files

如果你只想知道“最重要的结果在哪”，先看这几类文件。

### Round2 final outputs

- `outputs/scored/ln_name_round2_ranked.csv`
  作用：Round2 总排序表。

- `outputs/scored/ln_name_round2_shortlist.csv`
  作用：更严格的高潜 shortlist。

- `outputs/scored/ln_name_round2_rejected.csv`
  作用：Round2 明确排除表。

- `outputs/reports/name_round2_report.md`
  作用：Round2 汇总报告。

### Commonness-neutral supplementary outputs

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
  作用：不考虑 commonness / ordinary-name 惩罚的补充排序。

- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
  作用：更偏“经典译名友好”的补充 shortlist。

- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
  作用：适合专门人工复核经典译名风格候选。

- `outputs/reports/commonness_neutral_report.md`
  作用：commonness-neutral 汇总报告。

### Full Round1 outputs

- `outputs/scored/ln_name_scores_full_round1.csv`
  作用：Full Round1 合并后的完整评分表。

- `outputs/scored/ln_name_excluded_full_round1.csv`
  作用：第一轮已排除候选。

- `outputs/scored/ln_name_round2_candidates.csv`
  作用：进入 Round2 的候选池。

## Manual Review Guide

人工复核时，建议每个名字至少判断这些问题：

- 它像不像游戏里会正式采用的角色显示名
- 它是“自然经典”，还是“太普通没辨识度”
- 它更像角色名，还是更像现实路人名
- 是否有土味、搞笑感、奇怪感或负面联想
- 字形是否好看，读音是否顺口
- 如果它很常见，这种“常见”是减分，还是反而说明它像成熟译名

建议给每个名字人工打一个标签：

- `strong_keep`
- `keep`
- `manual_maybe`
- `drop`

尤其建议优先复核：

- 被 `rescued_by_commonness_neutral` 救回的名字
- 带 `manual_check_needed` 的名字
- 带 `rare_char_risk` 的名字
- 你主观上觉得“太常见但不能轻易排除”的经典译名
- 排名高但你一眼觉得不自然的名字

## Caching, Resume, and Cost Control

- 不要使用 `--overwrite`，除非你明确知道自己在做什么
- Full Round1 和 Round2 支持批次缓存和断点续跑
- 已成功完成的 batch 会被复用，不应重复调用 API
- 建议先从 `--concurrency 3` 或 `5` 开始
- 如果出现 `429`，应降低并发或缩小单次 `--max-new-batches`
- 在大规模运行前，优先先做 dry-run 和小批量 smoke test

## Suggested README Add-ons For Public Release

如果你准备把这个项目正式开源，除了当前 README，我还建议补这些内容：

- `LICENSE`
- 一个不含敏感信息的结果快照或 release asset
- 一份 `CHANGELOG.md` 或 “latest local run summary”
- 一份更适合非中文读者的英文简介

这些不是项目运行必须项，但会显著提高 GitHub 可读性。

## Limitations

- 所有名字级结果都只是 LLM 对中文角色显示名语感的判断
- 结果不能代表官方名称
- 结果也不能证明候选真实存在或不存在
- `commonness-neutral` 只是辅助人工复核的补充榜，不应机械替代原始 Round2 榜单
