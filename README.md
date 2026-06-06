# LN Name Ranker

## English Summary

`LN Name Ranker` is a multi-stage pipeline for generating, filtering, scoring, and reranking Chinese two-character `LN` name candidates for game-style character display names.

Current recommended workflow:

1. generate all raw `L` + `N` two-character candidates,
2. run single-character LLM prefiltering,
3. apply deterministic rule filtering with manual overrides,
4. run Full Round1 name-level scoring,
5. run the new Anchored Listwise Round2 pipeline,
6. aggregate to `v2` listwise rankings,
7. optionally build a commonness-neutral supplementary ranking for classic but common translation-style names.

Important:

- The current recommended Round2 path is `Anchored Listwise Round2 + v2 aggregation`.
- The older pointwise Round2 pipeline is still in the repo for reference, but is no longer the recommended main path.
- All results are LLM-based plausibility / ranking judgments, not official name confirmations.
- `outputs/` is ignored by Git, so reproducing results requires running the pipeline locally.

## 项目定位

这个项目用于系统性挖掘和排除 `LN` 缩写可能对应的中文二字角色显示名。

这里的“名字”不是狭义真实姓名，而是中文游戏角色显示名，可能包括：

- 中国式二字名
- 外国风格中文译名
- 偶像艺名、舞台名、代号
- 二次元、近未来、幻想风格角色名

项目目标不是“猜官方答案”，而是：

1. 尽量完整地保留可能候选。
2. 系统性排除明显不可能、读感差、风格弱、风险高的名字。
3. 给人工复核提供更小、更可读的 shortlist / maybe / weak / rejected 名单。

## 当前推荐结论

截至当前本地工作区，推荐把以下流程视为主线：

1. `Full Round1`
2. `Anchored Listwise Round2`
3. `v2 listwise aggregation`
4. `commonness-neutral supplementary ranking`

不再推荐把旧的 pointwise `score-names-round2` / `finalize-name-round2` 作为主要终盘流程。

旧 pointwise Round2 仍然保留在仓库中，原因是：

- 便于对比不同方法
- 便于复现实验历史
- 便于理解本项目是如何逐步演进到 listwise v2 的

但如果你今天第一次复现项目，请优先走本文档中的 `Anchored Listwise Round2` 主线。

## Latest Local Snapshot

以下数字是当前工作区的本地快照，不代表仓库克隆后默认自带这些结果：

- Full Round1 total scored: `31209`
- Round2 candidates: `5829`
- Round2 listwise ranked v2: `5831`
- Round2 listwise shortlist v2: `433`
- Round2 listwise maybe v2: `1664`
- Round2 listwise weak v2: `1228`
- Round2 listwise rejected v2: `2506`
- Commonness-neutral shortlist: `152`

说明：

- `5831 > 5829` 是因为 listwise 输入阶段支持 `manual_round2_listwise_include.txt`，会把少量人工关注候选额外并入。
- 这些结果文件通常只存在于作者本地 `outputs/` 中，不默认随 Git 提交。

## 仓库中有什么

仓库包含：

- 完整源码
- prompt 构造逻辑
- JSON 校验逻辑
- Full Round1 scorer
- Anchored Listwise Round2 scorer
- listwise v2 聚合器
- commonness-neutral 后处理
- 手工 override / 手工 include 文件

仓库默认不包含：

- 本地 `outputs/` 结果产物
- `.env` 中的私有配置
- DeepSeek API key

## Repository Layout

```text
ln_name_ranker/
├─ data/
│  ├─ common_chars.txt
│  ├─ manual_good_chars.txt
│  ├─ manual_soft_penalty_chars.txt
│  ├─ manual_stop_chars.txt
│  └─ manual_round2_listwise_include.txt
├─ outputs/                           # 本地生成物，默认被 Git 忽略
├─ scripts/
├─ src/
│  ├─ main.py
│  ├─ llm_char_filter.py
│  ├─ review_char_filter.py
│  ├─ rule_filter.py
│  ├─ name_scorer.py
│  ├─ full_round1.py
│  ├─ finalize_full_round1.py
│  ├─ round2_scorer.py                # 旧 pointwise Round2
│  ├─ finalize_round2.py              # 旧 pointwise Round2 finalize
│  ├─ round2_listwise_scorer.py       # 当前推荐 Round2
│  ├─ round2_listwise_prompts.py
│  ├─ round2_listwise_validation.py
│  ├─ round2_listwise_aggregate.py    # 当前推荐 v2 聚合
│  └─ commonness_neutral_review.py
├─ .env.example
├─ LICENSE
├─ README.md
├─ requirements.txt
└─ RUN_SUMMARY.md
```

## 环境准备

需要：

- Python 3.10+

安装依赖：

```bash
python -m pip install -r requirements.txt
```

复制环境文件：

```bash
copy .env.example .env
```

`.env.example` 当前字段：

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

- 不调用 API 的命令不依赖 `DEEPSEEK_API_KEY`
- 所有真实评分命令都会使用你的本地 `.env`
- 并发建议从 `3` 或 `5` 开始
- 遇到 `429` 应降低并发或缩小 `--max-new-batches`

## 当前推荐主流程

### 1. 生成原始候选

```bash
python -m src.main generate
```

输出：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

### 2. 单字 LLM 预筛

先 dry-run：

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
```

再做小样本验证：

```bash
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
```

确认无误后跑 full：

```bash
python -m src.main bootstrap-char-filter --full
```

典型输出：

- `outputs/filtered/llm_char_scores.csv`
- `outputs/filtered/good_chars.csv`
- `outputs/filtered/soft_penalty_chars.csv`
- `outputs/filtered/stop_chars.csv`

### 3. 复核单字结果并应用规则过滤

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

这一阶段会综合：

- `data/manual_good_chars.txt`
- `data/manual_soft_penalty_chars.txt`
- `data/manual_stop_chars.txt`

如果你修改了这些 manual override 文件，需要重新执行这一步。

关键输出：

- `outputs/filtered/ln_candidates_rule_filtered.csv`
- `outputs/reports/rule_filter_report.md`

### 4. 可选：先做名字级 sample 验证

如果你是第一次修改 prompt、batching 或验证逻辑，建议先跑 sample。

sample 120：

```bash
python -m src.main build-name-sample --size 120 --seed 42
python -m src.main score-names-sample --size 120 --dry-run
python -m src.main score-names-sample --size 120
```

sample v2 240：

```bash
python -m src.main build-name-sample-v2 --size 240 --seed 42
python -m src.main score-names-sample-v2 --size 240 --dry-run
python -m src.main score-names-sample-v2 --size 240
```

sample v3 500：

```bash
python -m src.main build-name-sample-v3 --size 500 --seed 42
python -m src.main score-names-sample-v3 --size 500 --dry-run
python -m src.main score-names-sample-v3 --size 500
```

合并 sample 报告：

```bash
python -m src.main report-name-scores-combined
```

### 5. Full Round1

先构建输入：

```bash
python -m src.main build-name-full-round1
```

建议先 dry-run：

```bash
python -m src.main score-names-full-round1 --dry-run --batch-strategy stratified --batch-seed 42
```

然后分段执行真实 API：

```bash
python -m src.main score-names-full-round1 --concurrency 5 --batch-strategy stratified --batch-seed 42 --max-new-batches 100
python -m src.main score-names-full-round1 --status
```

重复直到 `remaining batch: 0`，再 finalize：

```bash
python -m src.main finalize-name-full-round1
```

Full Round1 核心输出：

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_full_round1_ranked.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

## 当前推荐 Round2：Anchored Listwise Round2

这是当前推荐的 Round2 路线。

核心特性：

- 每个 batch 默认 `15` 个真实候选 + `5` 个 anchor
- 每个真实候选默认出现 `2` 次
- prompt 不向 LLM 暴露 Round1 分数、Round1 tier、Round1 rank
- 更强调相对比较，降低 pointwise 批次效应
- 支持缓存、并发、resume、dry-run、status

### Step 1: 构建 listwise 输入

```bash
python -m src.main build-name-round2-listwise-input
```

输入：

- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/scored/ln_name_scores_full_round1.csv`

输出：

- `outputs/filtered/ln_name_round2_listwise_input.csv`
- `outputs/filtered/ln_name_round2_listwise_meta.json`

manual include 文件：

- `data/manual_round2_listwise_include.txt`

它用于把少量人工特别关注的名字强制并入 listwise 输入，即使这些名字不在普通 `round2_candidates` 中。

### Step 2: 生成 listwise batch 计划

```bash
python -m src.main build-name-round2-listwise-batches --repeats 2 --candidates-per-batch 15 --anchors-per-batch 5 --seed 42
```

输出：

- `outputs/filtered/ln_name_round2_listwise_batch_plan.csv`
- `outputs/filtered/ln_name_round2_listwise_batch_meta.json`
- `outputs/filtered/ln_name_round2_listwise_anchors.csv`

### Step 3: dry-run / status

```bash
python -m src.main score-names-round2-listwise --dry-run --concurrency 5 --max-new-batches 5
python -m src.main score-names-round2-listwise --status
```

dry-run 会检查：

- prompt 是否泄露 Round1 分数
- batch plan 是否完整
- 推荐执行命令
- 预计 batch 数和缓存目录

### Step 4: 用户手动执行真实 listwise API batch

推荐分段运行：

```bash
python -m src.main score-names-round2-listwise --concurrency 5 --max-new-batches 50
python -m src.main score-names-round2-listwise --status
```

重复直到：

```text
remaining batch: 0
```

说明：

- 支持 resume
- 已完成 batch 会直接复用
- 不建议高并发无上限裸跑
- 不要用多个 key 规避账号级限制

### Step 5: 聚合为当前推荐的 v2 结果

```bash
python -m src.main aggregate-name-round2-listwise
```

当前这一步会生成 `v2` 聚合结果：

- `outputs/scored/ln_name_round2_listwise_aggregated_v2.csv`
- `outputs/scored/ln_name_round2_listwise_ranked_v2.csv`
- `outputs/scored/ln_name_round2_listwise_shortlist_v2.csv`
- `outputs/scored/ln_name_round2_listwise_maybe_v2.csv`
- `outputs/scored/ln_name_round2_listwise_weak_v2.csv`
- `outputs/scored/ln_name_round2_listwise_rejected_v2.csv`
- `outputs/reports/name_round2_listwise_report_v2.md`

这些文件就是当前项目最推荐查看的一组 Round2 结果。

## commonness-neutral 补充榜

这个步骤不调用 API，只基于已有 Round1 / Round2 结果做确定性后处理。

适用场景：

- 你担心一些“经典、自然、常见”的名字被普通姓名感压低
- 你想额外看一套“经典译名友好榜”
- 你想找回像 `露娜`、`莉娜` 一类常见但合理的名字

运行：

```bash
python -m src.main build-commonness-neutral-report
```

输出：

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

注意：

- 它不会修改原始 Round2 分数
- 它只是人工复核的补充榜

## 如果你只关心重要结果在哪里

优先看这些文件：

### Full Round1

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

### 当前推荐 Round2 主结果

- `outputs/scored/ln_name_round2_listwise_ranked_v2.csv`
- `outputs/scored/ln_name_round2_listwise_shortlist_v2.csv`
- `outputs/scored/ln_name_round2_listwise_maybe_v2.csv`
- `outputs/scored/ln_name_round2_listwise_weak_v2.csv`
- `outputs/scored/ln_name_round2_listwise_rejected_v2.csv`
- `outputs/reports/name_round2_listwise_report_v2.md`

### commonness-neutral 补充结果

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

## 人工复核建议

人工复核时，建议重点看：

1. `shortlist_v2`
2. `maybe_v2` 前 100-300
3. `commonness_neutral_shortlist`
4. `commonness_neutral_classic_names`

每个名字可以重点问这些问题：

- 它像不像正式游戏角色显示名
- 它是“自然经典”，还是“太普通、缺乏辨识度”
- 它更像角色名，还是更像现实路人名
- 是否有土味、怪异、口语、负面、读感拧巴的问题
- 常见是否反而说明它像成熟译名

建议人工标签：

- `strong_keep`
- `keep`
- `manual_maybe`
- `drop`

## 缓存、resume 与成本控制

- 不要随便使用 `--overwrite`
- Full Round1 和 Listwise Round2 都支持按 batch 缓存
- 中断后可直接继续跑
- 已成功 batch 不应重复调用 API
- 正式大规模运行前先做 dry-run 和小批量 smoke test
- 遇到 `429` 时优先降低并发或减小 `--max-new-batches`

## 旧 pointwise Round2：仅供参考

仓库中仍保留以下旧命令：

- `python -m src.main build-name-round2-input`
- `python -m src.main score-names-round2 ...`
- `python -m src.main finalize-name-round2`

它们目前属于历史方法，仍可用于：

- 复现实验历史
- 对照不同 Round2 思路
- 阅读旧报告或旧输出

但不推荐把它作为当前主流程。

如果你只是想得到当前最可靠的项目结果，请使用：

- `build-name-round2-listwise-input`
- `build-name-round2-listwise-batches`
- `score-names-round2-listwise`
- `aggregate-name-round2-listwise`

## 最小复现顺序

如果你要从零完整复现，推荐顺序是：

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
python -m src.main build-commonness-neutral-report
```

注意：

- 上述命令中的真实 API 调用步骤通常需要多次重复执行
- 每次先看 `--status`
- 不要假设一次就能跑完整个 full 流程

## Public Release Notes

如果你准备把项目公开发布，建议同时提供：

- `README.md`
- `LICENSE`
- `RUN_SUMMARY.md`
- 一份不含敏感信息的结果快照或 release asset

当前仓库已经包含：

- `LICENSE`
- `RUN_SUMMARY.md`

## 限制说明

- 所有名字级结果都只是 LLM 对中文角色显示名语感的判断
- 结果不能代表官方名称
- 结果也不能证明某候选真实存在或不存在
- listwise v2 是相对排序工具，不是事实判定器
- commonness-neutral 只是补充人工复核，不应机械替代主榜
