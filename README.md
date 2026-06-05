# LN Name Ranker

`LN Name Ranker` 用于生成、筛选、评分并逐步排除 `LN` 缩写对应的中文二字角色显示名候选。

这里的“名字”不是狭义的中国式真实姓名，而是中文游戏角色显示名，可能包括：

- 中国式二字名
- 外国风格中文译名
- 偶像艺名、舞台名或代号
- 二次元、近未来、幻想风格角色名

本项目中的所有名字级结果都只是 LLM 对中文角色显示名语感的判断，不代表官方名称，也不能证明候选真实存在或不存在。

## Current State

项目主链路已经完成到：

- 候选生成
- 单字预筛
- 规则过滤
- 名字级 sample 验证
- Full Round1
- Round2 finalize
- commonness-neutral 补充排序

如果你现在的目标是使用现有结果，而不是重跑整条链路，优先看：

- [outputs/scored/ln_name_round2_shortlist.csv](outputs/scored/ln_name_round2_shortlist.csv)
- [outputs/scored/ln_name_round2_ranked.csv](outputs/scored/ln_name_round2_ranked.csv)
- [outputs/scored/ln_name_round2_rejected.csv](outputs/scored/ln_name_round2_rejected.csv)
- [outputs/scored/ln_name_commonness_neutral_shortlist.csv](outputs/scored/ln_name_commonness_neutral_shortlist.csv)
- [outputs/scored/ln_name_commonness_neutral_classic_names.csv](outputs/scored/ln_name_commonness_neutral_classic_names.csv)
- [outputs/reports/name_round2_report.md](outputs/reports/name_round2_report.md)
- [outputs/reports/commonness_neutral_report.md](outputs/reports/commonness_neutral_report.md)

## Environment

- Python 3.10+

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## Data

主字表：

- `data/common_chars.txt`

manual override：

- `data/manual_good_chars.txt`
- `data/manual_soft_penalty_chars.txt`
- `data/manual_stop_chars.txt`

修改 manual 文件后，需要重新执行：

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

## `.env`

复制 `.env.example` 为 `.env` 后按需填写：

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
- Full Round1 和 Round2 都支持并发、缓存、resume
- 建议先从较低并发开始，遇到 `429` 时降低并发

## Recommended Reading Order

如果你现在要做人工复核，建议按这个顺序看：

1. [outputs/scored/ln_name_round2_shortlist.csv](outputs/scored/ln_name_round2_shortlist.csv)
2. [outputs/scored/ln_name_commonness_neutral_shortlist.csv](outputs/scored/ln_name_commonness_neutral_shortlist.csv)
3. [outputs/scored/ln_name_commonness_neutral_classic_names.csv](outputs/scored/ln_name_commonness_neutral_classic_names.csv)
4. [outputs/reports/name_round2_report.md](outputs/reports/name_round2_report.md)
5. [outputs/reports/commonness_neutral_report.md](outputs/reports/commonness_neutral_report.md)

其中：

- `round2_shortlist` 是更严格的主榜
- `commonness_neutral_shortlist` 用于补回像 `露娜`、`莉娜` 这类可能因“常见名惩罚”被压低的候选
- `classic_names` 适合集中看自然、经典、译名感较强的名字

## Final Outputs

### Full Round1

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_full_round1_ranked.csv`
- `outputs/scored/ln_name_high_potential_full_round1.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

### Round2

- `outputs/scored/ln_name_scores_round2.csv`
- `outputs/scored/ln_name_round2_ranked.csv`
- `outputs/scored/ln_name_round2_shortlist.csv`
- `outputs/scored/ln_name_round2_rejected.csv`
- `outputs/reports/name_round2_report.md`

### Commonness-neutral Supplement

- `outputs/scored/ln_name_commonness_neutral_ranked.csv`
- `outputs/scored/ln_name_commonness_neutral_shortlist.csv`
- `outputs/scored/ln_name_commonness_neutral_classic_names.csv`
- `outputs/reports/commonness_neutral_report.md`

## Manual Review Guide

人工复核时，建议每个名字至少判断这几件事：

- 它像不像游戏里会正式采用的角色显示名
- 它是“自然经典”，还是“太普通没辨识度”
- 它更像角色名，还是更像现实路人名
- 是否有土味、搞笑感、奇怪感、负面联想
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

## Current Recommended Commands

如果你只想基于已有结果生成 commonness-neutral 补充榜：

```bash
python -m src.main build-commonness-neutral-report
```

这个命令：

- 不调用 API
- 不修改原始 Round2 分数
- 生成不考虑 commonness / ordinary-name 惩罚的替代排序
- 适合找回 `露娜` 这类经典但常见的名字

如果你已经跑完 Round2，重新生成最终结果：

```bash
python -m src.main finalize-name-round2
python -m src.main build-commonness-neutral-report
```

## Rerun From Scratch

如果你要从头重跑完整流程，可以按这个顺序执行。

### 1. Generate

```bash
python -m src.main generate
```

输出：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

### 2. Single-char Filter

先做 dry-run：

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
```

再做小样本验证：

```bash
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
```

确认无误后再考虑 full：

```bash
python -m src.main bootstrap-char-filter --full
```

### 3. Review and Rule Filter

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

### 4. Name-level Samples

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

合并 sample：

```bash
python -m src.main report-name-scores-combined
```

### 5. Full Round1

构建输入：

```bash
python -m src.main build-name-full-round1
```

dry-run：

```bash
python -m src.main score-names-full-round1 --dry-run
```

并发分段执行示例：

```bash
python -m src.main score-names-full-round1 --concurrency 5 --max-new-batches 100
python -m src.main score-names-full-round1 --status
```

完成后 finalize：

```bash
python -m src.main finalize-name-full-round1
```

### 6. Round2

构建输入：

```bash
python -m src.main build-name-round2-input
```

dry-run / status：

```bash
python -m src.main score-names-round2 --dry-run --concurrency 5 --max-new-batches 5
python -m src.main score-names-round2 --status
```

真实分段执行：

```bash
python -m src.main score-names-round2 --concurrency 5 --max-new-batches 20
python -m src.main score-names-round2 --status
```

直到：

```text
remaining batch: 0
```

然后：

```bash
python -m src.main finalize-name-round2
python -m src.main build-commonness-neutral-report
```

## Caching and Resume

- 不要使用 `--overwrite`，除非你明确知道自己在做什么
- Full Round1 和 Round2 都支持批次缓存和断点续跑
- 已成功完成的 batch 会被复用，不应重复调用 API
- 并发运行时建议先从 `--concurrency 3` 或 `5` 开始
- 如果出现 `429`，应降低并发或缩小单次 `--max-new-batches`

## Important Reports

- `outputs/reports/rule_filter_report.md`
- `outputs/reports/name_score_combined_samples_report.md`
- `outputs/reports/name_exclusion_full_round1_report.md`
- `outputs/reports/name_round2_report.md`
- `outputs/reports/commonness_neutral_report.md`

## Limitations

- 所有名字级结果都只是 LLM 对中文角色显示名语感的判断
- 结果不能代表官方名称
- 结果也不能证明候选真实存在或不存在
- `commonness-neutral` 只是辅助人工复核的补充榜，不应机械替代原始 Round2 榜单
