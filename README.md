# LN Name Ranker

`LN Name Ranker` 用于生成、筛选、评分并逐步排除 `LN` 缩写对应的中文二字角色显示名候选。

这里的“名字”不是狭义的中国式真实姓名，而是中文游戏角色显示名，可能包括：

- 中国式二字名
- 外国风格二字中文译名
- 偶像艺名、舞台名、代号
- 二次元、近未来、幻想风格角色名

本项目所有名字级评分都只是 LLM 对中文角色名语感的判断，不代表官方名称，也不能证明候选真实存在或不存在。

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
BATCH_SIZE=20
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
- 只有真实调用 DeepSeek 时才会用到 API key
- full round1 与 round2 都支持并发、缓存、resume

## Pipeline

### 1. Generate

```bash
python -m src.main generate
```

输出：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

### 2. Single-char Filter

先 dry-run：

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
```

再做 sample：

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

## Full Round1

构建 full round1 输入：

```bash
python -m src.main build-name-full-round1
```

dry-run：

```bash
python -m src.main score-names-full-round1 --dry-run
```

串行 smoke：

```bash
python -m src.main score-names-full-round1 --serial --max-new-batches 10
```

并行 smoke：

```bash
python -m src.main score-names-full-round1 --dry-run --concurrency 3 --max-new-batches 10
python -m src.main score-names-full-round1 --concurrency 3 --max-new-batches 10
python -m src.main score-names-full-round1 --status
```

更大规模 staged run：

```bash
python -m src.main score-names-full-round1 --concurrency 5 --max-new-batches 100
python -m src.main score-names-full-round1 --status
```

完成后 finalize：

```bash
python -m src.main finalize-name-full-round1
```

关键输出：

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_full_round1_ranked.csv`
- `outputs/scored/ln_name_high_potential_full_round1.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

## Round2 Manual Workflow

Round2 是对 `outputs/scored/ln_name_round2_candidates.csv` 做更严格的二轮精排。

本阶段约定：

- Codex 只实现工具链，不应代替用户执行真实 Round2 API 调用
- 用户亲自运行所有会调用 DeepSeek API 的 Round2 命令
- Round2 支持缓存与 resume
- 不要使用 `--overwrite`
- 不要重跑 full round1

### 1. Build Round2 Input

```bash
python -m src.main build-name-round2-input
```

输出：

- `outputs/filtered/ln_name_round2_input.csv`
- `outputs/filtered/ln_name_round2_meta.json`

### 2. Dry-run and Status

```bash
python -m src.main score-names-round2 --dry-run
python -m src.main score-names-round2 --dry-run --concurrency 5 --max-new-batches 5
python -m src.main score-names-round2 --status
```

### 3. User-run API Batches

由用户亲自分段运行：

```bash
python -m src.main score-names-round2 --concurrency 5 --max-new-batches 20
python -m src.main score-names-round2 --status
```

持续运行直到 `status` 显示：

```text
remaining batch: 0
```

### 4. Hand Back to Codex

Round2 全部跑完后，再交给 Codex：

```bash
python -m src.main finalize-name-round2
```

当前阶段 `finalize-name-round2` 只是一个占位入口；在 Round2 完成前，它会明确提示先把剩余 batch 跑完。

## Commonness-neutral Supplement

如果你想补回“露娜”这类经典、自然、常见但可能被普通姓名/常见译名惩罚压低的名字，可以运行：

```bash
python -m src.main build-commonness-neutral-report
```

说明：

- 该命令不调用 API
- 它不会修改原始 Round2 分数
- 它会生成不考虑 commonness / ordinary-name 惩罚的替代排序
- 适合找回经典译名风格的自然候选
- 最终仍需人工复核

## Important Outputs

- `outputs/filtered/llm_char_scores.csv`
- `outputs/filtered/ln_candidates_rule_filtered.csv`
- `outputs/scored/ln_name_scores_combined_samples.csv`
- `outputs/filtered/ln_name_full_round1_input.csv`
- `outputs/scored/ln_name_scores_full_round1_partial.csv`
- `outputs/filtered/ln_name_round2_input.csv`
- `outputs/scored/name_score_batches/round2/`

## Limitation

- 名字级结果都只是 LLM 对中文角色显示名语感的判断
- 结果不能代表官方名称
- 也不能证明候选真实存在或不存在

## Round2 Manual Workflow

Round2 是对 `outputs/scored/ln_name_round2_candidates.csv` 做更严格的二轮精排。

本阶段约定：

- Codex 只实现工具链，不应替用户执行真实 Round2 API 调用
- 用户亲自运行所有会调用 DeepSeek API 的 Round2 命令
- Round2 支持缓存与 resume
- 不要使用 `--overwrite`
- 不要重跑 full round1

### 1. Build Round2 Input

```bash
python -m src.main build-name-round2-input
```

输出：

- `outputs/filtered/ln_name_round2_input.csv`
- `outputs/filtered/ln_name_round2_meta.json`

### 2. Dry-run and Status

```bash
python -m src.main score-names-round2 --dry-run
python -m src.main score-names-round2 --dry-run --concurrency 5 --max-new-batches 5
python -m src.main score-names-round2 --status
```

### 3. User-run API Batches

由用户亲自分段运行：

```bash
python -m src.main score-names-round2 --concurrency 5 --max-new-batches 20
python -m src.main score-names-round2 --status
```

持续运行直到 `status` 显示：

```text
remaining batch: 0
```

### 4. Hand Back to Codex

Round2 全部跑完后，再交给 Codex：

```bash
python -m src.main finalize-name-round2
```

当前阶段 `finalize-name-round2` 只是一个占位入口；在 Round2 完成前，它会明确提示先把剩余 batch 跑完。
