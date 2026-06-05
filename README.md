# LN Name Ranker

`LN Name Ranker` 用于生成并筛选缩写 `LN` 的中文二字角色名候选。

这里的“名字”指中文游戏角色显示名，不限于中国式真实姓名，也可以包括：

- 中国式二字名
- 外国风格二字中文译名
- 偶像艺名、舞台名、代号
- 二次元、幻想、近未来风格角色名

本项目不会声称任何结果代表官方名称。

## 当前流程

目前已经支持：

1. 基于 `pypinyin` 从 `data/common_chars.txt` 生成 `LN` 原始候选
2. 使用 DeepSeek 进行单字级预筛
3. 支持 `manual override`
4. 基于单字结果做规则过滤
5. 构建名字级 sample 并调用 DeepSeek 评分
6. 合并 sample 结果
7. 构建 full round1 输入，支持串行或并行 smoke / resume / ETA

## 环境要求

- Python 3.10+

## 安装依赖

```bash
python -m pip install -r requirements.txt
```

## 数据准备

### `data/common_chars.txt`

你可以使用示例字表，也可以替换为完整常用汉字表，例如：

- `GB2312` 一级汉字
- 《通用规范汉字表》一级字

输入文件中可以包含换行、空格、标点；程序只提取 `\u4e00` 到 `\u9fff` 范围内的 CJK 汉字，保持原始顺序并去重。

### manual override

可人工维护：

- `data/manual_good_chars.txt`
- `data/manual_soft_penalty_chars.txt`
- `data/manual_stop_chars.txt`

程序只提取其中的 CJK 汉字。

优先级：

```text
manual_stop > manual_good > manual_soft_penalty > LLM final_category
```

修改后需要重新运行：

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

## `.env` 配置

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
- 只有实际调用 DeepSeek 时才检查 key
- `FULL_ROUND1_CONCURRENCY` 默认建议从 `3` 开始
- 遇到 `429` 应降低并发，而不是继续抬高

## 常用命令

### 1. 生成原始 LN 候选

```bash
python -m src.main generate
```

输出：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

### 2. 单字级预筛

先检查 prompt：

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
```

再做极小 sample：

```bash
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
```

确认无误后再考虑 full：

```bash
python -m src.main bootstrap-char-filter --full
```

### 3. 规则过滤

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

### 4. 名字级 sample 评分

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

### 构建 full round1 输入

```bash
python -m src.main build-name-full-round1
```

输出：

- `outputs/filtered/ln_name_full_round1_input.csv`
- `outputs/filtered/ln_name_full_round1_reused.csv`
- `outputs/filtered/ln_name_full_round1_remaining.csv`
- `outputs/filtered/ln_name_full_round1_meta.json`

### 串行 smoke

```bash
python -m src.main score-names-full-round1 --serial --max-new-batches 10
```

### 并行 smoke

推荐从 `3` 并发开始：

```bash
python -m src.main score-names-full-round1 --dry-run --concurrency 3 --max-new-batches 10
python -m src.main score-names-full-round1 --concurrency 3 --max-new-batches 10
python -m src.main score-names-full-round1 --status
```

如果 `3` 并发稳定，再考虑 `5`：

```bash
python -m src.main score-names-full-round1 --dry-run --concurrency 5 --max-new-batches 10
python -m src.main score-names-full-round1 --concurrency 5 --max-new-batches 10
python -m src.main score-names-full-round1 --status
```

### 更大规模 staged run

```bash
python -m src.main score-names-full-round1 --concurrency 3 --max-new-batches 100
python -m src.main score-names-full-round1 --status
```

说明：

- `--serial` 会强制使用串行模式
- `--concurrency N` 会启用并行调度；默认值来自 `FULL_ROUND1_CONCURRENCY`
- `--max-new-batches N` 的含义是“本次最多新增 `N` 个 API batch”，缓存命中不计入其中
- 已成功且签名匹配的 batch 会直接复用
- 失败 batch 可在下次运行时重试
- 中断后可 resume
- 不建议直接高并发无上限运行
- 不要使用多个 key 规避账号级限制

### Full round1 相关输出

- `outputs/scored/name_score_batches/full_round1/`
- `outputs/scored/ln_name_scores_full_round1_new.csv`
- `outputs/scored/ln_name_scores_full_round1_partial.csv`
- `outputs/scored/name_score_full_round1_missing.jsonl`
- `outputs/scored/name_score_full_round1_failed_batches.jsonl`
- `outputs/reports/name_score_full_round1_execution_plan.md`
- `outputs/reports/name_score_full_round1_timing_report.md`

### Full round1 完成后的最终汇总

确认 status 已经显示 remaining 为 `0` 后，运行：

```bash
python -m src.main finalize-name-full-round1
```

会生成：

- `outputs/scored/ln_name_scores_full_round1.csv`
- `outputs/scored/ln_name_full_round1_ranked.csv`
- `outputs/scored/ln_name_high_potential_full_round1.csv`
- `outputs/scored/ln_name_excluded_full_round1.csv`
- `outputs/scored/ln_name_round2_candidates.csv`
- `outputs/reports/name_exclusion_full_round1_report.md`

排除层级说明：

- `明显不可能`
- `重点候选`
- `有可能`
- `中性保留`
- `低可能`

`round2_candidate` 用于导出下一轮精排候选，但 full round1 的结果依然只是 LLM 语感评分，不代表官方判断。

## 输出说明

关键输出：

- `outputs/raw/ln_candidates_raw.csv`：原始 LN 穷举
- `outputs/filtered/llm_char_scores.csv`：单字 LLM 评分总表
- `outputs/filtered/ln_candidates_rule_filtered.csv`：规则过滤后保留候选
- `outputs/scored/ln_name_scores_combined_samples.csv`：sample 合并总表
- `outputs/filtered/ln_name_full_round1_remaining.csv`：full round1 尚未评分的 retained 候选
- `outputs/scored/ln_name_scores_full_round1_partial.csv`：reused sample 分数与当前已完成 full 分数的合并表

## 限制说明

- 所有名字级分数都只是 LLM 对“中文游戏角色显示名语感”的判断
- 这些结果不能代表官方名称
- 也不能证明某候选真实存在

## 后续方向

后续可以继续推进：

- 启动 full round1
- 在 full round1 结果上做 round2 精排
- 增加更细的人审与规则修正
- 结合高分、低风险、译名感、游戏感做最终候选报告
