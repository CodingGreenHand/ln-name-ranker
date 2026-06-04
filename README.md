# LN Name Ranker

`LN Name Ranker` 用于生成并筛选缩写 `LN` 的中文二字角色名候选。

这里的“名字”不是狭义的中国式真实姓名，而是中文游戏角色显示名，可能包括：

- 中国式二字名
- 外国风格二字中文译名
- 偶像艺名、舞台名或代号
- 二次元、幻想、近未来风格角色名

项目目标既包括找出可能候选，也包括系统性排除明显不合适的候选。本仓库不会声称任何结果代表官方名称。

## 当前能力

目前已支持六段流程中的前半链路：

1. 基于 `pypinyin` 读取常用汉字并生成 `LN` 原始二字候选
2. 使用 DeepSeek 做单字级预筛，输出 `good / soft_penalty / stop`
3. 支持 `manual override`，并基于单字结果做规则过滤
4. 构建名字级 sample，并调用 DeepSeek 做 sample 评分
5. 合并 sample 评分结果
6. 构建 full round1 输入，复用 sample 结果，并做计时烟测、ETA 估算、断点续跑准备

## 当前不做什么

- 不默认直接跑 full 名字级评分
- 不做 round2 精排
- 不做官方名称预测
- 不把 API key 写入代码或仓库

## 环境要求

- Python 3.10+

## 安装依赖

```bash
python -m pip install -r requirements.txt
```

主要依赖：

```bash
python -m pip install pypinyin pandas python-dotenv tqdm openai tenacity jsonschema
```

## 数据准备

### `data/common_chars.txt`

你可以放入示例字表，也可以替换为完整常用汉字表，例如：

- `GB2312` 一级汉字
- 《通用规范汉字表》一级字

输入文件可以包含换行、空格、标点；程序只提取 `\u4e00` 到 `\u9fff` 范围内的 CJK 汉字，保持原始顺序并去重。

### manual override

可人工维护以下文件：

- `data/manual_good_chars.txt`
- `data/manual_soft_penalty_chars.txt`
- `data/manual_stop_chars.txt`

每行可以写多个汉字，程序只提取 CJK 汉字。

优先级：

```text
manual_stop > manual_good > manual_soft_penalty > LLM final_category
```

修改 manual 文件后，需要重新运行：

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
```

说明：

- `generate` 不依赖 `DEEPSEEK_API_KEY`
- 只有实际调用 DeepSeek 时才检查 key
- `BATCH_SIZE` 会影响 sample 与 full round1 的 batch 数

## 推荐运行顺序

### 阶段 1：原始候选生成

```bash
python -m src.main generate
```

输出：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

### 阶段 2：单字级预筛

先做 prompt 检查：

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

说明：

- `--dry-run` 不调用 API
- `--sample N` 只评估前 `N` 个合并后单字
- `--full` 会消耗 API 额度
- 已存在 batch 默认复用；显式传入 `--overwrite` 才重调

输出：

- `outputs/filtered/llm_char_scores.csv`
- `outputs/filtered/good_chars.csv`
- `outputs/filtered/soft_penalty_chars.csv`
- `outputs/filtered/stop_chars.csv`
- `outputs/reports/uncertain_chars.md`

### 阶段 3：人工复核与规则过滤

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

输出：

- `outputs/reports/possible_rescue_chars.md`
- `outputs/filtered/ln_candidates_rule_filtered.csv`
- `outputs/filtered/ln_candidates_rule_removed.csv`
- `outputs/reports/rule_filter_report.md`

说明：

- `soft_penalty` 不会直接移除组合
- 只要两字都不是 `stop`，组合仍可保留
- `manual override` 会通过 `effective_category` 生效

### 阶段 4：名字级 sample 评分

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

合并 sample 评分：

```bash
python -m src.main report-name-scores-combined
```

说明：

- `build-*` 只构建 sample，不调用 API
- `score-* --dry-run` 只打印 prompt 与 batch 信息
- `sample_120`、`sample_v2_240`、`sample_v3_500` 的缓存目录互相独立

### 阶段 6A：Full Round1 计时烟测与恢复准备

先确认 retained 池和 manual override 已经刷新：

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

构建 full round1 输入：

```bash
python -m src.main build-name-full-round1
```

这一步会输出：

- `outputs/filtered/ln_name_full_round1_input.csv`
- `outputs/filtered/ln_name_full_round1_reused.csv`
- `outputs/filtered/ln_name_full_round1_remaining.csv`
- `outputs/filtered/ln_name_full_round1_meta.json`

然后做 dry-run：

```bash
python -m src.main score-names-full-round1 --dry-run
```

小规模真实烟测：

```bash
python -m src.main score-names-full-round1 --max-new-batches 3
python -m src.main score-names-full-round1 --max-new-batches 10
python -m src.main score-names-full-round1 --status
```

说明：

- `--dry-run` 不调用 API
- `--max-new-batches N` 的意思是“本次最多新增 `N` 个 API batch”，不把缓存命中算进去
- `--status` 不调用 API，只读取当前缓存并输出完成度、剩余 batch 与 ETA
- full round1 默认复用 sample 已评分结果
- 如果 sample 缺少完整 `model / prompt_hash` 元数据，会在 meta 中标记 `REUSED_WITHOUT_FULL_SIGNATURE_CHECK`
- 完整 full 命令需要后续单独确认，不建议在没有烟测的情况下直接执行

当前 full round1 相关输出：

- `outputs/scored/name_score_batches/full_round1/`
- `outputs/scored/ln_name_scores_full_round1_new.csv`
- `outputs/scored/ln_name_scores_full_round1_partial.csv`
- `outputs/scored/name_score_full_round1_missing.jsonl`
- `outputs/scored/name_score_full_round1_failed_batches.jsonl`
- `outputs/reports/name_score_full_round1_execution_plan.md`
- `outputs/reports/name_score_full_round1_timing_report.md`

## 多音字处理

第一阶段使用 `pypinyin` 的多音字能力：

- 保留单字全部拼音候选
- 保留全部对应声母
- 只要某个读音命中目标声母，就保留该字

单字 LLM 预筛不会让模型判断拼音，仍以前一阶段 `pypinyin` 结果为准。

## 输出说明

关键输出文件：

- `outputs/raw/ln_candidates_raw.csv`：原始 `LN` 穷举结果
- `outputs/filtered/llm_char_scores.csv`：单字 LLM 评分总表
- `outputs/filtered/ln_candidates_rule_filtered.csv`：规则过滤后保留候选
- `outputs/scored/ln_name_scores_combined_samples.csv`：已合并 sample 评分
- `outputs/filtered/ln_name_full_round1_remaining.csv`：full round1 尚未评分的 retained 候选
- `outputs/scored/ln_name_scores_full_round1_partial.csv`：sample 复用分数与已完成 full round1 新分数的合并表

## 限制说明

- 所有名字级分数都只是 LLM 对“中文游戏角色显示名语感”的判断
- 这些结果不能代表官方名称
- 也不能证明某候选真实存在

## 后续方向

后续可以继续推进：

- 启动 full round1
- 在 full round1 结果上做 round2 精排
- 增加更细的人工复核与规则修正
- 结合高分、低风险、译名感、游戏感做最终候选报告
