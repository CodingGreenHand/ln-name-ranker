# LN Name Ranker

`LN Name Ranker` 是一个中文角色名候选生成与评分项目。

本项目中的“名字”指中文角色显示名，不是狭义的中国式姓名。它可以包括中国式姓名、外国风格译名、艺名、舞台名和代号。

当前仓库已经包含四个阶段：

- 第一阶段：按拼音声母生成 `LN` 二字候选
- 第二阶段：使用 DeepSeek 对单字做预筛
- 第三阶段：接入人工 override、复核报告和规则过滤

目前已经支持二字名字级 LLM sample 评分，但仍然不做 full 名字级评分，也不声称能预测官方名称。

## 项目目的

根据缩写 `LN` 构建一个可扩展的中文角色名候选生成与筛选流程：

- 第一个字的拼音声母为 `l`
- 第二个字的拼音声母为 `n`
- 第一阶段先做确定性候选生成
- 第二阶段只做单字级 LLM 预筛

## 当前阶段能做什么

第一阶段：

- 读取 `data/common_chars.txt`
- 提取 `\u4e00` 到 `\u9fff` 范围内的 CJK 汉字
- 保持原始顺序去重
- 用 `pypinyin` 获取多音字拼音候选和声母候选
- 筛出声母包含 `l` 的汉字
- 筛出声母包含 `n` 的汉字
- 穷举所有 `L字 + N字` 组合

第二阶段：

- 读取 `outputs/raw/l_chars.csv` 和 `outputs/raw/n_chars.csv`
- 合并单字并去重
- 按 batch 调用 DeepSeek 做单字适用性预筛
- 支持 `dry-run`、`sample`、`full` 模式
- 支持 batch 级缓存和 `--overwrite`
- 输出 `good / soft_penalty / stop` 字表和不确定字报告

第三阶段：

- 支持人工 `manual override`
- 支持疑似误杀单字复核报告
- 支持基于 `effective_category` 的组合规则过滤
- 为名字级 LLM 评分准备 prompt 草案，但本阶段不调用名字级 LLM

第四阶段：

- 构建分层名字级评分 sample
- 支持名字级评分 dry-run
- 对 sample 做真实名字级 LLM 评分与 JSON 校验
- 输出 sample 评分 CSV 与报告

## 当前阶段不能做什么

- 不做 full 二字名字级 LLM 评分
- 不做完整名字排序报告
- 不默认 full 调用 DeepSeek API
- 不手写大量 stop chars 或复杂组合过滤规则
- 不把 API key 写入代码或提交到仓库
- 不声称筛选结果代表官方角色名
- 不把“中文角色名”限制为中国式真实姓名

## 环境要求

- Python 3.10+

## 安装依赖

```bash
python -m pip install -r requirements.txt
```

依赖包括：

```bash
python -m pip install pypinyin pandas python-dotenv tqdm openai tenacity jsonschema
```

## 准备 `data/common_chars.txt`

`data/common_chars.txt` 可以使用小型 demo 字表，也可以直接替换为更完整的常用汉字表。

你可以替换为更大的常用字表，例如：

- `GB2312` 一级汉字
- 《通用规范汉字表》一级字

输入文件说明：

- 文件中可以包含换行、空格、标点
- 程序只提取 `\u4e00` 到 `\u9fff` 范围内的 CJK 汉字
- 程序保持原始出现顺序
- 程序自动去重
- 建议使用 `utf-8` 或 `utf-8-sig`
- 程序也会尝试兼容 `gb18030`

## 配置 `.env`

复制 `.env.example` 为 `.env` 后，按需填写：

```env
DEEPSEEK_API_KEY=replace_me
DEEPSEEK_MODEL=deepseek-v4-flash
BATCH_SIZE=50
MAX_RETRIES=3
REQUEST_SLEEP_SECONDS=0.5
```

说明：

- `DEEPSEEK_API_KEY` 必须由你自己提供，仓库中不会写入真实 key
- `DEEPSEEK_MODEL` 可通过环境变量切换
- 默认模型是 `deepseek-v4-flash`
- 第一阶段 `generate` 不依赖 API key
- 当前已有的全量单字预筛结果是在旧 prompt 表述下生成的；如果要和新 prompt 完全一致，可以之后手动重跑单字预筛

## 建议运行顺序

```bash
python -m src.main generate
python -m src.main bootstrap-char-filter --dry-run --sample 20
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
python -m src.main bootstrap-char-filter --full
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
python -m src.main build-name-sample --size 120 --seed 42
python -m src.main score-names-sample --size 120 --dry-run
python -m src.main score-names-sample --size 120
```

确认 sample 输出正常后，再考虑运行 `--full`。不要直接从 dry-run 跳到 full。

## 第一阶段运行方式

```bash
python -m src.main generate
```

也可以使用脚本：

```bash
bash scripts/run_generate.sh
```

第一阶段输出：

- `outputs/raw/l_chars.csv`
- `outputs/raw/n_chars.csv`
- `outputs/raw/ln_candidates_raw.csv`

`l_chars.csv` 和 `n_chars.csv` 字段为：

```text
char,initials,pinyin_candidates
```

`ln_candidates_raw.csv` 字段为：

```text
name,first_char,second_char,first_initials,second_initials,first_pinyin_candidates,second_pinyin_candidates
```

## 第二阶段运行方式

### dry-run

只打印将要发送的 prompt 和 batch 数量，不调用 DeepSeek：

```bash
python -m src.main bootstrap-char-filter --dry-run --sample 20
```

### sample

只取合并后的前 N 个单字，用于验证 API、JSON 解析和 CSV 输出：

```bash
python -m src.main bootstrap-char-filter --sample 5
```

## 小样本 API 验证

推荐先用一个极小 sample 做烟测：

```bash
python -m src.main generate
python -m src.main bootstrap-char-filter --dry-run --sample 20
python -m src.main bootstrap-char-filter --sample 5
python scripts/test_char_filter_validation.py
python -m src.main bootstrap-char-filter --full
python -m src.main rule-filter --use-llm-char-filter
```

确认 sample 输出正常后，再考虑运行 `--full`。不要直接从 dry-run 跳到 full。

### full

对 L/N 合并后的全部单字做单字预筛：

```bash
python -m src.main bootstrap-char-filter --full
```

强提醒：`--full` 会消耗 API 额度。

### overwrite

如果你想忽略已有 batch 缓存并重新调用：

```bash
python -m src.main bootstrap-char-filter --full --overwrite
```

## Batch 缓存说明

第二阶段会把每个 batch 的原始返回保存到：

```text
outputs/scored/char_filter_batches/sample_5/batch_000001.json
outputs/scored/char_filter_batches/full/batch_000001.json
outputs/scored/char_filter_batches/full/batch_000002.json
```

默认行为：

- 如果 batch 文件已存在，则跳过 API 调用并直接复用缓存
- 只有显式传入 `--overwrite` 时才会重新请求
- sample 和 full 使用不同的缓存作用域，不会互相污染
- 旧版未分作用域的缓存如果与当前 batch 完全匹配，会在首次使用时迁移到对应作用域

## 输出文件说明

第二阶段输出：

- `outputs/filtered/llm_char_scores.csv`
- `outputs/filtered/good_chars.csv`
- `outputs/filtered/soft_penalty_chars.csv`
- `outputs/filtered/stop_chars.csv`
- `outputs/reports/uncertain_chars.md`
- `outputs/scored/char_filter_batches/`
- `outputs/scored/char_filter_missing.jsonl`
- `outputs/scored/char_filter_failed_batches.jsonl`
- `outputs/filtered/ln_candidates_rule_filtered.csv`
- `outputs/filtered/ln_candidates_rule_removed.csv`
- `outputs/reports/rule_filter_report.md`
- `outputs/reports/possible_rescue_chars.md`
- `outputs/filtered/ln_name_score_sample.csv`
- `outputs/scored/name_score_batches/sample_120/`
- `outputs/scored/ln_name_scores_sample.csv`
- `outputs/scored/name_score_missing.jsonl`
- `outputs/scored/name_score_failed_batches.jsonl`
- `outputs/reports/name_score_sample_report.md`

`llm_char_scores.csv` 字段为：

```text
char,source_initials,pinyin_candidates,name_suitability,idol_fit,risk,category,risk_tags,reason,final_category,uncertain
```

本阶段只做单字预筛，不做名字评分。

第三阶段新增规则过滤命令：

```bash
python -m src.main rule-filter --use-llm-char-filter
```

`rule-filter` 只使用单字预筛结果，不会对二字名字再次调用 LLM。

复核命令：

```bash
python -m src.main review-char-filter
```

这个命令会读取现有的 `llm_char_scores.csv` 和 manual override 文件，生成疑似可救回单字报告，不会调用 DeepSeek。

人工 override 文件：

```text
data/manual_good_chars.txt
data/manual_soft_penalty_chars.txt
data/manual_stop_chars.txt
```

优先级为：

```text
manual_stop_chars > manual_good_chars > manual_soft_penalty_chars > LLM final_category
```

修改 manual 文件后，可以重新运行：

```bash
python -m src.main rule-filter --use-llm-char-filter
```

此时组合过滤会使用 `effective_category`，而不是直接使用 `final_category`。

离线校验脚本运行方式：

```bash
python scripts/test_char_filter_validation.py
```

名字级评分 prompt 与 sample 评分流程已加入代码，但当前默认只建议先跑 sample，不建议直接扩大到 full。

## 第四阶段运行方式

构建名字级 sample：

```bash
python -m src.main build-name-sample --size 120 --seed 42
```

这个命令只构建 sample，不会调用 DeepSeek。

检查名字级 prompt：

```bash
python -m src.main score-names-sample --size 120 --dry-run
```

这个命令只打印 system prompt、第一批 user prompt、batch 数量和 sample 文件路径，不会调用 DeepSeek。

运行名字级 sample 评分：

```bash
python -m src.main score-names-sample --size 120
```

这会真实调用 DeepSeek，但只评分 sample，不会对全部候选做 full 名字评分。

推荐运行顺序：

```bash
python -m src.main generate
python -m src.main bootstrap-char-filter --full
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
python -m src.main build-name-sample --size 120 --seed 42
python -m src.main score-names-sample --size 120 --dry-run
python -m src.main score-names-sample --size 120
```

名字级评分仍然是中文角色显示名语境，不限于中国式真实姓名。full 名字评分需要单独确认，不建议在本阶段直接扩大到全部候选。

## Sample V2

`sample v2` 更强调译名感、偶像感、二次元/游戏角色感，并尝试压低后字过度集中。

推荐顺序：

```bash
python -m src.main build-name-sample-v2 --size 240 --seed 42
python -m src.main score-names-sample-v2 --size 240 --dry-run
python -m src.main score-names-sample-v2 --size 240
```

说明：

- `sample v2` 和 `sample 120` 使用独立缓存目录，不会混用
- `sample v2` 的批次缓存位于 `outputs/scored/name_score_batches/sample_v2_240/`
- `sample v2` 结果输出到 `outputs/scored/ln_name_scores_sample_v2_240.csv`
- `sample v2` 报告输出到 `outputs/reports/name_score_sample_v2_240_report.md`
- `sample v2` 仍然只是 sample，不是 full 名字评分
- full 名字评分必须另行确认

## 多音字处理说明

第一阶段：

- 使用 `pypinyin` 的 `heteronym=True`
- 保留一个字的全部拼音候选
- 保留对应全部声母候选
- 只要某个读音包含目标声母，就保留该字

第二阶段：

- 不让 LLM 判断拼音声母
- 声母来源仍然以第一阶段 `pypinyin` 结果为准

## 后续计划

后续阶段会加入：

- 自动生成更稳定的 `stop / soft_penalty / good` 字表
- LN 二字名字级 LLM 批量评分
- top 候选排序报告

## Sample V2

`sample v2` 用于补强 foreign / idol / game-style 候选覆盖，并尽量降低后字过度集中。

推荐顺序：

```bash
python -m src.main build-name-sample-v2 --size 240 --seed 42
python -m src.main score-names-sample-v2 --size 240 --dry-run
python -m src.main score-names-sample-v2 --size 240
```

说明：

- `build-name-sample-v2` 只构建 sample，不调用 DeepSeek。
- `score-names-sample-v2 --dry-run` 只打印 prompt 和 batch 信息。
- `score-names-sample-v2` 会真实调用 DeepSeek。
- `sample_v2_240` 的缓存目录是 `outputs/scored/name_score_batches/sample_v2_240/`。
- `sample_v2` 与 `sample_120` 缓存、CSV、报告彼此独立。
- `sample_v2` 仍然不是 full 名字评分；full 需要另行确认。

## Sample V3 And Combined Report

在修改 `manual_good_chars.txt`、`manual_soft_penalty_chars.txt`、`manual_stop_chars.txt` 之后，建议先重新跑：

```bash
python -m src.main review-char-filter
python -m src.main rule-filter --use-llm-char-filter
```

构建并评分 `sample v3`：

```bash
python -m src.main build-name-sample-v3 --size 500 --seed 42
python -m src.main score-names-sample-v3 --size 500 --dry-run
python -m src.main score-names-sample-v3 --size 500
```

说明：

- `sample v3` 会优先排除已经在 `sample_120` 和 `sample_v2_240` 中评过的名字。
- `sample v3` 输出到 `outputs/filtered/ln_name_score_sample_v3_500.csv`。
- `sample v3` 的批次缓存目录是 `outputs/scored/name_score_batches/sample_v3_500/`。
- `sample v3` 的评分结果输出到 `outputs/scored/ln_name_scores_sample_v3_500.csv`。
- `sample v3` 的报告输出到 `outputs/reports/name_score_sample_v3_500_report.md`。
- `sample v3` 仍然只是 sample，不是 full 名字评分。

合并三份 sample 的评分结果：

```bash
python -m src.main report-name-scores-combined
```

说明：

- 合并 CSV 输出到 `outputs/scored/ln_name_scores_combined_samples.csv`。
- 合并报告输出到 `outputs/reports/name_score_combined_samples_report.md`。
- 同名重复时，当前策略是优先保留较新的 sample 结果：`sample_v3 > sample_v2 > sample_120`。
- 如果之后要继续扩大 sample，建议先看 combined report，而不是直接跳到 full。
