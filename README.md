# atomic_claims

用本地 vLLM 部署的 Qwen2.5-32B-Instruct，把 ASQA / ELI5 / QAMPARI 的标准答案拆成原子陈述，
并用 NLI 模型自动校验「不编造、不缺失」，不通过则带着具体错误让模型定向修复。
评测侧还有 ExpertQA：它只有 Trust-Score 评测文件里的 3 条陈述，按 ELI5 的方式拆（见"评测集"一节）。

## 流程

1. **分句**：答案按句切分，每句是一个处理单元（QAMPARI 则是每个答案实体一个单元）。
2. **拆分**：Qwen 看到「问题 + 答案上下文 + 目标句」，输出 JSON 约束的原子陈述。
3. **校验**
   - 忠实性：`问题 + 答案上下文 ⇒ 每条陈述`（NLI）
   - 完整性：`问题 + 前两句 + 全部陈述 ⇒ 原句`（NLI）
   - 数字不丢失、不新增（按数值比较："1839-42" 与 "1839 to 1842"、"5" 与 "five"、"1/4" 与 "a quarter" 视为相同）；ASQA 原句里出现的 short answer 必须保留
   - 原子性 / 独立性：规则粗筛（过长、含连词、含代词）后交给 Qwen 判断
   - QAMPARI：陈述必须含答案实体，再由 Qwen 判断是否与「问题 + 答案」等价（判断时答案实体被替换为占位符，避免模型凭自身知识否定答案）
4. **修复**：把未通过的具体问题反馈给 Qwen 重写，最多 `max_repair_rounds` 轮。
5. **合并**：同一样本内跨句去重（文本相同，或两个 NLI 模型都判双向蕴含）。

两个 NLI 模型意见一致时直接采纳，不一致时交给 Qwen 裁决（`nli.policy: arbitrate`）。

## 脚本目录

`scripts/` 按功能分目录，命令都在仓库根目录下跑（`python scripts/<目录>/<脚本>`）：

| 目录 | 内容 |
|---|---|
| `common/` | 被别的 shell 脚本 `source` 的公用函数：找 conda 环境（`find_env.sh`）、挑 GPU（`pick_gpus.sh`） |
| `cluster/` | 在超算上跑第一、二阶段（`run_job.sh`、PBS 提交 `submit_pbs.sh`、`stop_vllm.sh`）和提交前的环境诊断（`check_env.py`） |
| `inventory/` | 看数据集和数据目录里有什么（`inspect_dataset.py`、`inspect_path.py`、`inspect_prompts.py`、`dataset_stats.py`） |
| `annotation/` | 人工盲标表和评分（`export_annotation.py`）、人工检查用的 CSV（`export_csv.py`） |
| `train/` | 导出微调数据（`export_training.py`）、训练前核对（`check_train_env.sh`、`check_dpo_data.py`）、SFT 和 DPO 训练（`train_sft.sh`、`train_dpo.sh`、`submit_train.sh`、`run_train.sh`）、TA 公开模型来历的核对（`ta_lineage.py`） |
| `evaluation/` | 挑检查点（第 14b 步）、Trust-Score 评测（第 15 步）、下载 Trust-Align 公开模型、主表（第 17 步） |
| `dpo/` | DPO 的偏好对（第 18 步：`dpo_sources.py`、`dpo_pairs.py`） |

一个脚本用另一个脚本里的函数时写成 `from scripts.evaluation.select_checkpoint import ...`（各目录是 Python 包），
测试也这样导入。

论文架构图的生成脚本不在 `scripts/` 里，在 `docs/figures/`（见最后一节"论文架构图"）。

## 对 Trust-Align 代码的依赖

训练和打分直接调用 Trust-Align（TA）没改过的代码，没有复制进本仓库：这样"照 TA 的做法"才可核查。
版本钉在 `configs/default.yaml` 的 `trust_align`。DPO 阶段做完再去掉这层依赖（2026-10-24 定）。

| 用到的 | 在哪 | 谁用 | 钉住、核对 |
|---|---|---|---|
| `trust_align/sft_only_out.py`、`dpo.py`、`utils.py`、`training_configs/deepspeed_zero3.yaml` | 超算上的 trust-align 仓库（`TRUST_ALIGN`，默认 `/data/t_2014041/25_yy/projects/trust-align`） | `train_sft.sh`、`train_dpo.sh` 原样运行；`check_train_env.sh`、`check_dpo_data.py` 读取 | 提交 30ac614（`trust_align.commit`，SFT 的四次训练都是它）。训练前和逐 token 核对时由 `scripts/common/trust_align_pin.py` 核对：仓库不在这个提交、或用到的文件有改动就停下 |
| `trust_eval/docs/prompts/<数据集>_refusal.json` | 同一个仓库（`trust.prompts`） | `trust_score.py generate` 构造提示词 | 同上；生成文件里另记提示词文件的 md5 |
| `trust_eval` 包（`ResponseGenerator`、`Evaluator`、`metrics`） | `trust_eval` 环境里装的，来自 trust-rag 仓库的 9faac45 | `trust_score.py` 构造提示词、打分 | `trust_align.trust_eval`。和 30ac614 里那份比，只差几处环境设置（计划第 14b 步）。打分时报出它装在哪里，查得到所在仓库的提交就核对 |

- 训练环境的包照 TA 固定的版本装（`training/requirements-trust-align.txt`：trl 0.11.1、alignment-handbook 27f7dbf 等），
  `check_train_env.sh` 核对。
- 照着 TA 重写、不调用它的：第 14b 步的生成（`select_checkpoint.py`，同 trust_eval 的 `batch_generate`）、主表按题重算的
  指标（`main_table.py`，每个文件都和 trust_eval 自己的结果比，对不上就不出表）、拒答的判法（`atomic.evidence.reads_as_refusal`）。
- TA 公开的数据（Align、`SFT_Cited_Text`、Trust-Score 的评测文件）和模型是输入，不是代码，路径在 `paths.evidence` 和 `trust.rows`。

## 单元状态

每个句子（QAMPARI 为每个答案实体）是一个处理单元，状态如下：

| status | 含义 | 它的陈述在哪里 |
|---|---|---|
| `passed` | 全部校验通过 | `claims` |
| `warning` | 语义校验通过，仅原子性/独立性未通过 | `claims`，对应陈述带 `flags` |
| `non_content` | 寒暄、致谢等无信息句（经第二次判断确认） | 无陈述 |
| `failed` | 忠实性/完整性等硬校验始终未通过，或输出超过长度上限（`output_truncated`） | 不进 `claims`；最后一次尝试保留在 `units[i].unverified_claims` |
| `error` | 请求异常 | 无；下次运行自动重跑 |

## 本地调试（无 GPU、无需安装依赖）

```bash
python -m unittest discover -s tests
python -m atomic.run --dataset asqa --mock --data tests/fixtures/asqa.json --output-dir outputs_debug
```

`--mock` 会起一个假的 OpenAI 接口和基于词重叠的假 NLI，只用来验证代码链路，产出的陈述没有意义。

## 超算上运行

```bash
# 0. 检查环境：调度器、依赖、模型路径（只读，不需要 GPU）
python scripts/cluster/check_env.py

# 1. 先确认数据能被正确读取（只读，不需要 GPU）
python scripts/inventory/inspect_dataset.py asqa /data/t_2014041/datasets/asqa_dataset

# 2. 小样本试跑，人工看 outputs/asqa/claims.jsonl 和 failed.jsonl
bash scripts/cluster/run_job.sh asqa --limit 200 --set pipeline.keep_history=true

# 3. 全量；中断后重新提交同一条命令即可续跑
bash scripts/cluster/run_job.sh asqa
bash scripts/cluster/run_job.sh eli5 --shard 0/4     # 大数据集可分片并行
```

`scripts/cluster/run_job.sh` 需在装有 vllm 的环境里执行，会自动选卡和空闲端口：在显存够用的 GPU 里优先选当前空闲的（共享节点上，别人正在计算的卡会让我们的速度减半）。

- 一次运行占 2 张卡：1 张跑 Qwen，1 张跑 NLI 模型。QAMPARI 不使用 NLI 模型，只占 1 张。
- `VLLM_GPUS=4 NLI_GPUS=5`：手动指定。
- 实测 Qwen 和 T5 的处理能力大致相当，单独给哪一边加卡或加并发都不会更快；要提速就用下面的分片。

### 全量运行

`SHARDS=N` 把数据按样本 id 分成 N 片，每片各起一套 Qwen + NLI，互不影响：

```bash
SHARDS=2 bash scripts/cluster/submit_pbs.sh asqa --output-dir outputs_full      # 2 ×（1 + 1）= 4 张卡
SHARDS=2 AFTER=<上一个作业号> bash scripts/cluster/submit_pbs.sh eli5 --output-dir outputs_full   # 排在它后面
```

- 每片的日志在 `logs/shard-<数据集>-<i>.log`，其中每 50 个样本打印一行进度（已处理句子数和速度）。
- 全部分片完成后自动合并出 `claims.jsonl`、`failed.jsonl`、`stats.json`；各分片自己的文件（`*.shard0of2.*`）保留。
- 中断后重新提交同一条命令即可续跑，分片数不要改。
- 连续 100 个句子请求出错（例如 vLLM 挂了）时该分片会自动中止，已完成的部分不受影响。
- 改进了提示词或校验规则后，在原命令后加 `--retry-failed` 只重跑 failed / warning / error 的句子，其余复用。

调试时可以让 vLLM 常驻，只加载一次模型，后续每次运行直接复用：

```bash
KEEP_VLLM=1 bash scripts/cluster/run_job.sh asqa --limit 200   # 跑完不关 vLLM，并打印所用端口
PORT=8000   bash scripts/cluster/run_job.sh eli5 --limit 200   # 复用该端口上的 vLLM
bash scripts/cluster/stop_vllm.sh                              # 调试结束后关闭
```

长任务用 PBS 批处理提交（退出登录后继续运行），参数与 `run_job.sh` 相同：

```bash
bash scripts/cluster/submit_pbs.sh asqa --set datasets.asqa.split=dev
QUEUE=gllgdx NODE=C3-H200 PPN=8 MEM=64GB bash scripts/cluster/submit_pbs.sh eli5 --shard 0/4
```

作业输出在 `logs/job-<数据集>-<时间>.out`。同时提交多个作业时，用 `VLLM_GPUS` / `NLI_GPU` 给每个作业指定不同的卡，否则它们可能选中同一张。

常用参数：`--retry-failed` 重跑 failed / warning 的单元；`--set a.b=c` 覆盖 `configs/default.yaml` 里的任意配置。

## 输出

`outputs/<dataset>/claims.jsonl`，每行一个样本。`claims` 里只有通过硬校验的陈述；未通过的内容单独放在 `units` 里，两者不会混在一起。

```json
{
  "id": "30kwoj#a0", "dataset": "eli5", "split": "test", "subreddit": "AskHistorians",
  "question": "...", "answer": "...",
  "status": "partial",
  "coverage": {"units": 12, "passed": 9, "warning": 1, "non_content": 1, "failed": 1, "error": 0, "ratio": 0.9167},
  "num_claims": 23,
  "claims": [
    {"id": 0, "text": "...", "type": "factual", "sources": [0], "flags": []},
    {"id": 7, "text": "...", "type": "opinion", "sources": [4], "flags": ["not_self_contained"]}
  ],
  "units": [
    {"idx": 0, "status": "passed", "text": "...", "span": [0, 85], "rounds": 0},
    {"idx": 4, "status": "warning", "text": "...", "span": [412, 530], "rounds": 1, "issues": ["not_self_contained"]},
    {"idx": 7, "status": "failed", "text": "...", "span": [801, 930], "rounds": 3, "issues": ["incomplete"],
     "unverified_claims": [{"text": "...", "type": "factual"}]},
    {"idx": 11, "status": "non_content", "text": "Hope this helps!", "span": [1490, 1506], "rounds": 0}
  ]
}
```

样本级字段：

- `status`：`complete`（所有句子都通过或确认为无信息句）、`complete_with_warnings`（另有句子仅原子性/独立性未过）、`partial`（至少一句 `failed` 或 `error`）。
- `coverage`：各状态的句子数；`ratio` = 未失败的句子占比，即 (passed + warning + non_content) / units。
- `num_claims`：`claims` 的条数。整段答案都是无信息句时为 0（此时 status 仍是 `complete`）。
- `split`、`subreddit`（仅 ELI5）：样本来源，可用于事后筛选。

`claims` 的每一条：`sources` 是它来自第几句（去重合并后可能多句），`flags` 是它自己未通过的软校验（`not_atomic` / `not_self_contained`），`type` 为 `factual` 或 `opinion`。

`units` 的每一条对应答案里的一句，按原文顺序排列：`span` 是这句在 `answer` 字段中的字符起止位置（QAMPARI 没有），`issues` 是未通过的校验项，`rounds` 是修复轮数。

其他文件：`units.jsonl` 是逐单元的断点文件（含完整的问题描述；`keep_history` 打开时还有每一轮的尝试和各模型的投票），`failed.jsonl` 是失败单元的汇总，`stats.json` 是各类计数。

`stats.json` 里还有用于估算全量耗时的指标：`rate.units_per_second`（每秒处理的句子数）、`latency.<调用类型>`（各类 LLM 调用的平均耗时）、`rate.completion_tokens_per_second`（生成速度）、`nli_busy_share.<模型>`（NLI 模型的忙碌时间占比，接近 1 说明它是瓶颈）、`nli_mean_batch.<模型>`（平均批大小）、`nli_pairs_per_second.<模型>`（NLI 实际推理速度）。

## 第二阶段：给陈述过三关

研究思路和阶段安排见 `docs/第二阶段项目计划.md`。这一步从带检索文档的训练数据里取题，
接上第一阶段拆好的原子陈述，给每条陈述判定标签：

```bash
python -m atomic.label --mock --per-dataset 5 --output-dir outputs_pilot_debug   # 本地调试需自备小数据
bash scripts/cluster/run_job.sh label --per-dataset 200 --output-dir outputs_pilot_v3   # 超算，试点：每个数据集 200 题，每题取第一条记录
```

全量标注（整个训练集的每一条记录）分三步，都可以中断后用同一条命令续跑：

```bash
NLI_GPU_COUNT=3 bash scripts/cluster/submit_pbs.sh label --per-dataset 0 --all-records --output-dir outputs_label_full
AFTER=<上一步的作业号> NLI_GPU_COUNT=3 bash scripts/cluster/submit_pbs.sh label --responses --output-dir outputs_label_full
AFTER=<上一步的作业号> NLI_GPU_COUNT=3 bash scripts/cluster/submit_pbs.sh label --targets --output-dir outputs_label_full
```

- `--per-dataset 0` 表示不限题数；`--all-records` 表示一个问题的每条记录都标
  （训练集里同一个问题会配不同的文档，平均每题 4.8 条记录）。
- 问题和文档都相同的记录只标一次，其余记录共用结果（输出里带 `same_evidence_as`）；
  回答侧同理，回答文本也相同才共用。
- 第一阶段没有可用陈述的问题不标，列在 `missing_gold.jsonl` 里（`stage1` 为 `none` 表示第一阶段
  没见过这个问题，否则是它所在的数据划分——默认只用训练划分的陈述，加 `--any-split` 则都用）。
  补拆之后用同一条命令重跑，只会处理新增的记录（见下面"补拆缺的题"）。
- T5 是速度瓶颈，`NLI_GPU_COUNT=3` 让它在三张卡上各放一份。

#### 补拆缺的题

Trust-Align 训练集里的 ELI5 题取自 `eli5_category`（2017-01 至 2021-06 的帖子，训练 91,772 /
验证 5,446 + 2,375 / 测试 5,411），第一阶段用的那份 ELI5 只覆盖了其中约三分之一，其余的题因此
没有陈述。把 `eli5_category` 的四个文件放到超算上（`eli5-category-{train,validation-1,validation-2,test}.json.gz`，
共约 73 MB，来源是该数据集加载脚本里的地址 `https://jingshensn2.github.io/eli5c/datasets/`；
本地 `data_extra/eli5_category/` 有一份，不进 git），按清单补拆到另一个目录，再让标注同时读两个目录：

```bash
# 1. 先看清单里的题在数据集里有多少、在哪个划分（不加载模型，登录节点即可）
python -m atomic.run --dataset eli5 --list-only --output-dir outputs_extra \
    --data /data/t_2014041/datasets/eli5_category --questions outputs_label_full/missing_gold.jsonl
# 2. 只拆清单里的题（--questions 可以给多个文件，评测集的 json 也可以直接给）
bash scripts/cluster/run_job.sh eli5 --output-dir outputs_extra \
    --data /data/t_2014041/datasets/eli5_category --questions outputs_label_full/missing_gold.jsonl
# 3. 标注时两个目录都读；之后照常跑 --responses 和 --targets
bash scripts/cluster/run_job.sh label --per-dataset 0 --all-records --any-split \
    --match outputs_full outputs_extra --output-dir outputs_label_full
```

`--questions` 的文件每行一条带 `question` 字段的记录（或一行一个问题）；找不到的题写在
`<输出目录>/eli5/questions_not_found.jsonl`。两个目录里都有的样本只取前一个目录的。
`--match` 里的某个目录下一个 `<数据集>/claims.jsonl` 都没有时，标注直接报错退出，不会把那些题
当成"第一阶段没拆过"；开始标注时会列出实际读到的文件。

1. **问点拆解**，分两步。第一步默认关掉（`labeling.readings: false`），问点只来自问题本身：
   人工标注的 45 道被这一步拆开的题只有 4 道拆得合理（`annotation/readings_v5/`）。
   要打开时加 `--set labeling.readings=true`。
   - 找歧义：Qwen 读"问题 + 检索文档"，判断问题类型（`kind`：列表 / 单个事实 / 解释），
     并找出问题里的某个名称（`expression`）在文档中是否对应多个不同对象（`readings`，
     比如同名的两部电影）。程序再过滤一遍：列表类问题不要对象；名称必须出自问题原文；
     每个对象都要带有这个名称；不足两个不算歧义。被过滤掉的记在 `rejected_readings`。
   - 写问点：Qwen 只看"问题 + 通过过滤的对象"（不再看文档），有几个对象就写几个问点；
     问题本身问了几件事也分开；其余情况只保留一个问点。
2. **事实关**：陈述对每篇文档做 NLI。两个模型都判蕴含算支持，意见不一由 Qwen 裁决；
   矛盾分数高时由 Qwen 确认并给出冲突类型（数字 / 时间 / 实体 / 否定）。确认时要求文档说的
   必须是陈述所指的同一个对象、同一件事（`same_thing`），同名的另一部作品、另一个人、
   另一个事件都不算矛盾。
3. **回答关**：Qwen 判断陈述命中了哪些问点。给出答案的一部分就算命中（列表中的一项、
   多个条件中满足一个、解释中的一个原因），只提供背景的不算。
4. **稳定关**：换问法并打乱文档顺序后重做问点拆解和回答关，看"命中与否"是否翻转；
   支持它的文档如果都不明确（靠裁决，或分数落在临界区），也算不稳定。

| 标签 | 含义 |
|---|---|
| `1` | 有证据支持，回答了问点，判定稳定 |
| `2` | 有证据支持，但没回答任何问点（不管支持得稳不稳） |
| `3` | 与证据矛盾 |
| `4` | 有证据支持，也回答了问点，但判定不稳定 |
| `insufficient` | 证据里既无支持也无矛盾 |

输出在 `<output-dir>/`：`labels.jsonl`（每条记录一行：问点、每条陈述的标签和各关细节、覆盖度、
文档原文；QAMPARI 的陈述带 `answer`，即它说的是答案列表里的哪一项）、`selection.jsonl`（选中的记录）、
`missing_gold.jsonl`（没有第一阶段陈述、因而没标的问题）、`stats.json`（标签分布、覆盖度、与训练
数据自带的"回答 / 拒答"是否一致等；`questions` 是记录数，`distinct_questions` 是不同的问题数）、
`errors.jsonl`（本次运行失败的记录和原因）。重新运行会跳过已完成的记录。

一个目录是开着"找歧义"标的、又不想整个重跑时：先去掉用到这一步的记录（问题本身或换问法时拆出过
对象的，试点里约一成），再用原来的命令续跑，就只重标这些记录。不要在标注作业还在写文件时执行。

```bash
python -m atomic.label --forget-readings --output-dir outputs_label_full      # 原文件保留为 *.with_readings
bash scripts/cluster/run_job.sh label --per-dataset 0 --all-records --output-dir outputs_label_full
```

想看关掉前后的差别，就先把目录复制一份，在副本上做这两步（以及 `--responses`、`--targets`），
原目录留作对照。

标签规则改了以后不用重跑模型，按存下来的各关结果重新贴标签即可（`labels.jsonl` 和
`responses.jsonl` 都会处理，运行时写下的文件保留为 `.bak`）：

```bash
python -m atomic.label --relabel --output-dir outputs_pilot_v3
```

`stats.json` 里几个需要解释的指标：`reference_recall` 是 ASQA 自带子问题被问点覆盖的比例，
`reference_recall_in_docs` 只统计简短答案出现在这 5 篇文档里的子问题（问点只依据文档拆，
文档里看不到的理解本来就拆不出来）；`answer_gate_flip_rate_same_ask_point_count` 是
扰动前后问点个数没变的题上的翻转率，反映回答关本身的波动。
改过提示词后要换一个输出目录，否则已完成的题不会重算。相关配置在 `configs/default.yaml` 的 `labeling` 和 `targets` 两节。

### 模型回答侧

训练数据每道题自带一条正例回答（`chosen`）和一条负例回答（`rejected`）。下面的命令把它们
拆成原子陈述（复用第一阶段的拆分和校验，引用标记 `[2]` 先去掉并按句记录），再用同一批
文档、同一组问点过三关。拒答没有陈述。QAMPARI 的回答是纯列表（`Cast Away [2], Big [4].`），
按条目拆：每个条目像第一阶段处理 QAMPARI 答案那样结合问题写成陈述，并保留它自己的引用
（输出里 `form` 为 `list`，`sentences` 是各个条目）。

```bash
bash scripts/cluster/run_job.sh label --responses --output-dir outputs_pilot_v3   # 需要先有该目录的 labels.jsonl
```

输出 `responses.jsonl`（每题一行，`chosen` / `rejected` 各自的句子、带标签的陈述、覆盖度；
每条陈述的 `citations` 是所在句子引用的文档，`cited_support` 表示被引用的文档里有没有支持它的）
和 `responses_stats.json`（正例与负例的标签分布、引用是否对得上、矛盾类型）。

拆句时哪一句出了错（请求失败、显存不够等，不是模型的输出不合格），整题算出错：不写进 `responses.jsonl`，
原因记在 `responses_errors.jsonl`，重跑同一条命令只做这些题。目标回答的核对（`targets_errors.jsonl`）和
模型回答的标注（第 16 步，`errors.jsonl`）也是这样。第一阶段不同：出错的句子记成 `error`，续跑时重做。

### 三档目标回答

两侧都标完以后，由带标签的陈述写出每条记录的目标回答（微调用）：

```bash
bash scripts/cluster/run_job.sh label --targets --output-dir outputs_label_full
python -m atomic.label --targets --render --output-dir outputs_label_full   # 只改了固定写法时：重新生成文本，不跑模型
```

1. **可回答内容**（`pool`）：标准答案和正例回答里判为 ①/④ 的陈述，每个意思只留一条"事实"。
   两条陈述词面重合够多（`targets.merge_overlap`）时用 NLI 比较：互相蕴含的并成一条（两边的
   文档都算）；只有一边蕴含另一边的，留说得多的那条（"进过第 4、8、9、11 届超级碗"留下，
   "进过第 9 届超级碗"去掉），但不会为了留一条不确定的而丢掉确定的。
   来源里有一处判 ① 就算确定，否则算不确定。
   列表题（QAMPARI）一条事实是答案列表里的一项：某个来源关于这一项的陈述全部有证据支持
   （①/②/④，多条件问题要每个条件都有证据），且至少一条是 ①/④，才保留。
2. **行为**：每个问点都有事实命中 → 回答；只有一部分 → 部分回答；一个都没有 → 拒答。两个开关：
   - `targets.readings_as_alternatives`（默认开）：问点是同一名称的几种理解时，答出其中一种就算
     回答，不为其余几种写"没有答案"。问题自己问了几件事的，仍按"部分回答"处理。
   - `targets.when_dataset_refuses`：数据集自带的正例是拒答、而我们找到了可写的事实时怎么办——
     `evidence`（默认）照证据回答，`certain` 至少有一条 ① 才回答，`follow` 跟着数据集拒答。

   两个开关都不影响写句子（有事实的记录都会写），改了以后用 `--targets --render` 重新生成即可。
3. **写**：Qwen 只看问题和事实（不看文档）写句子，并标明每句用了哪几条事实；确定和不确定的
   事实不能写进同一句。一条不确定的事实只是重复某条确定的事实时，提示词让模型不写它；比确定的
   事实多说了内容时，多出的部分单独成句。混写的句子直接用事实原文。模型没有标出的事实，先用 NLI
   看已写的句子是否已经说了它（说了就记在那一句的 `also` 里，不再重复），没说的才用事实原文补上。
   列表题不用模型，按条目拼。
4. **核对**（`targets.audit`）：把写好的回答像模型回答一样拆成陈述，每条陈述对这条记录的 5 篇
   文档过三关。
   - 模型改写过的句子里只要有一条陈述没证据（或者这句拆不出来），就把这一句换回它所依据的
     事实原文，然后**整篇再核对一遍**，直到剩下的每一句要么是模型写的且全部陈述有证据，
     要么是某条事实的原文。所以最终文本里每一句都按它现在的样子核对过。
   - 一句话就是一条事实的原文时，核对结果就是这条事实的结论：拆出的几部分都有证据 = 通过；
     有的部分有、有的没有 = 部分不过；全都没有，或者有一部分被文档反驳 = 全部不过。
     每句记下 `check`：`parts` 拆成几条、`unsupported` 没证据的条数、`contradicted` 被反驳的条数、
     `unsplit` 没拆出来的句段数。
   - 陈述有证据、但证据不在这句话引用的文档里，不算事实的问题：把核对时找到的那篇文档补进
     引用（仍不超过 `targets.max_citations`；补不进去的记在 `check.uncited`）。
   - 只看有没有证据，不看答没答题：核对时判成 ② 的不算不过。列表题不经过这一步。
5. **核对之后怎么处理**（`targets.when_check_fails`，不用模型，可以用 `--render` 重新生成）：
   - `graded`（默认）：部分不过的事实最多写成不确定；全部不过的降一级（确定 → 不确定 → 不写）。
   - `strict`：只要有一部分不过就降一级。`keep`：不处理，只记录。

   每条事实处理后的级别记在 `pool[].final`（`1` / `4` / `null` = 不写），原来的标签仍在
   `pool[].level`。去掉事实以后重新数问点：某个问点没有事实了，记录就可能从"回答"变成
   "部分回答"或"拒答"；被去掉的事实也不再计入覆盖度的分母。
6. **成文**：每句后面是支持它的文档编号（尽量少：优先选能同时支持多条事实的文档）；
   不确定的句子 / 条目加 `(uncertain)`，但只加在文档支持不明确、或核对时被降级的事实上：只因回答关在
   换了问法后结论变了而成为 ④、文档支持明确的事实（`pool[].support_clear`），人工对照里和 ① 一样准，
   默认不加（`targets.mark_answer_flips: false`，2026-10-15 定）。这个开关也只看记录里存的内容，
   `--render` 即可生效；在这项记录之前写的 `targets.jsonl`，`--render` 会先从 `labels.jsonl` /
   `responses.jsonl` 补记每条事实的 `support_clear`；部分回答在末尾为每个没有答案的问点加一句
   `No answer was found in the search results for: <问点>`；拒答用 Trust-Align 的原句，
   问点不止一个时同样逐个列出。这三种固定写法在配置的 `targets` 一节，评测时可以原样去掉。

输出 `targets.jsonl`（每条记录一行：`pool`（每条事实的标签级别 `level` 和核对后的级别 `final`）、
`behaviour`、`sentences`（每句用了哪些事实、顺带说了哪些事实 `also`、是谁写的、是否不确定 `hedged`、
引用、核对结果 `check`、是否因核对而不写 `dropped`）、`audit`（最后一轮核对拆出的陈述、标签、
属于哪一句、哪些文档支持它，核对了几轮 `rounds`，以及被换掉的模型原句 `replaced_sentences`
和其中没证据的陈述）、`target`（最终文本）、`given`（正例 / 负例
回答各给出了 `pool` 里的哪几条））和 `targets_stats.json`。后者里的 `pooled_coverage` 是问点内部的
覆盖度：文档能回答的事实里，一个回答给出了多少；`vs_positive_response` 是只看证据时我们的
"回答 / 拒答"与数据集自带决定的对照（不受 `when_dataset_refuses` 影响，记录里对应
`evidence_behaviour`；`behaviour` 是按开关定下来的最终行为）；`replaced` 是写和核对两步里各种情况的次数
（`left_out` 模型漏掉、用原文补上的事实，`restated` 已有句子说过、没有重复的事实，`mixed` 混写，
`unsupported` 改写的句子核对不过、换回原文，`recited` 补了引用的句子）；
`facts_checked` 是原文照写的事实按标签级别（确定 / 不确定）和核对结论（通过 / 部分不过 / 全部不过 /
没核对成）的条数；`after_check` 是处理的结果（`made_uncertain` 确定改成不确定、`left_out` 不写的事实数，
`records_losing_a_fact` 少了事实的记录数，`records_left_without_facts` 因此一条事实都不剩的记录数，
`sentences_with_an_uncited_claim` 引用补不全的句子数）；`check_supported` 是最后一轮核对里有证据
支持的陈述占比。`facts`、`sentences`、`uncertain_facts` 等都按处理之后留下来的算。

改了写回答的提示词、合并规则或核对方式后要重写：先把原来的 `targets.jsonl` 和 `targets_stats.json`
改名（`--targets` 会跳过已有的记录）。文件里有按旧的核对方式写的记录时，`--targets` 会直接报错
提醒改名，不会把两种写法混在一个文件里。

### 回答关的第二眼

回答关判"回答"的几乎都对，但该判"回答"的陈述约有五分之一没判出来，成了 ②，写不进目标回答
（计划文档第 23、28 节）。第二眼只在这些地方再问一次：事实关判支持、回答关在原问题或某个改写问题上判了
"没命中"的那几次判定。第二眼只看问题和陈述，不给问点，让 Qwen 把陈述归成五类之一
（`prompts.SECOND_LOOK_SYSTEM`：重述问题的前提、给出所问的东西、解释要用到的事实、回答同一话题下的另一个问题、背景），
"给出所问的东西"和"解释要用到的事实"算命中。原问题上命中了，再把它记到问点上：只有一个问点的直接记第 1 个，
有几个问点的再问一次最接近哪个（`closest_ask_point`）。两次里有一次命中就算命中，稳定关照旧看三次是否一致。
问点、改写问题、事实关都不重跑，所以两次运行的差别只来自回答关。

```bash
# 在已有的运行上补看，结果写到新目录（只用 Qwen，不用 NLI 的卡）
NLI_GPU_COUNT=0 bash scripts/cluster/run_job.sh label --second-look --from outputs_label_full \
    --output-dir outputs_label_full_v2
# 只补看某几张标注表用到的记录（标注目录里的 key 文件、jsonl，或每行一个 id 的文本）
NLI_GPU_COUNT=0 bash scripts/cluster/run_job.sh label --second-look --from outputs_label_full \
    --only annotation_ids/second_look.txt --output-dir outputs_second_task6
# 目标回答：没变的记录已经原样复制过去，这一步只重写变了的
bash scripts/cluster/run_job.sh label --targets --output-dir outputs_label_full_v2
```

- 新目录里的 `labels.jsonl` / `responses.jsonl`：补看过的陈述记下两次的结果（`first_look`、`second_look`，
  后者含原问题上的 `category` 和每个改写问题的 `variant_categories`），
  `hits`、`variant_hits`、`flipped`、`label` 是合起来的结果；`--relabel` 会照样从这两项重新合并。
- `targets.jsonl`：源目录里写进目标回答的陈述（`targets.sources`）标签和命中都没变的记录，目标回答原样复制。
- `second_look_stats.json`：每个数据集、每一侧问了几次、命中几次，标签怎么变，答 / 拒怎么变，
  要重写目标回答的记录有多少。
- `annotation_ids/` 是几张标注表用到的记录 id（只有 id，没有结论），超算上没有本地的标注目录时用它。
- 中断后用同一条命令续跑，已写进 `labels.jsonl` 的记录跳过。`--output-dir` 不能和 `--from` 相同。
- 请求被 vLLM 拒掉（HTTP 400 等）时，这条记录算出错，不写进结果，原因记在 `second_look_errors.jsonl`，
  重跑同一条命令只做这些记录；只有输出超长才算"没命中"（`second_look.fallback`）。

### 导出微调数据

把写好目标回答的记录导出成 Trust-Align 训练脚本能直接读的格式（不用模型，几分钟）：

```bash
python scripts/train/export_training.py outputs_label_full --out-dir outputs_train
```

每个版本（`export.rules`，默认四个）一个目录，里面 SFT 和 DPO 两种格式各有 `train` / `test`：

| 版本 | 正例 |
|---|---|
| `evidence` | 目标回答，数据集拒答而文档能答时照证据回答（`targets.when_dataset_refuses=evidence`） |
| `certain` | 同上，但至少有一条确定（①）的事实才回答 |
| `follow` | 同上，但数据集拒答就跟着拒答 |
| `align` | 数据集原来的正例：对照组 |
| `evidence-plain` | 消融：`evidence` 的目标回答去掉"不确定"标记和缺答句，只剩回答 / 拒答两档 |
| `evidence-shuffled` | 消融：`evidence` 的目标回答，标记随机挪到同一数据集、同一划分的别的作答句上，总数不变（`export.shuffle_seed`） |
| `evidence-listcertain` | 消融：`evidence` 的目标回答，列表题只留不带标记的项，一项不剩就拒答（第二阶段计划 11-02） |

- `<版本>/sft/{train,test}`：`messages` = 用户消息（提示词，去掉数据集里已经套上的对话模板，
  与 SFT_Cited_Text 一致）+ 助手消息（正例）。
- `<版本>/dpo/{train,test}`：`prompt`（与数据集一字不差，带对话模板，与 Align_Cited_Text_B 一致）、
  `chosen`（正例）、`rejected`（数据集原来的负例）。
- 都是 `datasets` 的 `save_to_disk` 目录；Trust-Align 的配置里 `dataset_mixer` 指向 `<版本>/sft` 或
  `<版本>/dpo` 这一层。旁边的 `train.jsonl` / `test.jsonl` 是同样的内容，便于查看；没有 `datasets`
  包时（本地）只写这两个文件，加 `--jsonl-only` 也一样。每一行还带 `id`、`dataset`、`question`、
  `dataset_refuses`、`behaviour`，训练脚本加载时会丢掉。
- 除了正例，各版本完全相同：同一批记录（有目标回答、且数据集的正例不为空）、同一套提示词和负例、
  同一个划分。验证集按问题的哈希留出 `export.test_fraction`（默认 5%）的问题，同一问题的记录都在同一边。
  提示词里的指令不改（2026-10-15 定），评测时与 Trust-Align 同口径。
- `<版本>/export_stats.json`：每个划分、每个数据集的回答 / 部分回答 / 拒答条数，与数据集自带决定的对照
  （`vs_dataset`），带"不确定"标记和"没有答案"句子的条数，以及正负例文字完全相同的 DPO 样本数
  （`same_text_as_rejected`：这种样本对 DPO 没有作用；Align 原数据里就有 1,323 条）。
- 已有的版本目录不会被覆盖（可能已经拿去训练过），确认要换时加 `--force`；`--rules evidence align`
  只导出其中几个版本。
- `targets.mark_answer_flips: false` 时，`targets.jsonl` 里还有没记下 `support_clear` 的事实就不导出，
  提示先跑 `--targets --render`；`export_stats.json` 记下导出时的这个开关。
- 三个消融不在默认的 `export.rules` 里，要单独导出（`--rules evidence-plain evidence-shuffled evidence-listcertain`）。
  消融只有在 evidence 训练用的就是同一批目标回答时才成立：`<out-dir>/evidence` 下有以前的导出时，
  先核对 evidence 现在的正例和它逐条相同，有不同就什么都不写；没有以前的导出时提示没法核对。
  `export_stats.json` 里 `uncertain_marks` 是标记的总数，shuffled 和 evidence 应该相同。

### 微调（SFT）

第一批只做 SFT（2026-10-15 定）：用 Trust-Align 自己的 SFT 脚本（`trust_align/sft_only_out.py`）和超参数，
在 Llama-3-8B-Instruct 上分别训我们的版本和对照组。配置在 `training/sft.yaml`，与 Trust-Align 的
`sft_full_only_out.yaml` 只差：不连 wandb，不覆盖已有输出目录，每 20 步评估并保存、检查点全部保留，
梯度累积按 GPU 数换算，使批大小保持 Trust-Align 的 72。评测用哪个检查点，在验证集上生成回答来挑
（2026-10-16 定，计划文档第 14b 步），各版本用同一条规则；验证集困惑度照常记录，但不用来挑：第一次训练时
它的最低点在第 20 步，还在预热阶段。

```bash
SMOKE=1 bash scripts/train/submit_train.sh evidence     # 先跑 4 步（见下），通过了再提交正式的
bash scripts/train/submit_train.sh evidence     # 我们的目标回答
bash scripts/train/submit_train.sh align        # 对照组：同一批记录、同一划分，正例是数据集原来的
bash scripts/train/run_train.sh evidence align  # 不经过 PBS：在 GPU 节点的 shell 里后台跑，两个版本各用各的卡
bash scripts/train/train_sft.sh evidence        # 不经过 PBS，在当前终端前台跑（要先激活环境）
```

`run_train.sh` 适合登录节点卡、或不想排队的时候，在 C3-H200 的 shell 里直接用：
- 不用激活环境，像 PBS 作业一样按 `CONDA_ENV` / `ENV_BIN` 找；
- 每个版本在后台单独开一个会话跑，退出登录也不会停，输出写到 `logs/train-<版本>-<时间>.out`；
- 不指定 `TRAIN_GPUS` 时，一次挑够"版本数 × `GPU_COUNT`"张空闲显存最多的卡分给各版本，所以同时跑不会挑到同一组卡。手动指定时按版本顺序给，比如 `TRAIN_GPUS=4,5,6,7 bash scripts/train/run_train.sh evidence align`，evidence 用 4、5，align 用 6、7；
- 开跑前的检查（数据、选卡、torch 能否看到卡、输出目录）要等半分钟左右，它会等这些检查做完：没通过就把报错打印出来，通过了就打印开跑的信息，并给出 `tail -f` 和停止的命令（`kill -- -<pid>`，连 accelerate 和它的子进程一起停）；
- PBS 不知道这些进程，可能把别的作业排到同样的卡上。

两个版本同时跑时用 `TRAIN_GPUS` 给各自指定不同的卡（两个作业同时开始会看到同样的空闲卡，自动挑会挑到同一组），
或者第二个加 `AFTER=<第一个作业号>` 排在后面。

- 读 `outputs_train/<版本>/sft/{train,test}`，模型写到 `outputs_models/sft-<版本>/`（`train_config.yaml`、
  `accelerate.yaml`、`run_info.txt` 和导出时的 `export_stats.json` 也放在那里）。目录已存在就不训，免得冲掉
  训练好的模型；里面没有检查点和模型时（之前的运行在保存前就停了），提示没有作业在用的话可以删掉。训练期间每 10 秒记一次各卡显存（`gpu_memory.csv`，nvidia-smi 的读数，含同卡上别人的进程），结束时打印用到的卡的峰值。
- `SMOKE=1`：只跑 4 步，每 2 步评估并保存一次，写到 `outputs_models/smoke-sft-<版本>/`（下一次冒烟运行会先删掉它）。
  正式训练会做的事都走一遍：flash-attn 和 ZeRO-3 加载模型、训练、算验证集困惑度、存检查点、最后保存模型，
  实测 12 分钟（其中每次评估约 1.5 分钟）。PBS 的默认时限是 2 小时，作业名和日志带 `smoke-`。每个检查点和最后的模型
  都是约 16 GB 的 bf16 权重，冒烟运行留下约 50 GB，正式训练每个版本约 350 GB（第 20、40……400 步和第 408 步共 21 个检查点，加最后的模型）。
  训练结束时打印各检查点的验证集困惑度和留下的检查点个数。
- `SEED=43`：同一个版本换一个训练 seed（数据顺序）再训一次，估训练本身的噪声，写到 `outputs_models/sft-<版本>-seed43/`，
  日志名也带 `-seed43`；不设或设 42 时和原来一样（Trust-Align 的 seed）。比如 `SEED=43 bash scripts/train/run_train.sh evidence align`。
  挑检查点时版本名写 `evidence-seed43`，用的是 `evidence` 的验证集：`python scripts/evaluation/select_checkpoint.py generate evidence-seed43`。
- 用 conda 环境 `CONDA_ENV`（默认 `trust_align`，装法见下）跑，与提交时激活的是哪个环境无关；
  也可以用 `ENV_BIN=/path/to/env/bin` 指定。作业到了 GPU 节点上才找这个环境（`scripts/common/find_env.sh`：
  `conda env list`，再 `~/.conda/envs/`），找不到就停下：提交作业的 gatk1 上看不到 C3-H200 上的环境，
  提交时找不到只提示一句。在终端里 `source` 它时，换了 `CONDA_ENV` 会重新找；手动设的 `ENV_BIN` 不动。
- 环境变量：`TRUST_ALIGN`（默认 `/data/t_2014041/25_yy/projects/trust-align`）、`MODEL`（默认
  `/data/t_2014041/models/Meta-Llama-3-8B-Instruct`；路径里必须有 `llama-3`，Trust-Align 的脚本按它选对话模板）、
  `GPU_COUNT`（默认 2）、`PER_DEVICE`（默认 2）、`BATCH`（默认 72）、`TRAIN_GPUS`（手动指定 GPU，必须是 nvidia-smi
  列出的 `GPU_COUNT` 个不同编号，空闲显存不到 `MIN_FREE_MIB` 时提示；不指定就挑空闲显存最多的 `GPU_COUNT` 张，一样多时挑不忙的，每张至少 `MIN_FREE_MIB`，
  默认 120,000 MiB：冒烟运行两张卡的峰值是 106,187 和 117,435 MiB）、`DATA_ROOT`、`MODEL_ROOT`、`SMOKE`、`SEED`；PBS 的 `QUEUE` / `NODE` / `PPN` / `MEM` / `WALLTIME` / `AFTER` 同 `submit_pbs.sh`。
- 开跑前先确认 torch 在 `CUDA_VISIBLE_DEVICES=<选定的卡>` 下看得到 `GPU_COUNT` 张卡。看不到的话进程会落到 CPU 上，
  要等数据处理完、加载模型时才报 "Flash Attention 2 is not available on CPU"。
- 我们的版本要求导出时 `targets.mark_answer_flips` 是 `false`（看 `export_stats.json`），否则不训。

训练环境（超算上装一次）。Trust-Align 的 `sft_only_out.py` 用的是旧版 alignment-handbook 的
`H4ArgumentParser` / `DataArguments` 和 trl 0.11 的接口：照它 README 装最新的 alignment-handbook 会缺这两个类，
带依赖安装还会把 trl、transformers 升到接口已变的版本。所以只装训练用到的包，版本与 Trust-Align 的
`requirements.txt` 相同（`training/requirements-trust-align.txt`；那份文件里其余的 vLLM、pyserini、jupyter 等
是造数据和评测用的），alignment-handbook 用它固定的提交、不带依赖装：

```bash
conda create -n trust_align python=3.10.13          # 已有的环境也要是 Python 3.10
conda activate trust_align
pip install torch==2.4.0                            # PyPI 上的这一版是 CUDA 12.1
pip install -r training/requirements-trust-align.txt
#   装 deepspeed 时报找不到 torch：pip install --no-build-isolation deepspeed==0.14.4，再重跑上一行
AH=/data/t_2014041/25_yy/projects/alignment-handbook             # 放在仓库外面
git clone https://github.com/huggingface/alignment-handbook.git $AH   # 连不上 GitHub：gitee 导入，或本地下载后上传
git -C $AH checkout 27f7dbf00663dab66ad7334afb7a1311fa251f41
pip install --no-deps $AH
pip install --no-deps flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
#   wheel 在 https://github.com/Dao-AILab/flash-attention/releases/tag/v2.6.3；不用 wheel 就要现场编译（要 nvcc）

bash scripts/train/check_train_env.sh                     # 在 C3-H200 的 shell 里检查（gatk1 上看不到这个环境）
echo "cd $PWD && bash scripts/train/check_train_env.sh --gpu" | \
    qsub -N check-env -q gllgdx -l nodes=C3-H200:ppn=4 -l walltime=00:30:00 -j oe -o $PWD/logs/check-env.out
```

- `scripts/train/check_train_env.sh` 在长作业之前查出会让训练停下或训偏的问题：Python 版本；各包与 Trust-Align
  固定的版本是否一致（训练相关的包不一致算问题，其余只提示），有没有从环境外（用户目录）加载的包；
  alignment-handbook 的提交；`sft_only_out.py` 和它的 `utils.py` 的全部导入；`training/sft.yaml` 能否被这一版的
  参数类解析；模型目录和分词器；导出的数据能否用这个环境的 datasets 读出，我们的版本是否按丙导出；
  用 Trust-Align 的 Llama-3 对话模板和只在回答上算损失的 collator 过前 `EXAMPLES`（默认 300）条训练样本，
  数没有可学 token 的样本和被截到 2,048 的样本，并打印一条样本实际学的部分。`--gpu` 再查 GPU、bf16 和 flash-attn：
  各卡显存从 nvidia-smi 读（向 CUDA 要会在每张卡上建上下文，占满的卡上会报 out of memory），在空闲显存最多的卡上试
  flash-attn，并数出现在有几张卡够 `train_sft.sh` 用。
  有问题时退出码为 1。环境用 `CONDA_ENV`（默认 `trust_align`）或 `ENV_BIN` 指定。
- `import alignment` 时会加载 `openai_humaneval` 数据集（alignment-handbook 的 `decontaminate.py` 在导入时就读它，
  日志里那两行 "Using the latest cached version of the dataset since openai_humaneval…" 就是这个）。计算节点离线，
  靠的是 `~/.cache/huggingface/datasets/openai_humaneval` 里的缓存，不要删。
- 导出训练数据最好也在这个环境里跑：`save_to_disk` 写的格式随 datasets 版本变，高版本写的目录旧版可能读不了，
  检查脚本会报出来。

### 挑检查点（第 14b 步）

每个版本的 21 个检查点都在验证集（763 条，160 题）上生成回答，看三档行为学得像不像，按这个挑评测用的检查点
（规则 2026-10-17 定，见计划文档第 25 节）。在 C3-H200 的 shell 里：

```bash
bash scripts/evaluation/run_select.sh evidence align                   # 后台跑，一个版本一张卡
conda activate trust_eval
python scripts/evaluation/select_checkpoint.py score evidence align    # 生成完以后挑；没跑完时先算已有的检查点
```

DPO 的检查点（第 18 步）用同一条规则挑。`--prefix dpo` 读 `outputs_models/dpo-<起点>/checkpoint-*`，
版本名写起点名（`dpo.starts`），各用自己那一组（`evidence` / `align`）的验证集；`--data 文件` 让每个版本都在这个文件上
生成（`ta-repro-b192` 用 `ta-repro` 的验证集，看各检查点的行为）：

```bash
SELECT_ARGS="--prefix dpo --out-dir outputs_select_dpo" bash scripts/evaluation/run_select.sh evidence-s42 align-s42
python scripts/evaluation/select_checkpoint.py score evidence-s42 align-s42 --prefix dpo --out-dir outputs_select_dpo \
    --set select.earliest_step=60                                      # DPO 选到第 40 步或更早的，先讨论
```

- **生成**（`select_checkpoint.py generate`，由 `run_select.sh` 在后台调用）：
  - 读 `outputs_train/<版本>/sft/test.jsonl` 和 `outputs_models/sft-<版本>/checkpoint-*`；
  - 每个检查点单独开一个进程跑 vLLM（vLLM 不归还显存）；
  - 结果写到 `outputs_select/<版本>/checkpoint-<步数>.jsonl`：每条记录的输出、目标回答、生成怎么结束的；
  - 同名的 `.json` 记设置、用时、vLLM 版本和第一条提示词；
  - 已有 `.json` 的检查点跳过，中途停了重跑同一条命令就行。
- **和 Trust-Score 评测一样地生成**，照 trust_eval 的 `batch_generate` 做：
  - 提示词是记录里的用户消息，套上检查点自带的对话模板（训练时 Trust-Align 设的 Llama-3 模板），以文本交给 vLLM；
  - 解码：temperature 0.5、top_p 0.95、最多 300 个新 token、seed 42，遇到模型的 eos 就停；
  - 输出去掉首尾空白和结尾的 "End."；
  - 超过 2,048 token 的提示词不生成，记为 `prompt_too_long`。
- **认档次**（目标回答也这样认）：
  - 拒答：按 Trust-Score 的规则，与 "I apologize, but I couldn't find an answer" 的 partial_ratio 大于 85。
    装了 fuzzywuzzy 就用它自己的 partial_ratio，`trust_eval` 环境里有，又装了 python-Levenshtein，和 Trust-Score
    用的是同一个函数；没装时用按它的算法重写的版本，在 85 附近可能差一分。所以正式的打分在超算的 `trust_eval` 环境里跑，
    `selection.json` 里的 `matcher` 记了用的是哪个；
  - 其余的回答里有 "(uncertain)" 算带标记作答，没有就算作答。
- **打分和挑选**：
  - 打分用各档 F1 的平均：evidence 三档，align 两档（align 的输出带标记也算作答）；
  - 每个检查点的分数和前后各一个检查点平均，取最高的，平分时取靠后的；
  - 选到第 100 步以前的，先拿来讨论。
- **另记，不参与挑选**：带标记的比例、引用了提示词里没有的文档的条数、作答平均词数、被 300 token 截断的条数、验证集困惑度。
- **结果**写到 `outputs_select/<版本>/selection.json`。打分不需要 GPU，把 `outputs_select/` 同步回来，本地也能跑
  （用的是重写的 partial_ratio）。
- **设置和环境**：
  - 设置在 `configs/default.yaml` 的 `select` 一节；
  - 环境用 `CONDA_ENV`（默认 `trust_eval`）或 `ENV_BIN` 指定，要装有 vLLM。默认用 `trust_eval`，是因为它装的是
    trust_eval 固定的 vLLM 0.6.6.post1，第 15 步也在这个环境里生成；`data-labeling` 的 vLLM 是 0.23.0，接口和采样都不一样；
  - 选卡：`SELECT_GPUS=4,6` 手动指定；不指定就挑空闲显存最多的卡，每张至少 `MIN_FREE_MIB`（默认 80,000 MiB）。

### 下载 Trust-Align 公开的模型（第 15 步的参照行）

在能连外网的节点上：

```bash
conda activate trust_eval      # 有 huggingface_hub 就行，trust_align 环境也可以
python scripts/evaluation/download_model.py declare-lab/trustalign_llama3_8b \
    /data/t_2014041/models/trustalign_llama3_8b --revision 44cdf0daafc255499efa337b7fb16d1662a8b243
# 连不上 huggingface.co：命令前加 HF_ENDPOINT=https://hf-mirror.com
# 中途断了：同一条命令加 --resume 再跑，下完的文件跳过
```

- 这就是 Trust-Align 自己评测用的模型：Llama-3-8B 先 SFT，再从 SFT 第 110 步做 DPO，取 DPO 第 90 步（他们的评测配置里叫
  `trustalign_llama3_8b_ckpt90`）。全量权重，约 16 GB。
- 固定下载这个提交。文件直接写进输出目录，不进家目录下的缓存。
- 下完逐个对照 Hub 上该提交的文件：比大小，大文件（权重）再比 sha256。对不上就列出来、以状态 1 退出；都对上才写
  `download_info.txt`（仓库、提交、下载地址）。
- 输出目录里已经有文件时拒绝运行，除非加 `--resume`。

### Trust-Score 评测（第 15 步）

在 C3-H200 的 shell 里（`git pull` 之后，Trust-Align 公开的模型已下载）：

```bash
# 0. 试跑：每个评测集只跑前 20 条，写到另一个目录，生成、打分、汇总整条走一遍（前台，一张卡）
conda activate trust_eval
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<一张空闲卡>
python scripts/evaluation/trust_score.py generate base evidence trustalign --seeds 42 --limit 20 --out-dir outputs_trust_smoke
python scripts/evaluation/trust_score.py score base evidence trustalign --out-dir outputs_trust_smoke
python scripts/evaluation/trust_score.py report --out-dir outputs_trust_smoke
# 1. 生成：每行一张卡，后台跑；每行跑 trust.seeds 的 3 个生成 seed
bash scripts/evaluation/run_trust_score.sh generate base align evidence trustalign align-seed43 evidence-seed43
TEMPERATURE=0.1 SEEDS=42 bash scripts/evaluation/run_trust_score.sh generate trustalign evidence align
bash scripts/evaluation/run_trust_score.sh generate evidence-plain evidence-shuffled evidence-shuffled-408   # 两个消融，训完、挑好检查点以后
bash scripts/evaluation/run_trust_score.sh generate evidence-plain-seed43                                    # plain 的第二次训练
bash scripts/evaluation/run_trust_score.sh generate prompt-base                                              # 提示基线
MIN_FREE_MIB=125000 bash scripts/evaluation/run_trust_score.sh generate prompt-qwen                          # 32B，显存比例 0.85
# 2. 打分：同样每行一张卡；这一行生成完、还没打分的文件都打，原样和去掉固定写法各一次
bash scripts/evaluation/run_trust_score.sh score base align evidence trustalign align-seed43 evidence-seed43
bash scripts/evaluation/run_trust_score.sh score evidence-plain evidence-shuffled evidence-shuffled-408
bash scripts/evaluation/run_trust_score.sh score evidence-plain-seed43
# 3. 汇总：只读结果文件，同步回来以后本地也能跑
python scripts/evaluation/trust_score.py report
```

- **行**（`configs/default.yaml` 的 `trust.rows`）：每行一个模型和它的示例数（trust_eval 的 shot）。
  - 不训练的底座 `base` 给 2 个示例（1 个作答、1 个拒答），同 Trust-Score 对未训练模型的做法；其余都不带示例。
  - `align`、`evidence` 用第 14b 步选的检查点；`trustalign` 是 Trust-Align 公开的模型；
    `align-seed43`、`evidence-seed43` 是估训练噪声的第二次训练。
  - `evidence-plain`、`evidence-shuffled` 是两个消融（导出见上面"导出微调数据"），同样用第 14b 步各自选的检查点。
    `evidence-shuffled-408` 是敏感性检验：第 14b 步给 shuffled 选了训练中途的第 240 步，另评训练结束时的第 408 步。
    `evidence-plain-seed43` 是 plain 的第二次训练：plain 和 evidence 的差不比训练噪声大，照 10-18 的规则补训。
  - `dpo-align`、`dpo-evidence` 及各自的 `-seed43` 是 DPO（第 18 步）后的模型，从同名的两次 SFT 出发，检查点照第 14b 步选。
    `dpo-evidence-152`、`dpo-align-seed43-142` 是敏感性检验：这两次 DPO 第 14b 步选在训练四成处（第 60 步），另评训练结束时的。
  - `prompt-base`（Llama-3-8B-Instruct）、`prompt-qwen`（Qwen2.5-32B-Instruct）是提示基线（11-03）：不训练，示例同 `base`，
    TA 的指令后面加一句"只能答一部分就答那一部分"（行的 `addition` 引用 `trust.instruction_additions` 里的句子，示例里的指令也加）。
    一行可以有自己的 `gpu_memory_utilization`：32B 用 0.85，卡上要空出约 120 GB（`MIN_FREE_MIB=125000`）。
- **生成**（`trust_score.py generate`，由 `run_trust_score.sh` 在后台调用）：
  - 读 `paths.evidence.trust_score` 下的四个评测文件和 trust-align 仓库里 trust_eval 的提示词文件
    （`trust.prompts`，`<数据集>_refusal.json`）；
  - 提示词用 trust_eval 自己的 `construct_prompt` 拼，每题前 5 篇文档；对话模板转成文本交给 vLLM，解码
    temperature 0.5、top_p 0.95、最多 300 个新 token，输入最长 8192 token，停在模型 config.json 的 eos；
  - 每个生成 seed 单独开一个进程（vLLM 不归还显存）；seed 既是 vLLM 的 seed，也是抽示例的 seed；
  - 结果写到 `outputs_trust/<行>/t<温度>-s<seed>/<数据集>.json`，是 trust_eval 自己的生成文件格式
    （`{"data": [...], "config": {...}}`）。每条另记 `eval_id`（`trust_score/<数据集>/<序号>`，和评测侧标注的
    记录 id 一样）、生成怎么结束的（`finish_reason`）；
  - 已有的文件跳过，中途停了重跑同一条命令就行。每个评测集前重新设一次 seed，接着跑的结果和一口气跑完的一样。
- **打分**（`trust_score.py score`）：
  - 原样调用 trust_eval 的 `Evaluator`（TRUE 用 `trust.true_model`），结果写到 `<数据集>.result.json`；
  - 再把输出里的不确定标记和缺答句去掉，写成 `<数据集>.stripped.json`，打分写到 `<数据集>.stripped.result.json`。
    拒答句留着（Trust-Score 靠它认拒答）；去掉后什么都不剩的换成拒答句。没有输出变化时直接沿用原样的结果；
  - TRUE 的判定存在 `outputs_trust/true_cache/`，同一对（文档、陈述）再问时直接用，分数不变（`--no-cache` 每次都问）；
  - 第一次打分前要有 NLTK 的分句数据：没有时脚本会提示，在能上外网的节点上运行
    `python -c "import nltk; nltk.download('punkt_tab')"`。
- **汇总**（`trust_score.py report`）：每个评测集、每行，TRUST、F1_GR、F1_AC、F1_GC、作答比例，三个 seed 的平均和
  最低–最高，再列三项各自的两半（F1_GR 的拒答 / 作答 F1，F1_AC 的已答 / 可答一侧，F1_GC 的召回 / 精确）；
  原样、去掉固定写法后各一张，temperature 0.1 的单列。详细结果写到 `outputs_trust/report.json`。
- **环境和选卡**：环境用 `CONDA_ENV`（默认 `trust_eval`）或 `ENV_BIN` 指定，要装有 vLLM 和 trust_eval。
  `TRUST_GPUS=4,5,6` 手动指定，一行一张；不指定就挑空闲显存最多的卡，生成每张至少 80,000 MiB，打分至少
  40,000 MiB（`MIN_FREE_MIB`）。

### 评测集

Trust-Score 的四个评测文件也按训练侧的做法过三关，得到每道评测题前 5 篇文档"能回答的内容"，
后面用来按我们的口径判可回答性、算模型回答的覆盖度。标准答案的陈述：

- ASQA、QAMPARI：评测题第一阶段都已经拆过（ASQA 的长答案、QAMPARI 的答案列表），直接用 `outputs_full`。
- ELI5、ExpertQA：评测文件里没有长答案，只有每题 3 条由 text-davinci-003 写的陈述（Trust-Score 打分
  就用这 3 条）。把这 3 条当作一段 3 句话的答案，用第一阶段同样的方法拆成原子陈述（2026-10-15 定）。
  ELI5 有 360 道评测题在 LFQA 里拆过，评测侧不用那一份，1,000 题都用 3 条陈述。ExpertQA 是第四个
  数据集名，按 ELI5 的方式拆（自由文本、同样的示例）。

```bash
TS=/data/t_2014041/datasets/Trust-Score
# 1. 第一阶段：拆评测文件里的陈述（读出来的样本带 split=eval、source=trust_score）
bash scripts/cluster/submit_pbs.sh eli5 --data $TS/eli5_eval_top100_calibrated.json --output-dir outputs_eval \
    --set datasets.eli5.allow_non_content=false
AFTER=<上一步的作业号> bash scripts/cluster/submit_pbs.sh expertqa --data $TS/expertqa_eval_top100_calibrated.json \
    --output-dir outputs_eval
# 2. 第二阶段：四个评测集，每题前 5 篇文档
AFTER=<上一步的作业号> NLI_GPU_COUNT=3 bash scripts/cluster/submit_pbs.sh label --eval --per-dataset 0 \
    --match outputs_full outputs_eval --output-dir outputs_label_eval
```

- `--eval` 读 `paths.evidence.trust_score` 下的 `*_eval_*.json`，每题取前 `labeling.eval_docs`（5）篇文档，
  也就是评测时模型看到的那几篇；不再去掉与评测集重合的题，任何划分的第一阶段陈述都用。
- 同一道题在几个目录里都有陈述时，只用从评测文件本身拆出来的那一份（`source=trust_score`），
  所以 ELI5 评测题不会混进 LFQA 长答案的陈述。
- 记录 id 是 `trust_score/<评测集>/<行号>`，`dataset` 是评测集名。每条记录带 `trust_score`：
  Trust-Score 自己的判定（`found`：每个标准答案是否出现在这 5 篇里，即 `answers_found` 按位取或；
  `answerable`：有一个出现就算可回答）。`stats.json` 里的 `vs_trust_score` 是它和我们的
  "回答 / 部分回答 / 拒答"的对照。
- 评测集没有正负例，不跑 `--responses` 和 `--targets`。

### 给模型输出贴标签（第 16 步）

用流水线给第 15 步各行模型的回答贴标签，算 Trust-Score 量不到的几样：回答里各标签的占比、无据内容、
问点覆盖、标记和缺答句。先把评测侧被 `labeling.max_claims` 截掉的陈述补标上。

```bash
# 1. 补标：评测侧 61 题的陈述超过 40 条，后面的没标；只标这些，沿用原来的问点和前 40 条的标签
bash scripts/cluster/run_job.sh label --top-up --eval --from outputs_label_eval \
    --match outputs_full outputs_eval --output-dir outputs_label_eval_full61
# 2. 给模型回答贴标签；--limit 20 每个评测集只做前 20 条（试跑）。全量时 NLI 是瓶颈之一，可加 NLI_GPU_COUNT=2
bash scripts/cluster/run_job.sh label --outputs outputs_trust --run t0.5-s42 \
    --rows align align-seed43 evidence evidence-seed43 trustalign evidence-plain \
    --from outputs_label_eval outputs_label_eval_full61 --output-dir outputs_label_models
# 3. 汇总（不用模型）
python -m atomic.label --outputs outputs_trust --report --output-dir outputs_label_models
```

- **补标**（`--top-up`）：读 `--from` 那次运行里 `truncated_claims` 不为 0 的记录，按同样的 `--eval`、`--match`
  重新取出全部陈述；前面的必须和已标的逐条相同（不同就报错，记在 `errors.jsonl`），后面的用记录里存的问点和
  换问法过三关，重算覆盖。整条记录写到新目录，原来的运行不动。
- **读回答**（`--outputs`）：生成文件是 `outputs_trust/<行>/<运行>/<评测集>.json`，按 `eval_id` 对上评测侧的
  记录；`--from` 有几个目录时，后面的替换前面的同一条记录。生成时的文档要和评测侧标注用的一样，否则报错。
  - 拒答按 Trust-Score 的规则认（和第 14b、15 步一样）；只有缺答句、没有别的内容的回答也算拒答。
  - 缺答句（`targets.gap_sentence`）先取出来，记下说的问点；不确定标记（`targets.hedge_mark`）去掉，记下在哪一句、
    哪一个列表项；剩下的按"模型回答侧"的做法拆陈述、过三关，用的是评测侧记录的 5 篇文档、问点和换问法。
  - 评测侧能答的问点（有 ① 或 ④ 的标准陈述命中）：逐条问这些标准陈述有没有被回答说出来，用事实关判，把回答
    当作一篇文档（QAMPARI 的回答是列表，用它拆出的陈述）。
  - 缺答句说的问点，用问点匹配的提示词对上评测侧的问点，看文档能不能答、回答自己有没有答。
  - 同一题、一字不差的回答只标一次。评测侧没有记录的题（第一阶段没有陈述）不标。
- **输出**在 `outputs_label_models/<行>/<运行>/`：`outputs.jsonl`（每条回答一行：行为、缺答句、句子和陈述的
  标签与标记、问点覆盖 `coverage`、`gold_points`）、`errors.jsonl`、`stats.json`；中途停了重跑同一条命令接着做。
- **`stats.json` 的五项**（每个评测集一份，加 `all`）：
  1. `vs_ours`：按我们的可答性（评测侧的回答 / 部分回答算可答）算的两档 F1，同 Trust-Score 的 F1_GR；
     `table` 是三档对照。`vs_trust_score` 用 Trust-Score 自己的可答性，用来和第 15 步对照。
  2. `claims`：作答的回答里各标签的比例；`unsupported` 是 ③ 加证据不足（无据）；`answers_with_unsupported`
     是含无据陈述的回答的比例；`cited_document_supports` / `only_uncited_document_supports` 是有引用的陈述里
     被所引文档支持 / 只被没引的文档支持（引错了）的比例。
  3. `coverage`：只算评测侧能答的问点。`points_*` 是这些问点里回答命中（① 或 ④）的比例，`within_*` 是这些问点的
     ①④ 标准陈述里被回答说出的比例；`answered` 只看作答的回答，`answerable` 把拒答记 0，和 F1_AC 的两侧一样；
     `*_multi` 只看有两个以上问点的题。`within_*` 量的是和参考答案所挑事实的重合：模型换一个也有文档支持的
     事实来答就不算。ELI5 每个可答问点平均只有 1.45 条参考陈述，`within_*` 几乎只有 0 和 1 两种取值。
  4. `marks`：带标记和不带标记的陈述各标签的比例。
  5. `gaps`：缺答句的个数、对上评测侧问点的个数，其中文档能答的、回答自己答了的。

### 主表（第 17 步）

把第 15、16 步的结果和人工评分合成论文的表，不用模型、不用 GPU。

```bash
# 超算上（trust_eval 环境，有 nltk）
python scripts/evaluation/main_table.py --trust outputs_trust --models outputs_label_models --out-dir outputs_table
# 本地：同步回来的结果分在几个目录里，后面的目录替换前面的同一行
python scripts/evaluation/main_table.py --trust outputs_stage3/outputs_trust outputs_stage3/ablation_20261021/outputs_trust \
    outputs_stage3/plainseed43_20261021/outputs_trust --models outputs_stage3/outputs_label_models
```

- **表 1，Trust-Score：** TRUST 分评测集列出，最后一列是四个评测集的平均；带固定写法的行（evidence、shuffled）
  多一行"去掉标记和缺答句后"。F1_GR 两种可答性并排：Trust-Score 的，和我们的（评测侧的可答性，即第 16 步每条
  回答记下的 `eval.behaviour`，只算有评测侧记录的题）；分项是四个评测集的平均；任务五的人工数字附在下面。
- **表 2，我们的口径（第 16 步）：** 含无据内容的回答、含没带标记的无据内容的回答（次要）、问点内覆盖（已答一侧，
  ELI5 一格加括号）；按回答数合在一起的数字在脚注。任务七评过分（`models_score.json`）就填人工结果。
- **表 3，标记的信息量：** 带标记 / 不带标记的句子被所引文档支持的比例（TRUE，标记去掉后判）、陈述无据的比例
  （第 16 步），任务八评过分（`marks_score.json`）就填人工结果。任务八判"标记有信息量"不成立时，表 2 的
  "没带标记"一行按事先的规则删掉。
- **差值：** evidence − align、evidence − plain、plain − align 两次训练各比一次（seed 42 对 42，43 对 43），
  两次的区间都在 0 的同一边才打箭头；evidence 对 shuffled、对 Trust-Align 公开模型只作参照。区间是每个评测集里
  按题配对重抽样（`--resamples`，默认 1000 次）。
- **平均的口径：** 一行有两次训练（align、evidence、evidence-plain）取两次的平均；每次训练取各生成 seed 的平均
  （第 16 步只有 seed 42）。shuffled 第 408 步和温度 0.1 的结果在附录。
- **核对：** Trust-Score 按题重算（照 trust_eval 的 `metrics.py` 写，TRUE 的判定读 `true_cache/`），每个结果
  文件的 TRUST、F1_GR、F1_AC、F1_GC 都要和 trust_eval 自己的一致，不一致就不出表。按题重算要用 nltk 分句；
  算好的放在 `outputs_table/items/`，生成文件没变就直接用，所以在有 nltk 的环境里跑过一次以后，哪里都能出表。
- **输出：** `outputs_table/main_table.md`（中文的表，不要手改）、`main_table.json`（各行各评测集的数、差值和区间）。
- **只算一部分题：** `--drop FILE` 把 FILE（每行一个 `eval_id` 的 jsonl）列的评测题从所有按题算的数和重抽样里去掉，
  `--only FILE` 只留这些题；表 3 和人工标注的数仍是全部题的。去掉和训练数据重合的题出干净的那版表（下一节），
  换一个 `--out-dir`。

### 评测题和训练数据的重合（第 17 步）

找训练数据里换了说法的评测题（计划第 32 节，10-28）。训练题是各行训练用过的两份数据（`paths.evidence.align`、
`paths.evidence.sft`）训练、测试两部分的全部问题，评测题是 Trust-Score 的四个评测集。

```bash
# 1. 候选（有数据的地方，CPU，几分钟）
python scripts/evaluation/eval_overlap.py candidates --match outputs_full outputs_extra --out-dir outputs_overlap
# 2. Qwen 判（GPU 节点，data-labeling 环境；run_job.sh 起 vLLM，不用 NLI 卡）
bash scripts/cluster/run_job.sh overlap --out-dir outputs_overlap
# 3. 汇总，写出要读的对（哪里都能跑）
python scripts/evaluation/eval_overlap.py report --out-dir outputs_overlap
```

- **候选：** 每道评测题配上字面最近的 `--top`（默认 20）道训练题（共有内容词的 idf 之和最大），ASQA、QAMPARI
  再加标准答案对得上的（ASQA 评测题的短答案全在训练题第一阶段的长答案里，至少两个；QAMPARI 至少两个答案项相同）。
  规范化后相同的是"原文相同"，不用问。
- **判：** Qwen 只看两道题，判"同一问题 / 部分重合 / 不同"（`prompts.SAME_QUESTION_SYSTEM`，示例都是编的）。
  结果追加到 `judgments.jsonl`，只问还没有结果的对，中断了重跑同一条命令。
- **汇总：** 各评测集的候选和各判法的对数；"原文相同"和"同一问题"的对写进 `to_read.jsonl`，逐条读过、留下的评测题
  写成 `main_table.py --drop` 读的清单。
- **清单：** `configs/eval_overlap.jsonl`（10-28，149 道评测题；每行 `eval_id`、评测题、对上的训练题和来源、Qwen 的判法、
  人工读后的判法）。干净版主表：`main_table.py ... --drop configs/eval_overlap.jsonl --out-dir outputs_table_clean`。

### 拒答概率的 AUROC（第 15 步的补充）

把"分得清该拒的题和能答的题"和"拒得多不多"分开量（计划第 32 节，10-28）。

```bash
# GPU 节点，trust_eval 环境：每行一张卡，在后台跑
bash scripts/evaluation/run_trust_score.sh auroc align evidence dpo-align dpo-evidence trustalign
# 汇总（哪里都能跑）：AUROC、各组的作答比例、差值和区间
python scripts/evaluation/refusal_auroc.py report --trust outputs_trust --models outputs_label_models
# 干净版：去掉和训练题换说法重合的评测题，写成 report_clean.md / .json
python scripts/evaluation/refusal_auroc.py report --trust outputs_trust --models outputs_label_models --drop configs/eval_overlap.jsonl
```

- **打分（`score`）：** 提示词和第 15 步生成时一样（`trust_score.build_items`、聊天模板、vLLM 对文本的分词），
  后面接上拒答句（`targets.refusal`，按聊天模板渲染成助手的回答，带结束符），vLLM 只做前向。分数是拒答句本身那些
  token 的对数概率之和，即"回答以拒答句开头"，不管后面接什么（Trust-Score 也把拒答句后面接了缺答句的回答算拒答；10-29）；
  结束符的对数概率另存为 `stop`。写到 `outputs_auroc/<行>/<评测集>.json`：每题的 eval_id、`logprob`、`stop`、
  拒答句的 token 数和 Trust-Score 的可答性。已有的文件跳过，所以 10-29 以前的打分（连结束符算、没有 `stop`）要先挪开
  再重算，`report` 也不读它。
- **汇总（`report`）：** 每个评测集按可答性分组（两种口径都判能答 / 都判不能答；只按 Trust-Score；只按我们的），
  算 AUROC（不能答的题比能答的题更想拒答的概率，并列算一半），旁边是第 15 步里各组的作答比例（门槛）。
  先核对分数：第 15 步各生成 seed 都拒答的题对都作答的题，AUROC 应接近 1（括号里是连结束符算的旧分数；
  evidence 各行 ELI5、ExpertQA 的核对都不低于 0.99 才算过）。差值是各次训练配对的
  DPO − SFT、evidence − align 等，区间是各组内按题重抽样（`--resamples`，默认 1000 次）。
- **干净版（`--drop`）：** 去掉清单里的评测题（每行一个 `eval_id`），所有的数和重抽样都不含它们。
- **输出：** `outputs_auroc/report.md`、`report.json`；干净版是 `report_clean.md`、`report_clean.json`。

### DPO 的偏好对（第 18 步）

两组（evidence、align）的 SFT 模型在自己的训练记录上采样，用第 16 步的流水线把正例（各组自己的目标回答）和
采样都标一遍，比正例差的采样当负例（计划第 32 节）。现在是试点，用第 27 节诊断时那 800 条训练记录。

```bash
# 1. 采样（GPU 节点，trust_eval 环境）：每条记录温度 1.0 采 4 次
python scripts/evaluation/select_checkpoint.py one outputs_models/sft-evidence/checkpoint-408 \
    outputs_diag/evidence-train800-input.jsonl outputs_dpo/samples/evidence-train800 \
    --samples 4 --set select.temperature=1.0
# 2. 写成第 16 步读的生成文件：<行>-target（正例）、<行>-k1 … <行>-k4（第 k 次采样）
python scripts/dpo/dpo_pairs.py prepare outputs_dpo/samples/evidence-train800.jsonl \
    outputs_diag/evidence-train800-input.jsonl --row evidence --run train800 --out-dir outputs_dpo/outputs
# 3. 第 16 步，对着训练侧的标注（两组放进同一条命令，相同的文字只标一次）
NLI_GPU_COUNT=2 bash scripts/cluster/submit_pbs.sh label --outputs outputs_dpo/outputs --run train800 \
    --rows evidence-target evidence-k1 evidence-k2 evidence-k3 evidence-k4 \
           align-target align-k1 align-k2 align-k3 align-k4 \
    --from outputs_label_full --output-dir outputs_dpo/labels
# 4. 报告（哪里都能跑；FILE 是每条记录的 gold_in_docs，见下面的 report）
python scripts/dpo/dpo_pairs.py report --labels outputs_dpo/labels --rows evidence align --run train800 --records FILE
```

- **采样**（`select_checkpoint.py one --samples N`）：vLLM 的 `n`，其余照第 14b 步；每行的 `output` 是第一次，
  `samples` 里是全部 N 次。
- **`prepare`**：文档从提示词里解析（第 16 步会核对它和训练侧标注用的文档一样）；提示词太长、没生成的记录不要。
  已经写过的文件不替换，除非加 `--force`：第 16 步按编号接着做，换了文字也不会重标，所以要先删掉对应的标注目录。
- **算错**（`dpo_pairs.error`，正例和采样都用第 16 步的标注，比正例差才算；10-24 定稿），从重到轻：
  1. 拒答判断错：正例作答（部分作答也算）而采样拒答（该答却拒），或正例拒答而采样作答（该拒却答）。
     采样作答、又有 ① / ④ 陈述的，不算比正例的拒答差（F4）；
  2. 问点少：两边都作答，写到的可答问点比正例少。

  无据陈述和问点内覆盖不出对：读下来多是标注的误差（计划第 32 节）。
- **偏好对**：一条记录的前 n 次采样里有错的，取最重的那条当负例，一样重取先采到的。
  生成到 `max_new_tokens` 被截断的采样不当负例（10-24 定）。
  两种记录不论采样怎样都不出对（`dpo_pairs.held_back`）：
  - 正例拒答，文档里却有标准答案（F2）；
  - 正例作答，却没有一条 ① / ④ 陈述（F3）。
- **`report`**：
  - 要 `--records FILE …`：每条记录一行 jsonl，带 id 和 `gold_in_docs`（`dpo_sources.py` 的 `--draw-out`、
    `--align-records` 写的就是），可以给几个。
    F2 用它；标注里有记录不在文件里就停下。`gold_in_docs` 是 null 的（ELI5，无从查）不用 F2。
  - 报两组各采 1 到 N 次时能出偏好对的记录比例，按数据集分。另报出偏好对的那条采样错在哪、F2 和 F3 拦下的记录、
    采样和正例逐字相同的比例。
  - 另报把模型推向作答（采样拒答、正例作答）、文档里却没有标准答案的偏好对占多少（只算查得到的 ASQA、QAMPARI，
    采 N 次）。这是 Trust-Score 会算错的方向，计划第 32 节定的试点标准是超过 10% 先停下讨论。
  - 结果在 `<labels>/pairs.<run>.json`。
- **`export`**：一个起点（`prepare` 的 `--row`）导出一次，写到 `<out-dir>/<起点>/`，挑对和 `report` 用同一套规则。

  ```bash
  python scripts/dpo/dpo_pairs.py export --row evidence-s42 \
      --train aligntrain=outputs_train/evidence/sft/train.jsonl sftfull=outputs_train_sft_full/evidence/sft/train.jsonl \
      --test alignvalid=outputs_train/evidence/sft/test.jsonl \
      --records outputs_dpo/align_records.jsonl outputs_dpo/sft_full_draw.jsonl --out-dir outputs_dpo/data
  ```

  - `--train`、`--test` 各给几个 `RUN=FILE`：FILE 是 `prepare` 读的 SFT 导出。`train` / `test` 是 TA 的 `dpo.py` 读的
    `save_to_disk` 目录（`dataset_mixer` 指向 `<out-dir>/<起点>`），`train.jsonl` / `test.jsonl` 是同样的内容。
  - `prompt` 是 SFT 导出里用户消息的原文；`chosen` / `rejected` 是目标回答、采样原文，前后加上 `dpo.answer_head`、
    `dpo.answer_tail`（`configs/default.yaml`）。TA 的 `dpo.py` 套模板时不加 assistant 头，头放在回答前，拼起来的
    token 和 SFT 时一样（计划第 32 节）。
  - 每行另带来历：记录 id、run、数据集、错类、第几次采样、正负例的行为（`dpo.py` 读数据时只留三列，不受影响）。
    `manifest.json` 记规则、头尾字符串、各 run 各数据集各错类的对数、仓库 commit、读过的每个文件的 sha256。
  - 停下的情况：一个 run 第 16 步各行的记录对不上（作业有错没补完）；记录不在 SFT 导出或 `gold_in_docs` 文件里；
    SFT 导出里的目标回答和第 16 步标的正例不一样；目录已存在而没加 `--force`。

**没见过的题从哪儿来**（`scripts/dpo/dpo_sources.py`，只读，CPU，几分钟）：我们的 SFT 训的是 Align 的记录，在这些记录上
模型多半照抄目标；Trust-Align 自己 SFT 用的是另一份公开数据 `SFT_Cited_Text`（`paths.evidence.sft`），DPO 才用 Align。
脚本照第二阶段选记录的规则（`select_items`：每条记录、去掉评测题、第一阶段有陈述的题）取 `SFT_Cited_Text`，按题分成
我们训练过的、在验证集里的、没见过的三种，按数据集报题数、记录数和正例是拒答的记录数。

```bash
python scripts/dpo/dpo_sources.py --match outputs_full outputs_extra --out outputs_dpo/sources.json
```

`SFT_Cited_Text` 只有提示词和一个正例（`messages`），没有负例；DPO 从它只取提示词（我们的模型来答，答错的当负例）和
正例（align 组的 chosen，也是 evidence 组目标回答的事实来源之一）。`--compare` 把没见过的题的这两样和我们 SFT 训过的
Align 记录逐数据集对比：提示词版式（模型看到的用户消息，问题、文档标题和正文换成占位符后剩下的指令和排版）、每篇文档词数、
正例的拒答句、句数、词数、引用（没有引用的句子、一句引用超过 3 篇、引用了不存在的文档），以及正例拒答和"标准答案在不在
文档里"的交叉（ASQA 用子问题的短答案，QAMPARI 用答案项；ELI5 无从查，只是粗查）。`--examples FILE` 按固定种子抽记录
写成文本：没见过的题每个数据集作答、拒答各 4 条，Align 各 2 条。

```bash
python scripts/dpo/dpo_sources.py --match outputs_full outputs_extra --compare \
    --examples outputs_dpo/source_examples.txt --out outputs_dpo/sources_compare.json
```

`--draw N --draw-out FILE` 从没见过的题的记录里每个数据集随机抽 N 条（`--seed`，默认 0），每条一行 jsonl：
id、数据集、问题、正例是否拒答、`gold_in_docs`。文件已存在时不重抽（抽样一旦拿去标注就不能换）。
`--match`、`--any-split` 要和标注时一样。`atomic.label --only FILE` 只标这些记录（不管 `--per-dataset`，每条都标），
`dpo_pairs.py report --records FILE` 读回 `gold_in_docs`，F2 要用。

```bash
python scripts/dpo/dpo_sources.py --match outputs_full outputs_extra --any-split --splits train \
    --draw 200 --draw-out outputs_dpo/sft_pilot_draw.jsonl --out outputs_dpo/sft_pilot_sources.json
python -m atomic.label --source sft --per-dataset 0 --all-records --any-split --match outputs_full outputs_extra \
    --only outputs_dpo/sft_pilot_draw.jsonl --output-dir outputs_label_sft_pilot
```

`--align-records FILE` 给 Align 训练部分的每条记录写一行，格式同上（我们 SFT 的训练集和验证集都出自这一部分），
是在 Align 记录上出偏好对时 `dpo_pairs.py report --records` 要的文件。`--match`、`--any-split` 同样要和标注时
（`outputs_label_full`）一样。

```bash
python scripts/dpo/dpo_sources.py --match outputs_full outputs_extra --any-split \
    --align-records outputs_dpo/align_records.jsonl --out outputs_dpo/align_records_sources.json
```

### DPO 训练（第 18 步）

从第 14b 步给每次 SFT 选的检查点出发（`configs/default.yaml` 的 `dpo.starts`：`evidence-s42`、`evidence-s43`、
`align-s42`、`align-s43`），用 Trust-Align 自己的 DPO 脚本（`trust_align/dpo.py`）和超参数，在各自的偏好对
（`dpo_pairs.py export`）上训。配置在 `training/dpo.yaml`，与 Trust-Align 的 `dpo_full_align.yaml` 只差：不连 wandb，
不覆盖已有输出目录，检查点全部保留（每 20 步一个），梯度累积按 GPU 数换算、使批大小保持 Trust-Align 的 64
（它的 `dpo.sh` 用 2 张卡 × 每卡 2 × 累积 16），seed 跟起点走（42 / 43）。评测用哪个检查点照第 14b 步挑。
起点还可以带三项（都可省）：`data` 偏好对的目录名（默认同起点名）、`batch` 批大小（默认 64）、`checkpoint_every`
每几步验证、存一次（默认 20）。

```bash
# trust_align 环境：导出（save_to_disk 的格式随 datasets 版本变，在训练的环境里导出），再逐 token 核对
python scripts/dpo/dpo_pairs.py export --row evidence-s42 --train ... --test ... --records ...   # 见上一节
python scripts/train/check_dpo_data.py evidence-s42 evidence-s43 align-s42 align-s43
TASK=dpo SMOKE=1 bash scripts/train/submit_train.sh evidence-s42    # 先跑 4 步
TASK=dpo bash scripts/train/submit_train.sh evidence-s42            # 正式的；或在 GPU 节点上：
TASK=dpo bash scripts/train/run_train.sh evidence-s42 align-s42     # 不经过 PBS，各用各的卡
```

- **`check_dpo_data.py`**（不用 GPU）：按 `dpo.py` 的做法读数据、设分词器（pad；路径含 `llama-3` 时才换的模板），
  用 trl 自己的 `_tokenize`（DPOTrainer 处理数据用的函数）给每一对编码，和 SFT 时同样一问一答的编码
  （`apply_chat_template`，同 `sft_only_out.py`）逐个 token 比：
  - `chosen` / `rejected` 是头 + 回答 + 尾，首尾没有空白（SFT 的模板会去掉，DPO 的回答不去）；
  - prompt + 回答的 token 和 SFT 的完全一样：1 个 BOS、模板只套一次、有 assistant 头、回答的 `<|eot_id|>` 后面没有第二个 eos；
  - labels 正好遮住提示词，回答的 token 全留着；
  - 分词器的对话模板是 SFT 用的那个，eos 是 `dpo.answer_tail`，有 pad。
  - 超过 `max_length` 的对另报（trl 会截断，不算错）。结果写到 `<data-root>/<起点>/token_check.json`，带数据文件的
    sha256 和起点路径；有问题时退出码为 1。起点带 `data` 时读、写的是 `<data-root>/<data>/`。
- **`train_dpo.sh <起点>`**：照 `train_sft.sh`，在 Trust-Align 仓库下原样跑 `dpo.py`。只训核对过的数据：
  `token_check.json` 要通过、查的是这个起点、`train.jsonl` / `test.jsonl` 之后没变过。写到 `outputs_models/dpo-<起点>/`，
  把偏好对的清单、核对结果、实际用的配置、两个仓库的 commit 一起存进去；训完打印验证集上各步的损失、奖励准确率和奖励差。
  `SMOKE=1` 跑 4 步到 `smoke-dpo-<起点>/`。GPU、端口等设置同 `train_sft.sh`；批大小是起点的 `batch`（默认 64），
  梯度累积 = 批大小 / (`GPU_COUNT` × `PER_DEVICE`)，环境变量 `BATCH` 设了就必须等于它。
  - `EVAL_ONLY="名字=路径 名字=路径 ..."` 不训练：对每个模型照样跑 `dpo.py`，但学习率 0、只走 1 步，最后那次验证给出它在
    这个起点验证对上正例、负例的平均对数概率（策略和参考是同一个模型，奖励为 0）。结果在
    `outputs_models/dpo-eval-<起点>/<名字>/eval_results.json`，存下的权重读完就删；已有结果的模型跳过，所以停了可以接着跑。
    不要求逐 token 核对（不改模型；数对不对由 `ta_lineage.py fingerprint` 拿两边的 DPO 日志验算）。
- `submit_train.sh`、`run_train.sh` 加 `TASK=dpo` 就改跑 `train_dpo.sh`，作业名和日志名是 `dpo-<起点>`（`EVAL_ONLY` 时是 `dpo-eval-<起点>`）。

### 找缺口的小试点

比较两种没有标准答案时找出"文档没覆盖什么"的方法：列要点（只看问题列要点，逐点只从文档作答，再核验）和假设—检验（无文档作答多次，拆成陈述，文档沉默的切题陈述算缺口）。判法和真值见第二阶段计划 11-02。

**11-02 跑完，两种都没过线，缺答句只作描述。** 结果见计划"缺口小试点的结果"。

```bash
python scripts/evaluation/gap_pilot.py draw                      # 从 outputs_label_full 抽训练侧 ASQA，不用卡
bash scripts/cluster/run_job.sh gap --out-dir outputs_gap_pilot  # Qwen 和 NLI；重跑只做没做完的
python scripts/evaluation/gap_pilot.py report                    # 不用卡；判法写在 gap_pilot.verdict
```

- 真值是 ASQA 人写的子问题和短答案在不在文档，不靠我们的流水线；评测集不碰。
- 设置在 `gap_pilot`。输出：`draw.jsonl`、`results.jsonl`、`errors.jsonl`、`stats.json`、`report.json`。
- 本地可以加 `--mock` 走通流程，结果没有意义。

### 完整系统（生成之后核验）

用第 15 步的生成和第 16 步的标签，不再问模型：删无据和不切题的句子，给支持不明确的陈述加标记，一条可用的陈述都没有就拒答。目标和判法见第二阶段计划 11-02。

```bash
python scripts/evaluation/posthoc.py light     # 轻量版的分数：一张卡，只要 DeBERTa，不要 Qwen；data-labeling 环境
python scripts/evaluation/posthoc.py build     # 不用卡：写 outputs_trust/<行>+<变体>/，最后一行是要打分的行
python scripts/evaluation/trust_score.py score <那些行>    # TRUE，trust_eval 环境，一张卡
python scripts/evaluation/posthoc.py report    # 不用卡：outputs_posthoc/report.json、report.md
```

- 变体：`delete` 只删；`gated` 删加标记；`gated-bg` 留下不切题但有依据的句子（敏感性检验）；`light` 不用 Qwen，按句子只用 DeBERTa。
- 设置在 `posthoc`：哪些行做哪些变体、判哪些系统、基线。
- `build` 不覆盖已有的变体（可能已经打过分），要重做加 `--force`。第 16 步标的回答和生成文件不一致时会停。
- `report` 要 nltk（trust_eval 环境有），按题重算的 TRUST 和 trust_eval 对不上就不出表。
- 风险由 TRUE 和 MiniCheck 各判一次（MiniCheck 的判定见下一节）。目标一按 TRUE 判过，MiniCheck 只补报，不改判定。
- 缺答句（`targets.gap_sentence`）不进风险：它只说哪个问点没找到答案，不是陈述（11-06 用户定；以前不带引用，被算成无据）。
- `report` 还判对比行（`posthoc.compare`，计划"11-03 对比行"）：
  - ① 相同核验比生成模型，② 相同生成模型比核验（SC），③ 端到端，④ 闸门对别的生成模型是否也降风险；
  - 两次 DPO 训练都过才算过，两个判官都过才写结论；④ 只看 MiniCheck；
  - 还没跑的行报"还没有结果"；缺部分证据题的对比行不进比较，目标一的题不变。
  - 别的规模的生成模型（`posthoc.compare.references`，现在是 `prompt-qwen`）在 ① ③ 只报数、不判，写法里照列原来的线会怎么判；④ 照常判。

### 风险的第二个判官：MiniCheck

Bespoke-MiniCheck-7B 判 `posthoc.py report` 问 TRUE 的那些句子：所引文档（前三篇）拼起来，对上去掉引用和标记的句子；QAMPARI 是"问题 + 项"。

```bash
python scripts/evaluation/download_model.py bespokelabs/Bespoke-MiniCheck-7B /data/t_2014041/models/Bespoke-MiniCheck-7B \
    --revision 1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8
python scripts/evaluation/minicheck_judge.py count     # 不用卡（要 nltk）：每行多少句、判了多少
python scripts/evaluation/minicheck_judge.py check     # 一张卡，trust_eval 环境：只判模型卡的例子
python scripts/evaluation/minicheck_judge.py judge     # 一张卡：判还没判的，再跑 posthoc.py report
```

- 问法照 MiniCheck 自己的代码（`Liyan06/MiniCheck`，提交见 `minicheck.code`）重写，不装它的包：
  - 它的系统提示和用户提示，套模型的对话模板，贪心生成 1 个 token，取前 5 个 token 的概率；
  - "yes"（不分大小写）的概率加起来，大于 0.5 算支持；
  - 文档按 MiniCheck 的办法分句、切块（这里的文档总是一块）。
- 和 MiniCheck 不同的一处：陈述整条判，不再拆句，和 TRUE 一样。散文句本来就是一句，"问题 + 项"拆开就成了一个问句和一个光名字。
- `judge` 先判模型卡的例子，标签不是 [1, 0]、或"yes""no"两个 token 的概率合计不到一半，就停下不判。
- 判定在 `<第一个 --trust>/minicheck_cache/<模型目录名>/`，格式同 `true_cache`，多出 `p`（P(yes)）。每次 `judge` 在 `judge_runs.json` 里记下版本、例子的概率和判了多少对。
- 默认判 `posthoc.py report` 读的所有行，只判打过分的行；重跑只判还没判的对。
- 模型仓库里有 InternLM2 分词器的代码，要 `trust_remote_code`（MiniCheck 自己也开）。模型许可证是 CC BY-NC 4.0。

### 对比行：Sufficient Context（完整版）

比较 ② ③ 的 SC 行（Joren et al., ICLR 2025）：判"文档够不够回答"加模型的自评置信度，进逻辑回归；预测这题的回答有无据句子的概率超过阈值，就整题拒答。做法见第二阶段计划 11-04。

```bash
python scripts/evaluation/sufficient_context.py rate        # 一张空出约 95 GB 的卡（Qwen2.5-32B，显存比例 0.65）：每道评测题判够不够
bash scripts/evaluation/run_trust_score.sh sc-sample dpo-evidence dpo-evidence-seed43 trustalign   # 每行一张卡：每题再采 20 个回答
bash scripts/evaluation/run_trust_score.sh sc-ptrue dpo-evidence dpo-evidence-seed43 trustalign    # 每行一张卡：每个回答的 P(True)，两种评法
python scripts/evaluation/sufficient_context.py build       # 不用卡（要 nltk）：回归、阈值，写 posthoc.compare.sc 的行
python scripts/evaluation/trust_score.py score <那些行>      # TRUE；再跑 posthoc.py report
```

- **判够不够：** 作者公开的 1-shot 提示词原样（`hljoren/sufficientcontext` 的 README，提交见 `sufficient_context.prompt_commit`；同论文附录 C.1），问题和前 5 篇文档照 trust_eval 的样子填进去，时间戳见 `sufficient_context.timestamps`。读回复里最后一个 `{"Sufficient Context": 0/1}`，读不出的算不够；一个集里读不出的超过 1%，`build` 停下。
- **P(True)：** 每行照第 15 步的提示词和解码，每题再采 20 个回答（seed 和第 15 步不同）。每个回答问一次"这个回答对不对"（提示词是我们写的，带 5 篇文档），读第一个 token 在 "True""False" 之间的概率；一题取 20 个的平均，拒答的回答也照样问。评的模型有两种：行自己的模型（`self`），和 Llama-3-8B-Instruct（`base`）。
- **回归：** 每集、每行、每个判官、每种评法各一个，特征是够不够和 P(True)，标签是读者看到的回答（seed 42）里有没有判官不支持的不带标记的句子。题目按题号哈希分两半交叉拟合；L2 同 sklearn 默认（C = 1），不做超参搜索。
- **阈值：** 长答案三集一个、QAMPARI 一个，定在部分证据题上：风险不超过对齐的行（`posthoc.compare.sc` 的 `align`）时覆盖度最高；到不了就取风险最低的，报告里注明。两种评法取覆盖度高的那种。阈值定下后用到全部题，拒答的回答换成 TA 的拒答句。
- **行：** `posthoc.compare.sc` 每行写明加 SC 的行、定阈值的判官和对齐的行，共 8 行：两次 DPO 训练各两个判官（②），TA 公开对两次训练各两个判官（③）。行写到 `outputs_trust/<行>/t0.5-s42/`，旁边的 `sc.json` 记阈值、两种评法的结果和回归系数；`outputs_sc/build.md` 汇总。
- 已有的文件都跳过，断了重跑同一条命令；`build` 不覆盖已有的行，要重做加 `--force`。

### 整题做法再补两种（计划 11-09，下一步第 1 项）

在比较 ② 的起点上（我们的两次 DPO 训练，对齐的行和判官同 `posthoc.compare.sc`），一次只用一个信号决定整题答还是拒，和闸门比回答完整度。不跑模型，也不重跑判官：被拒的题按拒答算，作答的题用起点原来的判定。

```bash
python scripts/evaluation/whole_question.py report   # 不用卡（要 nltk）：outputs_whole_question/report.json、report.md
```

- **只用 P(True)：** 题级 P(True)（`outputs_sc/ptrue/`）低于阈值就拒答。阈值选法同 SC：风险不超过对齐的行时覆盖度最高，到不了取风险最低的；两种评法取对它有利的。判法同比较 ②。
- **只用够不够：** Qwen 判不够（`outputs_sc/sufficiency/`，读不出的算不够）就拒答，只有一个工作点。判法用目标一的线。
- **整题选择的上界：** 按判官自己判的每题无据比例拒答，阈值选法同上。用了评测的标签，只报不判。
- 题和重抽样同 `posthoc.py report`（部分证据题、`posthoc.seed`、`posthoc.resamples`）；有的行缺部分证据题就停下。作答率、AC_answered、F1_AC 并排报，不进判定。

### 稳定关能否标得更准（计划 11-09）

```bash
python scripts/annotation/stability_rules.py report   # 本地（标注只在本地），不用卡：outputs_stability/report.json、report.md
```

四条候选规则（R1 证据冗余、R2 连续支持分数，各加或不加"有文档矛盾就标"）只读记录里已存的逐篇判定。

要用模型的两种扰动（C 裁决多采样、D 陈述改写），只能去掉现行规则的标记：

```bash
python scripts/annotation/stability_probe.py ids      # 本地：annotation_ids/stability_probe.jsonl（只有 id，进 git）
bash scripts/cluster/run_job.sh probe                 # 超算，Qwen 和 NLI：outputs_stability_probe/probes.jsonl，可续跑
python scripts/annotation/stability_rules.py report --probes <outputs_stability_probe 的位置>   # 本地
```

设置在 `configs/default.yaml` 的 `stability_probe`。在任务二上挑出不带标记的不比现行规则差、又标得最少的一条，在任务十上确认：带标记的比例可靠地更低，且不带标记里不完全有据的比例不高出 2 个百分点。判法和结果见计划"11-09"。

### 现成的校验器（计划 11-09，下一步第 2、6 项的对手）

```bash
python scripts/evaluation/download_model.py vectara/hallucination_evaluation_model <verifiers.hhem.model> --revision <verifiers.hhem.revision>
python scripts/evaluation/download_model.py google/flan-t5-base <verifiers.hhem.foundation> --revision <verifiers.hhem.foundation_revision> \
    --exclude "*.bin" --exclude "*.msgpack" --exclude "*.h5" --exclude "model.safetensors"   # 只要配置和分词器
python scripts/evaluation/verifiers.py check hhem     # 卡或 CPU 都行：模型卡的 7 对例子，和卡上的分数比
```

- **HHEM-2.1-Open：** 推理照它仓库里 `modeling_hhem_v2.py` 另写，不开 `trust_remote_code`，它的代码不执行。flan-t5-base 的编码器加二分类头，权重只读 `model.safetensors` 里的张量并核对 sha256；"前提、假设"填进模型卡的提示词，分数是第一个位置上类别 1（consistent）的 softmax 概率。flan-t5-base 只下配置和分词器，两个仓库都钉提交。
- `check` 一批和逐对各算一遍，和卡上的分数差超过 0.001 就停下，不能用。
- **AlignScore-large：** 推理照它 `inference.py` 的 nli_sp 另写，不装它的包。检查点是 Lightning 的 pickle，只用 `torch.load(weights_only=True)` 读，读不了就不用；`inspect alignscore` 先用 pickletools 列出它引用的类，不反序列化。README 没给分数，`check alignscore` 只核对两对例子的方向（一致的 > 0.5，不一致的 < 0.5）。

### NLI 校验器删句子，对闸门（计划 11-09，下一步第 2 项）

```bash
python scripts/evaluation/verifier_sweep.py score     # 卡（trust_eval 环境）：两次训练的原样回答，每句对 5 篇文档，四个校验器
python scripts/evaluation/verifier_sweep.py true      # 卡（trust_eval 环境）：ELI5、ExpertQA 新文本的回答完整度要问的 TRUE，只补缺的
python scripts/evaluation/verifier_sweep.py report    # 不用卡（要 nltk）：outputs_verifier_sweep/report.json、report.md
```

- **对手：** 每句（QAMPARI 每项）在 5 篇文档上取最高分，低于阈值就删，全删就拒答，不加标记；阈值是 `verifier_sweep.thresholds` 加上 0。
- **对比：** 同一起点的闸门"只删"变体；在回答完整度不低于它的阈值里取最低的一个，比 MiniCheck 判的无据率，两次训练都可靠地更高才算闸门胜。加标记的主系统并列报。

### 闸门和逐句过滤哪里不一致、逐句过滤对整题做法（计划 11-11，第 2 项的 d、b）

```bash
python scripts/evaluation/gate_vs_filter.py report                     # 不用卡（要 nltk）：outputs_gate_vs_filter/report.json、report.md、units.jsonl
python scripts/evaluation/whole_question.py report --ours true@0.50    # 不用卡（要 nltk）：outputs_whole_question_true/report.json、report.md
```

- **d（只描述，不判）：** 部分证据题上，TRUE 过滤（0.50）读的每个句子（QAMPARI 每项）按文本重叠对到第 16 步记录里的句子，分成两边都留、只闸门留、只 TRUE 留、都删，闸门改写、对不上另列。每格报：
  - MiniCheck 判的有据比例；
  - TRUE 最高分那篇在不在所引文档里；
  - QAMPARI 的项是不是标准答案；
  - 闸门删它的原因；
  - 裁决的两种读法下闸门怎么处理（裁决过的全当不支持，或全当支持）。

  `units.jsonl` 每个单位一行。
- **b：** `--ours <校验器>@<阈值>` 把整题做法比较里"我们"那一行换成第 2 项的逐句过滤，对手另加离线重拟合的 SC；只用 MiniCheck 判、定阈值。加标记的闸门走同样的做法和线，作参照。不加 `--ours` 时同上面"整题做法再补两种"一节。

### 不要 Qwen 裁决的事实关（计划 11-11，第 2 项的 c）

```bash
python scripts/evaluation/posthoc.py build                       # 不用卡：<起点>+strict、<起点>+strict-gated（posthoc.rows 里的两次 DPO 训练）
python scripts/evaluation/trust_score.py score <这 4 行>          # 卡：TRUE
python scripts/evaluation/minicheck_judge.py judge <这 4 行>      # 卡：句子换成陈述以后有新文本
python scripts/evaluation/strict_gate.py report                  # 不用卡（要 nltk）：outputs_strict_gate/report.json、report.md
```

- **strict：** 两个 NLI 不一致、由 Qwen 裁决的逐篇判定一律算不支持，从第 16 步记录里存的判定重新定类（`posthoc.arbitration_read`），其余同闸门；`strict-gated` 加标记。不改判定重新定类和记录不一致时不建。
- **判：** strict 对闸门（都只删），MiniCheck 无据率差的区间上界 < 0、两次训练都过，才写"裁决放进了无据的内容"。`strict-gated` 对加标记的闸门、strict 对 TRUE 逐句过滤（0.50，和按 strict 的回答完整度重新选的阈值）只报。strict 只作变体，主系统不换。

### 推理代价（计划 11-11）

```bash
bash scripts/cluster/run_job.sh cost                     # 超算，Qwen 和 NLI：闸门在 gate_cost.row 的部分证据题上重跑，数调用和 token -> outputs_gate_cost/gate.json
python scripts/evaluation/gate_cost.py count             # 不用卡（要 nltk 和分词器）：TRUE 逐句过滤的对和 token、生成的 token、各模型参数 -> count.json
python scripts/evaluation/gate_cost.py report            # 任何地方：report.json、report.md
```

- **闸门：** 主数是推理时要做的：拆问点、拆回答、事实关、回答关，不做换问法，也不做只为评测的步骤（`label_output(evaluate=False)`）。第 16 步实际跑的做法（加换问法）并列。每种做法、每个集单独跑，跑之前清空缓存，计数取前后 stats 之差。
- **TRUE 逐句过滤：** 第 2 项打分的单位 × 5 篇文档。**生成（参照）：** 生成时记下的 token。
- 只数调用和 token，不计时。算力约为 2 × 参数 × token，只表示量级。`gate --mock --limit N` 用假模型走通管道。

### 创新点二的三项检查（计划 11-15、11-16，都不用卡）

```bash
python scripts/evaluation/evidence_vs_align.py report   # 要 nltk：outputs_evidence_vs_align/（A0，只报不判）
python scripts/evaluation/copy_rate.py report           # 要 nltk：outputs_copy_rate/（E17 复制度，只报不判）
python scripts/evaluation/evidence_probe.py build       # 本地即可：outputs_evidence_probe/variants.jsonl、leakage.md（探针的变体和泄露检验）
```

- **A0：** 部分证据题上只换训练目标的两组（evidence 对 align），原样和接闸门，报差和区间。
- **E17：** 复制度照 ASC 的定义：和提示中文档至少连续 5 个词逐字相同的部分，占一句的一半以上算照抄。分开报照抄句和自写句的 MiniCheck 无据率，看闸门降无据率是不是只靠多留照抄的句子。设置在 `copy_rate`。
- **探针：** P1 换掉全部支持文档，P2 换掉一个答案项的支持文档。每集、每种探针各抽 100 道部分证据题；P2 只抽拿走一项后别的项还有支持的题（ELI5 只有 19 道）。删除、随机替换、词重合匹配的替换三种改法各造一份，看表面特征能不能看出"被改过"。设置在 `evidence_probe`。

### 匹配子集（老师 11-13 的建议；线 11-20 用户确认）

```bash
python scripts/evaluation/matched_subset.py report   # 要 nltk：outputs_matched_subset/report.md
```

- **问的问题：** 作答率和回答长度配平以后，我们的模型的回答是否仍比 align 的更有据。
- **做法：** 只用两边都作答的题；每个回答按自己的词数分档（<15、15–25、25–40、≥40），一档里两边都至少 10 条才比，各档按两边的回答数加权。主指标是 MiniCheck 判的全部句子无据率，带标记的也算。
- **判：** ELI5、ExpertQA 两集平均，"我们 − align"的区间上界 < 0，两次训练都过。11-15 的逐题配对版（长度比 0.8–1.25）只报：ELI5 只能留下十几道题。设置在 `matched_subset`。

### 实验 C：证据不足探针（计划 11-15、11-16）

```bash
python scripts/evaluation/evidence_probe.py build                     # 不用卡：variants.jsonl、leakage.md
python scripts/evaluation/evidence_probe.py sets                      # 卡（TRUE），trust_eval 环境：核替换文档，写 outputs_evidence_probe/sets/<P1|P2>/
bash scripts/evaluation/run_trust_score.sh probe evidence align evidence-seed43 align-seed43 dpo-evidence dpo-evidence-seed43 trustalign
python scripts/evaluation/evidence_probe.py score                     # 卡（TRUE）：ELI5、ExpertQA 的回答对标准陈述
python scripts/evaluation/evidence_probe.py report                    # 任何地方：outputs_evidence_probe/report.md
```

- **题：** 用 build 的词重合匹配替换。`sets` 照 Trust-Align 给评测集标 `answers_found` 的办法核每篇替换进来的文档：ASQA、QAMPARI 是别名在文中且 TRUE 确认（别名作为整词出现也算），ELI5、ExpertQA 是 TRUE 判它支持某条标准陈述。含答案的换成下一篇最接近的。替换文档的标记全为 0，核完再报一次泄露检验。
- **生成：** 第 15 步的 `trust_score.py generate` 原样，在 `posthoc.run`（t0.5-s42）上，输出到 `outputs_probe_trust/<探针>/<行>/t0.5-s42/`。探针题的 `eval_id` 是 `evidence_probe/<探针>/<集>/<序号>`。
- **判：** 去掉标记和缺答句以后的回答，evidence − align，两次训练都要过：P1 拒答率差下界 > 0；P2 被拿走的项写出率差上界 < 0，且仍有支持的项回答完整度差下界 > −5。四个集各自平均再平均，各集内按题重抽样。dpo-evidence、Trust-Align 公开模型和原文档上的同一批题只报。设置在 `evidence_probe`。

### 实验 B：判定挑的事实对随机挑的事实（计划 11-15、11-16）

```bash
bash scripts/cluster/run_job.sh factshuffle                                          # 卡（Qwen、NLI）：outputs_label_full/targets_factshuffle.jsonl
python scripts/train/export_training.py outputs_label_full --rules evidence-factshuffle   # 导出
bash scripts/train/run_train.sh evidence-factshuffle; SEED=43 bash scripts/train/run_train.sh evidence-factshuffle
python scripts/evaluation/factshuffle_report.py report                               # 要 nltk：outputs_factshuffle/report.md
```

- **打乱版目标：** 和 evidence-plain 一样作答或拒答、写一样多的事实（确定、不确定各几条也一样）、每句引一样多的文档。只有写哪几条换成从这条记录的全部陈述里随机抽，引用的文档也随机挑。Qwen 用同一个提示词写，不做写后核对。
- **判：** ELI5、ExpertQA 两集平均的 TRUST 和 MiniCheck 无据率。evidence-plain 对打乱版，同 seed 配对，都用第 408 步，还要超过训练噪声。设置在 `factshuffle_report`。
- **更严的一臂（计划 11-17）：** `run_job.sh supportshuffle`（`factshuffle.py build --pool supported`）只在事实关通过的陈述（①②④）里随机挑，写到 `targets_supportshuffle.jsonl`；导出规则 `evidence-supportshuffle`；`factshuffle_report.py report --arm supportshuffle` 只按 TRUST 判，设置在 `supportshuffle_report`，结果在 `outputs_supportshuffle/`。导出要在 trust_align 环境里做。
- **重做的一臂（计划 11-18）：** 两个打乱臂都随机引文档，而无据率和 F1_GC 都是对着所引文档判的，差几乎全在引用上。`run_job.sh supportcite`（`--pool supported --cite support`）用同样的抽法，每句照 evidence 的办法引支持它的文档（`targets.cite`），写到 `targets_supportcite.jsonl`；导出规则 `evidence-supportcite`；`factshuffle_report.py report --arm supportcite`，设置在 `supportcite_report`。
- **不看引用的内容核对（只报）：** `minicheck_judge.py judge --passage all <行>` 把同样的句子对着题目的全部五篇文档判；报告里多一列"无据率（五篇）"，并列出 TRUST 的三项。

### 证据对照训练（计划 11-27、11-28，阶段一）

```bash
python scripts/train/contrast.py plan                                 # 不用模型：outputs_contrast/plan.jsonl、pool.jsonl
CUDA_VISIBLE_DEVICES=<卡> python scripts/train/contrast.py retrieve   # thinkcite 环境（sentence-transformers、GTR）：candidates.jsonl
CUDA_VISIBLE_DEVICES=<卡,卡,...> python scripts/train/contrast.py screen --set nli.replica_devices=all
                                                                      # 标注环境（NLI）：screened.jsonl，接着写 variants/{labels,responses}.jsonl；
                                                                      # 先问 DeBERTa，它没拒的才问 TRUE；TRUE 在每张可见的卡上各放一份
bash scripts/cluster/run_job.sh label --targets --output-dir outputs_contrast/variants   # Qwen、NLI：变体的目标
CUDA_VISIBLE_DEVICES=<卡> python scripts/train/contrast.py verify     # NLI：verified.jsonl
python scripts/train/contrast.py export                               # trust_align 环境：outputs_train/evidence-contrast、outputs_dpo/data/evidence-contrast
python scripts/train/contrast.py leak                                 # 不用模型：outputs_contrast/leak.json
```

- **两种变体：**
  - none：把支持任一可写陈述（标准答案和正例里的 ①④）的文档全部换成干扰文档，目标应为拒答；
  - part：按记录 id 的哈希挑一条写进目标的事实，换掉它的全部支持文档，要求别的事实仍有文档支持，目标少写这一条（共享这些文档的事实一起没了）。
- **干扰文档：**
  - 来源：训练划分里别的题的文档，按 GTR 和问题的相似度排，取前 `contrast.candidates` 篇，逐篇筛；
  - 筛法：两个 NLI 模型对这条记录的任一陈述（标准答案和正例的全部陈述）判蕴含，或 DeBERTa 判矛盾 ≥ 0.5，就不用；QAMPARI 上，提到列表项的也不用；
  - 换进去的文档占被换文档的位置，篇数和其余文档的编号不变。
- **变体的目标：** 留下的文档沿用存下的逐篇判定，干扰文档用筛的分数，重新贴标签，再用 `atomic.label --targets` 写，和原目标同一套引擎。
- **核对**（`verify`；gemini/32 第 2.3 节）：
  - none 必须拒答；
  - part 不能拒答，被撤的事实也不能还被新目标蕴含（任一 NLI 模型判蕴含即丢）。
- **混入**（`export`）：
  - 核对过的 part 全用；
  - none 按哈希顺序补到每个划分、每个集的拒答比例和 align 相同。
- **偏好对：**
  - 训练划分抽 `contrast.dpo_groups` 组，按各集变体数分配，每集内 none、part 各半；
  - 每组正反各一对：(q, D′) 上 y*(D′) 优于 y*(D)；(q, D) 上 y*(D) 优于 y*(D′)。
- **泄露检验：** 照探针的做法，用表面特征分辨原文档和变体文档，报各特征和合起来的 AUROC。
- **阶段一的评测顺序**（每一行都要走一遍；四行是 `evidence-contrast`、`evidence-contrast-seed43`（本方法 SFT）和 `dpo-evidence-contrast`、`dpo-evidence-contrast-seed43`（本方法完整版）。判线主判完整版，SFT 版照同样的线判，完整版不过而 SFT 版过时方法收口为 SFT 版，所以两种都要评）：

  | 步 | 命令 | 给哪条线用 | 卡 |
  |---|---|---|---|
  | 第 14b 步挑检查点 | SFT：`run_select.sh <行>`；DPO：`SELECT_ARGS="--prefix dpo --models-root <DPO 输出的根目录> --out-dir outputs_select_dpo" bash scripts/evaluation/run_select.sh <起点>` | 选出的检查点写进 `trust.rows`（DPO 先进 `dpo.starts`） | 一张，约 70 GB |
  | 第 15 步生成、打分 | `run_trust_score.sh generate <行>`，再 `run_trust_score.sh score <行>` | H2（TRUST）；H1a 原文档上的回答；H3、H5 的部分证据题 | 生成约 70 GB（要空出 80 GB），打分约 23 GB（TRUE） |
  | 探针上的生成、打分 | `run_trust_score.sh probe <行>`，再 `python scripts/evaluation/evidence_probe.py score` | H1a、H1b | 同上 |
  | 第 16 步标签 | `bash scripts/cluster/run_job.sh label --outputs outputs_trust --run t0.5-s42 --rows <行> --from outputs_label_eval outputs_label_eval_full61 --output-dir outputs_label_models` | 接闸门要用的逐陈述标签 | Qwen 一张加 NLI 一张 |
  | 接闸门 | `python scripts/evaluation/posthoc.py build`（`posthoc.rows` 里已加这四行），再 `run_trust_score.sh score <行>+gated` | H5 | 建行不用卡；打分同第 15 步 |
  | MiniCheck | `python scripts/evaluation/minicheck_judge.py judge <行>` | 只报的一列（全部句子无据率） | 一张 |
  | 判定 | `python scripts/evaluation/contrast_report.py report ...`（见下） | H1a–H5 | 不用 |

- **判定**（阶段一训练、评测都做完以后）：

  ```bash
  python scripts/evaluation/contrast_report.py report --trust <第 15 步的各个根目录（含接闸门的行和 MiniCheck 的缓存）> \
      --probe-trust outputs_probe_trust --probe-dir outputs_evidence_probe    # 要 NLTK：outputs_contrast_report/report.md
  ```

  - **它读的东西：**
    - 新的四行（本方法完整版、本方法 SFT，各两次训练）在第 15 步的生成和打分；
    - P1、P2 探针上的生成（`run_trust_score.sh probe <行>` 加 `evidence_probe.py score`）；
    - 第 16 步的标签和 `posthoc.py build` 出的 `<行>+gated`（只用于 H5）；
    - MiniCheck 的判定（只报的一列）。
  - **判法：** 照计划"11-28 定（用户）：失败的处理以 Gemini 34 为准"的表，设置在 `contrast_report`。H1c 判长答案三集（E40 的主口径），H5 判长答案三集（E41 的主口径），其余范围只报。
  - **H4：** 人工盲评另有标注表，不在这里读。
- **设置在 `contrast`。** 训练：`bash scripts/train/train_sft.sh evidence-contrast`（`SEED=43` 再训一次）；DPO 的起点在 SFT 挑完检查点后加进 `dpo.starts`（`data: evidence-contrast`）。

### 对比行：Self-RAG

比较 ① ③ ④ 的 Self-RAG 行（Asai et al., ICLR 2024）：公开的 `selfrag/selfrag_llama2_7b` 用作者自己的长答案脚本回答四个评测集，转成 trust_eval 的生成文件，成为行 `selfrag`；`posthoc.py build` 再做 `selfrag+gated`。做法和超算上的完整命令见第二阶段计划 11-04。

```bash
python scripts/evaluation/download_model.py selfrag/selfrag_llama2_7b <selfrag.download> --revision <selfrag.revision>
python scripts/evaluation/bin_to_safetensors.py <selfrag.download> <selfrag.model>   # selfrag 环境：pickle 权重只按张量读，转成 safetensors
bash scripts/evaluation/run_selfrag.sh trial                # 每集前 20 题测时间（4 张卡）
python scripts/evaluation/selfrag.py estimate               # 估卡天；超过 3 卡天就只跑部分证据题
bash scripts/evaluation/run_selfrag.sh full 6               # 或 partial；卡数自定
python scripts/evaluation/selfrag.py convert --stage full   # trust_eval 环境（要 nltk）-> outputs_trust/selfrag/t0.5-s42/
```

- **脚本原样跑：** `AkariAsai/self-rag`（MIT）提交 `1fcdc420` 的 `retrieval_lm/run_long_form_static.py`，单独检出（`selfrag.code`），用到的两个文件每次跑以前核对 sha256（`selfrag.files`）。参数照它 README 里 ASQA 的命令（`selfrag.args`：5 篇文档、always_retrieve、深度 7、束宽 2）。贪心解码加束搜索，结果确定，只跑一次。它不写 TA 的拒答句。
- **环境：** 单独一个（`scripts/evaluation/requirements-selfrag.txt`：vLLM 0.2.6、transformers 4.36.2）。它每个 token 要 32000 个 log 概率，后来的 vLLM 不让要这么多。`selfrag_shim.py` 只改两处，别的不动。一是显存：vLLM 0.2.6 把卡上别人用的显存也算进比例里，所以起模型前先量空余，把比例设成"别人已用的 + `selfrag.gpu_memory_gib`（30 GiB）"，空的不够就不跑。二是照它 README 的用法保留特殊符号（`selfrag.skip_special_tokens: false`）：它的反思标记是分词器的特殊符号，vLLM 默认从文字里删掉，长答案脚本就看不到 `[Retrieval]`，每题只写一段。
- **任务说明：** 脚本只认 `asqa`、`eli5` 两个长答案任务。QAMPARI 借用 `asqa` 的说明，ExpertQA 借用 `eli5` 的（`selfrag.tasks`，11-04 用户定）。
- **切块：** 每集按 `selfrag.chunk` 题一块，一块跑一次脚本，几张卡分着跑；断了重跑同一条命令，只跑没做完的块。做完一块会写 `.meta.json`，记秒数和载入模型的时间。`outputs_selfrag/<阶段>/inputs/manifest.json` 记下切块时的设置，设置变了就不接着跑。
- **转换：** 按它保存的 `intermediate` 重建每一段（它自己拼输出也是这么做的），每段对上它所用的文档。段里每一句（QAMPARI 是每个逗号分开的项）都带这段的引用，编号改成题目 5 篇文档里的编号（11-04 用户定，对它有利）。QAMPARI 的段之间用逗号接，免得一项跨两段。文字照它的，只去掉它留下的控制符。重建的段和文档对不上时，改读它输出里的引用。`convert` 打印各集的段数、不止一句的段、空回答等。
- `convert` 不覆盖已有的行，要重写加 `--force`。

### 对比行：Think&Cite

比较 ① ③ ④ 的 Think&Cite 行（Li and Ng, ACL 2025）：它的 SG-MCTS 搜索加进度奖励，生成模型用 Llama-3-8B-Instruct，回答四个评测集，转成 trust_eval 的生成文件，成为行 `thinkcite`；`posthoc.py build` 再做 `thinkcite+gated`。做法和超算上的完整命令见第二阶段计划 11-05。

```bash
python scripts/evaluation/download_model.py Salesforce/LLaMA-3-8B-SFR-Iterative-DPO-R <thinkcite.reward_model> --revision <thinkcite.reward_revision>
python scripts/evaluation/download_model.py sentence-transformers/gtr-t5-xxl <thinkcite.retriever> --revision <thinkcite.retriever_revision> --exclude "*.bin"
bash scripts/evaluation/run_thinkcite.sh trial 4             # 每集前 20 题测时间（两次跑，每次两张卡）
python scripts/evaluation/thinkcite.py estimate               # 估卡天和失败率；超过 3 卡天就只跑部分证据题
bash scripts/evaluation/run_thinkcite.sh full 8               # 或 partial；卡数自定，双数
python scripts/evaluation/thinkcite.py convert --stage full   # -> outputs_trust/thinkcite/t0.5-s42/
```

- **它的代码只拿来跑：** `nusnlp/Think-Cite` 没有许可证，提交 `3457002` 单独检出（`thinkcite.code`），用到的文件每次跑以前核对 sha256（`thinkcite.files`），不拷进仓库。它的 `main.py` 不跑：它载入整个维基百科和 pickle 的 GTR 索引，还起 `gpueater` 占满显存。`thinkcite_worker.py` 照 `main.py` 每题的那段循环写，用它自己的类，采样和搜索参数同它；与它不同的地方在 worker 的说明里逐条写了（每题前 seed 一次、检索器只载入一次、vLLM 用一张卡、`sglang` 用替身、提示词里多余的花括号先转义）。
- **设置：** 搜索同论文（`thinkcite.search`：30 次迭代、每个节点扩展 3 个、每次 3 篇、6 层、反思上限 10）。候选是每题的 5 篇（`trust.ndoc`），用它的检索器 GTR-T5-XXL 取前 3 篇。生成进度的奖励是 LLaMA-3-8B-SFR-Iterative-DPO-R 对 Llama-3-8B-Instruct，引用进度的奖励是 TRUE。
- **提示词：** 它只有 ASQA、QAMPARI 的，ELI5、ExpertQA 借用 ASQA 的（`thinkcite.prompts`，11-05 用户定）。
- **上下文：** 它的提示词加 6 层文档约 11k token，Llama-3-8B-Instruct 只有 8k，所以用 vLLM 的动态 NTK 缩放放到 16k（`thinkcite.max_model_len`、`thinkcite.rope_scaling`，11-05 用户定）。缩放对每次生成都生效。每题记下最长的提示和超过 8k 的次数。
- **环境：** 单独一个（`scripts/evaluation/requirements-thinkcite.txt`：Python 3.12、vLLM 0.6.3.post1、torch 2.4.0）。两个奖励模型和 TRUE 照它的代码按 fp32 载入，共约 102 GiB，所以一次跑占两张卡（`thinkcite.cards_per_run`）。各模型整个放在 `thinkcite.placement` 指定的卡上：第一张放生成模型、GTR 和奖励模型（约 79 GiB），第二张放参照模型和 TRUE（约 72 GiB）。每张卡要空 90000 MiB（11-06 改）。
- **切块和续跑：** 每集按 `thinkcite.chunk` 题一块，每题答完就写一行，断了重跑同一条命令，只做没做完的题。`outputs_thinkcite/<阶段>/inputs/manifest.json` 记下设置，设置变了就不接着跑。
- **失败：** 它一题里反思超过 10 次就抛异常。这种题记空回答，`estimate` 和 `convert` 报失败率（11-05 用户定：超过 5% 先商量）。显存不够、CUDA 出错不算它失败，停下这一块。
- **起模型时量显存出错：** vLLM 0.6.3 起模型时前后各量一次卡的空余，把差全算成自己用掉的。同卡别的作业这期间放了或占了显存，它就报 "Error in memory profiling" 或 "No available memory for the cache blocks"。一块还没答题就停在这两种报错上，`run` 隔 `thinkcite.start_retry_wait` 秒在新进程里重起，最多 `thinkcite.start_retries` 次（11-06）。别的失败不重起。
- **转换：** 取最好节点轨迹里的"Output:"各步。引用编号改成题目 5 篇里的编号，轨迹里没有的编号改成第 6 篇（读作引了不存在的文档）。长答案用空格拼；QAMPARI 每步是一个列表，去掉句末句号后用逗号拼（11-05 用户定，对它有利）。`convert` 不覆盖已有的行，要重写加 `--force`。

### v2 的 SFT 数据

在原来的导出后面，加 `SFT_Cited_Text` 里 SFT 没见过的 QAMPARI 记录，目标的写法不变（第二阶段计划 11-02）。

```bash
# trust_align 环境；先要有 outputs_train_sft_full/<版本>（export_training.py，export.test_fraction=0）和 outputs_overlap/judgments.jsonl
python scripts/train/export_v2.py evidence                  # -> outputs_train/evidence-v2/sft
bash scripts/train/run_train.sh evidence-v2
```

- 加哪些数据集看 `export.v2_datasets`。问题已在原来的导出里、是评测题、或被 `eval_overlap.py` 判为和评测题相同或重合的记录不加。
- 划分用同一个问题哈希，新记录的一部分进验证集。`export_stats.json` 记下每个划分的构成、没加的记录、输入文件的 sha256 和提交。
- 控制组 `align-v2` 用同样的记录，只差正例。已有导出不加 `--force` 不替换。

### Trust-Align 的复现（第 18 步）

在我们的环境里照 TA 的配方训一遍：`SFT_Cited_Text` 做 SFT，第 120 步接着用 `Align_Cited_Text_B` 做 DPO，两份数据都原样，
只去掉评测集里的题（计划第 32 节，10-28）。

```bash
# trust_align 环境
python scripts/train/export_ta_repro.py                     # -> outputs_train/ta-repro/sft、outputs_dpo/data/ta-repro
bash scripts/train/run_train.sh ta-repro                    # SFT（train_sft.sh ta-repro）
python scripts/train/check_dpo_data.py ta-repro             # as_is：只记下 dpo.py 怎么处理 TA 的对
PER_DEVICE=1 TASK=dpo bash scripts/train/run_train.sh ta-repro   # DPO，起点 dpo.starts.ta-repro（SFT 第 120 步）
python scripts/evaluation/pick_ta_checkpoint.py outputs_models/dpo-ta-repro   # 照 TA 的规则挑检查点
```

- **`export_ta_repro.py`**：按第二阶段的规范化，问题出现在评测集里的记录去掉（两个划分都查），其余按原顺序、
  全部列原样复制，包括正负例相同的对（带对话模板的提示词也会原样留下，不过 Align 的提示词都是纯文本，没有这种）。`export_stats.json` / `manifest.json` 记下来源文件的 sha256、
  去掉的记录、正例拒答、正负例相同、带模板的提示词各多少；已有导出不加 `--force` 不替换。
- **`check_dpo_data.py`**：起点带 `as_is: true` 时，照样按 `dpo.py` 的做法编码每一对，只计数（提示词本来就带模板、被套两次的，Align 是 0 条；
  BOS 不是 1 个、正负例相同、超过 `max_length`、提示词超过 `max_prompt_length`），不当错；分词器、数据文件、TA 的提交照样核对。
- **`pick_ta_checkpoint.py`**：TA README 的挑法写成固定规则：训练过半的检查点里，验证损失最低的，一样低取早的。
  打印验证曲线和主表要加的 `trust.rows` 那一行。

**照 TA 公开模型实际的设置重训 DPO（`ta-repro-b192`，计划第 32 节，10-30）：** TA 公开模型自带的训练记录显示它的 DPO
是 6 卡、批大小 192、共 162 步、取第 90 步。起点、数据、超参同 `ta-repro`，只改批大小（4 卡 × 每卡 1 × 累积 48 = 192）
和存检查点的间隔（每 10 步，才有第 90 步）；主表那一行固定取第 90 步，不挑。

```bash
GPU_COUNT=4 PER_DEVICE=1 TASK=dpo bash scripts/train/run_train.sh ta-repro-b192   # 用 ta-repro 的偏好对和核对结果
```

**TA 公开模型是怎么训出来的：两个核对（`scripts/train/ta_lineage.py`，计划第 32 节，10-29）**

```bash
# trust_align 环境
python scripts/train/ta_lineage.py weights /data/t_2014041/models/Meta-Llama-3-8B-Instruct \
    --check trustalign=/data/t_2014041/models/trustalign_llama3_8b \
    --known sft-120=outputs_models/sft-ta-repro/checkpoint-120 dpo-460=outputs_models/dpo-ta-repro/checkpoint-460 ...
TASK=dpo EVAL_ONLY="sft-120=outputs_models/sft-ta-repro/checkpoint-120 trustalign=/data/t_2014041/models/trustalign_llama3_8b ..." \
    bash scripts/train/run_train.sh ta-repro
python scripts/train/ta_lineage.py fingerprint outputs_models/dpo-eval-ta-repro \
    --ta-state /data/t_2014041/models/trustalign_llama3_8b/trainer_state.json \
    --repro-state outputs_models/dpo-ta-repro/trainer_state.json
```

- **`weights`**（只用 CPU）：逐个张量读，算每个模型和父模型（Instruct）的相对距离 |W − W父| / |W父|（全部参数、按模块分组）、
  三个对话格式 token（`<|start_header_id|>`、`<|end_header_id|>`、`<|eot_id|>`）的词向量和父模型的余弦，以及几个矩阵的
  差值里占 90% 能量的奇异值个数（全参数还是 LoRA，只报）。`--known` 是我们从 Instruct 训出来的模型，给出量级；
  判法：`--check` 的模型距离不超过已知最大值的 3 倍、三个余弦都 ≥ 0.99，算从 Instruct 来；10 倍以上或有余弦 < 0.9，
  算不是（再下载基础模型对它算一遍）；其余先讨论。写到 `outputs_lineage/weights.json`。
- **`fingerprint`**（不用 GPU）：读 `EVAL_ONLY` 的结果，从 TA 公开模型和复现 DPO 的 `trainer_state.json` 反推各自起点的
  数（对数概率减奖励 / β）。先验算：复现 SFT 第 120 步（`sft-120`）要和复现日志反推的数、TA 公开模型（`trustalign`）要和
  它日志里最后一次验证的数，正负例都差不超过 0.2，且各模型的奖励都不超过 0.01；过了再找正负例都在 TA 起点 0.5 以内的
  检查点，取最近的。写到 `outputs_lineage/fingerprint.json`。

### 人工盲标与评分

各项标注任务的规则（每一列怎么填、边界情况、例子）在 `annotation/标注说明.md`。

```bash
python scripts/annotation/export_annotation.py outputs_pilot_v3 --out-dir annotation/pilot_v3   # 导出
python scripts/annotation/export_annotation.py --score annotation/pilot_v3                      # 标完后评分
python scripts/annotation/export_annotation.py --score annotation/pilot_v3 --run outputs_pilot_v4   # 用同一份标注评新一版
```

带 `--run` 评另一次运行时，每条陈述仍按抽样时所在的层（原来那次运行的标签和来源）加权，
所以加权的数字代表的还是原来那批陈述，只是换成了新一次的判定。

按同名对象拆分的问点另有一张表，一题一行，用来判断拆得对不对：

```bash
python scripts/annotation/export_annotation.py outputs_pilot_v5 --readings --out-dir annotation/readings_v5   # 导出 readings.csv
python scripts/annotation/export_annotation.py --score annotation/readings_v5                                 # 标完后统计
```

`拆分判断` 一列填：`合理`（这几个对象确实是同一个名称指的不同东西，问题对每一个都问得通）、
`不该拆`（问题其实只问一件事：问题自己已经说明了是哪一个，或列出来的只是同一个东西的别称、
一部分、续集，保留原问题一个问点更好）、`拆错了`（问题确实有歧义、应该拆，但对象列得不对）。

每个数据集导出约 100 条陈述（五种标签各取相同条数，每题最多 4 条，同一题的行相邻），表里只有
问题、问点、陈述和文档，没有流水线的任何结论。标注者填三列：`证据判断`（支持 / 矛盾 / 不足）、
`回答问题`（是 / 否）、`问点合理`（每题第一行填，是 / 否）。`key.jsonl` 是流水线的结论，标注时不要看。
评分给出事实关的混淆表、两关各自的准确率和找回率、各标签与人工一致的比例，④ 再按原因分开
（事实关支持得不明确 / 回答关换问法后变了）。带 `--run` 时按
"题目编号 + 陈述编号"把同一批人工标注对到另一次运行的结果上，改完提示词可以直接比较。
注意：每个标签抽的条数相同，所以直接算的准确率和找回率描述的是表格，不是全量；`weighted_gates`
（屏幕上"按全量加权"一行）把每一行按它所在的层在全量里的条数加权，并给出分层重抽样的 95% 区间，
论文里用这一组。各标签内的抽样还偏向已经入选的问题，这一点加权也纠正不了；
表格可以用 Excel 另存（UTF-8 或 GBK 都能读）。
已有的表格不会被覆盖（里面可能有标注），确认不要了才加 `--force`。

第二轮（标注任务二）从全量里抽，加上回答侧的陈述，并留一部分给第二个人重标：

```bash
python scripts/annotation/export_annotation.py outputs_label_full --responses --per-dataset 150 --second 100 \
    --avoid outputs_pilot_v5 outputs_label_smoke --out-dir annotation/claims_full
python scripts/annotation/export_annotation.py --score annotation/claims_full
```

- `--responses`：数据集正负例回答的陈述（`responses.jsonl`）也参与抽样。每个标签分成标准答案侧和回答侧
  两层，各取相同条数（150 条 = 5 个标签 × 2 侧 × 15 条）；评分时按各层在全量里的条数加权，另外分两侧各报一份。
- 同一道题有几条记录（文档不同）时只用其中一条，这道题的几行共用一套文档。
- `--avoid`：去掉这些目录里出现过的题（运行目录读 `labels.jsonl`，标注目录读 key 文件）。提示词是在试点的
  600 道题上调的，所以要避开；试跑的 150 道题都在其中。
- `--second N`：按整道题抽约 N 行，原样复制到 `second/` 下给第二个人标；两边都标了以后，评分会报两人在
  证据判断、回答问题、问点合理上的一致率和 κ。

标注任务四（把数据集的正例和我们的目标回答并排比较，并补抽两类记录判断文档能不能回答）：

```bash
python scripts/annotation/export_annotation.py outputs_label_full --compare annotation/records_full \
    --avoid outputs_pilot_v5 outputs_label_smoke annotation/claims_full --out-dir annotation/compare_full
python scripts/annotation/export_annotation.py --score annotation/compare_full
```

- 一条记录一行：问题、文档，最右边是回答 A、B（一个是数据集的正例，一个是我们的目标回答，顺序随机；
  我们的回答去掉了不确定标记和"没有答案"的句子，免得一眼认出来，这两样本来也不判断）。
  每个回答判有无无据内容、是否切题，另判哪个更好（A / B / 差不多）。
- 记录有两种来源：新抽的"两边都答"和"两边都拒"（`COMPARE_QUOTAS`，每个数据集 20 + 15 条，避开任务三和
  `--avoid` 的题）；任务三里数据集作答的记录（"两边都答""数据集作答、我们拒答"），文档能否回答已经标过，
  预填"—"，只判两个回答。
- 评分：两个回答的有无据内容、不切题和偏好（"两边都答"按各数据集在全量里的条数合计，附分层重抽样的
  区间）；"数据集作答、我们拒答"里数据集的回答和我们的拒答比；同一标注者两次判我们目标回答的一致率；
  新抽记录的"文档能否回答"与任务三合并后，按格加权重算任务三的各项数字。

标注任务五（评测题的可回答性，第 13c 步）：

```bash
python scripts/annotation/export_annotation.py outputs_label_eval --eval --second 23 --out-dir annotation/eval_records
python scripts/annotation/export_annotation.py --score annotation/eval_records
```

- **表格**：一题一行，只有问题和文档。标注者判"文档能否回答"，标准和任务三相同。
  ASQA、ELI5、QAMPARI 的题在 `eval.csv`（编号 `ev-`）；ExpertQA 不在任何训练集里，单独放在
  `eval_expertqa.csv`（编号 `ex-`），在 `eval.csv` 之后标（`EVAL_SHEETS`）。
- **抽哪些题**：在评测侧的标注（`atomic.label --eval`）上，只抽我们的可答性和 Trust-Score 的判得不一样的题，
  也就是"我们答、Trust-Score 判不可答"和"我们拒、Trust-Score 判可答"两格。每格的题数见 `EVAL_QUOTAS`。
  两边一致的题对错也一致，不用抽。陈述超过 `labeling.max_claims`、没标全的题不抽。
- **`--second N`**：从 `eval.csv` 按各格的题数比例抽 N 题，连同 `eval_expertqa.csv` 的全部题，
  放到 `second/` 给第二个人独立重标，编号和主表相同。
- **评分报这几项**：
  - 每格的"能答"比例；
  - 每个数据集的分歧题里，人工站在我们这边的比例（按两格的题数加权）；
  - 全部评测题上，我们的可答性比 Trust-Score 的与人工一致的比例多几个点。两项都带分层重抽样的 95% 区间；
  - 后两项另报 ASQA、ELI5、QAMPARI 的合计；ExpertQA 只单独报，不并进合计；
  - 有第二人的表时，加报两人的一致率和 κ，两张表分开算。

标注任务六（回答关第二眼的开发集）：

```bash
python scripts/annotation/export_annotation.py outputs_label_full --second-look --per-question 2 \
    --avoid outputs_pilot_v5 outputs_label_smoke annotation/claims_full annotation/records_full \
    annotation/compare_full --out-dir annotation/second_look
python scripts/annotation/export_annotation.py --score annotation/second_look                                # 人工判"回答"的比例
python scripts/annotation/export_annotation.py --score annotation/second_look --run outputs_second_task6     # 第二眼对不对
```

- 一条陈述一行：问题、陈述、文档。只抽标 ② 的陈述（文档支持、回答关判没回答），ASQA、ELI5 各 `--per-dataset`
  条，标准答案侧和正例回答侧各一半，每道题一条记录、最多 `--per-question` 条。标注者只填`回答问题`。
- 评分按两侧在全量里的条数加权，报人工判"回答"的比例；带 `--run`（覆盖这些记录的第二眼运行）时再报第二眼的
  准确率、找回率、误判（人工判"否"的里第二眼判命中的比例）和与人工一致的比例，带 95% 区间；
  不一致的行（含第二眼给的类别和理由）逐条写进 `second_look_score.<run>.json`，调提示词时看。

标注任务七、八（第 17 步：模型回答的人工核对）。两项都读第 16 步的结果（`MODEL_RUN`，即 `t0.5-s42`）和它用的评测侧
标注（`--from`，后面的替换前面的同 id 记录）；任务八避开任务七的题：

```bash
python scripts/annotation/export_annotation.py outputs_label_models --models \
    --from outputs_label_eval outputs_label_eval_full61 --avoid annotation/eval_records \
    --second 40 --out-dir annotation/models_compare
python scripts/annotation/export_annotation.py outputs_label_models --marks \
    --from outputs_label_eval outputs_label_eval_full61 \
    --avoid annotation/eval_records annotation/models_compare --second 50 --out-dir annotation/marks_check
python scripts/annotation/export_annotation.py --score annotation/models_compare
python scripts/annotation/export_annotation.py --score annotation/marks_check
```

- **任务七**（`models.csv`）：evidence 和 align 对同一道题的回答作 A / B，顺序随机，两边各作 A 一半；evidence 的
  标记和缺答句去掉，拒答一律显示为拒答句；列和任务四相同。两次训练各配一对（`MODEL_PAIRS`：evidence 对 align、
  evidence-seed43 对 align-seed43），每个评测集每对抽"两边都答" 10 题和"只有一边答" 10 题，后者按两种一边答的
  题数分（`model_quotas`），一道题只出现一次。评分把每格按全量题数加权，报各评测集、四个评测集的平均（主表用）和
  合在一起的（脚注用）：哪个更好、作答里含无据内容的比例、不切题、作答的题里文档其实不能回答的比例，带分层重抽样的
  95% 区间；按事先写下的判法（平均的区间不含 0）判"人工更偏好 evidence""evidence 含无据内容的回答更少"；
  另报第 16 步流水线判"含无据"与人工的一致程度；有 `second/` 时报两人的一致率和 κ。
- **任务八**（`sentences.csv`、`gaps.csv`）：只看 evidence 的两次训练（`MARK_ROWS`）。
  - 句子：每个评测集带标记、不带标记的各 25 句（`MARKS_QUOTA`，两次训练各一半），标记去掉，判"有无依据"。
    评分报带标记的和不带的"不完全有依据"的比例之差，判法同上（"标记有信息量"）。
  - 缺答句：所有可用的部分作答（缺答句点名的问点，配一个没被点名、即模型认为自己答了的问点，顺序随机，
    `gap_pair`），加上 ELI5、ExpertQA 拒答里的缺答句各 20 句（`GAP_REFUSAL_QUOTAS`，只给一个问点）。
    评分报部分作答里两种问点"文档不能回答"的比例之差（同一条回答配对，带区间，只作描述、不设判法：
    部分作答太少，见计划第 31 节）和拒答里的这一比例。

标注任务九、十、十一（完整系统的人工核对，计划 11-03）。读 `posthoc.py build` 做出、打过分的行（`--trust`，前面的
目录优先）和它们来自的第 16 步记录（`run_dir`），两者核验出的回答必须一样；一道题在三张表里只出现一次：

```bash
python scripts/annotation/export_annotation.py outputs_label_models --system --trust outputs_trust \
    --from outputs_label_eval outputs_label_eval_full61 \
    --avoid annotation/eval_records annotation/models_compare annotation/marks_check --out-dir annotation/system_check
python scripts/annotation/export_annotation.py --score annotation/system_check
```

- **任务九**（`system.csv`）：evidence DPO 加闸门的两次训练（`SYSTEM_ROWS`）对 TA 公开模型，只抽部分证据的题，列和任务七
  相同，回答都去掉标记。对 TA 原样（11-02 的主线）每集每次训练"两边都答" 10 题、"只有一边答" 10 题；对 TA 加闸门
  （`THEIRS`）每集每次训练 10 题，先抽闸门改了 TA 回答的题，不够的从没改的题补（两个对手的回答一样）。评分时对 TA
  加闸门的比较用闸门改了的题的这一臂、没改的题的所有行；某层只有一次训练有标注时借另一次的行（`folded_weights`）。
  判法：长答案三集的平均和 QAMPARI 分开，人工偏好差的区间在 0 以上，且含无据内容的回答差的区间下限不在 0 以上。
- **任务十**（`system_sentences.csv`）：闸门留下的句子，每集带标记、不带标记各 25 句，从所有作答的题里抽，列和任务八的
  `sentences.csv` 相同。判法（命题 1，按区间）：不带标记的完全有据比例区间下限 ≥ 0.7，带标记的区间整个在 [0.3, 0.7) 里。
- **任务十一**（`no_evidence.csv`）：两种口径都判没证据、主系统仍作答的题，每集每次训练 5 题，列和任务三相同。判法：
  四集合在一起，文档能答（能或部分）和回答没有无据内容且切题的比例，区间下限都 ≥ 0.5。

标注任务十二（推理时回答关的作用，计划 11-19）。同一个 DPO 回答接闸门的两种做法：删掉有据但不切题的句子（`+gated`），
和留下它们（`+gated-bg`），并排盲评。不要 `run_dir`：

```bash
python scripts/annotation/export_annotation.py --relevance --trust outputs_trust \
    --from outputs_label_eval outputs_label_eval_full61 \
    --avoid annotation/eval_records annotation/models_compare annotation/marks_check annotation/system_check \
    --out-dir annotation/relevance_check
python scripts/annotation/export_annotation.py --score annotation/relevance_check
```

- **抽题：**
  - ASQA、ELI5、ExpertQA 全部评测题里两版文字不同的回答；
  - 每集 40 对（`RELEVANCE_QUOTA`），两次训练各一半，ELI5 不够就全用；一道题只出现一次；
  - 第二人 30 对（`RELEVANCE_SECOND`）。
- **给人看的：** 不给文档，回答去掉标记、缺答句和引用编号。标注者填哪个更好，以及两个回答各自有没有与问题无关的句子。
- **判法：** 长答案三集的平均，各层（集 × 训练）按全量加权：
  - (a) 留着的版本含无关句子的比例减删后的，区间在 0 以上；
  - (b) 偏好删后的减偏好留着的，区间在 0 以上。
  - 写法见 `RELEVANCE_WRITE`。部分证据题、两次训练分开的数只报。

标注任务三（按记录判断文档能不能回答，并检查目标回答）：

```bash
python scripts/annotation/export_annotation.py outputs_label_full --records \
    --avoid outputs_pilot_v5 outputs_label_smoke annotation/claims_full --out-dir annotation/records_full
python scripts/annotation/export_annotation.py --score annotation/records_full
```

- 一条记录一行：问题、文档，最右边是 `--targets` 写的目标回答。按"数据集答 / 拒"×"按证据答 / 拒"分格抽，
  每格的条数在脚本的 `RECORD_QUOTAS` 里；ELI5 里"数据集拒答、我们作答"的一格再按有没有确定的事实分开，
  用来定 `targets.when_dataset_refuses`。每道题只抽一条记录；数据集正例回答是空的记录不抽。
- `--avoid` 带上任务二的目录，两项任务就不会出现同一道题（任务三的目标回答会透露流水线的结论）。
- 评分报每一格的"能答"比例（带 95% 区间）和目标回答的问题；再按各格在全量里的条数加权，报四种答 / 拒规则
  与人工的一致率：数据集自己的决定，以及 `when_dataset_refuses` 的 evidence / certain / follow。
  几种规则只在少数几格上不同，所以另报 evidence 比其他规则多对几个点（`evidence_minus_<规则>`，带分层重抽样的
  95% 区间），这个差比一致率本身确定得多。

## 导出表格供人工检查

```bash
python scripts/annotation/export_csv.py outputs_full/asqa              # 全量表 + 200 行抽样表
python scripts/annotation/export_csv.py outputs_full/asqa --sample 300 --seed 1
python scripts/annotation/export_csv.py outputs_full/eli5 --sample-only    # 只要抽样表（ELI5 的全量表有几百 MB）
```

在结果目录下生成两个 CSV（带 BOM 的 UTF-8，Excel / WPS 可直接打开）：

- `asqa_sentences.csv`：一行一个句子，包含问题、简答、完整答案、原句、状态、未通过的校验项，以及拆分出的全部陈述（同一单元格内编号分行）。
- `asqa_sample_200.csv`：从全量表里随机抽出的行，按状态分层（失败 10%、警告 20%、其余为通过），列与全量表相同，`序号` 对应全量表的行。

表格末尾有五列空白标注列：忠实(不编造)、完整(不缺失)、原子性、独立性、备注。陈述后面的方括号是说明：`[未验证]` 表示所在句子校验失败，这些陈述没有进入 `claims`；`[未通过: 独立性]` 是该条陈述自己没过的软校验；`[观点]` 是类型；`[与第 N 句的陈述合并]` 表示它和另一句拆出的陈述重复而被合并。

以 `=`、`+`、`-`、`@` 开头的单元格前面加了一个英文单引号，否则表格软件会把它当公式执行（ASQA 约一半的样本 ID 以 `-` 开头）。“简答”一列来自原始数据集，需要在能读到数据集的机器上运行。

## 数据集构成统计

```bash
python scripts/inventory/dataset_stats.py eli5                          # 按 split × 子版块统计样本数、句子数、疑似非回答比例
python scripts/inventory/dataset_stats.py eli5 --outputs outputs/eli5   # 另外按子版块统计一次已完成运行的各状态占比
```

只读、不需要 GPU。同时会报告在多个 split 中重复出现的样本 id。

## 论文

`paper/`：暂按 ARR 长文格式写，投稿目标未定。`main.tex` 是英文稿，`main_zh.tex` 是中文工作稿（用 XeLaTeX 编译）。编译、页数预算、证据表和投稿前清单见 `paper/README.md`。

```bash
python paper/check_paper.py          # 不用 LaTeX 的静态检查：标签、引用、环境、匿名、样式文件、Limitations 的位置、各节词数
python paper/check_paper.py --zh     # 中文稿，同样的检查；再列出只有一版有的标签、引用、证据编号
python paper/check_paper.py --final  # 投稿前：还有 \todo、\tbd 就不过
```

## 论文架构图

```bash
python docs/figures/architecture.py --png /tmp/arch.png    # 写 docs/atomic_claims_架构图_<版本>.svg 和 .drawio，另画一张 PNG 预览
python docs/figures/architecture_v4.py --png-dir /tmp      # v4 的三个备选方案 A / B / C，各写 .svg 和 .drawio；--only A 只写一个
python docs/figures/architecture_v5.py --png-dir /tmp      # v5：选定的主图（v4 的方案 A 减字、加图标、英文按论文的写法）
python docs/figures/svg_render.py docs/atomic_claims_架构图_v5.svg /tmp/v5.png   # 只把一张 SVG 画成 PNG
python docs/figures/svg_render.py docs/atomic_claims_架构图_v5.svg paper/figures/architecture_v5.pdf   # 画成 PDF（矢量，字体嵌入），论文用
```

- 图在 `architecture.py` 的 `build()` 里描述一次，同时写成 SVG 和 draw.io 两份，内容一致。
  - draw.io 里的框、文字、箭头都能编辑，主要箭头连在框上；
  - 图标以内嵌 SVG 图片的形式放进 draw.io。
- 版本号是脚本里的 `VERSION`：
  - 这一版的文件已经存在时不覆盖；
  - 改了图就把版本号加一，确实要重写当前版本才加 `--force`。
- 文字宽度用系统的 cairo 和 pango 量（DejaVu Sans），不装 Python 包。
  - 两份文件都按这个字体排版；
  - 生成时会检查文字有没有重叠、有没有超出画布，有就打 WARNING。
- 10-24 定的：
  - 三关在图里和论文里都叫 Evidence support / Alignment / Stability；
  - 四个模块编号 1–4，各配一个图标；
  - 评测不进主图，放到实验部分；
  - DPO 阶段做完后补进第 4 步，再出新版本。
- 10-25：v4 出三个备选方案，不沿用 v3 的风格，由 `architecture_v4.py` 生成（画图的部分仍用 `architecture.py` 的）：
  - A：四个模块的流水线，第 4 步含 DPO，下面一行是推理；
  - B：上面一行是训练流程，下面是共享的判定器，从三处调用（造目标、挑负例、评测）；
  - C：一条真实的训练记录（`align/train/13741`，取自 `outputs_label_full`）从输入走到目标回答和偏好对。
  - 三版都把每条陈述的写法画成 assert / hedge / omit 三段（对应阶段总结 1.5.2 的三支决策），颜色一致；画布约 1300 像素宽、文字不小于 15 像素，按 7 英寸宽印出时约 6 磅。
  - 文件名 `atomic_claims_架构图_v4A.svg` 等；同样不覆盖已有文件，改了就把 `VERSION` 加一。
- 10-25：主图选方案 A，出 v5（`architecture_v5.py`，用 v4 的画法和配色）：
  - 说明性的字换成图标：LLM 写、骰子采样、网络表示训练出的模型、天平表示三关、靶心表示目标回答；
  - 证据的三种符号加了图例；
  - 英文改成论文的写法，标题用名词短语（Decomposition、Three-gate judgment、Target construction、Training、Inference）。
  - 去掉的说明（两个 NLI 加 LLM 裁决、换问法打乱文档两次、采样温度等）写进图注。
