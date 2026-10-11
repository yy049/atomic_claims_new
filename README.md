# atomic_claims

用本地 vLLM 部署的 Qwen2.5-32B-Instruct，把 ASQA / ELI5 / QAMPARI 的标准答案拆成原子陈述，
并用 NLI 模型自动校验「不编造、不缺失」，不通过则带着具体错误让模型定向修复。

## 流程

1. **分句**：答案按句切分，每句是一个处理单元（QAMPARI 则是每个答案实体一个单元）。
2. **拆分**：Qwen 看到「问题 + 答案上下文 + 目标句」，输出 JSON 约束的原子陈述。
3. **校验**
   - 忠实性：`问题 + 答案上下文 ⇒ 每条陈述`（NLI）
   - 完整性：`问题 + 前两句 + 全部陈述 ⇒ 原句`（NLI）
   - 数字不丢失、不新增；ASQA 原句里出现的 short answer 必须保留
   - 原子性 / 独立性：规则粗筛（过长、含连词、含代词）后交给 Qwen 判断
   - QAMPARI：陈述必须含答案实体，再由 Qwen 判断是否与「问题 + 答案」等价
4. **修复**：把未通过的具体问题反馈给 Qwen 重写，最多 `max_repair_rounds` 轮。
5. **合并**：同一样本内跨句去重（文本相同，或两个 NLI 模型都判双向蕴含）。

两个 NLI 模型意见一致时直接采纳，不一致时交给 Qwen 裁决（`nli.policy: arbitrate`）。

## 单元状态

| status | 含义 | 是否进入 claims.jsonl |
|---|---|---|
| `passed` | 全部校验通过 | 是 |
| `warning` | 语义校验通过，仅原子性/独立性未通过 | 是（样本标记 `complete_with_warnings`） |
| `non_content` | 寒暄、致谢等无信息句 | 无陈述，句号记录在 `non_content_units` |
| `failed` | 忠实性/完整性等硬校验始终未通过 | 否，写入 failed.jsonl，样本标记 `partial` |
| `error` | 请求异常 | 否，下次运行自动重跑 |

评测时建议只用 `status == "complete"` 的样本；ELI5 只取 `type == "factual"` 的陈述。

## 本地调试（无 GPU、无需安装依赖）

```bash
python -m unittest discover -s tests
python -m atomic.run --dataset asqa --mock --data tests/fixtures/asqa.json --output-dir outputs_debug
```

`--mock` 会起一个假的 OpenAI 接口和基于词重叠的假 NLI，只用来验证代码链路，产出的陈述没有意义。

## 超算上运行

```bash
# 0. 检查环境：调度器、依赖、模型路径（只读，不需要 GPU）
python scripts/check_env.py

# 1. 先确认数据能被正确读取（只读，不需要 GPU）
python scripts/inspect_dataset.py asqa /data/t_2014041/datasets/asqa_dataset

# 2. 小样本试跑，人工看 outputs/asqa/claims.jsonl 和 failed.jsonl
bash scripts/run_job.sh asqa --limit 200 --set pipeline.keep_history=true

# 3. 全量；中断后重新提交同一条命令即可续跑
bash scripts/run_job.sh asqa
bash scripts/run_job.sh eli5 --shard 0/4     # 大数据集可分片并行
```

`scripts/run_job.sh` 会自动挑选空闲显存最多的两张 GPU（一张跑 Qwen，一张跑 NLI）和一个空闲端口，需在装有 vllm 的环境里执行；也可用 `VLLM_GPUS=4 NLI_GPU=5` 手动指定。

调试时可以让 vLLM 常驻，只加载一次模型，后续每次运行直接复用：

```bash
KEEP_VLLM=1 bash scripts/run_job.sh asqa --limit 200   # 跑完不关 vLLM，并打印所用端口
PORT=8000   bash scripts/run_job.sh eli5 --limit 200   # 复用该端口上的 vLLM
bash scripts/stop_vllm.sh                              # 调试结束后关闭
```

长任务用 PBS 批处理提交（退出登录后继续运行），参数与 `run_job.sh` 相同：

```bash
bash scripts/submit_pbs.sh asqa --set datasets.asqa.split=dev
QUEUE=gllgdx NODE=C3-H200 PPN=8 MEM=64GB bash scripts/submit_pbs.sh eli5 --shard 0/4
```

作业输出在 `logs/job-<数据集>-<时间>.out`。同时提交多个作业时，用 `VLLM_GPUS` / `NLI_GPU` 给每个作业指定不同的卡，否则它们可能选中同一张。

常用参数：`--retry-failed` 重跑 failed / warning 的单元；`--set a.b=c` 覆盖 `configs/default.yaml` 里的任意配置。

## 输出

`outputs/<dataset>/claims.jsonl`，每行一个样本：

```json
{"id": "...", "dataset": "asqa", "question": "...", "answer": "...", "status": "complete",
 "claims": [{"text": "...", "type": "factual", "sources": [0]}], "num_units": 5}
```

`sources` 是该陈述来自第几句（QAMPARI 为第几个答案）。`units.jsonl` 是逐单元的断点文件，`stats.json` 是各类计数。
