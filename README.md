# AnchorFill

AnchorFill 在给定 token 预算内从可见历史中选择原文证据，再以入选片段为锚点，最多补入一处关系后继或事件接续。仓库包含选择器、冻结的 20 维评分权重、消融脚本和 MemoryAgentBench 本地评测入口。

## 安装

从仓库根目录执行。完整推理使用 Linux x86_64、Python 3.12 和一张支持 BF16 的 NVIDIA GPU。仅做 CPU 证据选择时，把下面的 `requirements-gpu.txt` 换为 `requirements.txt`，并去掉 `--weights`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
python -m unittest discover -s tests
python -m anchorfill prepare --weights
```

`prepare` 从 Hugging Face 下载并校验 [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) 和 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)。数据放在 `data/`，模型放在 `models/Qwen3-4B-Instruct-2507/`。已有文件可通过 `--data` 和 `--model` 指定目录。无需克隆其他代码仓库或启动 API 服务。

## 运行

先用两道题检查 CPU 流程。去掉 `--limit` 和 `--task` 可运行全部 22 个任务。

```bash
bash scripts/run_main.sh --select-only --task factconsolidation_mh_6k --limit 2 --out runs/smoke
```

完整实验使用本地 vLLM 连续批处理，依次选择证据、生成回答和评分。主实验与消融可分别运行。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_main.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/run_ablations.sh
```

主实验输出到 `runs/main/`。消融输出到 `runs/ablations/`，含完整方法和下列六项单独关闭的条件。重复运行请用 `--out` 指定新目录。用 `--jobs` 设置 CPU 进程数，显存紧张时先降并发，例如 `--max-seqs 16`。

| 条件 | 关闭的组件 |
| --- | --- |
| `no_multi_groups` | 多跳关系组 |
| `no_order_groups` | 时序组，保留事件接续所需的锚点路线 |
| `no_group_comparisons` | 组内删除、替换和单项比较 |
| `no_marginal_coverage` | 按已有证据扣减重复覆盖收益 |
| `no_relation_completion` | 初选后的关系补全 |
| `no_event_continuation` | 初选后的事件接续 |

默认 `historical` 使用随附的逐题预算，历史上限可能受原题选项长度影响。`--budget public` 只用可见历史和公开问题计价。

`python -m anchorfill run` 支持其他对照。`--methods base full` 比较基础选择器和完整方法。`--suite extended` 包含额外的归一化、学习打分、版本过滤、位置对照和多种预算条件。`--suite factorial` 运行交叉消融，`--suite bm25` 对比 BM25、初选和完整方法。

```bash
python -m anchorfill run --methods full no_relation_completion --budget public \
  --task 'factconsolidation_mh_*' --out runs/public
python -m anchorfill run --help
```

## 分步复现与输出

可先在 CPU 上选择证据。下列校验适用于未筛题的历史预算主实验或六项主消融，逐条件比对全部 3,671 题的预算、实际 token 数、选区和模型输入摘要。只有 `infer` 需要本地模型权重和 GPU。

```bash
bash scripts/run_main.sh --select-only --out runs/staged
python scripts/verify_selection.py runs/staged
CUDA_VISIBLE_DEVICES=0 python -m anchorfill infer --out runs/staged
python -m anchorfill score --out runs/staged
```

`selection.jsonl` 保存选区、实际 token 数和输入摘要，`predictions.jsonl` 保存生成结果，`scores.csv` 与 `summary.csv` 分别给出逐题和汇总分数。相同题目、相同输入只生成一次。汇总同时给出原生分和修正 ICL 数字标签格式的 `icl_label_v1`，`delta_vs_full` 为同题配对的后者差值。

**计分范围**　3,271 题可本地评分。LongMemEval 的 300 题和 InfBench 摘要的 100 题需要外部裁判，标为 `external_judge_required` 并从均分分母排除。请同时查看 `total` 与 `scored`。不同 GPU 和推理库版本可能改变生成结果。

[组件来源与许可](NOTICE.md)
