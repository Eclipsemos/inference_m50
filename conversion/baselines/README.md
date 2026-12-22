# 实验数据说明

[实验索引](../../docs/reports/README.md) · [性能对照](../../docs/benchmarks.md) · [验证方法](../../CONTRIBUTING.md)

这里保存可复查的测量记录、配置和测试样本。`.json` 是单个 JSON 文档，`.jsonl` 每行一条记录。不同实验的字段由相应脚本定义。回归测试直接读取这些文件，复测时另选输出路径。

| 目录或记录 | 内容 | 解读 |
|---|---|---|
| [qwen30b-m50](qwen30b-m50)、[qwen30b-m35](qwen30b-m35) | 30B 实机生成、批次和引擎对照 | [单卡](../../docs/reports/moe/board.md) · [批次](../../docs/reports/moe/batch.md) |
| [qwen30b-blind](qwen30b-blind)、[qwen30b-routed](qwen30b-routed) | 独立量化与校准 | [Astra](../../docs/reports/moe/astra.md) |
| [m4-elf.json](m4-elf.json)、[m47](m47) 至 [m49](m49) | 依赖清单、驱动运行时、K3s | [运行时](../../docs/reports/runtime/comparison.md) |
| [m50](m50) 至 [m60](m60) | 可执行文件、指令、算子与计算图 | [算子和编译器](../../docs/reports/README.md#硬件算子与编译器) |
| [m61](m61) 至 [m69](m69) | 文本模型、独立服务与并发验证 | [独立服务](../../docs/reports/qwen35/serving.md) |
| [m71](m71) 至 [m79](m79) | 硬件与端到端对照 | [M7](../../docs/reports/qwen35/m7.md) |
| [m81](m81) 至 [m84](m84) | 低位宽、调度、配对基准 | [M8](../../docs/reports/qwen35/m8.md) |
| [m91](m91) 至 [m94](m94) | 小行数调度、编码、权重预排和整模验证 | [M9](../../docs/reports/qwen35/m9.md) |
| [m101](m101) 至 [m104](m104) | 写回、列分块、前馈融合和整模对照 | [M10](../../docs/reports/qwen35/m10.md) |

## 读一份配对记录

在仓库根目录执行。下例对[0.8B 的数据](m94/small.jsonl)计算首 token 之后的总步数除以总时长。切换到 [large.jsonl](m94/large.jsonl) 可复算 2B。

```python
import json
from pathlib import Path

record = json.loads(Path("conversion/baselines/m94/small.jsonl").read_text())
for spec, key in zip(record["specs"], ("original", "scheduled"), strict=True):
    times = [t for p in record["pairs"] for t in p[key]["seconds"][1:]]
    print(spec["name"], round(len(times) / sum(times), 3), "token/s")
```

`original` 对应 M8.3，`scheduled` 对应 M9。读取 `m104` 数据时，两者分别对应 M9 和 M10。`seconds[0]` 包含预填充和首个输出。`resident` 是绑定占用的字节数。`logits` 与 `state` 存摘要，`reference` 保存逐步 CPU 对照结果。完整验证逻辑见 [compare_schedule.py](../compare_schedule.py) 和[回归测试](../../tests/test_qwen35_prepack.py)。
