# Astra 独立量化实验

[编译入口](../README.md) / Qwen3-30B-A3B Instruct-2507

本目录用于从原始 BF16 权重重新量化、校准和评估。看模型效果请先读[独立 Astra、Intel 与官方模型对照](../../docs/reports/moe/astra.md)。`--astra fast`、`--astra direct` 属于推理引擎的[解码选项](../../docs/reports/moe/decoding.md)，无需重新量化。

| 工作 | 源码 | 说明 |
|---|---|---|
| 第一版量化 | [solution.py](solution.py)、[calibration.py](calibration.py) | [输入布局与复现命令](../../docs/reports/moe/astra.md#重新量化和编译) |
| 校准数据实验 | [corpus.py](corpus.py)、[compare_routed.py](compare_routed.py) | [第二轮 GPU 评测](../../docs/reports/moe/calibration.md) |
| M50 对照 | [board.py](board.py)、[choices.py](choices.py) | [板端复测](../../docs/reports/moe/astra.md#板端复测) |
| GPU 评分 | [score.py](score.py)、[summarize.py](summarize.py) | [质量指标](../../docs/reports/moe/astra.md#gpu-质量测量) |

相关脚本假定工作目录内有外部模型和配置。运行前按各报告准备输入。部署前还需用匹配的后摩工具链编译图。
