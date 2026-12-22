# 模型转换与 XH2 编译

[首页](../README.md) / [文档](../docs/README.md) / 编译入口

已拿到可用模型的读者可以直接跳到 [GGUF 运行指南](../inference/README.md) 或 [.xh2 续写](../docs/guides/compiler.md#运行已有程序包)。下面按输入和期望产物选择工作流。命令从仓库根目录运行。

| 输入与目标 | 工具及环境 | 操作指南 |
|---|---|---|
| Qwen3.5-0.8B 或 2B 的原始权重 → `.xh2` | [qwen35.py](qwen35.py)，Python + NumPy | [独立编译、调度、预布局与验证](../docs/guides/compiler.md) |
| 原始 Qwen3.5-0.8B → 后摩 GGUF | [qwen35.sh](qwen35.sh)，x86_64 GPU、XH2 1.5.0 转换镜像 | [量化、编译和板端验收](../docs/guides/vendor-build.md) |
| 已编译的 HMM 图、词向量、分词器 → 后摩 GGUF | [pack_gguf.py](pack_gguf.py)，读取 `.pt` 时需要 PyTorch | [独立封装](../docs/reports/runtime/formats.md#m43-独立-gguf-封装) |
| Intel Instruct-2507 AutoRound → 30B 适配包 | [moe_full.py](moe_full.py) 与后摩工具链 | [导入和编译记录](../docs/reports/moe/export.md) |
| JSON 图和 NPZ 常量 → 静态图程序包 | [compile_graph.py](compile_graph.py) | [图定义与样例](../docs/reports/hardware/transformer.md#图定义) |
| 指定算子与形状 → 单张 HMM | [build_generated.py](build_generated.py)、[build_te.py](build_te.py) | [控制核](../docs/reports/hardware/control-core.md)和[张量引擎](../docs/reports/hardware/matmul.md) |

`conversion/requirements.txt` 仅用于后摩转换镜像里的 Python 3.12 环境。日常推理依赖在 [inference/requirements.txt](../inference/requirements.txt)。

## 在代码中定位功能

| 想修改的部分 | 先看这些文件 |
|---|---|
| 算子生成与权重布局 | [标量内核](xh2_scalar.py)、[量化线性层](quant_linear.py)、[G32E8 编码](g32e8.py)、[预排权重](prepack_te.py) |
| 计算图与内存 | [图规划](graph.py)、[打包与会话](compile_graph.py)、[解码层](block.py) |
| Qwen3.5 推理 | [编译与生成](qwen35.py)、[矩阵投影](qwen35_te.py)、[调度](qwen35_schedule.py)、[预布局](qwen35_prepack.py)、[分块](qwen35_tiles.py)、[融合激活](qwen35_swiglu.py)、[预填充](qwen35_prefill.py)、[缓存](qwen35_cache.py) |
| 精度与性能 | [CPU 参考](qwen35_reference.py)、[卡上验证](verify_qwen35.py)、[同卡对照](compare_schedule.py)、[原始数据](baselines/README.md) |
| MoE 与独立量化 | [AutoRound](autoround.py)、[单层](moe_block.py)、[Astra](independent/README.md) |

阶段编号和各项实验的适用范围见[研究报告索引](../docs/reports/README.md)。已收藏的 [M9 入口](m9.md)也可继续使用。
