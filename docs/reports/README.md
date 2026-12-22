# 实验报告索引

[文档首页](../README.md) / 实验报告 · [性能摘要](../benchmarks.md) · [原始记录](../../conversion/baselines/README.md)

按研究问题组织。M 编号对应实验阶段，保留在报告和基准目录里，便于从提交记录反查。旧报告中的“当前”描述当时的版本。首次使用请从[运行指南](../../inference/README.md)或[编译指南](../guides/compiler.md)开始。

## 格式、运行时与部署

| 阶段 | 主题 | 验证重点 |
|---|---|---|
| 调研 | [源码与二进制边界](runtime/openness.md) | 官方适配层、模型结构、35B 双卡互连限制 |
| M1–M1.5 | [推理与对话](../../inference/README.md) · [HTTP 与双卡](../guides/http.md) | 后摩 GGUF 加载、缓存、流式生成、双卡分发 |
| M4.0–4.3 | [REA 依赖清单、GGUF、HMM、HMMS](runtime/formats.md) | 共享权重、去重、还原和重新封装 |
| M4.4–4.6 | [TCIM 绑定](runtime/tcim-bindings.md) · [KV 显存规划](runtime/memory-plan.md) · [工作区复用](runtime/workspace.md) | 历史兼容路径与显存生命周期 |
| M4.7–4.9 | [驱动后端](runtime/driver.md) · [运行时对照](runtime/comparison.md) · [K3s](../../deploy/sathex/README.md) | 默认用户态运行时、稳定性、双副本部署 |
| M5.0 | [可执行文件结构](runtime/executable.md) | ELF 入口、上传区、符号及多设备调度 |

## 硬件、算子与编译器

| 阶段 | 主题 | 验证重点 |
|---|---|---|
| M2 | [厂商转换流程](../guides/vendor-build.md) · [显存与编译变体](qwen35/vendor-variants.md) | Qwen3.5-0.8B、32K、KV 精度、批次实验 |
| 算力 | [单卡算力口径](hardware/compute.md) | 稀疏卷积与稠密对照、纯整数算子限制 |
| M5.1–5.2 | [指令结构](hardware/operators.md) · [控制核算子生成](hardware/control-core.md) | 从已有图检查到自行生成 HMM0 |
| M5.3–5.4 | [张量引擎](hardware/tensor-engine.md) · [任意形状分块](hardware/matmul.md) | 2048、4096 原生块与跨块乘法 |
| M5.5–6.0 | [Transformer 算子与静态图](hardware/transformer.md) | 低位投影、逐元素运算、归一化、RoPE、注意力、解码层与图规划 |

## Qwen3.5 独立编译与优化

| 阶段 | 报告 | 查阅重点 |
|---|---|---|
| M6.1–6.3 | [从原始权重编译](qwen35/text-compiler.md) · [张量引擎投影](qwen35/tensor-engine.md) · [融合与分组](qwen35/fusion.md) | CPU 参考、权重拆分、减少提交次数 |
| M6.4–6.9 | [解码与独立服务](qwen35/serving.md) | 小行数矩阵、整模解码、分块预填充、前缀复用、双卡服务 |
| M7.1–7.9 | [性能与模型扩展](qwen35/m7.md) | [硬件基准](qwen35/m7.md#m71-硬件基准)、[低位宽](qwen35/m7.md#m74-int8-与-int4)、[跨卡切分](qwen35/m7.md#m77-同一模型跨卡切分)、[2B](qwen35/m7.md#m78-扩展至-qwen35-2b)、[引擎对照](qwen35/m7.md#m79-同模型引擎对照) |
| M8.1–8.4 | [整模编译优化](qwen35/m8.md) | 低位宽布局、精度筛选、图调度和同卡基准 |
| M9.1–9.4 | [张量引擎与权重预布局](qwen35/m9.md) | [小行数搬运](qwen35/m9.md#m91-小行数物理搬运)、[G32E8](qwen35/m9.md#m92-原生低精度编码)、[权重预排](qwen35/m9.md#m93-权重预布局)、[整模验证](qwen35/m9.md#m94-整模推理) |
| M10.1–10.4 | [缩小矩阵搬运与融合计算](qwen35/m10.md) | 按有效行写回、列分块、SwiGLU 融合和整模验证 |
| M11.1–11.38 | [缩短解码时间](qwen35/m11.md) | 复用启动参数、单次提交解码、成对访存、权重重排、四列归并、常量复用、线性注意力、短上下文增量历史、预填充、贪心选词、三方流式对照、输入合并、地址递增、混合精度词表、两行历史共用查询与键、分段归一化、激活打包合并读写、共享注意力分数、批量分发预排权重、共享历史内积、分列累加历史向量、四列读取前馈投影、归一化成对读写、张量引擎控制投影、算子耗时分析、双核心并行窄投影、合并历史更新、复用投影代码、复用地址和执行流检查、卷积写回实验与默认路径复测、缩小混合精度词表、分段读取投影权重、批量计算历史内积、并行词嵌入与注意力复制、共享衰减系数与扩大历史更新列数、四通道交错激活、分组复用注意力查询和在残差写回时计算平方和 |

## Qwen3-30B-A3B 与量化

| 阶段 | 报告 | 查阅重点 |
|---|---|---|
| M3.1–3.3 | [AutoRound 兼容性](moe/autoround.md) · [单层验证](moe/block.md) · [全层导出](moe/export.md) | Thinking、Instruct、分组、门控和混合位宽 |
| M3.4–3.5 | [单卡部署](moe/board.md) · [批次对照](moe/batch.md) | 后摩 b4、Intel b1、同权重批次差异 |
| 独立 Astra | [三方对照](moe/astra.md) · [第二轮校准](moe/calibration.md) · [解码加速](moe/decoding.md) | 区分模型质量、校准数据与引擎参数的影响 |
