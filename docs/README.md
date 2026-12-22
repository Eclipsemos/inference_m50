# M50 文档

[项目首页](../README.md) · [架构与源码](architecture.md) · [性能对照](benchmarks.md) · [全部实验](reports/README.md) · [贡献指南](../CONTRIBUTING.md)

## 运行模型

| 我想做什么 | 从哪里开始 |
|---|---|
| 判断手里的包能不能跑 | [支持的版本和文件](guides/models.md) |
| 在 M50 上跑第一个问题 | [设备节点、环境、CLI 和故障排查](../inference/README.md) |
| 从客户端调用、流式输出或开双卡 | [GGUF HTTP 服务](guides/http.md) |
| 运行项目自己的 `.xh2` 包 | [续写与独立 HTTP 服务](guides/compiler.md#运行已有程序包) |
| 部署到 SatHex | [K3s 镜像、滚动发布、检查与回退](../deploy/sathex/README.md) |
| 只有 CPU | [生成并查看 HMM 元数据](../README.md#在普通电脑上试跑) |

## 编译与调试

- [选择工具链](../conversion/README.md)说明每条路径所需的输入、环境和输出。
- [独立编译 Qwen3.5](guides/compiler.md)串起 BF16、窄行图、调度、权重预布局和精度对照。
- [使用后摩转换镜像](guides/vendor-build.md)覆盖 AutoRound 量化、HMONNX 编译和 GGUF 封装。已有编译图可直接[重封装](reports/runtime/formats.md#m43-独立-gguf-封装)。
- [代码导读](architecture.md)从请求跟到设备提交，标明模型包、运行时与内核驱动的分工。
- [测试与改动流程](../CONTRIBUTING.md)区分离线检查、可选板端用例和性能复测。

## 研究结果

| 问题 | 证据 |
|---|---|
| 哪些厂商组件仍有依赖 | [现有实现边界](architecture.md#依赖边界)和[原始生态调查](reports/runtime/openness.md) |
| 两个 PCIe 槽能否用于同一模型 | [三种双卡模式](guides/models.md#双卡模式) |
| 单卡测到了多少 TOPS | [稀疏卷积口径](reports/hardware/compute.md)与[双卡分别实测](reports/qwen35/m7.md#m71-硬件基准) |
| Intel 和 Astra 的差异来自哪里 | [权重对照](reports/moe/astra.md)和[引擎优化](reports/moe/decoding.md) |
| 自研运行时与官方服务差多少 | [同包对照](benchmarks.md#同一份后摩-gguf) |
| M10 加速了哪部分 | [写回、分块与前馈融合](reports/qwen35/m10.md) · [M9 基线](reports/qwen35/m9.md) |

报告按实验时的硬件、代码和配置记录。复现现行流程请优先使用上面的操作指南。需要阶段编号或原始数据时，查看[实验索引](reports/README.md)和[数据目录](../conversion/baselines/README.md)。
