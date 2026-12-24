# 从请求到 M50

[文档首页](README.md) / 架构与源码

项目有两个模型入口，分别使用不同的加载器和推理循环。它们共用 XH2 用户态运行时和设备访问层。

```mermaid
flowchart TD
  gguf["后摩 GGUF"] --> loader["HoumoGGUF 解析模型包"]
  user["CLI / Chat Completions"] --> engine["QwenEngine"]
  loader --> engine
  bf["原始 BF16 文本权重"] --> compiler["独立编译与调度"]
  compiler --> pkg[".xh2 图和常量"]
  pkg --> text["TextModel / Session"]
  local["续写 / 独立 HTTP"] --> text
  engine --> runtime["xh2_runtime · 加载 HMM0 与提交计算"]
  text --> runtime
  runtime --> device["xh2_device · 内存、传输与同步"]
  device --> linux["XH2A 内核驱动和设备固件"]
  linux --> card["M50"]
```

## 已经独立验证到哪一层

| 能力 | 已在 M50 上验证 | 还缺什么 |
|---|---|---|
| [用户态运行时](reports/runtime/driver.md) | 直接操作驱动，管理显存、传输、图提交和同步。运行已验证的单设备 HMM0 图无需厂商用户态库 | 仍依赖 XH2A 内核驱动与设备固件 |
| [格式和执行文件](reports/runtime/formats.md) | 解析后摩 GGUF、HMM0 和部分 HMMS 布局，识别共享权重，重新封装已有图 | 未覆盖任意版本的设备代码与多卡调度 |
| [设备算子](reports/hardware/transformer.md) | 自行生成矩阵乘、归一化、RoPE 和注意力等算子，针对特定布局安排计算和搬运 | 尚无完整指令规范和通用优化后端 |
| [独立编译](guides/compiler.md) | 从 Qwen3.5-0.8B、2B 的 BF16 文本权重生成可执行程序包 | 30B MoE、27B MTP 和 8B 视觉模型的运行验证使用后摩编译图 |
| [双卡](guides/models.md#双卡模式) | 双副本并发，0.8B 和 2B 经主机传递中间结果的跨卡分层 | 当前两卡分属不同 CTC 组，35B 双卡 HMMS 未跑通 |

[同轮三方测速](benchmarks.md#qwen35-08b-单卡三方实测)把加载官方图与独立编译分开比较。速度和数值回归目前主要针对 0.8B 的短文本，不能据此推断大模型和长上下文的表现。

## 跟踪一次 GGUF 请求

1. [启动脚本](../inference/run.sh)选择 Python 和模型路径，[CLI](../inference/qwen35.py)解析设备和采样选项。[HoumoGGUF](../inference/houmo_gguf.py)读取目录、词向量和预编译图。
2. [Chat](../inference/chat.py)处理对话模板和 token。HTTP 模式的 [Pool](../inference/server.py)从空闲实例中挑选能复用最长前缀的设备。
3. [QwenEngine](../inference/engine.py)按模型配置分块预填充，接着逐步解码。两张图共享 KV。Qwen3.5 还要保存卷积历史和递推状态，复用前缀时需要一起恢复。
4. [采样器](../inference/sampling.py)选出下一个 token。多位置验证走 [MTP](../inference/mtp.py)，图片走[视觉投影](../inference/vision.py)，30B 适配图可选 [Astra 解码](../inference/astra.py)。

默认后端由 [get_runtime](../inference/m50_runtime.py) 选择。历史对照可切换到厂商绑定或项目的 [C++ 扩展](../inference/m50_native.cpp)，两者均依赖额外的后摩用户态组件。

## 跟踪一份独立编译包

| 阶段 | 代码入口 | 需要保持一致的内容 |
|---|---|---|
| 读取 | [read_weights / compile_text](../conversion/qwen35.py) | 文本塔结构、权重维度和词表 |
| 生成 | [控制核](../conversion/xh2_scalar.py)、[投影](../conversion/qwen35_te.py)、[张量指令](../inference/xh2_te.py)、[代码生成](../inference/xh2_te_codegen.py) | 张量形状、物理步长、核间同步和缓冲区大小 |
| 规划 | [plan](../conversion/graph.py)、[schedule](../conversion/qwen35_schedule.py) | 输入输出类型、常量、状态和临时缓冲区生命周期 |
| 权重预布局 | [prepack](../conversion/qwen35_prepack.py)、[G32E8](../conversion/g32e8.py)、[列分块与前馈融合](../conversion/qwen35_tiles.py) | 主机编码必须与设备转换一致，解码与预填充共用权重 |
| 保存和加载 | [save / load / Session](../conversion/compile_graph.py) | 包含图清单、HMM 和常量。加载时核对摘要和分配计划 |
| 生成 | [TextModel](../conversion/qwen35.py)、[Prefill](../conversion/qwen35_prefill.py)、[PrefixCache](../conversion/qwen35_cache.py) | 多位置共享乘法，状态按位置更新，前缀按设备隔离 |

## 运行时与文件格式

- **GGUF** 是模型容器。本项目支持特定后摩布局，包含可执行图。普通 GGUF 里的量化张量无法直接作为这些图使用。
- **HMM0** 描述单设备计算图。**HMMS** 可以包含多设备子图和调度。能[离线读取](../inference/hmm.py)一种布局并不保证能执行它。
- **`.xh2`** 是项目程序包，保存静态图、常量及分配计划。`tokenizer.json` 由调用者单独提供。
- [xh2_runtime](../inference/xh2_runtime.py)加载 HMM、管理设备张量和工作区、组织提交。[xh2_device](../inference/xh2_device.py)通过 Linux 设备节点分配内存、搬运数据并等待完成。

只使用来源可信的 HMM、GGUF 和程序包。摘要用于检查内容一致性，文件来源需另行确认。

## 依赖边界

| 功能 | 项目提供 | 仍需外部提供 |
|---|---|---|
| 离线检查 | GGUF、HMM0、HMMS 解析，布局和权重分析 | 与解析器兼容的文件 |
| 默认 GGUF 推理 | Python 引擎、服务、用户态运行时 | 后摩预编译模型、XH2A 内核驱动、固件与设备 |
| 独立编译和推理 | 限定算子、代码生成、图规划、Qwen3.5 文本塔、运行时 | 匹配的原始权重及分词器，执行时需要驱动、固件与设备 |
| 后摩模型构建 | 量化与转换脚本、独立封装器 | 对应版本的后摩编译器、示例和 GPU 环境 |

当前实现只覆盖验证过的模型、形状和指令调度。REA 依赖清单可用于定位二进制组件。厂商完整编译器、通用多设备执行栈、内核驱动与固件仍超出项目实现范围。见[交付包调查](reports/runtime/openness.md)、[格式验证](reports/runtime/formats.md)和[独立用户态运行时](reports/runtime/driver.md)。
