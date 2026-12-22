# 后摩 XH2 推理引擎的源码与二进制边界

[文档首页](../../README.md) / [实验报告](../README.md) / 格式与运行时 · [当前运行方式](../../../inference/README.md)

> 这份调查记录了早期交付包的开放程度。后续项目已经实现特定模型的编译与用户态执行，当前能力见[依赖边界](../../architecture.md#依赖边界)。

核查对象为 RK3588 主机上的两块 LQ50-24GB、HLIELLama 安装包、独立 TCIM Runtime 1.5.0、XH2 驱动 1.5.0，以及后摩公开仓库。本文按能否读到实现、修改后重编来评估开放程度。“未找到”限于这些交付包和本次查到的公开资料。下载权限、使用许可、能否获得实现源码是三个独立问题。

## 最直接的结论

开发者能读到从请求处理、模型加载、设备选择到发起推理的 C++ 代码。要改变已经编译进模型的算子或双卡拆分策略，需要进一步接触后摩编译器和运行时。当前材料无法独立重建这两层。

本机 `llama-cli`、`llama-server` 的版本输出均为 `6043 (4a485c527)`。后摩公开仓库存在该提交。本机 `include/llama.h`、`include/ggml-houmonpu.h` 和 `scripts/convert_hm_to_gguf.py` 与该提交对应文件的 SHA-256 逐一相同。安装目录中 6 个 .cpp 文件都属于 Jinja 模板引擎，完整适配层源码可从公开仓库读取。本次未重编比对 ELF。[对应提交](https://github.com/houmo-ai/llama.cpp/commit/4a485c5270771a843f9801b949c2472ba82fb965) · [模型适配源码](https://github.com/houmo-ai/llama.cpp/tree/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo)

## 哪些实现仍缺失

| 组件 | 能看到或操作的部分 | 缺失的实现与影响 |
|---|---|---|
| PostMo-Compiler / TCIM 编译后端 | 量化和构建示例、HMONNX 输入、`build_from_hmonnx` 调用、设备数和优化参数 | 未找到完整的图优化、算子融合、设备划分和 XH2 代码生成源码。可以配置已支持的编译流程，无法单凭示例重建编译器或新增底层代码生成规则。[编译指南](https://developer.houmoai.com/hmdoc/v3/software/software-manual/latest/platform/compilation_user_guide/1_user_guide/2_build/llm_build.html) |
| HMM / HMMS 内部格式 | GGUF 封装脚本、部分构建元数据、`readhmm` 和 `hmmstrip` 可执行文件 | 未找到足够独立生成设备可执行文件的完整格式规范或工具源码。修改外层 GGUF 无法重新生成算子和分片。 |
| PostMo-Runtime / TCIM 执行核心 | `tcim_runtime.h`、Python 包装、`pytcim.cc` 和 `pydev_ctrl.cc` | `libtcim_runtime_lite.so` 提供执行能力。头文件只前置声明 `ModuleImpl`、`DevManagerImpl`，缺少模型装载、命令提交、同步和内存管理等内部实现。[运行时安装说明](https://developer.houmoai.com/hmdoc/v3/software/software-manual/latest/platform/runtime_user_guide/1_quickstart/runtime/linux.html) |
| 底层计算库与设备控制 | `libtcimblas.so`、`libtcim_dev_ctrl.so` 和控制接口 | 未找到这两个库的完整源码及构建工程。库名和动态依赖不足以确定某个 Transformer 算子在哪个库内执行。 |
| 单模型跨卡执行 | 构建端 `ndevice`、模型头 `device_num`、运行端设备 ID 列表 | 可读到主机选卡规则。现有资料不足以复现 35B 模型的分片、跨卡通信和同步策略，也无法仅据卡数确定张量并行或流水线并行。[多设备推理文档](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/3_infer/sminfer.html) |
| 用户态 HAL 和板端固件 | `hal/include`、管理接口、示例、Python 封装、固件版本与升级工具 | HAL 主体交付为 `libhal_xh2a.a` 和 `libhal_xh2a.so.1.0`。未找到对应完整实现及 V1.4.3 固件构建源码。Linux 主机驱动另有 C 源码。 |
| 本机模型管理 CLI | `bin/model-cli` 是 Go 可执行文件，帮助信息列出查询、下载、装卸等命令 | 未确认该构建对应的 Go 源码。后摩另有公开的服务管理工程，无法直接等同于此可执行文件。[PostMo Foundation](https://github.com/houmo-ai/postmo-foundation) |

## 沿源码追踪一轮推理

1. **模型封装**。转换脚本读取已有 HMM 的构建信息，写入 GGUF。设备端模型在封装前已经生成。[转换脚本](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/convert_hm_to_gguf.py#L149)
2. **模型加载**。`houmo_load` 解析 GGUF，查找 embedding、prefill、decode 和可选 MTP 条目，根据偏移量和长度调用 TCIM 的 `LoadModel`。[文件偏移加载](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-llmodel.cpp#L271) · [条目识别](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-llmodel.cpp#L293)
3. **设备选择**。`parse_deviceids()` 处理传入的设备列表和环境变量 `HOUMO_DEVICE_ID`。模型要求两卡而只给了一卡时，代码设置为 `{0,1}`。单卡模型传入多卡时，代码缩为 `{0}`。该规则属于这个版本的这条加载路径。[读取元数据](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-llmodel.cpp#L720) · [选卡逻辑](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-llmodel.cpp#L781)
4. **生成循环**。以 Qwen3.5 适配类为例，预填充、解码和状态管理有源码。解码路径经 `houmo_run_with_retry` 调用 `module.Run(true)`，随后取回输出。要研究 `Run` 内部每个算子的执行顺序，需要运行时和编译产物的进一步信息。[Prefill](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-qwen35llm.cpp#L793) · [Decode](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-qwen35llm.cpp#L1449) · [TCIM 调用](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo/houmo-runtime-recovery.cpp#L155)
5. **GGML 的角色**。此版本 HoumoNPU 的 `supports_op` 直接返回 `false`。通用 GGML 调度器无法据此把任意 GGML 算子分发给该设备。后摩走专用模型路径，构建还要查找 `tcim_runtime_lite` 库。[后端实现](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/ggml/src/ggml-houmonpu/ggml-houmonpu.cpp#L474) · [CMake 依赖](https://github.com/houmo-ai/llama.cpp/blob/4a485c5270771a843f9801b949c2472ba82fb965/CMakeLists.txt#L14)

## 两个本机模型的文件证据

以下内容来自 GGUF v3 元数据和张量目录。字节数表示容器条目长度，不能据此计算实际显存占用、阶段算力或两卡各自的权重比例。

| 字段 | SSD 上的 Qwen3-30B-A3B | 引擎 models 目录下的 Qwen3.6-35B-A3B |
|---|---:|---:|
| device_num | 1 | 2 |
| core_num | 2 | 2 |
| batch | 1 | 1 |
| context_length | 16,384 | 262,144 |
| GGUF 条目数 | 12 | 11 |
| quant_embedding.bin 字节 | 622,329,872 | 1,017,118,736 |
| prefill.hmm 字节 | 16,745,530,904 | 23,998,123,200 |
| decoder.hmm 字节 | 55,966,544 | 2,051,834,560 |

两个文件均使用内部条目名 `prefill.hmm` 和 `decoder.hmm`。35B 的两个条目都有 `HMMS` 文件标识。用随包的 `readhmm --info --models` 读取 35B 解码器，得到 device0 和 device1 两个子模型，均有 `ndevice=2` 和 `moe_device_sharding='ep'`。这确认了解码器 MoE 专家权重使用专家并行，其他层的拆分和通信细节仍待确认。[编译选项](https://developer.houmoai.com/hmdoc/v3/software/software-manual/latest/platform/compilation_user_guide/2_api_references/api/build_m50.html)

## 35B 双设备实测

使用官方 `llama-server`，以 `HOUMO_DEVICE_ID=0,1`、`LLAMA_ENABLE_LAZY_MODE=1`、单 slot、纯文本模式启动。服务约 229 秒后就绪，两卡各占 12,426 MiB。中文对话与最短算式 `1+1=` 均在预填充阶段遇到 5 秒同步超时，HTTP 500，无生成结果。两次设备 0、1 的 Real StaticOpIdx 分别停在 605、608。

两张卡分别接入两个 PCIe 接口。`hm_smi -a` 报告设备 0、1 的物理 CTC 组分别为 0、1，两者 Chip_Id 都为 0。TCIM 1.5.0 独立查询也得到两个不同逻辑组。依赖 CTC 的推理要求同组且芯片编号连续，当前拓扑不满足条件。这是最可能的阻塞点。[部署说明](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/1_quickstart/toolchain/setup.html) · [运行时分组要求](https://developer.houmoai.com/hmdoc/m50/software-manual/latest/api-reference/runtime_api_inferences/tcim_lite.runtime.get_device_chip_id.html)

停止测试服务后，使用 `tcim_lite.runtime.Option(0)` 和 `Option(1)` 分别加载 ResNet50 并发测试，均返回类别 294、置信度 99.80%。两张卡最终各有 24,448 MiB 空闲。

## 在主机上继续查阅

| 位置 | 内容 |
|---|---|
| `~/houmo/houmo-HLIELLama-xh2/` | CLI、服务端、动态库、转换脚本和 models 目录。version.txt 标注 TCIM 1.4.0。 |
| `~/cv-v1.5.0/houmo-examples-xh2/models/llm/qwen3.5/` | ptq.py、build.py、qwen_engine.py、qwen_mtp_engine.py，以及 C++ 推理和 Python 前缀缓存示例。[ModelZoo](https://github.com/houmo-ai/postmo-modelzoo/tree/release_xh2_v1.5.0/models/llm/qwen3.5) |
| `~/cv-v1.5.0/houmo-examples-xh2/hmatc/hmatc/exec/xh2_exec.py` | 第 408 行从 tcim.builder.api 导入 build_from_hmonnx，定位构建脚本和编译器的分界。 |
| `~/cv-v1.5.0/houmo_tcim_runtime_xh2_linux_aarch64-1.5.0/include/tcim/tcim_runtime.h` | 独立 1.5.0 包的接口。第 2178、2194 行为 LoadModel，第 2323 行为 Run，第 2367 行声明 ModuleImpl。此包与引擎自带库需分版本看待。 |
| `/usr/local/houmo-sdk/driver/` | Linux 驱动源码和 Makefile，含 PCIe、内存分配、传输和 IPU 模块。xh2a_host_drv.c 文件头标有 GPL-2.0。 |
| `/usr/local/houmo-sdk/hal/` | 硬件抽象层头文件、静态库、动态库和管理样例。 |

独立 Runtime 1.5.0 包的 LICENSE 是后摩 EULA，NOTICE 有 Apache-2.0 声明。本文按实际交付的源码范围判断可研究性，不据此推定整个包的再分发权限。官方 1.6.0 文档用于解释工具链概念，本机行为以对应提交及实物为准。[官方平台说明](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/rjptgl/latest/software_stack_architecture/index.html)
