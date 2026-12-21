# 后摩 M50 推理引擎 · M9.4

CLI 和 HTTP 服务默认使用[项目自研的 XH2 用户态运行时](conversion/driver.md)。Python 直接调用 Linux XH2A 内核驱动，管理显存、传输数据并提交计算。推理无需安装后摩 CLI、TCIM Runtime、HAL 或 SDK。默认服务加载含可信 XH2 预编译 HMM 图的后摩 GGUF，支持分词器、FP16 词向量和已验证的文本、视觉及 MTP 图。

实验性[独立编译器](conversion/qwen35.md)可从原始 BF16 权重生成 Qwen3.5-0.8B 的完整文本程序包。使用单独的命令行入口运行，编译时可选 [`--te` 张量引擎加速](conversion/qwen35_te.md)或 [`--fused` 算子融合与分组执行](conversion/qwen35_fused.md)。

每张卡常驻一个独立模型实例，每次处理一个请求。双卡模式可并行回答两条请求。35B 双芯模型的互连要求与实测结果见[后摩推理引擎分析](houmo-xh2-openness.md)。

从原始权重开始构建文本模型，请参考 [M2 量化、编译和封装流程](conversion/README.md)。自编译 32K 模型建议使用默认 INT16 KV。显式 FlashAttention 的 INT8 KV 实验版未通过长文检索。详见[显存分析、板端验收与单卡矩阵基准](conversion/variants.md)。

[M50 单卡算力验证](conversion/computing_perf.md)记录了厂商 INT8 稀疏卷积基准、同尺寸稠密对照、纯整数算子支持情况和板端复测方法。

[Qwen3-30B-A3B 兼容性复检](conversion/autoround.md)记录了 BF16 和两份 Intel AutoRound 的分片校验、单层权重导入及与后摩 GPTQ 转换函数的数值对照。

[Qwen3-30B-A3B 单层验证](conversion/moe_block.md)记录两份 Intel 权重的单层编译和仿真结果。

[Intel Instruct 全层适配](conversion/moe_full.md)记录 48 层导出、门控精度对照、权重验证与编译进展。

[Qwen3-30B-A3B 单卡实测](conversion/moe_board.md)对照后摩官方 b4 包与 Intel Instruct 适配 b1 包。单请求 29 个输入、256 个输出 token，五轮解码中位数分别为 10.31 和 20.11 token/s。适配版预填充较慢。

[M3.5 同权重批次对照与 Astra 实验](conversion/moe_batch.md)固定 Intel Instruct 适配权重和工具链，单请求 b1、b4 分别为 20.04 和 10.07 token/s。两者长文检索均为 9/9。项目 Python 引擎在 b1 上可选 `--astra fast`，六轮中位数由 19.50 提升到 21.76 token/s。

[独立 Astra 与 Intel 量化对照](conversion/independent/README.md)从 Qwen Instruct-2507 原始 BF16 重新量化全部 18,673 个线性矩阵。M50 单卡各测 10 次，Astra 与 Intel 适配版解码中位数分别为 20.10 和 20.12 token/s。报告另含板端逐题评分和 GPU 四套权重对照。

[Astra 第二轮量化](conversion/independent/routed.md)使用 16,384 个真实文本 token 校准各专家。GPU 上，第二版在留出文本的 KL 散度比第一版低约 7%，原题没有同步改善。M50 保留第一版。

[Astra 解码加速](conversion/independent/direct.md)固定独立 Astra 权重，使用项目 Python 引擎的 `--astra direct` 和 RK3588 大核。单卡五轮中位数从默认的 19.57 提高到 25.14 token/s。用相同大核运行 `fast` 已可达 24.90 token/s。

[M4 后摩软件依赖与模型格式](conversion/m4.md)记录 12 个 ARM64 文件的 REA 分析结果。用 Python 标准库即可读取 XH2 GGUF、HMM0 和 HMMS，检查图信息、张量布局和内存描述。运行 `python -m inference.hmm_weights model.gguf --summary` 查看解码权重共享情况，支持独立去重、还原和逐段验证。

[M4.3 独立 GGUF 封装](conversion/m4.md#m43-独立-gguf-封装)从已编译的 XH2 图、FP16 词向量和 Hugging Face 配置重建文本模型包。0.8B 新包已在 M50 上通过项目引擎和后摩 CLI 验证。Intel 和 Astra 30B 已完成离线重封装和逐文件比对。

[M4.4 自研 Python 绑定](conversion/runtime.md)通过 TCIM Runtime Lite 的公开 C++ 接口执行推理。0.8B 和 Intel 30B 在两种绑定下的预填充 logits 逐字节一致，贪心生成的 token 序列相同。原生扩展仍依赖后摩运行库、HAL 和驱动。

[M4.5 KV 显存规划与执行流](conversion/runtime-plan.md)支持离线查看主图显存需求。使用 `M50_RUNTIME=native` 和 `--managed-kv` 可在接收请求前分配整块 KV，供预填充与解码共享。0.8B 和 Intel 30B 的输出与默认路径一致，生成后的显存占用基本相同。

[M4.6 HMM 执行描述与工作区复用](conversion/execution.md)检查内核 ELF、图参数布局和权重段编号。板端实测同一权重管理器下的串行主图共用较大的工作区。运行 `python -m inference.runtime_plan model.gguf --summary` 查看 `serial_pair_bytes` 估算。

[M4.7 独立用户态运行时](conversion/driver.md)直接通过 Linux XH2A 内核驱动执行单卡 HMM0 图。

[M4.8 Runtime 性能和稳定性对照](conversion/runtime-benchmark.md)提供 0.8B 和 Intel 30B 的实测结果、原始记录和复测命令。

[M4.9 SatHex 双卡 K3s 部署](deploy/sathex/README.md)提供独立运行时镜像构建、逐副本发布、实机检查与回退步骤。

[M5.0 HMM 可执行文件结构](conversion/executable.md)覆盖 51 张图的字节布局、ELF 入口与上传区、符号表及 35B 双设备调度。使用 `python -m inference.hmm_executable model.gguf --entry decoder.hmm --hashes` 离线检查，无需 SDK。

[M5.1 XH2 算子与指令结构](conversion/operators.md)对照 13 张图，识别 21 类自定义指令组，定位卷积稀疏模式候选位。使用 `python -m inference.xh2_ops matmul_2048.hmm --pc 0x41ba8 --count 3` 查看指令和可静态还原的参数。SatHex 两张卡分别通过原版 MatMul 2048 稠密输入测试。

[M5.2 独立生成 XH2 控制核算子](conversion/generated.md)支持 INT32 向量加减乘、异或和小型矩阵乘法。运行 `python -m conversion.build_generated matmul 2 3 5 -o example.hmm` 即可从零生成项目运行时可加载的 HMM0。SatHex 两张卡分别验证了直接提交和封装加载。

[M5.3 XH2 张量引擎矩阵乘法](conversion/tensor_engine.md)可用 `python -m conversion.build_te -o m53.hmm` 独立生成固定 2048 方阵、FP16 输入输出、G32E8 内部计算的双核算子。两张 M50 分别通过整图验证。

[M5.4 参数化矩阵乘法](conversion/te_shapes.md)支持原生 2048 和 4096 方阵。用 `python -m conversion.build_te --shape 2051 2077 73 -o rect.hmm` 生成非方阵图。更大的矩阵用 `MatMulPlan(m, k, n).compile(device=0)` 分块执行，跨 K 块在主机上用 FP32 累加。完整语言模型仍需预编译图。

[M5.5 低比特投影](conversion/transformer.md)在 XH2 控制核直接读取 INT4、INT8 权重，支持分组缩放及纯整数乘加。

[M5.6 激活与逐元素运算](conversion/transformer.md)生成 FP32 四则运算、ReLU、Sigmoid、SiLU 和 SwiGLU。

[M5.7 归一化和位置编码](conversion/transformer.md)支持 RMSNorm、RoPE、稳定 Softmax 和带历史前缀的因果掩码。

[M5.8 因果注意力](conversion/transformer.md)在卡上计算 MHA、GQA、MQA 并追加 KV，支持分段预填充和解码。

[M5.9 完整 Transformer 解码层](conversion/transformer.md)串联 15 或 17 个自研 HMM0，预填充和解码共享卡上权重与 KV。

[M6.0 计算图编译器原型](conversion/transformer.md#m60--静态计算图编译器原型)将 JSON 图与 NPZ 权重编译为可移植的 `.xh2` 程序包。已在 SatHex 两张卡分别验证分支图、两层量化解码图和张量引擎矩阵乘法。

[M6.1 独立编译 Qwen3.5-0.8B 文本模型](conversion/qwen35.md)从原始 safetensors 生成 537 个执行步骤。两张 M50 分别验证中英文续写，12 步均与 CPU 参考一致。控制核版本约 0.086 token/s。

[M6.2 张量引擎加速](conversion/qwen35_te.md)将主要投影与词表输出头移至 G32E8 张量引擎。相同短输入的完整前向均值从 11.58 秒降到 1.93 秒。两卡共 16 步贪心输出均匹配 CPU 参考，程序包增至 3.57 GB。

[M6.3 算子融合与分组执行](conversion/qwen35_fused.md)将完整前向从 1,541 次内核启动降至 1,152 次，分为 400 组同步执行。短输入首 token 后的生成速度从 0.524 提高到 0.834 token/s。五个位置的词表分数和最终缓存摘要与 M6.2 一致。

[M6.4 小行数矩阵内核](conversion/m6x.md#m64-小行数矩阵乘法)支持单行及 4 至 64 行的指定形状，解码用四行算子两卡均通过逐位验证。

[M6.5 整模解码](conversion/m6x.md#m65-整模解码)支持原始权重编译和 M6.3 程序包升级，两卡短输入的后续生成速度为 0.915 token/s。

[M6.6 分块预填充](conversion/m6x.md#m66-分块预填充) 复用权重和算子，22 token 对话首 token 平均用时缩短约 30%。

[M6.7 前缀复用](conversion/m6x.md#m67-前缀复用) 保存卷积、递推和注意力状态，双卡验证重复输入和追加输入的完整分数。

[M6.8 独立 HTTP 服务](conversion/m6x.md#m68-独立-http-服务) 支持本地贪心续写和单轮问答，分卡保留前缀缓存。

[M6.9 双卡连续请求](conversion/m6x.md#m69-双卡连续请求) 两卡独立处理 16 个请求，验证缓存隔离、词表误差和显存回收。

[M7.1 硬件基准](conversion/m7.md#m71-硬件基准) 记录双卡矩阵、卷积和三种传输路径的实测结果。

[M7.2 整模瓶颈](conversion/m7.md#m72-整模瓶颈分析) 对照逐项与分组执行，核对完整输出。

[M7.3 矩阵行利用率](conversion/m7.md#m73-提高矩阵行利用率) 支持最多 16 个位置共享一次乘法及不满块的有序状态更新。

[M7.4 低位宽计算](conversion/m7.md#m74-int8-与-int4) 双卡核验有符号低位权重和位平面乘法。

[M7.5 减少启动和搬运](conversion/m7.md#m75-融合残差与门控) 通过融合省去 54 个内核，保留原始路径。

[M7.6 并行注意力](conversion/m7.md#m76-并行注意力和-kv-缓存) 支持分头计算、并行追加 KV 和当前行直读。

[M7.7 同一模型跨卡切分](conversion/m7.md#m77-同一模型跨卡切分) 两卡各自驻留部分模型权重和状态。

[M7.8 扩展至 2B](conversion/m7.md#m78-扩展至-qwen35-2b) 验证原始权重导入、单卡推理和 14+10 层切分。

[M7.9 同模型引擎对照](conversion/m7.md#m79-同模型引擎对照) 在单卡上对比官方服务、项目运行时和独立编译产物。

[M8.1 低位宽矩阵与权重布局](conversion/m8.md#m81-低位宽矩阵与权重布局) 在双卡验证 W4、W8 与两行激活归并。

[M8.2 整模编译与精度筛选](conversion/m8.md#m82-整模编译与精度筛选) 对照三种量化配置，保留原精度验收标准。

[M8.3 计算图与内核调度](conversion/m8.md#m83-计算图与内核调度) 并行处理位置编码与门控，复用递推输入并提前拼接词表分片。

[M8.4 同卡端到端对照](conversion/m8.md#m84-同卡端到端对照) 两个模型的解码速度均提高约 21%，核对完整词表和四类缓存。

[M9.1 小行数物理搬运](conversion/m9.md#m91-小行数物理搬运) 在两颗核心就地保留激活并验证九种形状。

[M9.2 原生低精度编码](conversion/m9.md#m92-原生低精度编码) 双卡核对 FP16 到 G32E8 转换，并验证单次矩阵乘的整数分解。

[M9.3 权重预布局](conversion/m9.md#m93-权重预布局) 每个物理权重块减至 4 MiB，双卡各九种形状与原调度输出逐位一致。

[M9.4 整模推理](conversion/m9.md#m94-整模推理) 对比同卡 M8.3，Qwen3.5 的 0.8B 和 2B 短文本解码分别提高 12.0% 和 13.8%，绑定显存节省约 42%。

## 在 XH2 主机运行

实测环境为 RK3588、Linux aarch64、LQ50-24GB、XH2A 驱动 1.5.0、固件 1.4.3、系统 Python 3.10、NumPy 1.21.5 和 tokenizers 0.22.2。当前用户需能读写所选卡的设备节点。视觉模型另需 OpenCV。以下为默认模型文件名。

```text
HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf
```

在仓库根目录执行。按实际安装位置调整模型路径。若系统已有 NumPy，可省略安装 NumPy 的步骤。

```bash
export M50_PYTHON=python3
export M50_RUNTIME=driver
export M50_MODEL="/media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf"
"$M50_PYTHON" -m pip install --target inference/deps numpy==2.2.6
"$M50_PYTHON" -m pip install --target inference/deps --no-deps tokenizers==0.22.2
./inference/run.sh --device 0 -n 32 '中国的首都是哪里？请只回答城市名称。'
```

预期回答为“北京”。标准输出为回答，标准错误显示设备、耗时、token 数及停止原因。`-n` 限制新生成的 token 数，默认 128。脚本也接受 `-m` 指定模型文件。

启动日志应显示 `Xh2Driver` 和 `runtime=xh2_runtime`。驱动路径失败时会直接报错。历史对照可以显式指定 `M50_RUNTIME=vendor` 使用厂商 Python 包，或按 [M4.4 构建说明](conversion/runtime.md)指定 `M50_RUNTIME=native` 使用依赖 TCIM 的 C++ 扩展。

## 交互与流式生成

```bash
./inference/run.sh --chat --system '使用中文回答' --device 1
./inference/run.sh --stream --temperature 0.8 --top-k 40 --top-p 0.9 \
  --repeat-penalty 1.1 --seed 42 -n 64 '写一段关于春天的短文'
```

`--chat` 在同一进程内保存本轮对话历史，输入 `/clear` 清空历史并保留系统消息，`/exit` 退出。超出上下文时可清空历史再提问。默认温度为 0，采用贪心解码。温度大于 0 时支持 Top-K 和 Top-P 联合采样。重复惩罚、存在惩罚和频次惩罚作用于当前回答已生成的 token。

## 常驻服务与双卡负载均衡

```bash
./inference/run.sh --serve --device 0,1 --alias qwen --port 8081
```

单卡使用 `--device 0`。服务默认监听 `127.0.0.1`，加载所有实例后可访问 `GET /health` 和 `GET /v1/models`。按 Ctrl+C 退出。调度器优先选择能复用最长前缀的空闲设备，命中长度相同时轮转。响应头 `X-M50-Device` 标示实际设备。

```bash
curl -N http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":64}'
```

兼容 OpenAI Chat Completions 的文本和单图问答子集。客户端每次提交完整的 `system`、`user`、`assistant` 消息历史。支持普通 JSON 和 SSE 流，支持 `max_tokens`、`max_completion_tokens`、`stop`、`temperature`、`top_p`、`seed`、`presence_penalty`、`frequency_penalty`，并提供 `top_k`、`repeat_penalty`。每次请求生成一个回答，请求体上限 16 MiB。工具调用和结构化输出超出当前范围。

文本服务与交互模式默认在每张卡上保存最近一次提示及其上一个完整分块边界。命中时恢复循环状态、卷积状态和未填满的 V 缓存块。复用量见 `usage.prompt_tokens_details.cached_tokens`。传入 `--no-cache` 可关闭复用。视觉请求和多位置验证模型会重新预填充。

## 已验证的模型

| 模型 | 后摩构建 | 使用方式 |
|---|---|---|
| Qwen3.5-0.8B | v1.3.0，256K | 默认模型，已验证双卡独立并发 |
| Qwen3.5-0.8B 自编译 | v1.5.0，W8A16，256K | 两张 LQ50 分别通过 5 条 BF16 输出对照，见[板端验收](conversion/README.md#板端验收) |
| Qwen3-30B-A3B 2507 | v1.4.0，16K，b4 | 使用解码器第 0 个批次位置 |
| Qwen3-30B-A3B Instruct 2507 自编译 | v1.5.0，16K，b1 | [Intel 混合量化适配包](conversion/moe_board.md)已验证单请求生成与前缀复用，独立 Astra 包已验证 direct 解码 |
| Qwen3.6-27B MTP | v1.5.0，128K | 文件名含 Qwen3.8，内部名称为 `qwen3.6-27b_decode`。每轮最多提议 4 个 token，目标模型逐位置验证，`--no-mtp` 关闭提议 |
| Qwen3-VL-8B | v1.3.0，32K | 单图、固定 448×448 投影器，依赖 OpenCV |

以下示例沿用测试机的目录布局。选择与本机文件匹配的命令，每个通配符应匹配一个文件。

```bash
./inference/run.sh -m /media/"$USER"/ssd/*2507*30b*gguf --stream '介绍太阳能'
./inference/run.sh -m /media/"$USER"/ssd/inference_m50/Intel-Instruct-2507-M50-adapted-16384.gguf --stream '介绍太阳能'
./inference/run.sh -m /media/"$USER"/ssd/*27b*mtp*128K*gguf --stream '介绍太阳能'
vl=("$HOME"/houmo/houmo-HLIELLama-xh2/models/Qwen3-VL_8b_*/)
./inference/run.sh -m "${vl[0]}"HiModel*.gguf --mmproj "${vl[0]}"mmproj*.gguf \
  --image sample.jpg '图中的动物是什么？'
```

视觉服务启动时保留 `-m` 和 `--mmproj`，用 `--serve --alias qwen-vl` 替换图片及问题。消息的 `content` 数组支持 `text` 和 `image_url`，其中 `image_url.url` 为 JPEG 或 PNG 的 Base64 data URL。测试机使用 `opencv-python-headless`。

## 基准测试与回归检查

启动上述双卡 0.8B 服务，在另一个终端运行以下命令。

```bash
python3 inference/bench.py --model qwen --requests 4 --concurrency 2 --warmup 1 -n 32
M50_TEST_URL=http://127.0.0.1:8081/v1 python3 tests/test_chat_api.py
```

基准程序从请求发出计时，首个非空文本片段到达时记录 TTFT。总吞吐为全部请求输出 token 数除以并发测试墙钟时间，排除预热。默认重复同一提示，可在服务端加 `--no-cache` 测量关闭缓存的结果。一次 RK3588 双卡测试中，4 次请求共输出 128 token，3 次命中缓存，总吞吐 37.51 token/s，平均 TTFT 89.73 ms。实测会随提示长度、缓存和设备负载变化。

## 实现与验证

- [容器读取](inference/houmo_gguf.py) 解析 GGUF v3 目录，校验 HMM 标识，使用内存映射访问词向量。
- [推理循环](inference/engine.py) 以 256 个 token 为一块执行预填充。预填充与解码模块在设备上共享 KV 缓存。Qwen3.5 系列还需要维护卷积缓存和循环状态。
- 在两张 LQ50 上分别验证了中文问答和并发运行。545 个 token 的长输入跨越 3 个预填充块，模型成功复述开头的代号。对同一条太阳能问题，程序与官方 CLI 在关闭思考、贪心解码下输出一致。

参考后摩公开的 [Qwen3.5 ModelZoo 示例](https://github.com/houmo-ai/postmo-modelzoo/tree/release_xh2_v1.5.0/models/llm/qwen3.5) 和 [llama.cpp 适配层](https://github.com/houmo-ai/llama.cpp/tree/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo)。
