# M4 后摩软件依赖与模型格式

[文档首页](../../README.md) / [实验报告](../README.md) / 格式与运行时 · [当前运行方式](../../../inference/README.md)

2026-12-20。现有 XH2 模型可以在无后摩 SDK、无 NumPy、无加速卡的 64 位主机上检查。读取器只依赖 Python 标准库，用只读文件映射访问元数据。推理入口仍要求单设备、batch 1 的模型。

## M4.1 离线检查

在仓库根目录运行。省略 `--entry` 会按文件名输出所有 HMM 条目。模型元数据可能包含编译时的绝对路径，分享输出前需检查。

```sh
python -m inference.hmm model.hmm
python -m inference.hmm model.gguf --entry decoder.hmm
python -m inference.hmm model.gguf --entry prefill.hmm --compare prefill.json
python -m conversion.check_graphs Qwen3.5-0.8B-xh2-w8a16-32k.gguf 32768 --kv-bits 16
```

`--compare` 接受同一张图的 `readhmm` JSON 或包含该 JSON 的 `graph` 字段。单图逐项对比参考文件提供的 `info`、`input`、`output`、`mem_usage`。双设备包核对子模型名称和各自的图描述，外层按顺序对比 `dev_type` 和 `info`，跳过进程指针和 `attrs`。不一致时返回非零退出码。要生成参考文件，在装有厂商工具的主机上执行以下命令，输入文件需为独立图或独立多设备包。

```sh
readhmm --info --input --output --mem_usage model.hmm > model.json
readhmm --info --models --input --output --mem_usage model.hmms > multi.json
```

### 实测范围

| 样本 | 核对结果 |
|---|---|
| 6 张卷积、2 张 MatMul、2 张首块图 | 存档 10/10 匹配，卷积参考不含内存描述 |
| 8 个 GGUF 的预填充与解码图 | 存档 16/16 匹配，含后摩官方 0.8B、5 个自编译 0.8B、Intel 和 Astra 30B |
| 板端算力、带宽读、带宽写 | 3/3 与运行时 1.5.0 的 `readhmm --all` 匹配，包括样本中的空 `quant_info`。非空量化描述尚未验证 |
| 官方 Qwen3.6-35B-A3B 双设备解码包 | 两个子图的四组字段均匹配，外层 147 个输入、121 个输出均匹配 |
| 同一 35B 的预填充包 | 23,998,123,200 字节，两个子图的四组字段与板端 `readhmm` 均匹配，外层 147 个输入、121 个输出均匹配 |

对 5 个自编译 0.8B 包额外运行了 `check_pair`。2K 和 32K 上下文的 INT8、INT16 以及 256K 的 INT16 均通过布局检查。32K INT16 的 KV 输入合计 402,653,184 字节。布局检查不能预测生成质量，INT8 的长文检索结果见[原实测](../qwen35/vendor-variants.md)。

### 已识别的字段

[读取器](../../../inference/hmm.py)根据文件内偏移 4 的四字节标识区分容器。35B 包内的 `prefill.hmm` 和 `decoder.hmm` 都是 HMMS。以下槽位从零开始，来自现有样本，未获得完整格式规范。

| 层次 | 已验证的读取方式 |
|---|---|
| HMM0 根表 | 1 为图名，3 为内核，4 为权重描述，5 为工作区，6、7 为输入输出，9 为配置，10 为字符串属性，11 为 64 位权重区引用 |
| 张量 | 0 为布局，1 为类型，2 为名称，3 为形状，4 为字节数，5 为步长，6 为分块，8 为存储位置 |
| HMMS 根表 | 0 为 64 位子模型数据区引用，1 为子模型目录，2 为设备表，3、4 为外层输入输出。每个子图在自身范围内解析 |
| 内存 | 样本内核按 64 字节对齐。逻辑权重、对齐后内核、工作区和输入输出相加得到图的 `mem_usage.total`，不能直接作为实测显存峰值 |

Intel 和 Astra 的 30B 解码图各自声明了 17,277,877,952 字节逻辑权重，图内的 `stored_weight_bytes` 仅 67,477,568 字节。判断模型占用时需要考虑预填充图和解码图共享的数据，直接相加会重复计数。单图读取只检查本图范围，跨图验证见 M4.2。

当前覆盖单内核、最多一个工作区、单段权重描述、FMT_ND，以及 INT8、INT16、INT32、FLOAT16 四种张量类型。双设备样本中外层的设备编号和子图内存编号含义不同，保留为独立字段。新版本和未知字段需要重新核对。解析双设备包不能证明两张 PCIe 卡可以协作运行它。

## M4.2 共享权重、去重和还原

[权重工具](../../../inference/hmm_weights.py)从 GGUF 直接读取两张图，也支持独立的预填充和解码文件。默认只打印 JSON 清单。写入时指定一个不存在的输出文件，工具生成独立 HMM0 或 HMMS，保留原文件和 GGUF。完整解码文件可能超过 20 GiB。

```sh
python -m inference.hmm_weights model.gguf --summary
python -m inference.hmm_weights model.gguf --sha256 > weights.json
python -m inference.hmm_weights model.gguf --mtp --summary
python -m inference.hmm_weights model.gguf --restore full.hmm --summary
python -m inference.hmm_weights prefill.hmm decode.hmm --strip stripped.hmm --summary
python -m inference.hmm_weights prefill.hmm stripped.hmm --original decode.hmm --restore restored.hmm --summary
python -m inference.hmm_weights prefill.hmm stripped.hmm --compare-list shared.json --summary
```

若需核对厂商清单，用 `hmmstrip --list --save_json shared.json -i prefill.hmm decode.hmm` 对完整单图生成参考。比较时逐项检查顺序、大小、哈希字段和可共享性。输出清单描述操作前的输入。双设备包按子图分别报告。

### 如何确认一段权重来自哪里

1. 读取 HMM0 根表槽 4 的权重组。组槽 1 指向段表向量，已验证的每组含一段。段表槽 0、1、2 分别保存长度、相对权重区的偏移和厂商 64 位标识。槽 1 缺省表示零，全 1 表示引用预填充图。
2. 在对应预填充子图中按长度和标识找唯一来源。双设备模型按目录名中相同的设备与内核配对，禁止跨设备借用。缺失引用、重复候选、数据越界或非连续存储均停止处理。
3. 清单中 `shared` 表示可共享，`external` 表示当前已去重。`prefill_index` 是匹配的预填充段序号。`source_offset` 从来源文件开头计数，已去重时指向预填充文件，其他情况指向解码文件。输入为 GGUF 时包含容器偏移。
4. 两边都有数据时，按最多 4 MiB 的块逐字节比较后才去重。仅有共享引用时，厂商标识只能定位候选。`--sha256` 按实际取出的字节计算摘要，`--original` 用一份完整解码图核对全部段的顺序、描述和内容。没有独立原件时，不能借助文件自身证明权重从未损坏。
5. 重写偏移和数据区长度，更新 HMMS 子图长度及起点。旧版段表可能省略零偏移，写非零值时追加段表并修改对应引用。头部长度可能改变。写完重新解析文件并检查权重描述。

### 验收结果

| 样本 | 共享段 / 解码段 | 共享字节 | 已做检查 |
|---|---:|---:|---|
| 0.8B 首块完整图 | 186 / 195 | 343,257,792 | 去重后从 484,474,456 降至 141,216,664 字节，还原后全文件与原件相同 |
| 5 个自编译 0.8B，各自 | 1,022 / 1,046 | 766,958,976 | 与 5 份厂商共享清单匹配，原图和还原图存档清单的段大小、标识均一致。还原再去重均与包内解码文件逐字节相同 |
| 后摩官方 0.8B | 1,154 / 1,194 | 533,883,456 | 板端 `hmmstrip` 与本工具双向交叉还原，逐段比对通过，两种输出均可由 `readhmm` 读取 |
| Intel 与 Astra 30B，各自 | 1,360 / 1,371 | 17,210,400,384 | 所有引用均唯一解析，计算全部解码段的 SHA-256。未留存独立完整解码图 |
| 后摩官方 30B b4 | 1,747 / 1,893 | 16,662,211,776 | 板端主图映射 |
| 后摩官方 27B 128K、256K，各自 | 3,495 / 3,597 | 15,844,010,880 | 板端主图映射，MTP 图通过 `--mtp` 单独选择 |
| 同一 27B 的 128K MTP 图 | 58 / 58 | 1,160,508,288 | 已全部共享，还原后逐段比对通过 |
| 同一 27B 的 256K MTP 图 | 58 / 59 | 1,160,508,288 | 输入未去重，去重再还原后与原图的权重逐段相同 |
| 后摩官方 35B，每个子图 | 809 / 2,650 | 10,995,757,248 | 完整还原后为 24,043,349,056 字节，再去重后为 2,051,834,560 字节，与原解码包逐字节相同。两次输出的图信息、输入输出和内存描述均通过板端 `readhmm` 核对 |

测试覆盖已有 XH2 样本。多输入源、非连续载荷和其他段布局尚未验证。上述数据描述模型文件，不能据此推断推理速度或两张独立 PCIe 卡的互连能力。

## M4.0 REA 依赖清单

用 [REA](https://github.com/morluto/rea) 的 `rea-agents@7.2.0` 在 Node.js 22.23.4 下检查了运行时 1.5.0 和 HLIELLama 脚本目录中的 12 个 ARM64 文件。[清单](../../../conversion/baselines/m4-elf.json)保留文件名、大小、SHA-256、架构和 ELF 直接依赖。未收录二进制文件或完整路径。

| 入口 | 观察到的后摩库依赖 |
|---|---|
| pytcim | libtcim_runtime_lite.so → libtcimblas.so |
| pydev_ctrl | libtcim_dev_ctrl.so |
| tester | libtcim_tester.so → libtcim_runtime_lite.so |
| test_bandwidth | libtcim_runtime_lite.so |
| 两套 readhmm 和 hmmstrip | 均未直接声明上述库，同名工具在 bin 和 scripts 下的哈希不同 |

离线包的 Python 扩展对应 CPython 3.9。板端实际使用 CPython 3.10，经 `readelf -d` 核对，两套扩展的直接依赖一致。四个 libtcim 库的 SHA-256 也一致。ELF 的 DT_NEEDED 只反映链接关系，不能据此确定动态加载的库、HAL 调用、驱动交互或设备端执行过程。

复查时给每个文件指定不同的报告名，将所有报告放入同一个目录。汇总脚本拒绝不完整、有问题或名称冲突的记录。

```sh
mkdir -p reports
rea inspect-elf-dependencies "$SDK/bin/readhmm" --detail complete --json > reports/bin-readhmm.elf.json
python conversion/rea_inventory.py reports > inventory.json
```

## M4.3 独立 GGUF 封装

[封装器](../../../conversion/pack_gguf.py)直接写入小端 GGUF v3。它使用 M4.1 解析图，使用 M4.2 解析共享引用并按需去重。封装阶段无需 `readhmm`、`hmmstrip`、`convert_hm_to_gguf.py`、gguf-py 或后摩硬件。输入仍需包含编译好的 XH2 图。现有流程中的图编译和链接仍依赖 `Xh2Exec.build_from_hmonnx`、`hmcc-link`，上卡执行仍依赖 TCIM Runtime、HAL 和驱动。

### 使用方法

在仓库根目录使用 64 位 Python 3.10 或更新版本。以下命令从独立文件创建新包。输出目录须已存在，已有文件不会被覆盖。写入时还需为临时词向量和去重后的解码图预留空间。

```bash
python -m conversion.pack_gguf \
    --hf ./hf_config --embedding ./quant_embedding.bin \
    --prefill ./prefill.hmm --decoder ./decoder.hmm \
    --strip --name Qwen3.5-0.8B --size-label 0.8B --outfile ./new.gguf
python -m inference.hmm_weights ./new.gguf --summary
python -m conversion.check_graphs ./new.gguf 262144 --kv-bits 16
```

最后一行专用于 0.8B 示例，按实际编译上下文和 KV 位宽调整。其他模型可用 `python -m inference.hmm ./new.gguf --entry decoder.hmm` 核对图描述。

| 输入或选项 | 约定 |
|---|---|
| `--hf` | 至少包含 `config.json`、`tokenizer.json`、`tokenizer_config.json`。按代码中的 `ASSETS` 清单嵌入已知配置、模板和分词器文件，跳过无关 JSON 和权重分片 |
| `--embedding` | 现有 `quant_embedding.bin` 可仅用标准库读写。头为四个小端 uint32，分别是 2、词表大小、隐藏宽度和 1，后接行优先 FP16。也可传 `.pt` 浮点张量或含 `weight` 的字典，需 PyTorch 和 NumPy，使用 `weights_only=True` 在 CPU 加载并分块转为 FP16 |
| `--prefill`、`--decoder` | 可传 HMM0 或 HMMS。默认保留输入图，`--strip` 先对相同权重去重。已去重的图需配套原预填充图 |
| `--prefill-mtp`、`--decoder-mtp` | 同时提供两张 MTP 图。按对应图对独立解析共享权重 |
| `--flash-attention`、`--no-flash-attention` | 仅在编译图缺失该信息时需要。已知 27B 256K 样本的 `custom_msg` 为空，原包标记为启用 |
| `--timestamp` | 默认写 UTC 时间。复现实验可指定固定字符串，如 `"2026-12-14 10:19:07"`。还需固定 `--name`、可选的 `--basename` 和 `--size-label` |

已有构建目录可直接选用独立封装分支。两个脚本仍默认使用原厂工具。0.8B 分支需要唯一的 `*embedding.pt`，会复核编译上下文和 KV 布局。30B 脚本读取已有的 `meta.json`、`token_embedding.pt`、`hf_config` 和 `build-16384`，使用 Python 3.11 或更新版本，需保留新的 `pack` 目录和 GGUF 输出路径供脚本创建。

```bash
M50_PACKER=independent bash conversion/qwen35.sh pack
python conversion/pack_moe_full.py /path/to/build-root --context 16384 --independent
```

### 格式和校验

- 从 HF 配置生成 `qwen35`、`qwen3moe` 或 `qwen35moe` 元数据。重建 BPE 词表、额外 token、控制 token、保留位置、合并规则和聊天模板。架构的 `context_length` 取配置上限，`hmm.info.context_length` 取图中 KV 和编译设置。Intel 30B 示例分别为 262144 和 16384。
- 校验词向量与输入输出形状、完整图的 K/V 缓存数、头数和头宽、预填充和解码共享缓存的布局、设备数和图版本。b4 解码有额外通道，首通道必须与预填充图一致。
- 每个文件以一维 `GGML_TYPE_I8` 数组写入，使用 64 位长度和偏移，按 32 字节对齐。数据按 4 MiB 分块复制。写完后重新读取目录，逐个核对成员的 SHA-256。此检查验证写入内容，输入模型与分词器的来源仍需由构建者确认。

### 验收记录

用存档包内的独立图、词向量及 HF 文件作为输入，重新计算元数据和目录。没有复制原 GGUF 头。对照结果如下。

| 实验 | 结果 |
|---|---|
| M2 自编译 0.8B 256K | 固定原名称 `pack.whDTXI`、大小标签 `1.7B` 和转换时间，整包 1,680,813,248 字节逐字节相同。SHA-256 为 `e8f35c9501cf1b77df8788f7e4ebade76ec859cf7c2c20506156463e4df30a3c`。大小标签来自原工具，模型参数量仍为 0.8B |
| 0.8B 脚本分支 | 从存档 FP16 词向量构造 `.pt` 输入，独立封装后 13 个成员逐字节相同，24 层 INT16 KV 布局通过检查 |
| 后摩官方 0.8B | 改名、更新时间后生成 1,185,460,928 字节新包。`llama-gguf` 可读。在 M50 的 1 号卡上分别用项目 Python 引擎和厂商 `llama-cli` 单轮模式测试，原包与新包均对 `Answer with only the number. 6 times 7 =` 输出 `42`。CLI 关闭思考，项目引擎关闭缓存。此项只验证加载和短提示生成 |
| Intel 与 Astra 30B Instruct | 两份 16K 包分别重建，Intel 的 12 个和 Astra 的 9 个成员按名称逐字节一致。固定转换时间后 `hmm.info` 一致。配置文件顺序不同，文件整体哈希不同。另以重建的 `.pt` 词向量实测 Intel 30B 脚本分支 |
| 官方 27B MTP、30B b4、35B 双设备 | 实际样本完成图信息、缓存布局与 GGUF 头生成检查。MTP 和 HMMS 使用合成样本测试写入与回读，未对这些真实大包做整包推理 |

当前范围是上述 Qwen 文本模型，不含视觉投影器封装、任意分词器或未知厂商扩展字段。厂商 CLI 早期使用非对话模式时在原包上超时，改用 `--single-turn --reasoning off` 后原包和新包均完成。测试结束后清理了临时模型，保留原始存档。

## M4.4 自研 Python 绑定

项目引擎可以直接通过自研扩展 `_m50_native` 调用 `libtcim_runtime_lite.so`，无需导入厂商的 `tcim_lite` 和 `pytcim`。已验证文本、视觉、双卡独立服务与矩阵计算。详见[构建方法、验收记录与依赖边界](tcim-bindings.md)。

## M4.5 KV 显存规划与执行流

运行 `python -m inference.runtime_plan model.gguf --summary` 检查两张主图的共享权重、KV 分配和总量估算。板端可用 `--managed-kv` 将 KV 分配提前到接收请求前。详见[模型加载、显存采样和提交等待时间](memory-plan.md)。

## M4.6 执行描述与工作区复用

用 `python -m inference.hmm_execution model.gguf --entry decoder.hmm --summary` 检查内核、工作区和权重段。详见[两份 MLIR 对照、工作区扩容和板端实测](workspace.md)。
