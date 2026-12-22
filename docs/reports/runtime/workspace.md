# M4.6 HMM 执行描述与工作区复用

[文档首页](../../README.md) / [实验报告](../README.md) / 格式与运行时 · [当前运行方式](../../../inference/README.md)

在 TCIM Runtime Lite 1.5.0 上，串行执行的预填充和解码模块共用一个 `WeightManager` 时，两者看到同一块工作区。实测容量取两张图声明值的较大者。项目原有加载方式已经获得这种复用，因此本轮改进的是显存估算和诊断能力。KV 缓存的分配仍见 [M4.5](memory-plan.md)。

## 工作区实测

[原始测量](../../../conversion/baselines/m46-workspace.json)记录模块的工作区长度、设备号、是否有数据及两张图的起始地址是否相同。探针只在模块空闲时比较地址，不输出指针值，也不修改工作区。

| 模型 | 预填充声明字节 | 解码声明字节 | 两个模块各自报告的字节 | 同一起始地址 |
|---|---:|---:|---:|---|
| 官方 0.8B 256K，卡 0 | 12,658,432 | 545,792 | 12,658,432 | 是 |
| Intel Instruct 30B b1 16K，卡 1 | 9,150,720 | 170,240 | 9,150,720 | 是 |

两个模型均开启项目分配 KV。加载绑定完成、预填充后、第一次解码后三次观察结果一致。分别核对两张图的核数和输入输出名称顺序。固定 [M4.4 提示](tcim-bindings.md)后，两份预填充 logits 的 SHA-256 与历史值一致，前两个 token 分别为 `[99519, 113140]` 和 `[785, 12941]`。另用默认 KV 路径复测 0.8B，三次观察也都显示共享。

### 如何区分权重共享和工作区共享

选择两张没有模型权重的独立 MatMul 图，分别需要 4 MiB 和 16 MiB 的工作区。在同一设备上改变管理器和加载顺序。表内数值为两个模块报告的工作区长度，单位为 MiB。

| 选项 | 加载顺序 | 两图均已加载 | 同一起始地址 | 释放第二张图后第一张图 |
|---|---|---|---|---:|
| 分别构造 `Option(device)` | 2048 → 4096 | 4、16 | 否 | 4 |
| 分别构造 `Option(device)` | 4096 → 2048 | 16、4 | 否 | 16 |
| 同一 `WeightManager` | 2048 → 4096 | 16、16 | 是 | 16 |
| 同一 `WeightManager` | 4096 → 2048 | 16、16 | 是 | 16 |

先加载小图时，它最初报告 4 MiB。加入大图后，小图报告值变为 16 MiB。释放大图后，在本次观察点仍为 16 MiB。每组依次验证第一张图、第二张图、第一张图和释放第二张图后的第一张图。16 次单位矩阵乘法都与输入逐元素一致。四组都按顺序执行，未验证共享工作区上的并发执行。

### 对显存规划的影响

[规划器](../../../inference/runtime_plan.py)保留原始 `pair_bytes`，新增以下字段。

| 字段 | 含义 |
|---|---|
| `workspace_bytes` | 预填充和解码各自声明的字节数，按此顺序 |
| `shared_workspace_bytes` | 两者的最大值 |
| `serial_pair_bytes` | 原始合计减去两者的较小值，适用于同一管理器下的串行主图 |

0.8B 的估算从 2,193.78 变为 2,193.26 MiB，Intel 30B 从 17,340.41 变为 17,340.25 MiB。运行库还会复用其他输入输出或延迟分配，板端整卡读数仍应单独采样。两个主图之外的 MTP 和视觉模块没有计入本公式。这里没有新增物理显存节省。

## 离线执行描述

[读取器](../../../inference/hmm_execution.py)只需 Python 标准库。省略 `--summary` 可以查看完整权重段和推断的参数表。

```bash
python -m inference.hmm_execution model.gguf --entry decoder.hmm --summary
python -m inference.hmm_execution matmul_2048.hmm --compare-mlir matmul_2048.mlir
python -m inference.runtime_plan model.gguf --summary
```

- **内核**。HMM0 根表槽 3 指向内核表。样本中内核槽 0 是 ELF64 小端载荷，槽 1 的单个描述项中槽 4 给出节名 `kernel_entry`。读取器检查 ELF 机器编号 259、入口落点、可执行节和可执行 LOAD 段的文件及虚拟地址范围。文件偏移从最外层文件起算，节偏移相对内核载荷。描述项槽 0 在三个板端工具样本中是 40，其他样本常等于 ELF 长度。保留原值 `descriptor_value`，载荷长度始终按字节向量读取。
- **工作区**。根表槽 5 的样本含一个 24 字节记录。偏移 8 处为 64 位长度，偏移 20 处为 32 位空间编号。即使长度为零，样本中也保留一个参数位置。
- **输入输出**。实测 `args_num = 输入数 + 1 + 输出数`，工作区编号等于 100000 加输入数。2048 和 4096 两份 MatMul MLIR 的函数签名直接验证了顺序和大小。输入 a、b 分别为 100000、100001，临时区为 100002，输出 y 为 100003。对 Qwen 仅验证了计数、工作区编号和各自的输入输出顺序。其余编号按相同规则推断，输出字段为 `inferred_arguments`。这些编号不能直接用作硬件调用参数。
- **权重**。按根表槽 4 的段顺序，段描述槽 4 的标签形如 `200000` 或 `Buffer200000`。去掉可选前缀后与 200000 加段序号吻合。权重段独立于上述参数计数。图内数据给出绝对文件偏移，跨图引用为 `null`。结合 [M4.2](formats.md) 的 `map_weights` 按序号查实际来源，不能用两个图的同号标签认定它们共享同一权重。

在本地 13 份独立 HMM 和 8 份 GGUF 的 16 张主图上通过检查。板端另检查官方 30B b4 两张主图、27B 128K 和 256K 各四张主图与 MTP 辅图，以及重复的 0.8B 两张主图。27B 和官方 30B 仅做文件检查。HMMS 子图的外层偏移用合成样本验证。当前工具只处理已观察到的单内核、单工作区描述。MLIR 校验支持这两份 MatMul 的单行函数签名，仅核对参数名、编号、顺序和临时区大小。

## 复现板端测量

使用 [M4.4](tcim-bindings.md) 的环境变量和 Python 依赖。SDK 将 `GetWorkspaces` 标注为内部接口，常规构建不引用它。用独立目录编译诊断扩展，并将探针脚本放在扩展旁边，避免导入已有的常规扩展。

```bash
probe=$(mktemp -d)
M50_WORKSPACE_PROBE=1 bash inference/build_native.sh "$SDK" "$probe"
cp inference/check_workspace.py "$probe/"
export M50_RUNTIME=native
export PYTHONPATH="$PWD/inference:$PWD/inference/deps${PYTHONPATH:+:$PYTHONPATH}"
"$M50_PYTHON" "$probe/check_workspace.py" --model "$M50_MODEL" --managed-kv --device 0
"$M50_PYTHON" "$probe/check_workspace.py" --matmul /path/to/matmul_2048.hmm /path/to/matmul_4096.hmm
```

[诊断脚本](../../../inference/check_workspace.py)针对单 token 解码主图及上述 MatMul 样本。模型模式输出摘要和前两个 token，便于与历史记录比较。诊断接口依赖具体 SDK 版本。项目仍调用后摩库完成内核加载、权重绑定、工作区分配及设备任务提交，尚未恢复内核内部的权重访问规则或设备端调用约定。
