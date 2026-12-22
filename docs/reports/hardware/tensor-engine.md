# M5.3 · 生成 XH2 张量引擎矩阵乘法

[文档首页](../../README.md) / [实验报告](../README.md) / 硬件与算子

项目现在可以独立生成一个使用张量引擎的双核 HMM0，计算 `Y = A @ B`。A、B、Y 的逻辑形状均为 `[1,2048,2048]`，输入输出为 FP16，内部沿用 M2 样本的 G32E8 分组格式。SatHex 两张 M50 各自独立执行完整图。

开发时以项目用后摩工具链编译的 [M2 MatMul](../../../conversion/build_matmul.py) 为参照，提取执行顺序和参数规律。生成和运行新图只需要项目代码、Python、NumPy，板端另需 XH2A 驱动和固件。生成器不读取参考文件，不链接厂商用户态库。两份程序的控制代码和文件摘要不同，张量命令顺序、模式常量和布局来自这个特定样本。

## 复现

在仓库根目录生成文件。输出路径须尚未存在。前两条命令可在无卡主机上运行。

```bash
python -m conversion.build_te -o m53.hmm
python -m inference.xh2_ops m53.hmm --pc 0x40000 --count 13
python -m conversion.verify_elf m53.hmm
python -m conversion.verify_te --device 0
python -m conversion.verify_te --device 1
```

第三条需要 GNU readelf。最后两条在 Linux M50 上调用生成器，使用临时文件分别运行三组具有 CPU 参考值的用例。直接加载已经保存的文件可使用以下代码。

```python
import numpy as np
from inference import xh2_runtime as rt

model = rt.load("m53.hmm", rt.Option(0))
a = np.eye(2048, dtype=np.float16)[None]
b = np.random.default_rng(53).integers(-3, 4, (1, 2048, 2048)).astype(np.float16)
model.set_input("a", a)
model.set_input("b", b)
model.run(sync=True)
np.testing.assert_array_equal(model.get_output("y").numpy(), b)
```

持有 M2 原始样本时可以增加逐线程对照、随机小数对照和计时。脚本核对参考文件摘要。两张卡按顺序测试，每张卡单独执行整张图。

```bash
python -m conversion.trace_matmul matmul_2048.hmm
python -m conversion.verify_te --reference matmul_2048.hmm --device 0 --rounds 51
python -m conversion.verify_te --reference matmul_2048.hmm --device 1 --rounds 51
python -m unittest discover -s tests -p test_te.py
```

## 数据布局与执行顺序

| 缓冲区 | 字节数 | 字节步长 | 分块 |
|---|---:|---|---|
| A | 8,388,608 | [8388608,4096,2] | [1,1,256] |
| B | 8,388,608 | [8388608,2,4096] | [1,256,1] |
| 工作区 | 4,194,304 | 连续字节 | 两核共享 |
| Y | 8,388,608 | [8388608,4096,2] | [1,1,128] |

[封装器](../../../conversion/build_te.py)把步长写入 HMM0，运行时负责按列存入 B，调用方按正常矩阵传入即可。无权重启动包偏移 296 处给出工作区地址，352 处给出 A、B、Y 地址表的地址。四个设备地址都按 64 字节对齐。生成代码将基址右移 6 位，再加入描述符偏移与模式位。运行时拒绝未对齐的操作数或工作区。

[调度生成器](../../../inference/xh2_te.py)按照 hart 编号的低 5 位分派。每核有 4 个参与计算的 tile，每个 tile 的 4 个 hart 中只有第一个发出张量计算指令，其余仍参与屏障和结束同步。下列编号沿用 [M5.1](operators.md) 的末项 funct7 记法。

1. 每核 tile 0 发出 A 的读取命令，两个核的起点相差 4 MiB。各 tile 转换格式并把中间结果写到工作区。8 个写入起点按 `(2 × tile + core) × 512 KiB` 排列。
2. 第一轮跨核屏障后，读取 B 和工作区。两核按相同 tile 编号从工作区的同一起点读取，步长 1 MiB。32 组命令中，奇数与偶数 tile 访问同伴的顺序相反。
3. 每个计算 hart 执行两轮，每轮 8 个 8 组命令。tile 0/1 与 2/3 交替准备数据，40 组负责布局变换，44 组和事件等待交错。每个 hart 在两轮中共发出 16 个 8 组，整图共 128 个。这里的轮次由命令参数变化划分，尚未独立确定各位对应的全部张量维度。
4. 最后一次计算完成后，输出写入起点为 `Y + core × 2048 + tile × 64` 字节。随后执行第二轮跨核屏障、线程间完成通知与结束序列。60、64 组分别按观察到的等待、通知顺序发出。已验证组合可用，未证明每个同步字都不可省略。

[代码生成器](../../../inference/xh2_te_codegen.py)把 32 条线程路径展开成新的控制代码，按 PC 相对偏移访问常量池。文件共 72,992 字节。设备上传段 67,344 字节，含 63,500 字节代码、4 字节对齐和 480 个 64 位常量。ELF 的函数符号只覆盖代码，常量池随 LOAD 一起上传。

## 验收结果

[离线跟踪器](../../../conversion/trace_matmul.py)解释整数控制流、栈和启动参数，在两套不同的模拟地址下逐线程比较参考图和生成图。每套均匹配 6,476 个自定义指令字对应的操作编号及寄存器值，以及 352 个 SYSTEM 扩展字。[跟踪记录](../../../conversion/baselines/m53/dispatch.json)保存两套命令流摘要。跟踪器不模拟张量数据、线程时序或 CSR 写入的硬件副作用。Capstone 5.0.6 另行核对了生成图的 9,047 条标准指令操作名和 64 处跳转位移。

[板端脚本](../../../conversion/verify_te.py)逐项检查每组 4,194,304 个输出。单位矩阵、置换矩阵和稠密 Hadamard 乘法均与 CPU 参考值完全相同。随机小数结果与 M2 同格式参考图逐位相同。该用例只验证与参考图一致，未测量相对高精度浮点乘法的量化误差。两张卡的输入、输出、工作区前后各 64 KiB 保护区均未变化，执行前后设备代码摘要一致，空闲显存恢复到测试前水平。另用默认分配方式直接加载保存的图，Hadamard 输出摘要与 [M5.1 基线](../../../conversion/baselines/m51/sathex.jsonl)一致。

| 卡 | 轮次 | M2 参考图中位耗时 | M5.3 中位耗时 | 耗时降低 |
|---|---:|---:|---:|---:|
| 0 | 1 | 1.279 ms | 1.179 ms | 7.8% |
| 0 | 2 | 1.289 ms | 1.248 ms | 3.2% |
| 1 | 1 | 1.309 ms | 1.275 ms | 2.6% |
| 1 | 2 | 1.309 ms | 1.278 ms | 2.3% |

[原始记录](../../../conversion/baselines/m53/sathex.jsonl)前四行是两轮配对测试，最后两行是无参考图的功能复测。配对测试使用相同运行时和驻卡随机小数输入，每个版本预热 3 次，交替先后顺序，各测 51 次同步提交。计时包含驱动提交和等待，排除生成、加载及主机传输。两轮之间存在波动，无法据此外推整模型速度或峰值 TOPS。

## 适用范围

本阶段完成固定形状的张量引擎后端。[M5.4](matmul.md)增加原生 4096 调度、非方阵和跨块执行。描述符里仍有固定的模式字段，修改常量 N 不足以生成新的原生尺寸。新图仅验证过项目运行时，完整语言模型仍需后摩编译产物。
