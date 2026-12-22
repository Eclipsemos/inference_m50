# M5.4 · 参数化 XH2 矩阵乘法

[文档首页](../../README.md) / [实验报告](../README.md) / 硬件与算子

项目现在可从 Python 独立生成原生 2048 和 4096 方阵内核，并按 `M, K, N` 计算 `A[M,K] @ B[K,N]`。每次运行使用一张 M50 的两个核，输入输出为 FP16，内部为 G32E8。使用项目运行时及 Linux XH2A 驱动、固件即可。只有复核后摩编译器输出时才需要 M2 参考图。

## 用法

在仓库根目录执行以下命令。文件名须尚未存在。单个 HMM0 支持三个维度都在 1 到 4096 之间的逻辑形状。省略尺寸仍生成与 [M5.3](tensor-engine.md) 逐字节一致的 2048 图。

```bash
python -m conversion.build_te --size 4096 -o large.hmm
python -m conversion.build_te --shape 2051 2077 73 -o rect.hmm
python -m inference.xh2_ops large.hmm
python -m conversion.verify_elf large.hmm rect.hmm
```

使用 `inference.xh2_runtime.load` 加载文件时，传入形状分别为 `[1,M,K]`、`[1,K,N]` 的数组，调用 `set_input("a", a)` 和 `set_input("b", b)`，再调用 `run(sync=True)`。通过 `get_output("y").numpy()` 读取 `[1,M,N]`。非方阵使用完整物理块的步长，返回值可能不连续。主机输入路径每次清零全部填充空间。直接绑定设备输入时，调用方必须保证物理块中未使用的部分为零。

推荐用 [MatMulPlan](../../../conversion/te_matmul.py) 直接处理二维数组，支持单块和多块。编译结果可重复调用，复用同一套设备缓冲区。

```python
import numpy as np
from conversion.te_matmul import MatMulPlan

plan = MatMulPlan(63, 4097, 97)
print(plan.tile, plan.grid)  # 2048 (1, 3, 1)
op = plan.compile(device=0)
rng = np.random.default_rng(54)
a = rng.integers(-1, 2, (63, 4097)).astype(np.float16)
b = rng.integers(-3, 4, (4097, 97)).astype(np.float16)
y = op(a, b)
np.testing.assert_array_equal(y, a.astype(np.int32) @ b.astype(np.int32))
```

## 分块与精度

- 三个维度均不超过 2048 时使用原生 2048。最大维度在 2049 到 4096 之间时使用原生 4096。两种情形都只提交一次。小矩阵仍承担整个物理块的计算和存储成本。
- 更大的矩阵按两种候选块长分别向上取整，比较块数乘以块长的三次方，选择填充后计算量较小的方案。相同时选 4096，减少传输和提交次数。这个规则没有建模设备带宽或实际执行时间。
- 主机按 M、N 切分输出，对每一块遍历 K。补零后交给张量引擎相乘，再裁掉尾部。跨 K 块的 FP16 部分积在主机上用 FP32 累加，最后转回 FP16。单块和多块都没有 CPU 矩阵乘法回退。分块时会发生额外传输和舍入，部分积可能溢出。任意小数输入不保证与全精度乘法或一次性规约逐位相同。
- 原生块长为 T 时，A、B、Y 各占 2T² 字节，工作区为 T² 字节。A、Y 按行存放，B 按列存放。两种规模的四块设备内存合计为 28 MiB 和 112 MiB，另需代码和提交参数。主机需容纳逻辑输入输出及临时块。

## 原生 4096 调度

[调度生成器](../../../inference/xh2_te_large.py)依据 M2 的 4096 样本生成双核事件序列。每核分四次转换 A 并写入共享工作区，屏障后分八次转换和分发 B。每个计算线程依次处理八段输出，每段有四轮、每轮 16 组张量计算。8 个计算线程共执行 4096 组，另 24 个线程参与同步。

[代码生成器](../../../inference/xh2_te_codegen.py)把八段输出共用的计算代码和重复分发序列封装为子程序，将高频常量放在空闲寄存器中。ELF 有 77 个带长度的函数符号。静态检查可见 512 组张量计算，动态次数还要乘以 8。执行代码 117,828 字节，含常量及对齐共上传 129,112 字节。

[逐线程对照记录](../../../conversion/baselines/m54/dispatch.json)覆盖两套缓冲区地址，每套分别核对 32 个线程的 173,336 条扩展指令和 352 条系统指令。参考图与生成图在每个线程内的命令顺序、操作数相同。此检查不模拟跨线程实际时序。生成器仍使用已验证的两套硬件布局，其他原生块长、量化格式和完整模型编译尚未覆盖。

## SatHex 验证结果

两张 M50 分别测试。原生 4096 的 Hadamard、单位阵、置换矩阵均与独立参考值一致。随机小数的 16,777,216 个输出与后摩编译的 M2 参考图逐位一致。下面是[两轮配对记录](../../../conversion/baselines/m54/sathex.jsonl)中各 51 次同步提交的中位数。两个版本各预热三次，每次轮换先后顺序，输入常驻卡上。耗时差按自研相对参考图计算。

| 卡 | 轮次 | 后摩参考图 | M5.4 | 耗时差 |
|---|---|---:|---:|---:|
| 0 | 1 | 4.837 ms | 4.842 ms | +0.10% |
| 1 | 1 | 5.010 ms | 4.978 ms | −0.64% |
| 0 | 2 | 5.360 ms | 5.371 ms | +0.22% |
| 1 | 2 | 5.155 ms | 5.231 ms | +1.46% |

差异小于轮次间波动，未观察到稳定的速度优势。计时包括同步等待，排除生成、加载和主机传输，仅适用于原生方阵。无法据此估计多块端到端速度、语言模型吞吐量或峰值 TOPS。

[九组形状记录](../../../conversion/baselines/m54/shapes.jsonl)覆盖 1×1、非对齐尾部、K 边界和跨 M、K、N 分块。每个用例复用缓冲区，再将 A 取负、B 逆序排列列并验证新输出。小用例以稠密整数乘法为参照，大用例通过选取 B 的行并求和构造独立参考值。两卡都通过逐元素检查，输入、输出及工作区两侧的 64 KiB 保护区未变化，测试前后可用显存相同。

| M、K、N | 物理块长 | 单次乘法提交次数 | 输出元素数 |
|---|---:|---:|---:|
| 2051、2077、73 | 4096 | 1 | 149,723 |
| 63、4097、97 | 2048 | 3 | 6,111 |
| 2051、4099、2053 | 2048 | 12 | 4,210,703 |
| 6145、2049、2049 | 4096 | 2 | 12,591,105 |

## 复测

```bash
python -m unittest discover -s tests -p 'test_te*.py'
python -m conversion.verify_te_shapes --device 0
python -m conversion.verify_te --size 4096 --device 0
```

最后两条需要 M50，换 `--device 1` 可测另一张。持有原始 M2 样本时再运行以下命令，脚本会核对参考文件摘要。

```bash
python -m conversion.trace_matmul matmul_4096.hmm
python -m conversion.verify_te --size 4096 --device 0 --reference matmul_4096.hmm --rounds 51
```
