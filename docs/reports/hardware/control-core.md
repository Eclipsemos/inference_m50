# M5.2 · 独立生成 XH2 控制核算子

[文档首页](../../README.md) / [实验报告](../README.md) / 硬件与算子

给定操作、形状和步长，项目能够直接生成 XH2 控制核执行的指令字节，或将它们写成项目运行时可加载的 HMM0。生成过程只需要 Python 和 NumPy，无需示例 HMM、厂商编译器、后摩 CLI 或 GPU 服务器。执行仍需要 XH2A 驱动、固件和 M50 硬件。

这条路径验证了从算子描述到设备计算的全过程。运算由一个控制核上的整数指令完成，未调用张量引擎。结果不能用于评估 M50 的 INT8 TOPS，完整语言模型仍需要厂商编译的计算图。

## 复现

在仓库根目录使用 Python 3.10 或更高版本。写入命令要求输出路径尚不存在。

```bash
python -m conversion.build_generated add 257 --strides 2 3 4 -o add.hmm
python -m conversion.build_generated matmul 2 3 5 -o example.hmm
python -m inference.hmm_executable example.hmm --hashes
python -m inference.xh2_ops example.hmm --pc 0x40048 --count 2
python -m conversion.verify_elf example.hmm
python -m unittest discover -s tests -p test_generated.py
```

其中 `verify_elf` 需要 GNU readelf。矩阵样例的乘法和累加分别位于 `0x40048` 和 `0x4004c`。可在 SatHex 上运行以下示例，通过项目现有的 [XH2 运行时](../runtime/driver.md) 加载刚生成的文件。

```python
import numpy as np
from inference import xh2_runtime as rt

a = np.arange(6, dtype=np.int32).reshape(2, 3)
b = np.arange(15, dtype=np.int32).reshape(3, 5)
model = rt.load("example.hmm", rt.Option(0))
model.set_input("a", a)
model.set_input("b", b)
model.run(sync=True)
np.testing.assert_array_equal(model.get_output("y").numpy(), a @ b)
```

也可以跳过文件封装，使用自带保护区检查的直接提交接口。

```python
from inference.xh2_device import Device
from inference.xh2_vector import execute

y = execute(Device(0), "matmul", a, b)
np.testing.assert_array_equal(y, a @ b)
```

## 支持范围

| 操作 | 输入与输出 | 生成代码 |
|---|---|---:|
| `add`、`sub`、`mul`、`xor` | 两个等长 INT32 向量，逐元素输出。长度 1 至 65,536 | 84 或 88 字节 |
| `matmul` | INT32 行优先矩阵 [M,K] 乘 [K,N]，输出 [M,N]。三个维度各为 1 至 64 | 136 字节 |

向量的三个正步长分别对应 a、b、y，以元素计，范围 1 至 16。宿主数组可以是不连续视图，设备布局按显式步长重新排布。矩阵采用连续行优先布局。算术结果保留低 32 位并解释成有符号整数。尺寸上限是本版生成器设定的验证范围。

## 启动与执行

1. [代码生成器](../../../inference/xh2_vector.py)按操作选择整数指令，计算循环分支位移，通过 [M5.1 解码器](operators.md)逐字核对编码和字段。向量长度超过 2047 时分为高位和有符号低 12 位。矩阵内层按 4 字节读取 A 的行，按 4N 字节读取 B 的列，每个输出完成 K 次乘加后写回。
2. 入口读取 CSR `0xcf2` 的低四位，仅编号为零的执行流进入计算。读取 CSR `0xcf3` 后右移 24 位取得启动参数基址。复用项目的 [HMPM 参数生成器](../../../inference/xh2_packet.py)，限定无权重 368 字节布局。偏移 352 处的 64 位值指向 I/O 表，偏移 360 处的元素数为 3。表内依次是 a、b、y 的设备可见地址，每项 8 字节。
3. 每次按单核提交。所有路径都以 `0xfd000073`、`0xfc000073` 两个 SYSTEM 字结束。宿主通过 `Device.submit` 同步等待。此组合已在标量计算中验证，未确定每个 SYSTEM 字的独立作用或异步张量命令的完成条件。
4. [封装器](../../../conversion/build_generated.py)独立构造 ELF64 和 HMM0。ELF 入口为 `0x40000`，唯一 LOAD 位于文件偏移 4096，`kernel_entry` 符号长度覆盖整个代码段。HMM0 描述两个输入、零字节工作区和一个输出，INT32 类型编号为 8192，张量步长以字节表示。该子集通过项目加载器验证，尚未验证厂商加载器兼容性。

## SatHex 验收

```bash
python3 -m conversion.verify_generated --device 0
python3 -m conversion.verify_generated --device 1
```

[验收脚本](../../../conversion/verify_generated.py)针对两张卡分别生成 44 组向量和 6 组矩阵。每组分别直接执行和经 HMM0 加载执行。向量使用 NumPy INT32 对照，矩阵使用 Python 任意精度整数累加后取低 32 位。包含 INT32 极值、反向视图、转置矩阵、立即数边界、非方阵、非单位步长和最大支持尺寸。

| 卡 | 每条路径用例 | 每条路径输出元素 | 两条路径错误元素 | 测试前后空闲 DDR |
|---|---:|---:|---:|---:|
| 0 | 50 | 317,267 | 0 | 均为 22,720,204,800 字节 |
| 1 | 50 | 317,267 | 0 | 均为 22,720,204,800 字节 |

总计 200 次执行、1,269,068 个输出元素。直接提交路径还检查了输入、输出前后各 64 字节保护区、输出步长填充、调度表、地址表及代码回读。两张卡的结果记录相同，[板端记录](../../../conversion/baselines/m52/sathex.json)保留两张卡的统计和一份共用的逐例摘要。50 个生成文件另经 GNU readelf 核对 ELF 头、段、节、符号与上传区摘要。

[离线回归](../../../tests/test_generated.py)重新生成全部代码、文件及参考输出并核对摘要，另用小型解释器检查读写地址、单写入路径、循环、非方阵和整数回绕。后续若要生成高吞吐量模型算子，仍需验证张量引擎的描述符、数据布局和同步协议。
