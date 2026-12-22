# M5.5 起的 XH2 算子和计算图

[文档首页](../../README.md) / [实验报告](../README.md) / 硬件与算子

## M5.5 · INT4 与 INT8 投影

[生成器](../../../conversion/quant_linear.py)直接输出项目运行时可加载的 HMM0。M50 的一个控制线程读取有符号压缩权重并执行乘加。使用了整数和单精度指令。此路径优先验证可编程性与数值，未使用张量引擎的低比特指令，不能据此估算 TOPS。

```python
import numpy as np
from inference import xh2_runtime as rt
from conversion.quant_linear import Weights, build_linear

w = np.random.default_rng(55).normal(size=(37,13)).astype(np.float32)
q = Weights.quantize(w, bits=4, group=7)
mod = rt.load_bytes(build_linear(3,37,13,4,7), rt.Option(0))
mod.set_input("weight", q.packed)
mod.set_input("scale", q.scales)
mod.set_input("x", np.ones((3,37), np.float32))
mod.run(sync=True)
print(mod.get_output("y").numpy())
```

权重逻辑形状为 K×N。沿 K 分组，存为按列排列的 `[N,组数,每组字节数]`。INT4 低半字节在前，采用补码，奇数组与尾组补零。每组一个 FP32 对称缩放系数，零组使用 1。浮点路径先在组内累加再乘缩放。传入 `integer=True` 时使用 INT8 激活与 INT32 输出，无缩放输入。接口使用项目自己的打包约定。8194 是本项目在生成图中使用的 FP32 类型编号。

运行 `python -m conversion.verify_linear` 可在两张卡上复测。[实测记录](../../../conversion/baselines/m55/sathex.jsonl)每卡 16 例，含 1、7、32、64 分组，极值和尾组。整数结果完全一致，浮点结果相比解包权重的 CPU 乘法最大绝对误差 2.68×10⁻⁵ 以内。这里的差异不含权重量化误差。每例重复运行并检查输入未改变、缓冲区前后保护区与显存回收。

## M5.6 · 逐元素运算和激活

[build_pointwise(op, shape)](../../../conversion/pointwise.py) 生成 FP32 HMM0，输入名为 `x`，双输入时第二项为同形状的 `b`，输出名为 `y`。支持 add、sub、mul、div、relu、sigmoid、silu、swiglu，最后一项计算 SiLU(x) × b。输入应为有限数，除数应非零。负指数使用以 2 为底的范围缩减、六阶多项式和指数位重建，低于 −87 时截断，避免负数激活产生指数溢出。

[两卡实测](../../../conversion/baselines/m56/sathex.jsonl)覆盖每个算子的 2053 个元素，输入含正负零和 ±100 附近的值。四则运算及 ReLU 与 NumPy 逐元素相同，三个激活的最大绝对误差为 3.82×10⁻⁶ 以内。运行 `python -m conversion.verify_pointwise` 复测。

## M5.7 · RMSNorm、RoPE 与 Softmax

[生成器](../../../conversion/norms.py)使用连续的 FP32 张量。RMSNorm 沿最后一维规约，乘以一维权重，默认 ε 为 10⁻⁶。RoPE 输入为 [token, head, dim]，按前后半维成对旋转，使用主机生成的 [token, dim/2, 2] 余弦与正弦表。Softmax 先减去行最大值，可选择二维因果模式。此时第 i 行可见前 K−Q+i+1 个键，剩余位置显式清零。

运行 `python -m conversion.verify_norms`。[两张卡各 9 例](../../../conversion/baselines/m57/sathex.jsonl)覆盖零行、近零行、1024 维归一化、位置 8191 起的旋转、极端分数与带历史前缀的因果掩码。相对独立 CPU 参考值，最大绝对误差分别为 9.54×10⁻⁷、2.39×10⁻⁷ 和 2.99×10⁻⁸ 以内。

## M5.8 · 因果注意力与设备 KV 缓存

[Attention(heads, kv_heads, dim, capacity, device=0)](../../../conversion/attention.py) 接受 [token, head, dim] 的 FP32 Q、K、V。查询头数须为 KV 头数的整数倍。Q、K 在调用前完成旋转。单个 HMM0 将 K/V 追加到设备输出缓冲区，逐头计算缩放点积、对可见前缀做 Softmax，再加权求和。临时分数每次只用一行，工作区为 4 × capacity 字节。每个调用对象处理一个序列，跨块共享同一对设备缓存。reset() 仅将逻辑位置归零，后续访问限定在新序列已写入的范围内。

主机在提交前拒绝越界，生成代码也检查位置。直接使用底层图时需绑定历史输出，保证位置合法且历史已初始化。执行 `python -m conversion.verify_attention` 可复测 MHA、GQA 和 MQA。[两卡结果](../../../conversion/baselines/m58/sathex.jsonl)对比一次预填充、四段处理和逐 token 执行，最大绝对误差 2.39×10⁻⁷ 以内。每段之后逐元素检查有效 KV 内容，验证达到容量后拒绝追加。

## M5.9 · 完整稠密解码层

[DecoderBlock](../../../conversion/block.py) 接收 FP32 权重字典和 `Config`，七个投影矩阵采用 [输入,输出] 排列并自动量化为 W4 或 W8。两次前置 RMSNorm、Q/K/V、可选逐头 Q/K 归一化、RoPE、因果注意力、输出投影、两次残差、SwiGLU 门控前馈组成 15 或 17 个 HMM0。主机按顺序提交，每个算子的输出直接绑定为后续输入。权重、KV 和中间激活都保留在卡上，主机传入隐藏状态、位置和旋转表，读取最终隐藏状态。一个实例同时管理一条序列，可用 reset() 从头开始。

```python
from conversion.block import DecoderBlock, Config
from conversion.verify_block import example

cfg = Config(4, 2, 8, 65, 11, bits=4, group=7)
weights, x = example(cfg)
layer = DecoderBlock(cfg, weights, device=0)
prefill = layer(x[:6])
decode = layer(x[6:7])
```

执行 `python -m conversion.verify_block`。[两卡各三种配置](../../../conversion/baselines/m59/sathex.jsonl)覆盖 MHA、MQA、GQA，INT4 和 INT8，含 Q/K 归一化开关。独立 CPU 对照重新逐组量化，用稠密矩阵、复数旋转和显式因果掩码计算。全段逐项核对中间结果，再比较四段及逐 token 输出和 KV。全部中间值最大绝对误差低于 1.45×10⁻⁶，层输出低于 8.32×10⁻⁷。测试使用固定种子合成的 32 或 64 维隐藏状态，范围是单个无偏置、无 MoE 的解码层。

## M6.0 · 静态计算图编译器原型

[编译器](../../../conversion/graph.py)接收 JSON 计算图和可选的 NPZ 权重。它检查命名、依赖、形状及端口类型，按拓扑排序，裁掉与输出无关的节点，将投影权重量化、打包，生成有序的 HMM0，并根据最后一次使用位置为激活分配可复用的显存槽。执行时允许同类型连续张量只改变视图形状。只在旧值的最后一个消费者已经执行完时才复用其槽位，图输出保留到最后。

[命令行和加载器](../../../conversion/compile_graph.py)提供项目自定义的 `.xh2` 程序包。包内是 JSON 清单、独立 HMM0、NPY 数组和每个长度的执行计划。相同内容只存一份。加载器检查数据摘要并重新计算计划，执行只需现有项目代码和设备环境。程序包含设备指令，只加载来源可信的文件。摘要检查用于发现内容变化，不提供来源认证。

### 复现

在仓库根目录执行。使用新建的输出目录，避免覆盖原先的示例。以下三条命令均可在无卡机器上执行。

```bash
python -m conversion.verify_graph demo --generate
python -m conversion.compile_graph demo/decoder.json --weights demo/decoder.npz --tokens 1 3 4 -o decoder.xh2
python -m unittest discover -s tests -p test_graph.py
```

第一条同时生成三套源文件和程序包。第二条用命令行单独编译双层示例，保留源图的 9-token 版本，并增加 1、3、4-token 三个版本。命令输出每个版本的内存计划。将 demo 目录下的 branch.xh2、decoder.xh2、te.xh2 放到有两张卡的 SatHex 同名目录，执行 `python -m conversion.verify_graph demo` 可验证三个程序。只运行解码示例时可直接加载第二条命令的输出。

```python
import numpy as np
from conversion.compile_graph import load, Session

session = Session(load("decoder.xh2"), device=0)
x = np.random.default_rng(60).normal(size=(5, 32)).astype(np.float32)
prefill = session.run(x=x[:4])["layer1"]
decode = session.run(x=x[4:])["layer1"]
session.reset()
```

### 图定义

下例输出与输入同形的残差，无需传入权重文件。节点可以乱序声明，输入和输出标识符需要唯一。图的外部输入取实际存活的依赖，见计划中的 feeds。含解码层时，位置和旋转表由 Session 提供。

```json
{
  "inputs": {"x": [3, 32]},
  "nodes": [
    {"op": "add", "args": ["x", "a"], "out": "y"},
    {"op": "silu", "args": ["x"], "out": "a"}
  ],
  "outputs": ["y"]
}
```

| 节点 | 输入与参数 |
|---|---|
| add、sub、mul、div、swiglu | 两个同形 FP32 张量，禁止广播 |
| relu、sigmoid、silu | 单个 FP32 张量 |
| linear | 二维 FP32，NPZ 键为 `输出名.weight`，形状为 [K,N]。attrs 指定 bits 和 group |
| rms、softmax | 最后一维规约，rms 使用 `输出名.weight` 和可选 epsilon，softmax 可指定 causal |
| rope | 三维张量，attrs 可指定固定 start 和 theta |
| block | 二维 [token,hidden]，attrs 为 Config 字段，NPZ 键使用输出名加点号和 Config.shapes() 中的名称 |
| matmul | M5.4 张量引擎，输入为 FP16 的 [1,M,K] 和 [1,K,N]，维度均不超过 4096。当前不自动转换成 FP32 控制核布局 |

### SatHex 实测

Windows 离线编译的三个程序包传到 SatHex 后，使用同一份产物在卡 0 和卡 1 分别执行。[双卡原始结果](../../../conversion/baselines/m60/sathex.jsonl)含文件摘要、误差和内存计划。无后摩用户态库参与生成或执行。

| 程序 | 实际运行 | 对照结果 |
|---|---|---|
| branch | 无用节点被裁剪，剩余 4 个 HMM0，输出残差与概率 | 最大绝对误差 1.20×10⁻⁷ 以内 |
| decoder | 32 个 HMM0，首层 W4 GQA，次层 W8 MQA，隐藏维度 32 | 整段、4+3+1+1 和逐 token 三种执行对照 CPU 的最大绝对误差 1.20×10⁻⁶ 以内 |
| te | 原生 2048 物理块，逻辑矩阵 37×127 和 127×59 | 整数样例逐元素相同 |

双层 9-token 版本的激活逐项合计 37,260 字节，按最后使用位置计算的同时存活峰值为 8,172 字节，按 64 字节对齐的复用空间为 9,984 字节。实测逐项检查设备地址、大小和不同长度程序间的 KV 共享。小型 branch 图对齐后为 832 字节，超过未对齐逐项合计的 800 字节。以上只计算每个版本的激活，不含输入、常量、KV、工作区、代码和驱动页对齐。Session 按需为每个用过的长度保留独立激活空间。

当前为单卡、单序列、静态形状的原型。两层示例使用可复现的合成权重，未编译完整 Qwen，也没有替换线上模型。控制核串行执行低比特投影与注意力，性能尚未针对大模型优化。完整模型导入、词嵌入和语言模型输出头、MoE 调度及高吞吐低比特张量内核仍需后续实现。

## M6.1 · 真实文本模型

[Qwen3.5-0.8B 文本模型](../qwen35/text-compiler.md)已接入原始权重、词嵌入、18 层 Gated DeltaNet、6 层全注意力和共享词表输出头。两张 M50 分别通过了中英文短序列验证。高吞吐投影与 MoE 调度仍待实现。
