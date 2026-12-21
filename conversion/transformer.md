# M5.5 起的 XH2 算子和计算图

## M5.5 · INT4 与 INT8 投影

[生成器](quant_linear.py)直接输出项目运行时可加载的 HMM0。M50 的一个控制线程读取有符号压缩权重并执行乘加。使用了整数和单精度指令。此路径优先验证可编程性与数值，未使用张量引擎的低比特指令，不能据此估算 TOPS。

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

运行 `python -m conversion.verify_linear` 可在两张卡上复测。[实测记录](baselines/m55/sathex.jsonl)每卡 16 例，含 1、7、32、64 分组，极值和尾组。整数结果完全一致，浮点结果相比解包权重的 CPU 乘法最大绝对误差 2.68×10⁻⁵ 以内。这里的差异不含权重量化误差。每例重复运行并检查输入未改变、缓冲区前后保护区与显存回收。

## M5.6 · 逐元素运算和激活

[build_pointwise(op, shape)](pointwise.py) 生成 FP32 HMM0，输入名为 `x`，双输入时第二项为同形状的 `b`，输出名为 `y`。支持 add、sub、mul、div、relu、sigmoid、silu、swiglu，最后一项计算 SiLU(x) × b。输入应为有限数，除数应非零。负指数使用以 2 为底的范围缩减、六阶多项式和指数位重建，低于 −87 时截断，避免负数激活产生指数溢出。

[两卡实测](baselines/m56/sathex.jsonl)覆盖每个算子的 2053 个元素，输入含正负零和 ±100 附近的值。四则运算及 ReLU 与 NumPy 逐元素相同，三个激活的最大绝对误差为 3.82×10⁻⁶ 以内。运行 `python -m conversion.verify_pointwise` 复测。

## M5.7 · RMSNorm、RoPE 与 Softmax

[生成器](norms.py)使用连续的 FP32 张量。RMSNorm 沿最后一维规约，乘以一维权重，默认 ε 为 10⁻⁶。RoPE 输入为 [token, head, dim]，按前后半维成对旋转，使用主机生成的 [token, dim/2, 2] 余弦与正弦表。Softmax 先减去行最大值，可选择二维因果模式。此时第 i 行可见前 K−Q+i+1 个键，剩余位置显式清零。

运行 `python -m conversion.verify_norms`。[两张卡各 9 例](baselines/m57/sathex.jsonl)覆盖零行、近零行、1024 维归一化、位置 8191 起的旋转、极端分数与带历史前缀的因果掩码。相对独立 CPU 参考值，最大绝对误差分别为 9.54×10⁻⁷、2.39×10⁻⁷ 和 2.99×10⁻⁸ 以内。

## M5.8 · 因果注意力与设备 KV 缓存

[Attention(heads, kv_heads, dim, capacity, device=0)](attention.py) 接受 [token, head, dim] 的 FP32 Q、K、V。查询头数须为 KV 头数的整数倍。Q、K 在调用前完成旋转。单个 HMM0 将 K/V 追加到设备输出缓冲区，逐头计算缩放点积、对可见前缀做 Softmax，再加权求和。临时分数每次只用一行，工作区为 4 × capacity 字节。每个调用对象处理一个序列，跨块共享同一对设备缓存。reset() 仅将逻辑位置归零，后续访问限定在新序列已写入的范围内。

主机在提交前拒绝越界，生成代码也检查位置。直接使用底层图时需绑定历史输出，保证位置合法且历史已初始化。执行 `python -m conversion.verify_attention` 可复测 MHA、GQA 和 MQA。[两卡结果](baselines/m58/sathex.jsonl)对比一次预填充、四段处理和逐 token 执行，最大绝对误差 2.39×10⁻⁷ 以内。每段之后逐元素检查有效 KV 内容，验证达到容量后拒绝追加。

## M5.9 · 完整稠密解码层

[DecoderBlock](block.py) 接收 FP32 权重字典和 `Config`，七个投影矩阵采用 [输入,输出] 排列并自动量化为 W4 或 W8。两次前置 RMSNorm、Q/K/V、可选逐头 Q/K 归一化、RoPE、因果注意力、输出投影、两次残差、SwiGLU 门控前馈组成 17 或 19 个 HMM0。主机按顺序提交，每个算子的输出直接绑定为后续输入。权重、KV 和中间激活都保留在卡上，主机传入隐藏状态、位置和旋转表，读取最终隐藏状态。一个实例同时管理一条序列，可用 reset() 从头开始。

```python
from conversion.block import DecoderBlock, Config
from conversion.verify_block import example

cfg = Config(4, 2, 8, 65, 11, bits=4, group=7)
weights, x = example(cfg)
layer = DecoderBlock(cfg, weights, device=0)
prefill = layer(x[:6])
decode = layer(x[6:7])
```

执行 `python -m conversion.verify_block`。[两卡各三种配置](baselines/m59/sathex.jsonl)覆盖 MHA、MQA、GQA，INT4 和 INT8，含 Q/K 归一化开关。独立 CPU 对照重新逐组量化，用稠密矩阵、复数旋转和显式因果掩码计算。全段逐项核对中间结果，再比较四段及逐 token 输出和 KV。全部中间值最大绝对误差低于 1.45×10⁻⁶，层输出低于 8.32×10⁻⁷。测试使用固定种子合成的 32 或 64 维隐藏状态，范围是单个无偏置、无 MoE 的解码层。
