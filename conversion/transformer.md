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
