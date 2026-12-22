# M6.1 · 从原始权重编译 Qwen3.5-0.8B 文本模型

[文档首页](../../README.md) / [实验报告](../README.md) / Qwen3.5 · [当前编译步骤](../../guides/compiler.md)

> 本页限于首版控制核实现。后续的 HTTP 服务、2B 支持与双卡切分见[模型清单](../../guides/models.md)。

M6.0 使用合成权重测试两层解码图。M6.1 从 [Qwen3.5-0.8B 固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 的原始 safetensors 读取完整 24 层文本权重，在 SatHex 的两张 M50 上分别完成文本续写。编译和运行使用本项目的 Python 工具、HMM0 生成器和用户态运行时。硬件运行仍依赖后摩 Linux XH2A 内核驱动和设备固件。

**适用范围**为纯文本、单序列、逐 token 贪心解码，每张卡加载一份完整模型。当前没有接入视觉、MTP、MoE、跨卡切分或 HTTP 服务。默认 256 个位置，本轮仅校验了两条短输入，不代表长上下文稳定性或问答质量。

## 实测

[双卡记录](../../../conversion/baselines/m61/sathex.jsonl)包含两张卡相反顺序的测试。每张卡在同一进程内复用权重，两次输入间清空卷积状态、递推状态和 KV。以 CPU 上 Transformers 5.3.0 和 PyTorch 2.8.0 的 FP32 eager 全前缀重算为参考，禁用 KV 缓存，每步比较全部 248,320 个 logits。

| 原始输入 | 贪心续写 | 卡 0 | 卡 1 |
|---|---|---|---|
| `The capital of France is` | ` Paris.\n` | 3/3 | 3/3 |
| `中国的首都是` | `哪个城市？` | 3/3 | 3/3 |

输入没有应用聊天模板，中文样例续写成了问句。两卡共 12 步的最大绝对误差为 2.8134×10⁻⁵，单步 RMSE 最大为 5.960×10⁻⁶。测试前和模型释放后每张卡的可用显存均为 21,087,363,072 字节。单独通过 CLI 在卡 1 续写两个 token 得到 ` Paris.`。

| 卡 | 英文前 4 个输入 token | 中文前 2 个输入 token | 含输出头的 6 步平均耗时 |
|---|---:|---:|---:|
| 0 | 33.15 秒 | 16.26 秒 | 11.56 秒/步 |
| 1 | 32.73 秒 | 16.96 秒 | 11.59 秒/步 |

计时从设备绑定完成、重置状态后开始。输入末尾之前的每个位置省去最终归一化与词表投影。六步均值包含两次输入末尾的完整前向和四次后续解码，含 logits 回读，折合约 **0.086 token/s**。该版本在控制核上以 FP32 实现投影，尚未用张量引擎加速，无法据此推断 M50 的峰值算力。现有 8081 服务继续使用原有模型。

## 编译和执行

[编译器](../../../conversion/qwen35.py)按固定结构生成 537 个 HMM0 执行步骤。词嵌入和输出头共享同一张表，投影矩阵使用 INT16 容器原样保存 BF16 位，设备加载后扩展到 FP32。归一化、卷积和衰减参数在编译时转换。主机负责分词、生成位置相位、调度、读回分数和取最大值。

- 18 层 Gated DeltaNet 使用 4 点因果深度卷积、Q/K 归一化、衰减与逐头状态更新。每个头由两个硬件线程各负责 64 行。
- 6 层全注意力使用 8 个查询头、2 个 KV 头、64 维部分 RoPE、输出门控和持久化 KV。
- 每层包含残差、RMSNorm 和 SwiGLU 前馈网络。[设备代码](../../../conversion/qwen35_kernels.py)将投影、卷积和递推按输出分给 32 个硬件线程。调试早期曾出现层间结果漂移和一次驱动等待超时。增加线程通知、计算单元和双核同步后通过上述交叉复测。

容量 256 时常量共 1,505,783,552 字节，48 项缓存共 26,492,928 字节，复用激活区为 1,087,488 字节。这里不含代码、工作区、输入和驱动对齐。程序包为 1,506,279,853 字节，在 SatHex 重编译后逐字节相同。

## 复测

将固定版本的 `config.json`、`tokenizer.json` 和单个 `model.safetensors-00001-of-00001.safetensors` 放在同一目录。仓库仅保存[配置和代表层形状](../../../conversion/baselines/m61/fixture.json)及实测摘要。模型与程序包的 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| safetensors | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| qwen35.xh2 | `60a6cf069e7854b62b4fdd685b0d8ab5f9774c854441d651be971c5134cf09c4` |

在仓库根目录运行。编译需要 Python 3.10+ 和 NumPy，文本 CLI 另需 tokenizers。使用新的输出路径，编译器和验证器均拒绝覆盖已有结果。只运行可信的程序包。

```bash
MODEL=/path/to/Qwen3.5-0.8B
python3 -m conversion.qwen35 compile "$MODEL" -o qwen35.xh2 --capacity 256
python3 -m conversion.qwen35 run qwen35.xh2 "$MODEL/tokenizer.json" "The capital of France is" --device 1 --count 2
```

[CPU 参考](../../../conversion/qwen35_reference.py)另需 torch、transformers 和 safetensors。可在其他 CPU 主机离线计算，再把两个 NPZ 传到 SatHex。对照脚本使用独立的输出文件。

```bash
python3 -m conversion.qwen35_reference "$MODEL" english.npz --prompt "The capital of France is" --count 3
python3 -m conversion.qwen35_reference "$MODEL" expected.npz --prompt "中国的首都是" --count 3
python3 -m conversion.verify_qwen35 qwen35.xh2 english.npz expected.npz --device 0 -o both0.json &
p0=$!
python3 -m conversion.verify_qwen35 qwen35.xh2 expected.npz english.npz --device 1 -o both1.json
wait "$p0"
```

[M6.2 张量引擎版本](tensor-engine.md)已完成投影和词表输出头加速，提供同卡分项计时、共同输入的生成速度和精度对照。
