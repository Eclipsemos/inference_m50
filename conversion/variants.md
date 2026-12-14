# Qwen3.5-0.8B 显存与编译实验

## 256K 模型的板端显存

在同一张 LQ50 上，保留原有服务，分别启动两个独立的测试进程，依次加载官方 v1.3.0 和自编译 v1.5.0 模型。两次 `hm_smi` 报告的初始可用 DDR 均为 22274.30 MB。下表是相对各自初始值的累计增量，保留工具报告的 MB 单位。

| 采样点 | 官方 | 自编译 | 差额 |
|---|---:|---:|---:|
| 加载 prefill 后 | 599.78 | 942.10 | 342.32 |
| 继续加载 decoder 后 | 616.51 | 1087.09 | 470.58 |
| 绑定共享张量后 | 616.51 | 1087.09 | 470.58 |
| 生成后，关闭前缀缓存 | 2163.86 | 4170.45 | 2006.59 |
| 再次生成后，保留短提示的前缀检查点 | 2173.71 | 4180.29 | 2006.58 |

**KV 缓存解释约 77% 的差额。** 两版模型都有 6 层全注意力，每层各有 K、V 两个输入，单个形状为 `[1, 2, 262144, 256]`。实测 TCIM 的张量字节数与按形状计算的结果一致。官方 INT8 合计 1536 MiB，自编译 INT16 合计 3072 MiB。首次请求在绑定之后增加的占用分别为 1547.35 和 3083.36 MB，相差 1536.01 MB。关闭前缀缓存只省掉检查点，限制输出 token 数也不会改变编译图里的 KV 形状。

**加载阶段另有约 471 MB 差额。** `readhmm --input --output --mem_usage` 显示预填充图权重从 509.70 增至 859.47 MiB，内核和工作区合计从 90.03 降到 82.59 MiB。这与预填充阶段多用的 342.32 MB 相符。解码图单独加载的增量从 16.73 增至 144.99 MB。自编译模型的 `shared.json` 中有 24 个未共享权重头，两个各为 64 MiB，其余共 5056 字节。两图通过 WeightManager 共享权重和 KV，不能把两份静态图的总量直接相加。这些数据不足以确定官方权重量化方法或两个大权重的具体用途。

在板端仓库根目录复测，确保采样期间没有其他任务在同一设备上分配或释放 DDR。两次调用分进程执行，日志报告驻留增量，未测瞬时峰值。

```bash
export PYTHONPATH="$PWD/inference/deps"
py=${M50_PYTHON:-$HOME/cv-v1.5.0/.venv/bin/python}
"$py" inference/profile_memory.py "$OFFICIAL_GGUF" --device 0 >official.json
"$py" inference/profile_memory.py "$CUSTOM_GGUF" --device 0 >custom.json
```

## 复用量化结果编译 32K

沿用[构建环境](README.md)，在转换容器内运行。保留默认 `M50_OUTPUT=/hmdd/exp08` 中的 `hmquant` 和 `qwen3.5_quant`。以下命令只读取既有 HMONNX，编译结果进入 `variants/ctx32768-b1/`。不设置变量时保持原来的 256K 输出路径。脚本遇到已有构建目录会退出，重试前可将失败目录改名保留。

```bash
M50_CONTEXT=32768 M50_JOBS=12 bash conversion/qwen35.sh build
M50_CONTEXT=32768 bash conversion/qwen35.sh pack
```

`M50_CONTEXT` 按 token 填写，脚本限制在预填充块长度 256 和导出的位置表上限 262144 之间。此范围内的具体长度仍取决于编译器。默认 6 个编译任务。打包时重新读取两张 HMM，校验上下文、实际 KV 形状、层数和共享状态布局，随后验证 GGUF 内容与目标上下文。

32K 完整模型编译和封装成功。预填充和解码各有 12 个 `[1, 2, 32768, 256]` 的 INT16 KV 输入，绑定时共享 384 MiB。对照 256K 图，KV 占用减少 2688 MiB。单图的 `readhmm --mem_usage` 结果如下，单位为 MiB。

| 构建 | 预填充总量 | 解码总量 | 预填充权重 | 解码权重 | KV |
|---|---:|---:|---:|---:|---:|
| 256K 全部 24 层 | 4025.72 | 3968.70 | 859.47 | 859.43 | 3072 |
| 32K 全部 24 层 | 1337.72 | 1280.70 | 859.47 | 859.43 | 384 |
| 32K 前 4 层 | 546.34 | 529.80 | 455.39 | 455.36 | 64 |

32K 版和 256K 版的 `shared.json` 中，1046 项权重头的哈希、大小、顺序和共享标记全部相同，1022 项共享。两个 GGUF 都是 1680813248 字节。缩短上下文节省的是运行时缓存空间。本次 `Qwen3.5-0.8B-xh2-w8a16-32k.gguf` 的 SHA-256 为 `0d786c5a138b12c7e9c8053ae034c377f2270c239cb43c757db9e947bd847a52`。重新封装时使用本次生成的 SHA256SUMS。

将 GGUF、SHA256SUMS 和原来的 reference.json 放在板端同一目录。运行 `"$py" inference/check_qwen35.py "$CUSTOM_GGUF" --device 0 --boundary` 对照 5 条 BF16 样本，再用重复 token 填满上下文，检查额外请求 1 个 token 会被拒绝。长度测试只验证执行边界，不能衡量长文检索或回答质量。

## 前四层实验

```bash
bash conversion/qwen35.sh export-block
M50_CONTEXT=32768 M50_PART=first-block bash conversion/qwen35.sh build
```

脚本使用量化检查点，在独立目录复制并修改工作流的 `export.model.only_first_block`。导出元数据中的线性注意力层数从 18 变为 3，全注意力从 6 变为 1。结果位于 `first-block/variants/ctx32768-b1/`。两张 HMM 编译成功，均保留词表 logits 输出，验证了相同的 14 个缓存和状态输入布局。该接口只能选择首个完整的混合注意力块，尚未实现任意层切分或两卡串联执行。脚本禁止将这一子集打包成完整模型。

## Batch 2 编译限制

```bash
M50_CONTEXT=32768 M50_BATCH=2 bash conversion/qwen35.sh build
```

厂商 build.py 只把 `llm_batch` 传给解码图。为避免重复编译相同的预填充图，脚本在 Batch 大于 1 时只编译解码图并保留诊断结果，禁止打包。对默认单路 HMONNX，分别设置 `M50_FLASH=0`、`1`、`2`，v1.5.0 均在 `hmir.concat` 失败。两个输入是 `1×2×32768×256xf16`，结果要求 `2×2×32768×256xsi16`，元素类型不一致。该结论仅适用于本模型、编译版本和参数。现有双卡服务仍按独立请求调度。

进一步做了两个对照实验。

- 设 `M50_CONTEXT=2048 M50_BATCH=2`，上下文保持原始导出长度，默认 Flash Attention 模式 2 仍报同一类型错误。
- 复制默认工作流 `qwen3_5_0_8b_full.yaml`，仅设置 `export.model.batch_size: 2`，不修改量化时的 batch_size。用 `ptq.py --export-from-quanted-model` 指定这份 `--quant_config_path` 并复用完整模型量化检查点。导出在 xhquant 的 `batch_gather.py` 报错 `AssertionError: 2 != 1`。配置要求 2 路，实际输入第一维为 1。这条路径未能得到可编译的双路 HMONNX。
