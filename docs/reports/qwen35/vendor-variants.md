# Qwen3.5-0.8B 显存与编译实验

[文档首页](../../README.md) / [实验报告](../README.md) / Qwen3.5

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

沿用[构建环境](../../guides/vendor-build.md)，在转换容器内运行。保留默认 `M50_OUTPUT=/hmdd/exp08` 中的 `hmquant` 和 `qwen3.5_quant`。以下命令只读取既有 HMONNX，编译结果进入 `variants/ctx32768-b1/`。不设置变量时保持原来的 256K 输出路径。脚本遇到已有构建目录会退出，重试前可将失败目录改名保留。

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

## 32K 板端验收

在 RK3588 上保留原服务，分别加载 32K 和 256K 自编译模型，使用相同的短提示。两次对照均在 0 号卡单独采样。下表为 `hm_smi` 报告的累计 DDR 增量，单位为 MB。

| 上下文 | 加载预填充图 | 加载两图并绑定 | 生成后，无前缀缓存 | 保留短提示检查点 |
|---|---:|---:|---:|---:|
| 256K | 942.10 | 1087.09 | 4170.45 | 4180.29 |
| 32K | 942.10 | 1087.09 | 1482.45 | 1492.29 |

关闭前缀缓存后，每卡少用 2688 MB，降幅约 64.5%。启动双卡服务后，两张卡各自的可用 DDR 都从 22274.30 降到 20791.85 MB，与单独采样一致。

0 号卡和 1 号卡各自有 5/5 条输出与 BF16 参考逐 token 一致，忽略停止标记。参考中 `17 + 25` 的错误回答 `52` 也被保留。0 号卡使用 32760 个重复模式的输入 token，生成 8 个 token，共用 12.37 秒。额外请求 1 个 token 时引擎在运行前拒绝。该测试检查上下文边界，不能衡量长文回答质量。

另在 0 号卡对照了一条 32742 token 的长文。按编号 0000 至 1816 生成 1817 行“观测记录0000：天气晴朗，风力二级，仪器运转正常。”，在编号 0908 前插入单独一行“特别通知：本次科考任务的代号是蓝鲸。”，末尾提问“本次科考任务的代号是什么？只回答代号。”。两版都输出“蓝鲸”，token ID 同为 `[97460, 107873]`。从开始生成调用到返回结果，32K 版耗时 11.96 秒，256K 版耗时 12.08 秒。单条样本不能反映整体检索准确率。

按[原双卡基准](../../guides/vendor-build.md#板端验收)复测，关闭前缀缓存，各组预热 2 次、计时 6 次，两张卡各处理 3 个请求，每个请求生成 32 个 token。并发 1 的平均首个非空文本片段延迟为 182.12 ms，总吞吐为 28.77 token/s。并发 2 时分别为 303.58 ms 和 31.16 token/s。样本量小，未验证缩短上下文能带来稳定加速。重新启用前缀缓存后，`tests/test_chat_api.py` 的重复采样、长前缀复用和双卡流式并发测试均通过。

复测时将 GGUF、SHA256SUMS 和原来的 reference.json 放在板端同一目录。设置 `CUSTOM_GGUF` 为 32K 文件路径，并沿用前面的 Python 环境。

```bash
(cd "$(dirname "$CUSTOM_GGUF")" && sha256sum -c SHA256SUMS)
"$py" inference/check_qwen35.py "$CUSTOM_GGUF" --device 0 --boundary
"$py" inference/check_qwen35.py "$CUSTOM_GGUF" --device 1
```

## INT8 KV 实验

两张卡的 `hm_smi` 均报告 LQ50-24GB、2 个 IPU 核、1300 MHz。[后摩单卡产品规格](https://www.houmoai.com/48/6/Product.html)列出每卡一颗 M50，INT8 峰值为 160 TOPS，bFP16 峰值为 100 TFLOPS。[LQ50 用户指南](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-m.2/LQ50_M.2_guidelines/intro/index.html)将 160 TOPS 称为最高弹性算力。这里没有测量 INT8 算子吞吐。KV 的存储位宽和整卡算力是不同指标，不能据此推算每秒生成的 token 数。

### 从 HMM 确认缓存位宽

同为 256K 时，官方和自编译图都启用编译参数 `flash_attention=2`，实际缓存位宽不同。检查两版预填充和解码图的 `readhmm --input --output --mem_usage`，每个 K 或 V 张量有两个头，每个头宽度为 256。下表为张量输入描述和按字节计的最后两个维度的步长。

| 图 | KV 类型 | K 步长 | V 步长 | 每 token 合计 |
|---|---|---|---|---:|
| 官方 v1.3.0 | INT8 | 1, 262144 | 256, 1 | 6 KiB |
| 自编译 v1.5.0 | INT16 | 2, 524288 | 512, 2 | 12 KiB |

只改 GGUF 元数据或在运行时给 INT16 图绑定更小的缓冲区会破坏布局。需要让编译器生成兼容的两张图。按 6 层全注意力、每层一对 K/V 计算，32K 的 INT8 目标是 192 MiB，256K 是 1536 MiB。前四层只有一层全注意力，32K 目标为 32 MiB。以上目标仅计算 KV。前文的 1482.45 MB 仍是 INT16 版整机实例的板端实测值。

### 可复现的导出对照

在 ModelZoo v1.5.0 的 `hmodel/xh2/xhmodel_merak/xh_llm/models/qwen3_5/` 下，`qwen3_5_llm_model.py` 将 `flash_attention` 传给模型，`_hybrid_gated_delta_net.py` 中的 `HybridGatedAttentionMixin` 用 `LLMCacheV2` 更新 K、V。导出阶段启用 FlashAttention 后，算子可分别接收 Q、K、V、S、P 的位宽。默认 0.8B 工作流未开启该导出选项，原模型使用 MatMul。编译阶段的 `M50_FLASH` 是另一个选项。

实验在同一 W8A16 量化检查点上显式启用导出阶段的 FlashAttention，保持 Q、S 为 16 位、P 为 8 位，只改变 K、V。初试时导出器接受了 P 为 16 位的配置。检查转换镜像中的 `tcim/hmcc_converter/xh2_op_converter.py` 发现 XH2 前端只允许显式的 `p_bits=8`，因此将两组的 P 同时调为 8。原始 MatMul 版本与本实验存在算子和精度差异。

在[转换镜像](../../guides/vendor-build.md)中先试前四层。未设置 `M50_KV_BITS` 时保持原流程。显式指定 16 会启用 FlashAttention 对照组，分别写入 `fa-p8-kv16/` 和 `fa-p8-kv8/`，保留原有模型。下面先用 2048 做同长度对照，再编译 32K 实验组。

```bash
set -e
for bits in 16 8; do
    M50_KV_BITS=$bits bash conversion/qwen35.sh export-block
    M50_KV_BITS=$bits M50_CONTEXT=2048 M50_PART=first-block bash conversion/qwen35.sh build
done
M50_KV_BITS=8 M50_CONTEXT=32768 M50_PART=first-block bash conversion/qwen35.sh build
```

只有两张 HMM 中每个 KV 输入的类型、形状、字节步长、分块布局与预期一致，且共享状态匹配，才算通过图检查。若算子使缓存变为分页布局，需先确认运行时如何绑定。检查通过后再运行完整模型对照。

```bash
set -e
for bits in 16 8; do
    M50_KV_BITS=$bits bash conversion/qwen35.sh export
    M50_KV_BITS=$bits bash conversion/qwen35.sh compare
done
M50_KV_BITS=8 M50_CONTEXT=32768 bash conversion/qwen35.sh build
M50_KV_BITS=8 M50_CONTEXT=32768 bash conversion/qwen35.sh pack
```

两组完整 HMONNX 均在 GPU 上通过 5 条 BF16 参考输出对照，包含停止标记的 43 个 token 全部一致。最长输入为 546 token。此对照仅覆盖导出阶段。32K 的 INT16 前四层预填充图编译期间内存持续增加，给该容器设置 32 GiB 限额后编译失败。该次失败无法证明硬件不支持此组合。

### 编译结果

以下为 `readhmm --input --output --mem_usage` 实测静态分配，单位为 MiB。表中每行的两张图都通过了共享状态检查。显式 FlashAttention 将 K 与 V 均按 token 连续存放，INT8 时两者最后两维的步长均为 256、1。这里的 INT8 表示图输入的存储类型，编译中间表示标注为 G32E8。

| 层数 | 上下文 | KV | 共享 KV 大小 | 预填充总量 | 解码总量 |
|---|---|---|---:|---:|---:|
| 4 | 2K | INT16 | 4 | 487.28 | 473.66 |
| 4 | 2K | INT8 | 2 | 484.15 | 469.66 |
| 4 | 32K | INT8 | 32 | 543.30 | 529.66 |
| 24 | 32K | INT8 | 192 | 1175.24 | 1120.54 |

相比原 32K MatMul 构建，完整模型 KV 减少 192 MiB。预填充工作区从 8.11 增至 37.56 MiB，解码工作区从 0.15 增至 32.02 MiB。单图总量分别减少约 162.48 和 160.16 MiB，不能将两者相加作为板端显存节省量。

完整模型的 1046 项权重头与原 32K 构建逐项相同，1022 项共享。生成文件 `Qwen3.5-0.8B-xh2-w8a16-fa-p8-kv8-32k.gguf` 共 1680843264 字节，本次 SHA-256 为 `7e0b9e459bbd15c7330af78d439f4915f436453c510e091e3af88eecc84125ac`。

前缀检查点按输入的字节步长识别 K 的布局。显式 FlashAttention 版本在提示未填满最后一个块时备份该块的 K 和 V。原有转置 K 布局仍只备份 V。主机模拟测试覆盖两种布局。

### INT8 KV 板端验收

**保留原 32K MatMul + INT16 KV 作为自编译基线。** 显式 FlashAttention + P8 + INT8 KV 在两张卡上都未通过验收。以下为 0 号卡相对初始可用 DDR 22274.30 MB 的累计增量，单位沿用 `hm_smi` 的 MB。

| 32K 自编译图 | 加载预填充图 | 绑定两图 | 生成后，关闭前缀缓存 | 保留短提示检查点 |
|---|---:|---:|---:|---:|
| MatMul，INT16 KV | 942.10 | 1087.09 | 1482.45 | 1492.29 |
| FlashAttention，INT8 KV | 971.62 | 1116.58 | 1319.93 | 1329.78 |

运行时 KV 从 384 MiB 降至 192 MiB，绑定两图时多占 29.49 MB。首次生成后净省 162.52 MB，约 11.0%。启动双卡实验服务并完成请求后，每卡可用 DDR 为 20954.37 MB，与单卡采样一致。

关闭前缀缓存后，实验版在两张卡上都只有 2/5 条输出与 BF16 参考逐 token 一致。算术题输出 `25`，参考为 `52`，两者都算错。水的化学式问题转而解释氢氧根，546 token 的样例未能找回“蓝鲸”。0 号卡的 32760 输入加 8 输出边界测试耗时 10.27 秒，超出 1 token 会被拒绝。两张卡在 32742 token 长文测试中均未找回“蓝鲸”。同一版引擎复测原 32K INT16 KV 图，0 号卡仍为 5/5，长文检索通过。逐 token 一致率只衡量复现程度。

在 0 号卡改变样例顺序，并在每次请求前清零全部 K、V，实验版仍为 2/5。在 1 号卡只比较首个生成 token，默认分块在第 2、4、5 条已出现偏差。改为每次预填充 8 个 token，或将提示最后一个 token 单独交给解码图，均仍有第 2、5 条偏差。原 32K 图三种方式的首个 token 均为 5/5。

同一引擎在 0 号卡加载官方 v1.3.0 的 256K INT8 KV 图，546 token 和 32742 token 的检索均返回“蓝鲸”，长文调用耗时 8.00 秒。官方图只有 2/5 条输出与 BF16 参考完全一致，差异涉及算术、标点和化学式表述。官方图的权重和 K 布局不同，当前证据无法将实验版失败单独归因于 KV 位宽。下一步可在 2048 上编译同为 FlashAttention + P8 的 KV16 和 KV8 完整图，对照首个 token 的 logits。

按前文相同的双卡独立请求测试方法，每组计时 6 个请求，未命中前缀缓存。两版分批测试，样本不足以判断稳定加速。

| 32K 自编译图 | 并发 1 平均首片延迟 | 并发 1 总 token/s | 并发 2 平均首片延迟 | 并发 2 总 token/s |
|---|---:|---:|---:|---:|
| MatMul，INT16 KV | 182.12 ms | 28.77 | 303.58 ms | 31.16 |
| FlashAttention，INT8 KV | 143.09 ms | 25.85 | 272.45 ms | 28.31 |

开启前缀缓存后，实验版通过重复采样和双卡流式并发测试。共享前缀测试在核对“蓝鲸”时失败，未执行到缓存命中量断言。关闭缓存时也能复现检索失败。

可用同一份 `reference.json` 复测。加上 `--retrieval` 后，脚本固定使用前文的 1817 行长文和 16 token 输出上限，检查去掉首尾空白的回答是否为“蓝鲸”。任一参考输出不符或检索失败都会返回非零状态。

```bash
"$py" inference/check_qwen35.py "$CUSTOM_GGUF" --reference reference.json --device 0 --boundary --retrieval
"$py" inference/check_qwen35.py "$CUSTOM_GGUF" --reference reference.json --device 1 --retrieval
```

### 2048 上下文的首个 token 对照

在相同的 24 层 FlashAttention + P8 导出上，用两个 GPU 分别保存每条提示的输入 ID 和首个生成位置的原始 logits。5 组输入 ID 完全相同。每组 248320 个词表分数，KV16 与 KV8 的首选 token 全部一致，前 3 名的 ID 和顺序也都一致。按 23、25、20、17、546 token 的样例顺序，逐词表均方根误差分别为 0.1211、0.2602、0.0839、0.1008、0.0876。

在转换容器内运行。`M50_FIRST_LOGITS` 指向一个尚不存在的 NPZ 文件。此模式只保存提示 ID 和首个位置的原始分数，保留原来的完整生成对照结果。

```bash
set -e
for bits in 16 8; do
    dir=/hmdd/exp08/fa-p8-kv$bits
    M50_KV_BITS=$bits M50_FIRST_LOGITS="$dir/first.npz" bash conversion/qwen35.sh compare
    M50_KV_BITS=$bits M50_CONTEXT=2048 bash conversion/qwen35.sh build
    M50_KV_BITS=$bits M50_CONTEXT=2048 bash conversion/qwen35.sh pack
done
python inference/compare_logits.py /hmdd/exp08/fa-p8-kv{16,8}/first.npz
```

两组 24 层 HMM 均通过共享状态校验。以下为 `readhmm` 静态统计，单位为 MiB。

| 缓存类型 | 共享 KV | 预填充总量 | 解码总量 | 预填充权重 | 解码权重 |
|---|---:|---:|---:|---:|---:|
| INT8 | 12 | 965.62 | 910.58 | 859.47 | 859.43 |
| INT16 | 24 | 979.10 | 924.58 | 859.47 | 859.43 |

两个 GGUF 已封装并验证。两份 `shared.json` 的 1046 项权重头完全相同，其中 1022 项共享。词嵌入形状均为 `[248320, 1024]`。分别加载内嵌分词器，核对了全部 5 组输入 ID 和参考输出解码。以下哈希标识本次板端待测文件，重新构建请使用对应的 SHA256SUMS。

| 构建 | 字节 | SHA-256 |
|---|---:|---|
| fa-p8-kv8-2k | 1680713984 | `ecee2ab8aac73523a9411d3706e9f9345614962359509f96fc9a7005f14de309` |
| fa-p8-kv16-2k | 1680735360 | `f5b706cbb56af6a38180fce1cdb16359e5f86276e67146a1016a0f748010f61c` |

预填充和解码的 MLIR 中各有 12 处 `xh2.attention`，两组均为 Q16、S16、FlashAttention。KV8 的 `kv_length_tile_size` 为 1024，KV16 为 512。若观察到板端差异，还需考虑分块策略的影响。

板端比对时，为每个 GGUF 指定对应位宽的 `first.npz`。脚本按存档中的 ID 预填充，禁用前缀缓存，报告两边首选 ID 是否一致、GPU 首选 ID 在板端的排名和分数、全词表均方根误差及最大绝对误差。首选 token 不一致时返回非零状态。

```bash
"$py" inference/compare_logits.py first.npz "$CUSTOM_GGUF" --device 0
"$py" inference/check_qwen35.py "$CUSTOM_GGUF" --reference reference.json --device 0 --boundary
```

## 单卡矩阵乘法基准

转换镜像 v1.5.0 的标准 ONNX `MatMulInteger` 探测返回 `NotImplementedError`。使用标准浮点 `MatMul` 编译出单卡双核 HMM，输入和输出均为 FP16。通过编译器的 `perf_info.json` 和 MLIR 检查张量引擎的两路操作数均为 8 位共享指数格式 G32E8，关闭稀疏计算。此测试只能测得该格式的有效吞吐，不能验证纯整数 INT8 峰值。

在转换容器内运行以下命令，使用空的输出目录。已编译并校验 2048 和 4096 阶 HMM。额外尝试的 8192 阶任务运行 30 分钟后仍未生成目标算子中间表示，本次手动停止，未得到可测试的模型。

```bash
python conversion/build_matmul.py /hmdd/mm-g32e8 2048 4096
```

将同名的 HMM 和 JSON 放在板端同一目录，设置 `MM_DIR` 指向该目录。选择一张卡，按矩阵大小分别运行。

```bash
for n in 2048 4096; do
    "$py" inference/bench_matmul.py "$MM_DIR/matmul_$n.hmm" --device 0
done
```

脚本校验哈希，生成两个独立的方阵，元素从 −1、0、1 中均匀抽样。10 次预热后检查结果是否有限，并在 32×32 的采样网格上核对 FP32 参考值。计时 50 次同步执行，包含卡上数据转换和同步开销，排除主机输入上传、输出下载与校验。乘加按两次操作计，`effective_tops = 2 × n³ / 中位耗时（纳秒） / 1000`。

每个设备和矩阵尺寸独立运行三轮，均通过结果校验。下表取三轮中位耗时的中位数计算有效吞吐。

| 设备 | 方阵阶数 | 三轮有效 TOPS | 中位耗时 ms | 有效 TOPS |
|---|---:|---|---:|---:|
| 0 | 2048 | 12.56 / 13.54 / 12.70 | 1.3526 | 12.70 |
| 0 | 4096 | 26.82 / 25.45 / 27.13 | 5.1252 | 26.82 |
| 1 | 2048 | 11.03 / 14.20 / 10.89 | 1.5578 | 11.03 |
| 1 | 4096 | 26.02 / 25.66 / 25.74 | 5.3391 | 25.74 |

单卡 4096 阶 G32E8 同步执行实测约 26 TOPS。这组数据不能用来估算 INT8 峰值利用率。另见[厂商卷积基准、同尺寸稠密对照与纯整数算子探测](../hardware/compute.md)。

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
