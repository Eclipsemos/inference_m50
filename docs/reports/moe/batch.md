# M3.5 · 同权重批次对照与 Astra 独立实验

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

**单请求推荐 Intel Instruct 适配 b1 加 `--astra fast`。** 后摩服务同权重换成四路解码图后，单请求解码速度从 20.04 降至 10.07 token/s。项目 Python 引擎在 b1 上启用 fast，相对默认路径快 11.59%，本轮测试输出一致。进一步改成 W4 输出头仅再快约 1%，且会改变回答。

## 两个独立问题

1. [M3.4](board.md) 的后摩官方包和 Intel 适配包同时改变了权重、工具链和解码批次。这次使用同一套 [Intel Instruct 适配权重](export.md)、同一份预填充图和同一版编译器，测量单条请求在 b1 和 b4 解码器上的差异。
2. 新的 Codex 会话独立选择优化方案。只给出目标、部署条件、可用输入及评测限制。第一版修改主机推理代码，第二版改变输出头权重。分别测量，避免把运行时收益算作量化收益。

## 同权重 b1 / b4

固定 XH2 v1.5.0、单卡双核、16K、FlashAttention 2、公共子图优化、INT8 KV、预填充块 256。b4 编译读取与 b1 相同的解码 HMONNX 和外置权重文件，保留原始预填充 HMM。编译器将解码图的 `llm_batch` 设为 4，通用 `batch` 字段仍为 1。以图的输入输出和 `custom_msg` 为准。

| 解码图属性 | b1 | b4 |
|---|---:|---:|
| 输入张量 | 99 | 393 |
| 独立 KV 张量 | 96 | 384 |
| 词向量输入 | 1 × 1 × 2,048 | 4 × 1 × 2,048 |
| logits | 1 × 1 × 151,936 | 4 × 1 × 151,936 |
| 编译前端 INT4 权重字节 | 14,495,514,624 | 14,495,514,624 |
| 编译前端 INT8 权重字节 | 1,229,717,504 | 1,229,717,504 |

[原图编译器统计](../../../conversion/baselines/qwen30b-m35/mixed48a-perf.json)和[四路编译器统计](../../../conversion/baselines/qwen30b-m35/m35-b4-perf.json)的权重计数相同。各图的前端激活字节总数不能用作卡上峰值。

在厂商服务上固定卡 0、单槽、无缓存、温度 0，8081 保持常驻。使用同一条卫星通信提示，预热一次，再取五轮中位数。额外测试每档三组编号检索。结果限于单请求延迟，未测试四个并发用户。

| 单卡指标 | [b1 五轮](../../../conversion/baselines/qwen30b-m35/b1.json) | [b4 五轮](../../../conversion/baselines/qwen30b-m35/b4.json) |
|---|---:|---:|
| 预填充 29 token | 206.35 ms | 204.95 ms |
| 解码 256 token | **20.04 token/s** | **10.07 token/s** |
| 逐轮解码范围 | 19.91–20.45 token/s | 9.92–10.26 token/s |
| 每输出 token 耗时 | 49.89 ms | 99.33 ms |
| 本机 HTTP 请求耗时 | 13.04 s | 25.69 s |
| 解码图 readhmm 内存 | 16.85 GiB | 19.10 GiB |
| 卡 0 采样新增内存 | 16.93 GiB | 19.12 GiB |
| 卡 0 采样平均板功耗 | 8.65 W | 8.50 W |
| 长文检索 | 9/9 | 9/9 |

固定权重和编译器后，b1 的单请求解码吞吐量为 b4 的 **1.99 倍**，HTTP 耗时减少 **49.25%**。M3.4 后摩官方 b4 约 10.31 token/s，本次 Intel b4 约 10.07 token/s。单独改变解码批次就能重现此前约两倍的差距。两份 b4 包的工具链版本和权重来源仍有差异，无法据此断言哪种量化更优。

两版的输入模板和全部输入 ID 一致，均无缓存命中。各自五轮生成文本完全稳定，但两版之间从第 46 个字符开始出现措辞差异。另测首都、算术和代码三个短提示。首都均回复 Paris，算术均在 24 个 token 上限被截断，代码回答也触及长度上限且文本有差异，不计入正确率。995、3,947、15,323 token 三档长文检索的预填充中位数分别是 b1 的 1.09、4.48、22.41 秒和 b4 的 1.08、4.45、22.28 秒。

用 hm_smi 对五轮请求采样，b1 取得 45 个样本，b4 取得 88 个。新增内存按启动前可用量减去采样最低可用量计算，b4 多用 2.19 GiB。该值受采样频率、已有服务和运行时分配影响。退出后两次卡 0 可用内存均恢复到 22,274.3 MiB。复测沿用 [M3.4 板端命令](board.md#复算与复测)，两次仅更换 GGUF。

| GGUF | 字节数 | SHA-256 |
|---|---:|---|
| b1 | 18,022,249,280 | `e4fbbca236fe9156d4fc7e14b50cd22ea4a98a3d73b2855edf56c66aaeb58f3f` |
| b4 | 17,956,308,032 | `52eeaa631a364fe144efe1362069adbaa214f7c1dce5d0fe7a0414ddb6d6e296` |

## Astra 第一版

在同一张 M50 上由 Python 直接调用 TCIM，固定同一个 Intel Instruct b1 GGUF。对比默认引擎、Astra 同步解码和 Astra 异步解码。Astra 复用主机侧输入数组和位置数据，简化贪心采样。存在采样惩罚或随机采样时沿用原采样器。异步模式在生成下一 token 时允许调用方同时消费当前 token。

每种模式预热一次，六轮中轮换顺序。无缓存，29 个输入 token，256 个输出 token，解码按首个 token 之后的 255 步计时，包含增量文本处理。与厂商服务返回的 timings 口径不同，跨引擎可对比同机 HTTP 耗时。

| 模式 | 解码中位数 | 首 token | 合计 |
|---|---:|---:|---:|
| 默认 | 19.50 token/s | 208.74 ms | 13.28 s |
| fast | 21.76 token/s | 204.16 ms | 11.92 s |
| overlap | 21.52 token/s | 204.83 ms | 12.05 s |

[逐轮记录](../../../conversion/baselines/qwen30b-m35/astra.jsonl)中，三种模式短提示的输出 token 序列完全相同，fast 比默认模式快 11.59%。另在 995、3,947、15,323 个输入 token 上各检索一次编号，三模式均答对且输出序列一致。

集成到 CLI 后用本机 HTTP 非流式请求复测，先 fast 后默认，关闭缓存。每题分别预热一次，卫星通信测五轮、数据库索引测三轮。每次强制上限为 256 个输出 token，全部达到上限。各题的输出文本 SHA-256 均在两个模式、全部轮次之间一致。原始耗时见 [HTTP 记录](../../../conversion/baselines/qwen30b-m35/http.json)。

| 请求 | 默认 | fast | 耗时变化 |
|---|---:|---:|---:|
| 卫星通信 | 13.292 s | 11.994 s | −9.77% |
| 数据库索引 | 13.228 s | 12.003 s | −9.26% |

在配置好 [M50 环境](../../../inference/README.md)的板端运行，MODEL 指向 Intel 适配 b1 文件。默认引擎不变。

```bash
./inference/run.sh -m "$MODEL" --astra fast --device 0 --stream '介绍太阳能'
PYTHONPATH=inference/deps "$M50_PYTHON" inference/bench_astra.py "$MODEL" results.jsonl
```

## Astra 第二版

候选 head4 保持专家 W4、注意力和门控 W8，只将输出头从 W8G64 改为 W4G64。用最终 RMSNorm 权重的平方作通道重要性估计，搜索缩放系数并按加权平方误差择优。输出头包含全部 151,936 行，理论整数码减少 155,582,464 字节。实际大小受编译器布局影响。

在 GPU 服务器使用 CPU 算出 48 层适配模型的隐藏状态。保持隐藏状态不变，以原始 BF16 输出头转 FP16 为参考，分别计算 W8 和 W4 的全词表 logits。共用同一提示的 29 个位置。详见[输出头检查](../../../conversion/baselines/qwen30b-m35/head.json)。可用 `python conversion/check_astra_head.py "$SRC" head.json` 复算。

| 输出头 | 首选一致 | 前十候选重合 | 全部 logits 余弦 |
|---|---:|---:|---:|
| W8 | 29/29 | 286/290 | 0.999987 |
| Astra W4 | 27/29 | 270/290 | 0.997386 |

两版在末位置都预测“一”。29 个输入位置含聊天模板，不能据此推断真实问答准确率。候选 out4 还将改动 48 层注意力输出投影，尚未选入本轮整模型对照。

### 只改输出头的板端对照

在独立目录重编译 head4 的预填充和解码图，沿用 v1.5.0、16K、b1、双核和相同的编译选项。两组均用后摩 HLIELLama，关闭缓存并预热后测五轮，模板与输入 ID 相同。解码图权重减少 155,582,464 字节。新 GGUF 共 17,866,666,048 字节，较基线少 155,583,232 字节。编译端和板端 SHA-256 一致，为 `04b23e0e48d022d5653ad3cb0a285ffaf7256d0b662cf5a1e5a10bda1e20e2d4`。

| 单卡指标 | [Intel 适配 W8](../../../conversion/baselines/qwen30b-m35/b1.json) | [Astra head4](../../../conversion/baselines/qwen30b-m35/head4.json) |
|---|---:|---:|
| 预填充 | 206.35 ms | 199.41 ms |
| 解码中位数 | 20.04 token/s | 20.43 token/s |
| 逐轮解码范围 | 19.91–20.45 token/s | 20.20–20.75 token/s |
| 本机 HTTP 请求耗时 | 13.04 s | 12.78 s |
| 卡 0 采样新增内存 | 16.93 GiB | 16.79 GiB |
| 三档长文检索 | 9/9 | 9/9 |

head4 解码中位数高 1.95%，实测可用内存多 148.38 MiB。两组逐轮速度范围有重叠，分时段运行且生成文本不同，不能确定存在稳定的速度优势。每组内部五轮的输出文本哈希一致。

### 20 题独立检查

在候选方案确定后准备[题目与参考续写](../../../conversion/baselines/qwen30b-m35/cases.jsonl)，覆盖算术、推理、抽取、代码、中英文等。两种权重均用项目 Python 引擎默认路径，关闭缓存，逐题贪心生成一次，最多 64 token。另从原始提示开始，每步喂入给定参考答案的前文，统计下一 token 命中和负对数似然。两组的提示与参考 token ID 逐题校验一致。

| 指标 | [Intel 适配 W8](../../../conversion/baselines/qwen30b-m35/quality-b1.jsonl) | [Astra head4](../../../conversion/baselines/qwen30b-m35/quality-head4.jsonl) |
|---|---:|---:|
| 参考 token 首选命中 | 146/172 | 145/172 |
| 参考续写困惑度，越低越好 | 3.878 | 3.864 |

两版有 17/20 道题逐字相同。差异集中在变量名、二分查找的解释和库存摘要措辞。两版都把 `'shanghai'[1:6:2]` 答成了 `hag`，正确值是 `hnh`。可见相同输出也可能出错。参考续写有多种合理表达，首选命中率不等于答题正确率。样本量不足以判断通用质量高低。

复测时分别将 MODEL 设为待测 b1 模型，输出保存到不同文件。困惑度按 `exp(sum(nll) / sum(count))` 计算。

```bash
PYTHONPATH=inference/deps "$M50_PYTHON" inference/score_30b.py "$MODEL" \
    conversion/baselines/qwen30b-m35/cases.jsonl --rounds 1 -n 64
```

### 两项优化叠加

对两套 b1 权重分别按第一版的 Python 直接调用方法复测。每种模式各预热一次后轮换测六轮。两份模型分时段运行，下表只报告同一口径的解码中位数。

| 权重 | 默认 | fast | overlap |
|---|---:|---:|---:|
| [Intel 适配 W8](../../../conversion/baselines/qwen30b-m35/astra.jsonl) | 19.50 | 21.76 | 21.52 |
| [Astra head4](../../../conversion/baselines/qwen30b-m35/combo.jsonl) | 19.85 | **21.98** | 21.86 |

单位为 token/s。head4 加 fast 比 Intel 适配 W8 加默认引擎高 12.68%，比 W8 加 fast 高 0.98%。每份权重内部，三种模式在短提示和三个长文检索请求上均生成相同的 token 序列。跨权重的输出有差异。

本次独立会话给出的两个方案都以 Intel Instruct 混合精度权重为基础。第一版在主机端带来的加速更明显，第二版主要节省了内存。两版都保留 Intel 的专家量化结果，无法用这组测试评判谁从相同 BF16 基座独立量化的能力更强。Thinking 模型未参加本轮。

## 复现编译

在 M3.3 的 SDK 环境中，B1 指向已通过验证的原模型构建目录。B4 使用新目录，软链接需在容器内有效。下面使用 Bash。

```bash
set -eo pipefail
mkdir -p "$B4/build-16384"
for item in hmonnx weights.data meta.json token_embedding.pt hf_config
do
    ln -s "$(realpath "$B1/$item")" "$B4/$item"
done
ln -s "$(realpath "$B1/build-16384/prefill")" "$B4/build-16384/prefill"
python -u conversion/build_moe_full.py "$B4" decode --common --batch 4 2>&1 | tee "$B4/decode-build.log"
PYTHONPATH="inference:/hmdd/gguf-tools/gguf-py:$PYTHONPATH" python conversion/pack_moe_full.py "$B4" --batch 4
```

若编译已生成完整内核与常量，最后的 hmcc-link 失败，可在原编译进程退出后单独运行 `python conversion/link_moe_full.py "$B4" decode "$B4/decode-build.log" --batch 4`，通过图检查再封装。生成 head4 可在 [M3.3 导出](export.md)时添加 `--head-bits 4`，使用独立输出目录和默认 b1 参数。
