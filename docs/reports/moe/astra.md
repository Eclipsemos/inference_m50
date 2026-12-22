# 从 Qwen 原始 BF16 开始的独立量化对照

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

[第二轮真实文本校准](calibration.md)已完成 GPU 评测。留出文本上与 BF16 的 KL 散度降低约 7%，原题未见一致改善。以下板端对照继续采用第一版 Astra。

**单卡速度基本持平，现有结果不足以判定通用质量的胜负。** M50 上 Astra 与 Intel 适配版分别为 20.10 和 20.12 token/s。Intel 在四选一中多答对 2 道，参考续写困惑度更低。Astra 多命中 11 个参考 token，在 GPU 上与 BF16 的全词表分布更接近。已有 Intel 部署可以继续使用，当前数据没有显示为提速而替换权重的收益。

本轮比较独立 Astra 从 BF16 重新量化的权重与 Intel 的 AutoRound 权重。[M3.5](batch.md) 中的 `--astra fast` 是引擎优化，本轮两边都关闭该选项。以下将板端部署效果和 GPU 权重误差分开报告。

后续的[解码加速实验](decoding.md)固定独立 Astra 权重，单独测量项目引擎和 CPU 调度的影响。

## 与后摩官方模型的质量对照

在同一张 M50 卡 0 上，用原有评分脚本补测[后摩官方 Qwen3 2507 30B-A3B](board.md)。三份包对全部 36 组提示和参考文字、128 道选择题使用完全一致的 token ID。以下只比较模型在板端的输出，未启用 Astra 的推理加速选项。

| 指标 | 后摩官方 | 独立 Astra | Intel 适配版 |
|---|---:|---:|---:|
| 20 道短题命中，172 个位置 | 142 | 144 | 146 |
| 16 段续写命中，1,282 个位置 | 723 | 731 | 718 |
| 参考 token 命中，1,454 个位置 | 865（59.49%） | 875（60.18%） | 864（59.42%） |
| 短题困惑度 ↓ | 4.408 | 4.509 | 3.878 |
| 续写困惑度 ↓ | 14.491 | 13.016 | 12.620 |
| 合计困惑度 ↓ | 12.589 | 11.482 | 10.976 |
| 首位置四选一 | 46/128 | 44/128 | 46/128 |
| GGUF 大小 | 16.25 GiB | 16.78 GiB | 16.78 GiB |

与官方包相比，Astra 的参考续写合计困惑度低约 8.8%，Intel 低约 12.8%。按题配对重采样，平均负对数似然差的 95% 区间分别为 −0.135 至 −0.044 和 −0.189 至 −0.089 nat/token。优势主要体现在指定参考文字的概率上。Astra 多命中 10 个位置，命中率差的区间为 −0.67 至 +2.13 个百分点。Intel 少命中 1 个，区间为 −1.71 至 +1.54 个百分点。两者的命中率差都不足以区分胜负。

四选一中，官方和 Intel 共同答对 40 道，各自另答对 6 道。官方和 Astra 共同答对 38 道，官方单独答对 8 道，Astra 单独答对 6 道。自由回答中，闰年日期题只有 Intel 答对，Python 切片题三者均答错。题目与数据量的限制见下文。

官方包的配置、词表和对话模板与 Instruct 匹配，原始权重版本和量化细节未确认。官方包是 XH2 v1.4.0 的 b4 图，另外两包是 v1.5.0 的 b1 图。比较结果限于三份部署包，无法单独归因于量化算法。没有官方原始量化权重可供同口径 GPU 对照。

[官方逐题续写与自由回答](../../../conversion/baselines/qwen30b-blind/board-official.jsonl) · [官方选择题分数](../../../conversion/baselines/qwen30b-blind/choices-official.jsonl) · [三方复算代码](../../../conversion/independent/board.py)

## 独立性和模型范围

使用新的 Codex 会话，在单独工作目录关闭记忆，启动记录确认为 gpt-6.3-astra、high。初始目录只包含 Qwen 原厂配置、分片索引、分词器和许可证。会话收到目标模型、单卡 24 GB 双核、16K 单请求、保留模型功能的要求、可用计算资源与导出接口。接口允许有符号 4 或 8 位、每 64 个输入通道共享一个正 FP16 比例，并要求同一 MoE 算子的专家共用位宽。没有提供对手身份、现成优化权重、项目代码、旧会话、优化建议或测试题。独立性指本次会话的输入隔离，无法排除模型预训练已有的知识。

使用 [Qwen3-30B-A3B-Instruct-2507 BF16](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) 与 [Intel Instruct 混合精度版](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-mixed-AutoRound/tree/4db21fb419f121a1fb71dcae047de1c56bad3ad1)。未用 Thinking 基座。两份发布包采用同名基座，词表和原始词向量核对相同，无法独立确认 Intel 训练时用的原始提交。

代码交付后，评测方在 4090 上执行了独立会话建议的合成校准和量化。16 个原始分片均通过固定版本 SHA-256 校验。合成校准使用固定种子生成 32 段各 128 token 的输入，用于估计通道权重。独立方案选择对全部 18,432 个专家矩阵使用 W4，对其余 241 个线性矩阵使用 W8。每组搜索多个缩放系数，在 FP16 舍入后按加权误差选择整数码和比例。词向量与归一化转为 FP16。详见[转换审计](../../../conversion/baselines/qwen30b-blind/audit.json)。审计中的源码哈希对应提交时的原始文件，仓库版做了排版及自测路径适配。

编译端共用 SDK 图结构和后摩封装流程。先移除单层模板中全部 23 个可学习张量的内容和外部引用，再用独立方案从 BF16 生成的权重填充 48 层。模板保留位置编码、操作常量和查表数据。Intel 的权重仅在对照评测中使用。[M3.5](batch.md) 的 fast 路径和 head4 候选均未参与本轮质量对照。

## M50 单卡速度

在同一台机器的卡 0 上使用后摩 HLIELLama 的 `llama-server`，单槽、温度 0、关闭提示缓存，8081 原服务保持运行。按 Intel、Astra、Astra、Intel 的顺序独立启动四次，每次先做三条功能检查、核对模板及 29 个输入 ID，再用卫星通信提示预热一次、正式生成五次。20 个正式请求都输出 256 个 token，缓存命中为零。每个模型的十份输出文本完全一致，两份模型之间措辞不同。[逐轮计时、文本哈希与检索明细](../../../conversion/baselines/qwen30b-blind/board.json)可离线复算。

| 指标 | 独立 Astra | Intel M50 适配版 |
|---|---:|---:|
| 第一组解码中位数，Intel 先测 | 20.21 token/s | 20.00 token/s |
| 第二组解码中位数，Astra 先测 | 20.09 token/s | 20.23 token/s |
| 合计 10 次解码中位数 | **20.10 token/s** | **20.12 token/s** |
| 逐次解码范围 | 19.96–20.25 token/s | 19.82–20.30 token/s |
| 29 token 预填充中位数 | 207.49 ms | 203.15 ms |
| 板端本机 HTTP 总耗时中位数 | 12.985 s | 12.980 s |
| 采样新增卡内存 | 16.93 GiB | 16.93 GiB |
| 采样平均板功耗 | 8.77 W | 8.74 W |
| 六位编号精确检索 | 18/18 | 18/18 |
| 995 token 预填充中位数 | 1.089 s | 1.092 s |
| 3,947 token 预填充中位数 | 4.477 s | 4.479 s |
| 15,323 token 预填充中位数 | 22.435 s | 22.423 s |

合并十次原始数据取中位数，Astra 解码低 0.10%，HTTP 总耗时多约 5.5 ms。两组领先顺序相反，同一模型的逐次波动超过合计差值。两包使用相同的矩阵位宽、解码批次和图配置，当前结果没有显示稳定的单请求速度优势。未测并发吞吐。

每档检索重复同一组三个编号两次，合计 9 个不同问题。短请求期间用 `hm_smi` 对 Astra 和 Intel 分别采样 89 和 90 次，以加载前可用量减采样最低可用量估算新增内存。板功耗包含空闲功耗，采样精度不足以区分如此小的差异。每次退出后卡 0 可用内存均恢复至 22,274.3 MiB。

## M50 上的参考续写与自由回答

使用本项目 [Python 引擎](../../../inference/engine.py)和 TCIM 默认路径逐份加载 GGUF。卡 0、b1，关闭前缀复用和 MTP。两份包的 36 组输入和参考 token ID 均与 Qwen 原厂分词器逐题一致。每题先贪心生成最多 64 个 token，再从头输入提示和参考前文，逐个位置读取全词表 logits。后一步覆盖全部参考文本，不受自由生成长度限制。

| 板端结果 | [独立 Astra](../../../conversion/baselines/qwen30b-blind/board-astra.jsonl) | [Intel M50 适配版](../../../conversion/baselines/qwen30b-blind/board-intel.jsonl) |
|---|---:|---:|
| 20 道短题命中 | 144/172 | 146/172 |
| 16 段续写命中 | 731/1,282 | 718/1,282 |
| 合计首选 token 命中 | 875/1,454（60.18%） | 864/1,454（59.42%） |
| 短题困惑度 ↓ | 4.509 | 3.878 |
| 续写困惑度 ↓ | 13.016 | 12.620 |
| 合计困惑度 ↓ | 11.482 | 10.976 |

命中数只看参考 token 是否排第一，困惑度还会惩罚给参考 token 极低概率的情况。Astra 多命中 11 个位置，优势来自续写组。按题配对重采样，Astra 减 Intel 的命中率差 95% 区间为 −0.47 至 +2.06 个百分点，平均负对数似然差区间为 +0.0087 至 +0.0880 nat/token。Intel 对这组参考文字给出的整体概率更高。两项统计均按 token 加权，16 段较长文字占全部位置的 88%。

36 个自由回答里有 17 个逐字相同，两份模型各有 17 个回答达到长度上限。以下题号从 1 起算，对应 JSONL 的 `case` 加一。

- 第 4 题问 2024 年 2 月 28 日的下一天。Intel 正确回答 `2024-02-29`，Astra 回答 `2024-03-01`。
- 第 13 题问 Python 的 `'shanghai'[1:6:2]`。两份模型都回答 `hag`，实际取下标 1、3、5，结果是 `hnh`。
- 第 1 题要求只写数字。双方都算出 150，也都写了算式。精确字符串匹配会把格式偏差和计算错误一起计入。

## M50 四选一补测

观察到短回答的格式偏差后追加了这组测试。两份模型和全部量化参数已固定。在测任何一方前，用[生成脚本](../../../conversion/independent/choices.py)固定题目与答案，随机种子 2507。每类 16 道，各有 4 道正确选项为 A、B、C、D。两份包的输入 token ID 逐题相同，且与原厂分词器一致。

项目引擎读取首个输出位置的分数，在 A、B、C、D 四个 token 中取最高分。分数并列按字母顺序取第一个。Intel 有一道题 A 和 D 并列，正确答案为 C，不影响得分。

| 题型 | [独立 Astra](../../../conversion/baselines/qwen30b-blind/choices-astra.jsonl) | [Intel M50 适配版](../../../conversion/baselines/qwen30b-blind/choices-intel.jsonl) |
|---|---:|---:|
| 库存计算 | 3 | 4 |
| 时刻推算 | 9 | 8 |
| 日期推算 | 5 | 7 |
| Python 字符串切片 | 5 | 5 |
| 取模 | 5 | 5 |
| 到达顺序 | 3 | 3 |
| 十六进制转换 | 13 | 14 |
| 字母计数 | 1 | 0 |
| 合计 | 44/128（34.38%） | 46/128（35.94%） |

双方共同答对 37 道，共同答错 75 道。其余 16 道中仅 Astra 答对 7 道，仅 Intel 答对 9 道。若按题独立做双侧精确 McNemar 检验，p 约为 0.80。同类题共享模板，独立性有限，这个数仅供参考。

该任务只测一步选项判断。若允许从整个词表选择，Astra 有 30 道、Intel 有 32 道首选落在四个字母之外。两者均没有生成中间推理步骤。8 个合成模板覆盖有限，得分不能当作完整问答的正确率。

## GPU 质量测量

与 Intel 原始发布版相比，Astra 多命中 7 个位置，Intel 困惑度低约 0.31。Astra 与 BF16 的全词表概率分布更接近，Intel 与 BF16 的首选 token 多重合 2 次。

同一实现逐层载入四套权重，按实际比例反量化，使用 FP32 运算，关闭 TF32。给定同一提示和参考前文，比较下一个 token。统计 36 个样本共 1,454 个预测位置，按 token 数加权。两组分别是原有 [20 题](../../../conversion/baselines/qwen30b-m35/cases.jsonl)的 172 个位置及追加的 [16 段中英文和代码](../../../conversion/baselines/qwen30b-blind/extended.jsonl)的 1,282 个位置。第二组在查看第一组后撰写，候选量化代码和权重均已固定。

| 权重 | 参考 token 命中 | 与 BF16 首选一致 | 相对 BF16 的平均 KL ↓ | 参考续写困惑度 ↓ |
|---|---:|---:|---:|---:|
| Qwen BF16 | 878 | 1,454 | 0 | 11.996 |
| 独立 Astra | 878 | 1,380 | 0.02137 | 11.747 |
| Intel 原始发布 | 871 | 1,382 | 0.02390 | 11.435 |
| Intel 经 M50 格式适配 | 870 | 1,367 | 0.02789 | 11.306 |

KL 按全词表计算 D_KL(BF16 ‖ 候选)，单位为 nat。困惑度衡量对指定参考文字赋予的概率，参考文字并非唯一合理回答。首选命中也不等于整题正确率。两份量化模型有时会比原版更偏好这些特定文字。表中未使用 M50 的激活量化、KV 量化或厂商运行时，不代表板端表现。

按题配对有放回抽样 10,000 次，种子 2507。Astra 减 Intel 原始发布版的命中率差 95% 百分位区间约为 −0.26 至 +1.21 个百分点，KL 差区间为 −0.00639 至 +0.00086，平均负对数似然差区间为 −0.00108 至 +0.05657。三者均跨过零。样本较少且为人工选取，区间只描述本组样本内的波动。

[短题逐题记录](../../../conversion/baselines/qwen30b-blind/score.json) · [追加样本逐题记录](../../../conversion/baselines/qwen30b-blind/extended.json) · [合计](../../../conversion/baselines/qwen30b-blind/summary.json)

## M50 编译包

使用 XH2 v1.5.0、单卡双核、b1、16K、256 token 预填充、FlashAttention 2 和 INT8 KV。两次 SDK 链接阶段均报错，保留原始产物后独立重链成功。解码图和预填充图分别有 99 个输入，readhmm 内存需求分别为 18,089,977,920 和 18,108,465,344 字节。编译端与 Windows 端均已核对完整文件。

- 文件名为 `Astra-BF16-Instruct-2507-M50-16384.gguf`，大小 18,022,246,272 字节。文件名中的 BF16 指原始来源，部署权重为混合 W4/W8。
- SHA-256 为 `8a6edafbf807b490dec0ae05bc8f7628b8c171b09a6da7e14aa07ad55dd2f039`。
- M50 端再次核对 SHA-256，与 GPU 和 Windows 上的文件一致。Intel 对照包为 [M3.5 的 b1 版本](batch.md)，大小 18,022,249,280 字节，仅多 3,008 字节。SHA-256 为 `e4fbbca236fe9156d4fc7e14b50cd22ea4a98a3d73b2855edf56c66aaeb58f3f`。

## 复算与复现

在仓库根目录用标准库离线复算。第一条命令复算 GPU 结果，第二条检查板端分词摘要、短请求长度和缓存状态，并汇总速度和质量。第三条列出选择题与答案。

```bash
python conversion/independent/summarize.py
python -m conversion.independent.board
python conversion/independent/choices.py
```

### 板端复测

按 [HLIELLama 复测命令](board.md#复算与复测)依次测 Intel、Astra、Astra、Intel。每次使用独立输出目录，先读完整 GGUF 预热文件缓存，启动新服务。用单独的短请求预热后测五轮，再测检索，最后关闭该实例。无须暂停原有 8081 服务。

运行项目引擎时退出临时服务，在已安装 TCIM 的环境设置 `GGUF` 为模型绝对路径，`NAME` 为 `intel`、`astra` 或 `official`，在仓库根目录对每份模型分别执行。

```bash
export PYTHONPATH="$PWD/inference:${PYTHONPATH:-}"
cat conversion/baselines/qwen30b-{m35/cases,blind/extended}.jsonl > all.jsonl
python inference/score_30b.py "$GGUF" all.jsonl --rounds 1 -n 64 > "board-$NAME.jsonl"
python conversion/independent/choices.py "$GGUF" > "choices-$NAME.jsonl"
```

### 重新量化和编译

独立实现位于 [conversion/independent](../../../conversion/independent)，[`solution.py`](../../../conversion/independent/solution.py) 是量化入口，[`calibration.py`](../../../conversion/independent/calibration.py) 生成合成校准数据。以下命令在 XH2 v1.5.0 开发环境执行，设置 REPO 为仓库绝对路径，TEMPLATE 指向 SDK 导出的同构单层图。使用空工作目录，source 放原版快照及带分片哈希的 metadata.json，src 指向该代码目录。评测脚本假设上级目录中的 autoround/Instruct-full 和 autoround/mixed48a 分别是 Intel 发布快照和适配导出目录。

```bash
set -eo pipefail
export PYTHONPATH="$REPO/conversion:$REPO/inference:/hmdd/gguf-tools/gguf-py:$PYTHONPATH"
ln -s "$REPO/conversion/independent" src
python src/solution.py --self-test --source source
python src/solution.py --source source --backend cuda --calibrate probe.npz
python src/strip_template.py "$TEMPLATE" graph
python src/independent.py
cp "$REPO"/conversion/baselines/qwen30b-m35/{cases,quality-b1}.jsonl .
cp "$REPO"/conversion/baselines/qwen30b-blind/extended.jsonl .
python src/score.py
python src/score.py --extended
for phase in decode prefill
do
    log="candidate/$phase-build.log"
    if ! python -u "$REPO/conversion/build_moe_full.py" candidate "$phase" --common 2>&1 | tee "$log"
    then
        grep -q 'command: .*hmcc-link ' "$log" || exit 1
        python "$REPO/conversion/link_moe_full.py" candidate "$phase" "$log"
    fi
done
python "$REPO/conversion/pack_moe_full.py" candidate
```
