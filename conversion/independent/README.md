# 从 Qwen 原始 BF16 开始的独立量化对照

本轮独立 Astra 与 Intel 原始发布版各有领先指标，**36 个样本不足以判定通用质量的胜负**。在参考续写上，Astra 多命中 7 个位置，Intel 困惑度低约 0.31。Astra 与 BF16 的全词表概率分布更接近，Intel 与 BF16 的首选 token 多重合 2 次。

## 独立性和模型范围

使用新的 Codex 会话，在单独工作目录关闭记忆，启动记录确认为 gpt-6.3-astra、high。初始目录只包含 Qwen 原厂配置、分片索引、分词器和许可证。会话收到目标模型、单卡 24 GB 双核、16K 单请求、保留模型功能的要求、可用计算资源与导出接口。接口允许有符号 4 或 8 位、每 64 个输入通道共享一个正 FP16 比例，并要求同一 MoE 算子的专家共用位宽。没有提供对手身份、现成优化权重、项目代码、旧会话、优化建议或测试题。独立性指本次会话的输入隔离，无法排除模型预训练已有的知识。

使用 [Qwen3-30B-A3B-Instruct-2507 BF16](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) 与 [Intel Instruct 混合精度版](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-mixed-AutoRound/tree/4db21fb419f121a1fb71dcae047de1c56bad3ad1)。未用 Thinking 基座。两份发布包采用同名基座，词表和原始词向量核对相同，无法独立确认 Intel 训练时用的原始提交。

代码交付后，评测方在 4090 上执行了独立会话建议的合成校准和量化。16 个原始分片均通过固定版本 SHA-256 校验。合成校准使用固定种子生成 32 段各 128 token 的输入，用于估计通道权重。独立方案选择对全部 18,432 个专家矩阵使用 W4，对其余 241 个线性矩阵使用 W8。每组搜索多个缩放系数，在 FP16 舍入后按加权误差选择整数码和比例。词向量与归一化转为 FP16。详见[转换审计](../baselines/qwen30b-blind/audit.json)。审计中的源码哈希对应提交时的原始文件，仓库版做了排版及自测路径适配。

编译端共用 SDK 图结构和后摩封装流程。先移除单层模板中全部 23 个可学习张量的内容和外部引用，再用独立方案从 BF16 生成的权重填充 48 层。模板保留位置编码、操作常量和查表数据。Intel 的权重仅在对照评测中使用。[M3.5](../moe_batch.md) 的 fast 路径和 head4 候选均未参与本轮质量对照。

## GPU 质量测量

同一实现逐层载入四套权重，按实际比例反量化，使用 FP32 运算，关闭 TF32。给定同一提示和参考前文，比较下一个 token。统计 36 个样本共 1,454 个预测位置，按 token 数加权。两组分别是原有 [20 题](../baselines/qwen30b-m35/cases.jsonl)的 172 个位置及追加的 [16 段中英文和代码](../baselines/qwen30b-blind/extended.jsonl)的 1,282 个位置。第二组在查看第一组后撰写，候选量化代码和权重均已固定。

| 权重 | 参考 token 命中 | 与 BF16 首选一致 | 相对 BF16 的平均 KL ↓ | 参考续写困惑度 ↓ |
|---|---:|---:|---:|---:|
| Qwen BF16 | 878 | 1,454 | 0 | 11.996 |
| 独立 Astra | 878 | 1,380 | 0.02137 | 11.747 |
| Intel 原始发布 | 871 | 1,382 | 0.02390 | 11.435 |
| Intel 经 M50 格式适配 | 870 | 1,367 | 0.02789 | 11.306 |

KL 按全词表计算 D_KL(BF16 ‖ 候选)，单位为 nat。困惑度衡量对指定参考文字赋予的概率，参考文字并非唯一合理回答。首选命中也不等于整题正确率。两份量化模型有时会比原版更偏好这些特定文字。表中未使用 M50 的激活量化、KV 量化或厂商运行时，不代表板端表现。

按题配对有放回抽样 10,000 次，种子 2507。Astra 减 Intel 原始发布版的命中率差 95% 百分位区间约为 −0.26 至 +1.21 个百分点，KL 差区间为 −0.00639 至 +0.00086，平均负对数似然差区间为 −0.00108 至 +0.05657。三者均跨过零。样本较少且为人工选取，区间只描述本组样本内的波动。

[短题逐题记录](../baselines/qwen30b-blind/score.json) · [追加样本逐题记录](../baselines/qwen30b-blind/extended.json) · [合计](../baselines/qwen30b-blind/summary.json)

## M50 编译包

使用 XH2 v1.5.0、单卡双核、b1、16K、256 token 预填充、FlashAttention 2 和 INT8 KV。两次 SDK 链接阶段均报错，保留原始产物后独立重链成功。解码图和预填充图分别有 99 个输入，readhmm 内存需求分别为 18,089,977,920 和 18,108,465,344 字节。编译端与 Windows 端均已核对完整文件。

- 文件名为 `Astra-BF16-Instruct-2507-M50-16384.gguf`，大小 18,022,246,272 字节。文件名中的 BF16 指原始来源，部署权重为混合 W4/W8。
- SHA-256 为 `8a6edafbf807b490dec0ae05bc8f7628b8c171b09a6da7e14aa07ad55dd2f039`。
- 本节只记录编译和本地验证，尚无这份独立模型的板端速度。

## 复算与复现

仓库根目录执行 `python conversion/independent/summarize.py` 可离线核对合计和区间。独立实现位于本目录，`solution.py` 是量化入口，`calibration.py` 生成合成校准数据。以下命令在 XH2 v1.5.0 开发环境执行，设置 REPO 为仓库绝对路径，TEMPLATE 指向 SDK 导出的同构单层图。使用空工作目录，source 放原版快照及带分片哈希的 metadata.json，src 指向本目录。评测脚本假设上级目录中的 autoround/Instruct-full 和 autoround/mixed48a 分别是 Intel 发布快照和适配导出目录。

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
