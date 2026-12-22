# Astra 第二轮量化实验

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

**第二版在留出的真实文本上更接近 BF16，原有问答集没有同步改善。** 暂时保留[第一版](astra.md)的 M50 部署。第二版已重新量化并导出 48 层解码和预填充图，完成 GPU 权重评测，尚未编译成 M50 GGUF。

## 做了什么

沿用独立 Astra 会话交付的量化器，在看到第一轮评测后进行改进。这一轮没有重新组织盲测。原始 Qwen3-30B-A3B-Instruct-2507 BF16 的 16 个分片再次按固定版本逐个校验。两版均为专家 W4、其余线性矩阵 W8，每组 64 通道，比例存为 FP16。共重新量化 18,673 个矩阵。两版导出的外置权重文件均为 31,165,566,976 字节。这个数包含未压紧的整数码，最终部署包大小待编译验证。

第一版使用 4,096 个合成 token。同一层的所有专家共用输入通道统计，每个专家单独统计中间激活。第二版有两处变化。

1. [采样脚本](../../../conversion/independent/corpus.py)从 SDK 自带的 NeelNanda-pile-10k.jsonl 中抽取 160 条去重文档，每条截取 128 个连续 token，种子为 2507。前 128 条共 16,384 个 token 用于校准，其余 32 条只用于评测。训练用语料是否与 Intel 的校准语料重合未知。
2. [校准脚本](../../../conversion/independent/calibration.py)为每层每个专家分别收集输入和中间通道二阶矩。每个 token 按该专家归一化路由概率的平方加权。用有效样本量控制平滑强度，让样本稀少的专家更多参考全层输入统计。保留原有的正比例搜索和 FP16 舍入方式。

两项变化一起应用，单项收益尚未分离。[校准记录](../../../conversion/baselines/qwen30b-routed/calibration.json)包含语料、切分和校准参数文件的摘要，[转换记录](../../../conversion/baselines/qwen30b-routed/audit.json)包含逐层矩阵统计。仓库只保存统计和代码。

## 评测方法

所有模型使用[同一前向计算](../../../conversion/independent/score.py)，按权重的实际整数码和比例还原为浮点数，GPU 上用 FP32 计算并关闭 TF32。原题共 36 条、1,454 个参考位置。新增验证集每条前 64 个 token 作为上下文，后 64 个逐个预测，共 2,048 个位置。两组分别汇总。此次合并批次后重新计算 BF16 及所有对照项，避免与早先批次混用。结果仅描述权重误差，未计入 M50 激活和 KV 量化。后摩官方包缺少同口径原始权重，板端成绩见[三方板端对照](astra.md#与后摩官方模型的质量对照)。

困惑度衡量参考文本概率，KL 为平均 D_KL(BF16 ‖ 候选)，两者越低越好。首选一致数统计与 BF16 排名第一的 token 相同的位置。命中数统计模型首选与参考文字相同的位置。

## 第二轮实测

| 权重 | 留出文本困惑度 ↓ | 留出文本 KL ↓ | 与 BF16 首选一致 / 2,048 | 参考命中 / 2,048 |
|---|---:|---:|---:|---:|
| [Qwen BF16](../../../conversion/baselines/qwen30b-routed/bf16.json) | 8.417 | 0 | 2,048 | 1,106 |
| [Astra 第一版](../../../conversion/baselines/qwen30b-routed/astra.json) | 8.640 | 0.02012 | 1,913 | 1,095 |
| [Astra 第二版](../../../conversion/baselines/qwen30b-routed/routed.json) | 8.608 | 0.01871 | 1,925 | 1,095 |
| [Intel 原始发布](../../../conversion/baselines/qwen30b-routed/intel.json) | 8.567 | 0.01869 | 1,936 | 1,103 |
| [Intel 经 M50 格式适配](../../../conversion/baselines/qwen30b-routed/intel_m50.json) | 8.654 | 0.02303 | 1,911 | 1,100 |

| 权重 | 原题困惑度 ↓ | 原题 KL ↓ | 与 BF16 首选一致 / 1,454 | 参考命中 / 1,454 |
|---|---:|---:|---:|---:|
| Qwen BF16 | 11.998 | 0 | 1,454 | 878 |
| Astra 第一版 | 11.747 | 0.02137 | 1,380 | 878 |
| Astra 第二版 | 11.759 | 0.02377 | 1,373 | 875 |
| Intel 原始发布 | 11.435 | 0.02390 | 1,382 | 871 |
| Intel 经 M50 格式适配 | 11.306 | 0.02789 | 1,367 | 870 |

留出文本上，第二版相对第一版的 KL 降低 7.04%，与 BF16 首选多一致 12 次。以文档为单位配对重采样 10,000 次，种子 2507，KL 差的 95% 百分位区间为 −0.00310 至 −0.00016，平均负对数似然差为 −0.00906 至 +0.00141。后者跨零，困惑度的改善仍有不确定性。第二版减 Intel 原始发布版的 KL 差区间为 −0.00113 至 +0.00118，不能据此认定超过 Intel。

原题上，第二版相对第一版少命中 3 个位置，KL 增加约 11.2%。KL 差区间为 −0.00042 至 +0.00590。两组样本呈现不同方向，现阶段保留两版权重供复核。留出文本与校准文本来自同一语料库，无法据此推断通用问答质量。下一轮可以固定真实文本，单独测量去掉路由概率加权后能否兼顾两组结果。

## 复算和复现

仓库根目录运行 `python -m conversion.independent.routed_report` 可离线检查归档和配对区间。重做 GPU 实验时，按[第一版导出环境](astra.md#重新量化和编译)设置 REPO、TEMPLATE 和 PYTHONPATH，在独立空目录中准备好 source、三个对照权重目录和 SDK 语料路径。脚本会生成约 2 GiB 的参考 logits，外置权重和两份图另需约 30 GiB。

```bash
set -eo pipefail
ln -s "$REPO/conversion/independent" src
cp "$REPO"/conversion/baselines/qwen30b-m35/{cases,quality-b1}.jsonl .
cp "$REPO"/conversion/baselines/qwen30b-blind/extended.jsonl .
python src/solution.py --self-test --source source
python src/corpus.py "$CORPUS"
python src/strip_template.py "$TEMPLATE" graph
python src/independent.py
python src/compare_routed.py bf16 source
python src/compare_routed.py astra "$ASTRA_V1"
python src/compare_routed.py intel "$INTEL_RAW"
python src/compare_routed.py intel_m50 "$INTEL_ADAPTED"
python src/compare_routed.py routed candidate
```
