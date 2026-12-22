# Qwen3-30B-A3B 2507 性能对照与 M3.2 单层验证

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

后摩现成包在一张 M50 上解码约 **10 token/s**。本阶段的两份 Intel 权重只测试了第 0 层。后续已完成 [Instruct 全层适配](export.md)和[单卡同机对照](board.md)。Intel Thinking 尚无整模型板端速度。Qwen Thinking BF16 权重约 56.87 GiB，超过两张 24 GB 卡的总容量。

## 后摩整模型实测

在 RK3588 主机上用厂商 HLIELLama 的 llama-server 加载 `HiModel-Qwen3_2507-30b_a3b-p256-16K-b4-2core-1d-xh2-v1.4.0-20260527184720.gguf`。单卡双核，16,384 上下文。文件大小 16.25 GiB，包含编译产物。[元数据比对](autoround.md)确认聊天模板和生成配置匹配 Instruct，未确认权重来源。Thinking 另列，避免把任务和模板差异计入量化收益。

| 归档日期 | 输入 / 输出 token | 服务端首 token | 预填充 token/s | 解码 token/s | 每输出 token | 服务端总耗时 | 端到端 token/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-07 | 29 / 256 | 223.09 ms | 129.99 | 9.90 | 100.96 ms | 26.07 s | 9.82 |
| 2026-11-18 | 28 / 80 | 203.28 ms | 137.74 | 10.38 | 96.31 ms | 7.91 s | 10.12 |

两行各为单次请求。输出长度不同，不取均值。主对照采用 12 月 7 日的本机 18084 端口记录，未命中提示词缓存，temperature 为 0，输出达到 256 token 上限。服务端预填充 223.091 ms、解码 25,845.676 ms，解码占服务端总耗时的 99.14%。客户端测得 26.14 秒。延迟加载模式下的启动耗时 235.04 秒单列。没有在现有 8081 服务上替换模型或压测。

> 请用中文分点介绍卫星通信的基本原理、典型应用和主要限制，约五百字。

原始证据位于本机 local-archive 下的 `2026-12-07/model-ram-phases/qwen30b_text/`，包括 request-meta.json、response.json、server.log 第 91–103 行和 summary.json。短输出记录见 `2026-11-18/npu-recurrence-29/qwen-debug/pm-on-server.txt` 第 70–82 行。

## Intel 单层的编译与精度

使用[固定版本](autoround.md)的第 0 层，包含 128 个专家，每个 token 选择 8 个。保留 4 个注意力投影、路由门控和归一化，词向量与输出头仅保留前 1,024 行。诊断图采用 batch 1、上下文 2,048、预填充块 256、单卡双核。GPU 服务器负责导出、仿真与编译，没有在 GPU 上测整模型生成速度。

每个阶段分别核对 384 个专家投影和 4 个注意力投影，共 622,854,144 个权重。按 FP32 比较整数码乘以缩放系数的结果。组长 128 的源权重映射到相邻两个 64 通道组，复制原缩放系数。组长 64 保持不变。下表为单个阶段的差异计数，预填充和解码结果相同。

| 模型 | SDK 默认导出后变化 | 转换缩放符号后变化 | 转换后的变化比例 |
|---|---:|---:|---:|
| Instruct，专家 W4G64、注意力 W8G128 | 18,844,747 | 5,776,370 | 0.9274% |
| Thinking，全部 W4G128 | 102,685,361 | 3,694,739 | 0.5932% |

直接写回有符号缩放系数和整数码后，两版 HMONNX 投影权重乘积均零差异。但 XH2 编译器在预填充图的 Linear 和 MoeBlock 上拒绝负缩放系数，报错 `must be non-negative`。因此测试一种有损转换，将缩放系数的负号移入整数码，在 INT4 的 −8 反号时截到 7，在 INT8 的 −128 反号时截到 127。表中的比例仅统计权重乘积发生变化的元素，不代表模型准确率损失，也未验证编译后 HMM 中的权重。BF16 路由门控在导出后为 SSFP 4 位，尝试设置 `w16a16h1_sefp` 后检查预填充图仍为 4 位。门控和输出头不在上述 388 个投影之内。

参考端使用各自反量化的 FP16 权重和相同截断词表。GPU 上比较 HMONNX 仿真与原生 Transformers 单层的最后位置 logits。每个长度用种子 42 生成合成 token，取长度 1、17、29、128、256 的前缀各跑一次预填充，再各喂入相同的下一个 token 做解码。两端共享相同输入，各长度的前缀有重叠。这些结果只用于诊断转换误差。

| 模型与路径 | 预填充平均余弦 | 解码平均余弦 | 预填充首选一致 | 解码首选一致 |
|---|---:|---:|---:|---:|
| Instruct 默认 | 0.996033 | 0.998703 | 3/5 | 3/5 |
| Instruct 转换符号 | 0.996184 | 0.998686 | 3/5 | 3/5 |
| Thinking 默认 | 0.997031 | 0.998136 | 4/5 | 3/5 |
| Thinking 转换符号 | 0.996053 | 0.998166 | 4/5 | 3/5 |

符号转换减少了权重乘积差异，首选 token 一致数没有提高。不能据此判断完整模型的文本质量。后续需验证门控的专家选择和完整词表输出，再决定 48 层编译方案。所有有损转换包均应标明后摩适配版。

### 编译产物

两版的默认导出和符号转换路径均成功生成预填充、解码 HMM，共 8 个文件。readhmm 核验了 XH2 双核目标。下表为单层诊断图的 mem_usage，默认和转换符号两条路径读数一致。各阶段分别列出，未测设备实际分配或整模型峰值。

| 诊断图 | 权重 MiB | 预填充总计 MiB | 解码总计 MiB |
|---|---:|---:|---:|
| Instruct | 464.719 | 478.696 | 467.760 |
| Thinking | 455.719 | 469.696 | 458.760 |

单层 Instruct 权重多约 9 MiB。无法据此推算整模型吞吐或与后摩成品包的速度差。

## 复现单层实验

在联网机器上，将 MODEL 指向含 metadata.json、config.json、model.safetensors.index.json 的 Intel 版本目录。使用 `python conversion/fetch_autoround.py "$MODEL" "$CACHE" --block` 获取对应分片头和切片。每个版本使用独立的 CACHE。将 CACHE 和 conversion 目录复制到 XH2 v1.5.0 转换镜像可读的目录，分别设为 SRC 和 CODE 的绝对路径。镜像使用自带 Transformers 4.57.1、PyTorch 2.8.0 和 xhquant 0.4.0。以下命令在 GPU 容器里运行，OUT 指向新目录的绝对路径，ZOO 指向 houmo-examples-xh2。

```bash
cd "$ZOO"
source env.sh
export CUDA_HOME="${CUDA_HOME:-/hmdd/cuda-12.8}"
for inc in /opt/venv/dadao/lib/python3.12/site-packages/nvidia/*/include
do
    export CPATH="$inc${CPATH:+:$CPATH}"
done
export PYTHONPATH="$ZOO/hmodel/xh2:$ZOO/hmatc:$CODE:$PYTHONPATH"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python "$CODE/moe_block.py" "$SRC" "$OUT"
python "$CODE/audit_moe.py" "$SRC" "$OUT" --restore "$OUT-normalized" --normalize
for dir in "$OUT" "$OUT-normalized"
do
    python "$CODE/check_moe_block.py" "$SRC" "$dir"
    python "$CODE/build_moe_block.py" "$dir"
done
```

移除 `--normalize` 并使用新目录即可复现保留带符号缩放系数的实验。查看各目录的 audit.json、scores.json 及 build 下 readhmm 导出的 JSON。切片按固定版本和长度校验，没有校验整份权重文件哈希。

## 整模型复测

仓库保留了[请求参数](../../../conversion/baselines/qwen30b-20261207/request-meta.json)和[响应计时摘录](../../../conversion/baselines/qwen30b-20261207/response.json)，可直接复算。获得可运行的 48 层适配包后，两版都在同一张空闲 M50 上用独立端口的 HLIELLama 实例依次预热，使用相同上下文、批次、采样与缓存条件。每版至少重复 5 次，记录中位数和逐次结果，另测峰值设备 DDR。保留原始响应，避免用客户端流式首包时间代替服务端预填充时间。

```bash
python inference/compare_30b.py --baseline conversion/baselines/qwen30b-20261207
python inference/compare_30b.py --baseline conversion/baselines/qwen30b-20261207 \
    --url "$OFFICIAL_V1" --model "$OFFICIAL" --save official --runs 5
python inference/compare_30b.py --baseline official/* \
    --url "$ADAPTED_V1" --model "$ADAPTED" --save adapted --runs 5
python inference/compare_30b.py --baseline official/* --candidate adapted/*
```

URL 以 `/v1` 结尾。脚本要求服务端返回 timings 和 usage，拒绝缓存命中、提示词记录不符或 token 数不一致的结果。仍须人工确认模型文件身份、模板、设备和运行参数。变化率按候选中位数除以基准中位数减一计算，吞吐量越高越好，耗时越低越好。
