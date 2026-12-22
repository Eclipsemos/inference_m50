# 独立 Astra 权重的 M50 解码加速

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

在 RK3588 主机的卡 0 上，项目 Python 引擎用 `--astra direct` 配合 Cortex-A76 大核，解码达到 **25.14 token/s**。与默认引擎相比提高 28.42%，同一条 256 token 回答减少约 2.89 秒。和原先使用默认 CPU 调度的 `fast` 相比提高 15.80%。

本次固定[独立 Astra](astra.md) 的 Instruct-2507 W4/W8、16K、b1 GGUF，沿用后摩 TCIM 1.5.0，未改动量化参数和 HMM。此前和 Intel 的对照使用厂商 HLIELLama，速度口径不同。此次未给 Intel 包应用相同改动，结果不能用来判定量化方案的胜负。

## 逐项对照

只加载一次模型，五种配置各预热一次，之后轮换顺序测五轮，每种配置在各个顺位各出现一次。使用相同的 29 token 卫星通信提示、贪心采样、关闭前缀缓存，全部生成 256 个 token。下表为五轮中位数。解码计时从首 token 之后开始，包含其余 255 步和增量文本处理。

| 模式 | 测试线程可用 CPU | 解码 token/s | 首 token 耗时 | 总耗时 |
|---|---|---:|---:|---:|
| 默认 | 0–7 | 19.57 | 204.01 ms | 13.233 s |
| fast | 0–7 | 21.71 | 202.90 ms | 11.953 s |
| direct | 0–7 | 22.07 | 205.01 ms | 11.760 s |
| fast | 4–7 | 24.90 | 196.90 ms | 10.439 s |
| direct | 4–7 | 25.14 | 196.76 ms | 10.342 s |

主要收益来自调度。仅将 `fast` 的调用线程限制到四个大核，解码就提高了 14.70%。相同 CPU 范围下，改用 `direct` 在 0–7 上提高 1.66%，在 4–7 上提高 0.96%。CPU 编号取决于主机，项目没有自动更改亲和性。

[`direct`](../../../inference/astra.py) 在解码图上复用 TCIM 设备缓冲区和一个主机端 FP16 输出数组。逐步写入当前词向量和位置，同步执行后复制全部 151,936 个分数，沿用原来的选择和采样逻辑。仍有主机与设备间的数据传输。启用前检查形状、数据类型和连续布局。该路径仅用于受支持的双核单卡 b1 图。

在独立的 96 步检查中，四种 fast/direct 和 CPU 范围组合的全词表分数逐元素相同。[逐轮记录](../../../conversion/baselines/qwen30b-blind/direct.jsonl)中，30 次短请求的输出 token 序列 SHA-256 全部相同。固定随机种子 2507，启用 top-k、top-p、重复和频率惩罚，默认与 direct 的四次 64 token 输出在首次计算和三次缓存命中时一致。

默认模式和大核 direct 各测一次 995、3,947、15,323 token 检索，都准确返回 785143。最长一档从 23.06 秒降至 22.81 秒，主要耗时在预填充。短提示生成的加速比不能套用到长输入短回答或并发场景。

## HTTP 请求

在板端本机依次启动 [direct 大核](../../../conversion/baselines/qwen30b-blind/direct-http.jsonl) 和 [fast 默认调度](../../../conversion/baselines/qwen30b-blind/fast-http.jsonl)。两次均使用项目的 `qwen35.py --serve --no-cache`，绑定本机回环地址，温度 0，29 个输入、256 个输出 token。每种模式预热一次，取三次非流式请求中位数，另测一次流式请求。计时从客户端发出请求到收到完整响应，不含模型加载。

| 项目服务 | 非流式中位数 | 单次流式 |
|---|---:|---:|
| fast 默认调度 | 11.981 s | 12.273 s |
| direct 大核 | 10.316 s | 10.495 s |

非流式请求少用约 1.67 秒，降幅 13.90%。HTTP 测试没有轮换顺序，主要用于确认引擎收益能反映到用户请求上。

首次检查用上轮后摩服务的输出哈希做断言，发现文本有差异。重新保存[两份原文](../../../conversion/baselines/qwen30b-blind/direct-text.json)后，用同一分词器重新编码，两份文本均为 256 个 token，前 234 个相同。后摩服务写“实现多用户同时通信”，项目引擎写“允许多个用户共享同一卫星资源”。项目 HTTP 的全部十份文本一致，重新编码后的 token 哈希与项目默认引擎、fast 和 direct 的直接调用记录相同。跨运行时差异的根因未确定。

## 运行和复测

在该 RK3588 板端，CPU 4–7 为 Cortex-A76。其他主机先用 `lscpu` 核对核心编号。下例只对新进程设置 CPU 亲和性。将 MODEL 指向已有的独立 Astra 包，使用仓库根目录执行。

```bash
MODEL="/media/$USER/ssd/inference_m50/Astra-BF16-Instruct-2507-M50-16384.gguf"
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
taskset -c 4-7 ./inference/run.sh -m "$MODEL" --device 0 --astra direct --stream '介绍太阳能'
PYTHONPATH=inference/deps "$M50_PYTHON" inference/bench_astra.py "$MODEL" results.jsonl --direct-cpus 4,5,6,7
```

基准命令独立运行，启动时保留对全部核心的访问权限，脚本每轮自行切换调用线程的亲和性。运行 `python -m conversion.independent.direct` 可用标准库离线核验并汇总归档结果。
