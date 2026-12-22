# 模型、文件格式与双卡模式

[文档首页](../README.md) / 模型选择

**先确认模型包的来源与内部图。** 文件名、参数量和量化位宽都不足以判断兼容性。这里只列出做过验证的组合，标称上下文来自构建配置，测试覆盖长度见对应报告。

## 后摩 GGUF

使用 [`inference/run.sh`](../../inference/README.md)。包内需要可信的 XH2 设备代码。可用 `python3 -m inference.hmm "$M50_MODEL" --entry decoder.hmm` 只读检查图信息。

| 模型 | 测过的构建 | 使用范围 |
|---|---|---|
| Qwen3.5-0.8B | v1.3.0，256K | 默认文本包。验证单卡、双卡并发和前缀缓存 |
| Qwen3.5-0.8B 自编译 | 后摩工具链 v1.5.0，W8A16，256K | [每卡 5 条 BF16 输出对照](vendor-build.md#板端验收)。[32K 实验](../reports/qwen35/vendor-variants.md)建议保留默认 INT16 KV，显式 FlashAttention 的 INT8 KV 未通过长文检索 |
| Qwen3-30B-A3B 2507 | v1.4.0，16K，b4 | 单请求使用解码器第 0 个批次位置，[单卡对照](../reports/moe/board.md) |
| Qwen3-30B-A3B Instruct 2507 | v1.5.0，16K，b1 | [Intel 适配包](../reports/moe/batch.md)验证生成与前缀复用。[独立 Astra](../reports/moe/astra.md)另做权重对照和 [direct 解码](../reports/moe/decoding.md) |
| Qwen3.6-27B MTP | v1.5.0，128K | 样本文件名含 Qwen3.8，图名 `qwen3.6-27b_decode`。每轮最多提议 4 个 token，目标模型逐位置验证。`--no-mtp` 可关闭提议 |
| Qwen3-VL-8B | v1.3.0，32K | 固定 448×448 投影器，单张图片，另需 OpenCV |

从仓库根目录运行，按实际文件替换路径。`--astra fast` 和 `--astra direct` 是适配 16K b1 图的解码选项。比较量化权重时应固定引擎选项，详见[实验设计](../benchmarks.md#比较-30b-量化权重)。

```bash
./inference/run.sh -m /path/to/Intel-Instruct-2507-M50-adapted-16384.gguf --stream '介绍太阳能'
./inference/run.sh -m /path/to/qwen-27b-mtp.gguf --no-mtp '介绍太阳能'
```

## 单图问答

```bash
./inference/run.sh -m /path/to/HiModel-vl.gguf --mmproj /path/to/mmproj.gguf \
  --image sample.jpg '图中的动物是什么？'
```

视觉服务保留 `-m` 和 `--mmproj`，用 `--serve --alias qwen-vl` 替换图片和问题。按 [HTTP 示例](http.md)发送，`content` 为包含 `text` 和 `image_url` 的数组。`image_url.url` 使用 JPEG 或 PNG 的 Base64 data URL。

## 项目独立编译包

[自研编译器](compiler.md)支持 Qwen3.5-0.8B 和 2B 的文本塔。使用原始单文件 BF16 权重和对应 `tokenizer.json`。使用 `.xh2` 入口进行贪心续写。M9 和 M10 的短文本回归在 256 位置配置上进行。独立编译包的 HTTP 服务只支持非流式单轮问答与续写。

## 双卡模式

| 需要解决的问题 | 可用方式 | 约束 |
|---|---|---|
| 两个请求并发 | [GGUF 服务](http.md)的 `--device 0,1` 或独立服务的 `--devices 0 1` | 每卡完整驻留一个模型，各自维护缓存，单条请求由一张卡处理 |
| 一份独立编译模型分两卡 | [0.8B 层切分](../reports/qwen35/m7.md#m77-同一模型跨卡切分)与 [2B 层切分](../reports/qwen35/m7.md#m78-扩展至-qwen35-2b) | 通过主机传递层间结果。已验证特定分层方案，未证明可线性加速 |
| 厂商 35B 双设备 HMMS 包 | [双设备实测](../reports/runtime/openness.md#35b-双设备实测) | 测试机上两卡位于不同 CTC 组，未跑通此包。单卡 GGUF 服务不会自动拆分它 |

## Intel AutoRound 权重

[兼容性检查](../reports/moe/autoround.md) → [单层导入](../reports/moe/block.md) → [全层导出](../reports/moe/export.md) → [板端实测](../reports/moe/board.md)。实测的 Intel 包来自 Instruct 适配流程。Thinking 使用不同基座，请分别判断质量与性能。
