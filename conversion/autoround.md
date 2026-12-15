# Qwen3-30B-A3B 2507 在 M50 上的兼容性复检

## 范围

通过局域网只读查询 RK3588 上的 8081 服务和两张 LQ50-24GB。服务返回 `ok`，设备为 0、1，模型别名为 `qwen`。每卡可用 DDR 约 22274 MB，时钟 1300 MHz。未重启服务、修改依赖、替换模型或提交推理负载。

以归档的三个 Hugging Face 版本为准。使用 HTTP Range 下载全部 24 个 safetensors 分片的文件头，对照索引、模型维度、逐层配置、张量类型、字节偏移及总字节数。只下载了 Intel 两版的 6 个矩阵共 18 个张量的内容。未验证整份权重的哈希，也未获得三者的 M50 性能数据。

| 模型及固定版本 | 分片 | 张量 | 索引载荷 | 结果 |
|---|---:|---:|---:|---|
| [Qwen Thinking BF16](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507/tree/144afc2f379b542fdd4e85a1fcd5e1f79112d95d) | 16 | 18,867 | 56.87 GiB | 全部 BF16，原精度权重超过两卡总容量 |
| [Intel Thinking INT4](https://huggingface.co/Intel/Qwen3-30B-A3B-Thinking-2507-int4-AutoRound/tree/c6217639f17fcaeecf7377635c223659cae2be44) | 4 | 56,115 | 15.65 GiB | 18,624 个 W4G128 线性层 |
| [Intel Instruct 混合位宽](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-mixed-AutoRound/tree/4db21fb419f121a1fb71dcae047de1c56bad3ad1) | 4 | 56,115 | 16.60 GiB | 专家 18,432 个 W4G64，注意力 192 个 W8G128 |

两份 Intel 文件均有 243 个 BF16 张量，包括路由门控、归一化、嵌入和输出头。每个量化层均有 I32 的 qweight 和 qzeros，F16 的 scales。没有独立的 g_idx 张量。Instruct 配置还有 48 个 qkv_proj 别名，与对应拆分的 Q、K、V 位宽和分组一致，不重复计数。

## 适配器的验证边界

`conversion/autoround.py` 逐层按需读取，不修改原始配置。针对上述对称 AutoRound AutoGPTQ 格式，qweight 沿输入维打包，qzeros 沿输出维打包，低位优先。按连续组推导通道映射。INT4 和 INT8 样本的零点原始码分别为 7 和 127，按 AutoGPTQ v1 加一还原到 8 和 128。发现不符合该约定的样本会停止。缩放系数保留原始符号，不能取绝对值。

每个 Intel 版本各检查第 0 层第 0 个专家的 down_proj、gate_proj 和注意力 k_proj。使用 CPU PyTorch 2.8.0，独立调用 v1.5.0 ModelZoo 中 `hmodel/xh2/xh_model_zoo/xh_llm/models/base_converter.py` 的 `general_qlinear_converter` 函数，按 `g_idx[i] = i // group_size` 构造输入。该源文件 SHA-256 为 `adf19a0931c96f474c1ce60981b7629045d49e9219f4093ee625293baa970ce8`。仅执行了此函数的转换逻辑，未运行完整厂商导出器。

| 样本 | 输出×输入 | Thinking | Instruct | 对照 |
|---|---|---|---|---|
| 专家 down_proj | 2048×768 | W4G128 | W4G64 | 两版一致通过 |
| 专家 gate_proj | 768×2048 | W4G128 | W4G64 | 两版一致通过 |
| 注意力 k_proj | 512×2048 | W4G128 | W8G128 | 两版一致通过 |

共 8,388,608 个权重。每个矩阵的有符号整数值、FP16 还原值及固定种子 42 的 4 行 FP16 随机输入对应的 CPU 线性层输出，均与 SDK 函数逐元素相等。两版分别含 16,341 和 28,688 个负缩放系数。该验证覆盖样本解包和同一连续分组假设下的数值对照，无法证明整个模型在编译后保持这些权重或与 Intel 官方推理结果完全一致。

## 复现

Python 环境需要 NumPy，远程获取样本另需 requests。已下载完整分片时，设置 `MODEL` 为模型目录，省略 `--samples`，直接运行 `python conversion/autoround.py "$MODEL"`。索引和配置必须与分片匹配。检查样本时，设置 `MODEL` 为原归档中含 metadata.json、config.json 和 model.safetensors.index.json 的子目录，`CACHE` 为该版本专用的空目录或同版本的样本缓存。

```bash
layers=(
    --linear model.layers.0.mlp.experts.0.down_proj
    --linear model.layers.0.mlp.experts.0.gate_proj
    --linear model.layers.0.self_attn.k_proj
)
python conversion/fetch_autoround.py "$MODEL" "$CACHE" "${layers[@]}"
python conversion/autoround.py "$MODEL" --samples "$CACHE" "${layers[@]}"
```

BF16 版本没有量化线性层，运行前将 `layers=()`。可用 `Checkpoint(directory, samples).torch_linear(key)` 获取一个带 `weight` 和 `quant_weight` 的 CPU 线性层，依赖 PyTorch。前者是 FP16，后者为 int8 容器中的有符号整数。原始 scale 可通过 `packed(key)` 单独读取。

## 板端已有模型的身份

SSD 中已存在 `HiModel-Qwen3_2507-30b_a3b-p256-16K-b4-2core-1d-xh2-v1.4.0-20260527184720.gguf`，文件大小 17,447,419,264 字节，目标为 XH2 单卡双核，上下文 16,384。读取其内嵌元数据，与 [Qwen Instruct](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) 和 [Qwen Thinking](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507) 上游文件按 JSON 内容比较。

- 两个上游的 config.json 和权重索引相同，均匹配此 GGUF。索引只给出张量与文件的映射，不能证明权重内容一致。
- 该包的 tokenizer_config.json、generation_config.json 匹配 Instruct。Thinking 的模板在生成前会追加 `<think>`，现有包没有这一步。内嵌配置未提供 Intel AutoRound 的量化来源证明。

因此该包只适合作为独立的后摩部署对照。不能把它的测试结果标为三个指定模型中任意一个的性能。

## 下一项验收

现有服务依赖含预填充和解码 HMM 的后摩 GGUF。板上无法直接加载这些 HF 分片。当前已验证样本可解包，仍需在 x86_64 XH2 转换镜像中接入 Qwen3-MoE 导出流程。先做单个 MoE 块，核对导出后各层的码值、带符号 scale、组边界、位宽和 logits，再决定是否编译 48 层。尤其要验证每组 128 个输入通道的源权重如何映射到 XH2 以及混合注意力位宽是否保留。发生重新量化的构建单列。加载通过后再测峰值 DDR、TTFT、预填充和解码吞吐。量化误差比较只在相同基座内进行，Instruct 需要自己的 BF16 对照。
