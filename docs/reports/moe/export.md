# M3.3 · Intel Instruct 全层适配

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

本实验针对 [Intel Qwen3-30B-A3B Instruct 2507 混合量化](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-mixed-AutoRound/tree/4db21fb419f121a1fb71dcae047de1c56bad3ad1)。性能对照基准见[后摩单卡记录](block.md)。Intel Thinking 和 Qwen Thinking BF16 不在此次转换范围内。

## 输入

四个完整 safetensors 文件均已在 GPU 服务器宿主机上按 Hugging Face 固定版本的 LFS SHA-256 校验，配置和词表按对应的 Git blob 或 LFS 哈希校验。分片包含 56,115 个张量，索引载荷 17,825,427,456 字节。

| 分片序号 | 文件字节数 |
|---|---:|
| 1 | 5,001,116,792 |
| 2 | 5,002,049,024 |
| 3 | 5,001,805,208 |
| 4 | 2,827,264,896 |

## 导出方式

用上阶段由 XH2 v1.5.0 SDK 导出的单层 Instruct HMONNX 作为结构模板。从输入归一化到 MoE 残差连接按层展开，每层绑定对应的真实权重和独立的 K、V 输入。旋转位置编码、标量常量及激活查找表沿用同架构模板。移除只描述原始单层的 graph_meta 调试记录。这个自定义导出流程需要单独通过 TCIM 编译和板端验证。

- 每层含 128 个专家，路由选择 8 个。专家矩阵用 W4G64，注意力投影从 W8G128 映射至 W8G64。非负缩放变换与单层验证相同，反号溢出的整数码会截断。
- 门控和输出头由原始 BF16 经 FP16 转成 SSFP W8G64。显式更改了门控 Linear 的位宽以及输出头 Linear 的量化属性。输出头保留全部 151,936 行。词向量为 FP16。
- 预填充和解码图共享同一份外置权重，通过硬链接定位，需放在同一文件系统。图模板上下文为 2,048，编译目标为单卡双核、16,384 上下文、batch 1 和 256 token 预填充块。编译后须按 readhmm 结果核实实际配置。

## 导出实测

已处理 48 层的 18,624 个量化投影。29,896,998,912 个整数码中 279,757,195 个发生截断，约占 0.936%。HMONNX 用一个字节存储一个 INT4 码，外置权重共 31,165,566,976 字节。这个数字不能用作设备内存占用估算。

| 图 | 节点数 | 输入数 | MoE 块 | KV 输入 | 输出形状 |
|---|---:|---:|---:|---:|---|
| 预填充 | 2,070 | 99 | 48 | 96 | 1 × 1 × 151,936 |
| 解码 | 2,068 | 99 | 48 | 96 | 1 × 1 × 151,936 |

两图均通过 ONNX 静态检查，外置权重范围和映射一致。已回读所有门控及每层各一个专家矩阵和注意力矩阵，对照源数据按相同规则重新转换，整数码和缩放系数逐元素相同。对照使用同一个转换实现，可发现文件与层映射错误，不能独立证明量化算法正确。

## 门控验证

用分词器编码中文卫星通信、英文地理、编程和算术四个请求，长度分别为 29、21、26、26。使用第 0 层的原始反量化注意力生成同一份门控输入。比较原始门控转换到 FP16 后与各量化版本的专家选择结果。共有 102 个位置，包含重复的聊天模板 token。激活与累加采用 FP32。

| 门控 | 首选专家一致 | 8 个专家集合完全一致 | 相同专家数 | 路由 logits 相对 L2 误差 |
|---|---:|---:|---:|---:|
| SDK 单层图 W4 | 93/102 | 55/102 | 760/816 | 1.55% |
| 自定义 W8 | 102/102 | 98/102 | 812/816 | 0.090% |

这项检查只衡量首层路由权重的量化影响。不能将其解读为回答准确率。

另用 1,024 行词表复跑 M3.2 的单层 HMONNX 仿真。预填充和解码的首选 token 各有 4/5 与参考相同，原先各为 3/5。两阶段的 logits 平均余弦分别为 0.998736 和 0.998955。门控、输出头及导出过程同时变动，不能把这项变化单独归因于门控。

## 完整词表数值对照

用后摩历史请求的同一条卫星通信提示，按 Instruct 模板编码得到 29 个输入 token。以原始 AutoRound 解包和 BF16 参数转 FP16 为参考，在 CPU 上计算 48 层。两条路径使用相同的 FP32 激活和累加，分别计算路由，不强制选择相同专家。

| 检查项 | 结果 |
|---|---|
| 首个预测 token | 两端均为“一”，ID 14777 |
| 151,936 维 logits 余弦相似度 | 0.998793 |
| 前十候选重合 | 9/10 |
| 48 层所有输入位置所选专家重合 | 10,845/11,136 |
| 最后一层隐藏状态余弦相似度 | 0.974234 |

该实验只覆盖一个提示的第一个预测位置。无法判定连续生成质量。原始数值见[完整词表对照记录](../../../conversion/baselines/qwen30b-20261207/instruct-weight-check.json)。

## 双图编译和 GGUF 封装

使用 x86_64 XH2 v1.5.0 镜像，开启公共子图优化和 FlashAttention 2。两张图已通过编译器设备检查和 readhmm 核验。均为 XH2 单卡双核、16,384 上下文、batch 1，96 个 KV 输入采用 INT8，布局一致。下列数字为 readhmm 返回的单图 mem_usage，不能相加作为运行峰值。

| HMM | 文件字节 | 权重 GiB | KV MiB | 单图总计 GiB |
|---|---:|---:|---:|---:|
| 预填充 | 17,298,490,504 | 16.091 | 768.006 | 16.865 |
| 解码 | 17,290,011,304 | 16.091 | 768.006 | 16.848 |

两次编译在最终链接阶段返回失败。预填充期间容器达到 78 GiB 限额，记录一次 OOM kill。解码失败日志只给出通用错误。保留编译器的常量、model.json、设备内核及日志，释放主编译进程内存后单独执行 hmcc-link，两图均成功。链接恢复后以 readhmm 输出的 JSON 和实际 HMM 为准，原编译任务的 codegen.json 仍可能停在 building。

hmmstrip 识别到解码图的 1,371 条权重记录中有 1,360 条可共享，减少 17,210,400,384 字节，解码 HMM 缩至 79,611,584 字节。厂商封装工具生成 `Intel-Instruct-2507-M50-adapted-16384.gguf`，大小 18,022,249,280 字节，约 16.78 GiB。相对现有后摩官方包大约 548 MiB，增幅 3.29%。已核对 GGUF 内的两张图、完整 FP16 词向量、分词器和配置。

文件 SHA-256 为 `e4fbbca236fe9156d4fc7e14b50cd22ea4a98a3d73b2855edf56c66aaeb58f3f`。

此包已在单张 M50 加载并连续生成，见 [M3.4 官方包与适配包同机对照](board.md)。该实验在独立端口进行，保留原有 8081 服务。

## 复现

准备固定版本的全量分片及配套文件，目录中还需有从 Hugging Face 模型版本 API 加上 `?blobs=true` 取得的 metadata.json。将路径设为 SRC。TEMPLATE 指向[单层实验](block.md)导出的 Instruct 目录，含 meta.json 和两张图。OUT 使用未占用的目录。Python 侧依赖 NumPy、ONNX、tokenizers 和 PyTorch，构建命令需要已初始化环境的后摩转换镜像。分机执行时需同步同版本的项目脚本。

```bash
python conversion/moe_full.py "$SRC" "$TEMPLATE" "$OUT"
python conversion/check_moe_full.py "$SRC" "$OUT"
python conversion/check_moe_router.py "$SRC" \
    "$TEMPLATE"/hmonnx/decode/*.onnx "$OUT/hmonnx/decode/decode.onnx"
python conversion/check_moe_logits.py "$SRC" "$OUT/logits.json"
set -eo pipefail
for phase in decode prefill
do
    log="$OUT/$phase-build.log"
    if ! python -u conversion/build_moe_full.py "$OUT" "$phase" --context 16384 --common 2>&1 | tee "$log"
    then
        # Only retry when hmcc-link was reached and all inputs still exist.
        python conversion/link_moe_full.py "$OUT" "$phase" "$log"
    fi
done
PYTHONPATH="inference:/hmdd/gguf-tools/gguf-py:$PYTHONPATH" \
    python conversion/pack_moe_full.py "$OUT" --context 16384
```

check_moe_full 核对两图结构、外置张量范围、位宽和共享关系。对每层各抽一个注意力和一个专家矩阵，同时检查全部门控。check_moe_logits 分别从源文件解包得到参考权重和模拟转换权重，用 FP32 激活计算 48 层输出，检查单条基准提示的第一个预测位置。此检查不运行 HMONNX，不模拟设备的激活截断、KV 量化或编译器优化。
