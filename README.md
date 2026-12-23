# 后摩 M50 推理引擎

在 Linux ARM64 主机上用 Python 驱动后摩 M50，运行文本生成、流式对话和双卡服务。默认的 XH2 用户态运行时直接调用 XH2A 内核驱动，无需安装后摩 CLI、TCIM、HAL 或 SDK。**实机仍需驱动、固件和匹配的可信模型。**

[文档首页](docs/README.md) · [支持的模型](docs/guides/models.md) · [架构与源码](docs/architecture.md) · [性能数据](docs/benchmarks.md) · [开发与测试](CONTRIBUTING.md)

## 先看手里的文件

| 已有输入 | 接下来做什么 |
|---|---|
| 内含 XH2 编译图的后摩 `.gguf` | [在 M50 上运行](inference/README.md)，可启动兼容 OpenAI Chat Completions 子集的服务 |
| 项目编译的 Qwen3.5 `.xh2` 和 `tokenizer.json` | [文本续写或启动独立服务](docs/guides/compiler.md#运行已有程序包) |
| Qwen3.5 原始 BF16 权重 | [选择编译路径](conversion/README.md)，可生成独立的 `.xh2` 或用后摩工具链生成 GGUF |
| 暂时没有卡或模型 | [离线生成并解析一张计算图](#在普通电脑上试跑)，只需 Python 和 NumPy |

常规 GGUF 和 Hugging Face 权重不能直接传给 `run.sh`。仓库不包含模型权重、厂商工具链或驱动。

## 在 M50 上生成第一条回答

在仓库根目录执行。下面以已安装 XH2A 驱动的 Linux ARM64 主机、Python 3.10 和单卡 Qwen3.5-0.8B 后摩包为例。将路径换成本机文件。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r inference/requirements.txt
export M50_MODEL=/path/to/HiModel_xh2_qwen3.5_0.8b.gguf
./inference/run.sh --device 0 -n 32 '中国的首都是哪里？请只回答城市名称。'
```

日志中的 `Xh2Driver` 表示正在使用项目运行时。已有系统依赖、需要检查设备权限或遇到模型格式错误时，见[运行指南](inference/README.md)。

```bash
./inference/run.sh --serve --device 0 --alias qwen --port 8081
```

另开终端执行 `curl -fsS http://127.0.0.1:8081/health`。两张卡分别服务请求时改用 `--device 0,1`。继续查看 [HTTP 请求示例](docs/guides/http.md) 或 [SatHex K3s 部署](deploy/sathex/README.md)。

## 在普通电脑上试跑

在仓库根目录用 Python 3.10 或更高版本执行。输出文件需为新路径。

```bash
python -m pip install numpy
python -m conversion.build_generated matmul 2 3 5 -o example.hmm
python -m inference.hmm example.hmm
```

最后一条命令输出矩阵乘法图的 JSON 元数据。这个例子验证生成器和解析器，执行图仍需要 M50。

## 当前进展

SatHex 卡 0 实测 Qwen3.5-0.8B，中英文各五轮，每次流式输出 32 个 token。速度排除首 token。各行分别复测官方服务，官方 GGUF 与独立包的输出有差异。

| 独立编译路径 | 独立包 token/s | 同轮官方 token/s | BF16 参考首选 | 另测多语种首选 |
|---|---:|---:|---:|---:|
| [M11.99 默认对照](docs/reports/qwen35/m11.md#m1199-合并注意力输出归一化与门控) | 26.27 | 53.11 | 8/8 | 32/32 |
| [M11.152 第 9 层配对实验](docs/reports/qwen35/m11.md#第-9-层实卡对照) | 28.96 | 54.22 | 8/8 | 32/32 |
| [M11.141 按词表分片调整 GPTQ 阻尼](docs/reports/qwen35/m11.md#m11141-按词表分片调整-gptq-阻尼) | **28.90** | **53.68** | 8/8 | 32/32 |
| [M11.140 批量读取设备选词结果](docs/reports/qwen35/m11.md#m11140-批量读取设备选词结果) | **28.66** | **53.41** | 8/8 | 32/32 |
| [M11.135 投影归并时成对读取残差](docs/reports/qwen35/m11.md#m11135-投影归并时成对读取残差) | **28.58** | **54.48** | 8/8 | 32/32 |
| [M11.133 词表分片 6 和 7 配对](docs/reports/qwen35/m11.md#m11133-词表第六和第七号分片配对) | **28.30** | **51.93** | 8/8 | 32/32 |
| [M11.125 循环更新卷积历史](docs/reports/qwen35/m11.md#m11125-循环更新卷积历史) | **28.26** | **52.00** | 8/8 | 32/32 |
| [M11.116 一次清零全部解码缓存](docs/reports/qwen35/m11.md#m11116-一次清零全部解码缓存) | 27.98 | 52.50 | 8/8 | 32/32 |
| [M11.115 复用历史键的打包结果](docs/reports/qwen35/m11.md#m11115-复用历史键的打包结果) | 27.79 | 53.42 | 8/8 | 32/32 |
| [M11.109 末层平方和分段计算](docs/reports/qwen35/m11.md#m11109-分段计算末层平方和) | 27.63 | 54.64 | 8/8 | 32/32 |
| [M11.108 提前使用向量计算](docs/reports/qwen35/m11.md#m11108-提前使用向量注意力和历史加权) | 27.47 | 53.76 | 8/8 | 32/32 |
| [M11.107 合并归一化与旋转位置编码](docs/reports/qwen35/m11.md#m11107-合并查询键的归一化和旋转位置编码) | 26.77 | 52.96 | 8/8 | 32/32 |
| [M11.105 保留首个词表分片](docs/reports/qwen35/m11.md#m11105-保留首个词表分片的精度) | 26.46 | 53.86 | 8/8 | 32/32 |
| [M11.104 重排与校准词表](docs/reports/qwen35/m11.md#m11104-词表通道重排与误差补偿) | 26.80 | 53.61 | 8/8 | 30/32 |
| [M11.154 三组配对权重实验](docs/reports/qwen35/m11.md#m11154-压缩主干流式复测与周期对照) | **36.77** | **52.86** | 7/8 | 31/32 |
| [M11.129 压缩词表与循环卷积组合复测](docs/reports/qwen35/m11.md#m11129-压缩词表与循环卷积组合复测) | **36.46** | **53.79** | 7/8 | 31/32 |
| [M11.125 循环更新卷积历史，压缩实验](docs/reports/qwen35/m11.md#m11125-循环更新卷积历史) | 36.00 | 52.55 | 7/8 | 31/32 |
| [M11.124 保留第一个词表分片，压缩实验](docs/reports/qwen35/m11.md#m11124-保留第一个词表分片) | 35.76 | 55.00 | 7/8 | 31/32 |
| [M11.123 单卡双核分担注意力输出列，压缩实验](docs/reports/qwen35/m11.md#m11123-单卡双核分担注意力输出列) | 35.22 | 51.34 | 7/8 | 31/32 |
| [M11.122 主干压缩复测，未通过原精度要求](docs/reports/qwen35/m11.md#m11122-压缩主干与最新调度) | 34.64 | 52.91 | 7/8 | 31/32 |
| [M11.101 主干压缩实验](docs/reports/qwen35/m11.md#m11101-配对投影的卷积和门控融合) | 32.46 | 55.41 | 7/8 | 未测 |

**M11.141 原精度主干首 token 平均 120.49 ms，官方 133.15 ms。独立版持续解码达到同轮官方的 53.8%。交替测试中，进一步压缩词表使解码提速 0.25%。M11.154 压缩版为 36.77 token/s，达到同轮官方的 69.6%，未通过原精度要求。** 多语种结果按 M11.99 的固定历史与原始权重逐步核对。样本参与调参，只反映回归表现。项目运行时在 M11.141 同轮加载官方 GGUF 为 62.51 token/s，单列作运行时对照。

[M11.121 的 224 token 长输出复测](docs/reports/qwen35/m11.md#m11121-长输出流式复测)中，独立版为 **26.80 token/s**，官方为 **53.51 token/s**。首 token 分别为 125 和 127 ms，整次请求分别为 8.45 和 4.30 秒。双方均排除结束符并关闭前缀复用。

M11.125 在 M11.116 的参数上增加 `--ring-conv`。M11.116、M11.115 和 M11.109 的独立包测速启用 `--te-controls --early-vp --split-rms --device-greedy`，较早版本启用 `--te-controls --vp-update --vp-attention --split-rms --device-greedy`。此前有过驱动超时和重复性检查失败，向量选项默认关闭。[驱动跟踪](conversion/baselines/m198/trace.jsonl)显示独立包在 `/dev/xh2a_ipu0` 每步提交一次，主要时间花在设备执行与等待。

M10 缩小矩阵写回范围，按列分块，并融合前馈层的投影归并与激活。与同轮重测的 M9 独立编译包相比，Qwen3.5-0.8B 和 2B 的短文本解码分别提高 **19.4% 和 28.0%**，绑定显存分别减少 **17.6% 和 4.4%**。详见 [M10 实测与复现](docs/reports/qwen35/m10.md) 和 [同一 GGUF 的运行时对照](docs/benchmarks.md#同一份后摩-gguf)。

研究后摩生态可从[源码与二进制边界](docs/reports/runtime/openness.md)、[Astra 与 Intel 量化对照](docs/reports/moe/astra.md)和[完整实验索引](docs/reports/README.md)开始。
