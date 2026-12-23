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

[M11](docs/reports/qwen35/m11.md) 支持用 `--linked` 把 0.8B 解码图合并为每步一次提交。SatHex 卡 0 的[流式测试](docs/reports/qwen35/m11.md#m1146-合并前馈激活与下投影打包)中，每次输出 32 个 token，后摩服务 **56.07 token/s**，项目运行时加载同一后摩 GGUF 为 **61.85 token/s**，192 个输出 ID 一致。M11.31 混合精度自研包启用 `--half-history --device-greedy --split-rms --te-controls`，同轮为 **21.03 token/s**，此前有过间歇性超时。权重格式、图和生成结果有差异。实测条件及加载顺序限制见报告。

[M11.70 单卡实测](docs/reports/qwen35/m11.md#m1170-固定缩放系数的-qk-归一化)中，Qwen3.5-0.8B 的自编译包在固定缩放优化后达到 **24.49 token/s**。叠加实验前馈压缩后的流式速度为 **25.61 token/s**，同轮后摩服务为 **53.84 token/s**，自研运行时加载后摩 GGUF 为 **60.90 token/s**。前馈压缩的分数误差超过精度门槛，默认关闭。

[M11.62 单卡实测](docs/reports/qwen35/m11.md#m1162-复用投影填充区)中，32 token 流式请求的后摩服务为 **53.94 token/s**，项目运行时加载官方 GGUF 为 **62.98 token/s**，加载自编译包为 **23.86 token/s**。两种包在相同输入下均使用 `/dev/xh2a_ipu0`，驱动执行含等待平均每步分别为 9.59 和 40.33 ms。自编译包测试启用 `--vp-update --vp-attention`。此前长请求出现过驱动超时和重复性检查失败，两个选项默认关闭。

M10 缩小矩阵写回范围，按列分块，并融合前馈层的投影归并与激活。与同轮重测的 M9 独立编译包相比，Qwen3.5-0.8B 和 2B 的短文本解码分别提高 **19.4% 和 28.0%**，绑定显存分别减少 **17.6% 和 4.4%**。详见 [M10 实测与复现](docs/reports/qwen35/m10.md) 和 [同一 GGUF 的运行时对照](docs/benchmarks.md#同一份后摩-gguf)。

研究后摩生态可从[源码与二进制边界](docs/reports/runtime/openness.md)、[Astra 与 Intel 量化对照](docs/reports/moe/astra.md)和[完整实验索引](docs/reports/README.md)开始。
