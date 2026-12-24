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

| 独立编译配置 | 独立包 token/s | 同轮官方 token/s | 速度比 | BF16 参考首选 | 多语种首选 |
|---|---:|---:|---:|---:|---:|
| [M11.285 原主干，双核交替预读](docs/reports/qwen35/m11.md#m11285-双核交替预读连续投影权重) | **35.32** | 53.40 | 66.1% | 沿用 8/8 | 沿用 32/32 |
| [M11.278 原主干，卷积历史预计算](docs/reports/qwen35/m11.md#m11278-投影期间并行计算卷积历史项的整模验收) | **35.08** | 55.80 | 62.9% | 沿用 8/8 | 沿用 32/32 |
| [M11.244 原主干，按线程读取投影地址](docs/reports/qwen35/m11.md#m11244-按线程读取投影地址) | **34.58** | 52.36 | 66.1% | 沿用 8/8 | 沿用 32/32 |
| [M11.237 原主干，卷积原地解包](docs/reports/qwen35/m11.md#m11237-两行卷积原地解包的整模验收) | **34.47** | 53.82 | 64.1% | 沿用 8/8 | 沿用 32/32 |
| [M11.231 原主干，前馈权重连续读取](docs/reports/qwen35/m11.md#m11231-前馈权重连续读取的整模验收) | **34.44** | 54.36 | 63.4% | 沿用 8/8 | 沿用 32/32 |
| [M11.229 原主干，控制投影期间计算当前内积](docs/reports/qwen35/m11.md#m11229-控制投影期间计算当前内积) | **34.30** | 54.20 | 63.3% | 沿用 8/8 | 沿用 32/32 |
| [M11.227 原主干，保持下投影双缓冲](docs/reports/qwen35/m11.md#m11227-分段时保留下投影双缓冲) | **34.16** | 54.35 | 62.8% | 沿用 8/8 | 沿用 32/32 |
| [M11.219 原主干，错开两级指针访问](docs/reports/qwen35/m11.md#m11219-错开两级指针访问) | **34.31** | 51.49 | 66.6% | 沿用 8/8 | 沿用 32/32 |
| [M11.208 原主干，24 线程并行选词](docs/reports/qwen35/m11.md#m11208-词表投影期间用三个线程选词) | **33.24** | 53.25 | 62.4% | 沿用 8/8 | 沿用 32/32 |
| [M11.205 原主干，四位置预填充](docs/reports/qwen35/m11.md#m11205-四位置预填充的双缓冲连续投影) | **32.80** | 53.06 | 61.8% | 8/8 | 32/32 |
| [M11.202 原主干，线性注意力共享缩放可选](docs/reports/qwen35/m11.md#m11202-直接调整物理权重的指数) | **32.89** | 52.77 | 62.3% | 8/8 | 32/32 |
| [M11.200 原主干，线性注意力复用私有键](docs/reports/qwen35/m11.md#m11200-在线程栈传递卷积输出的键) | **32.77** | 53.58 | 61.2% | 8/8 | 32/32 |
| [M11.189 原主干，线性注意力共享缩放可选](docs/reports/qwen35/m11.md#m11189-线性注意力共享缩放的单卡验收) | **32.58** | 55.68 | 58.5% | 8/8 | 32/32 |
| [M11.187 原主干，共享缩放可选](docs/reports/qwen35/m11.md#m11187-预填充和解码共用调整后的权重) | **32.04** | 54.66 | 58.6% | 8/8 | 32/32 |
| [M11.184 原主干，两行累加可选](docs/reports/qwen35/m11.md#m11184-两行累加扩展至前馈门控和上投影) | **31.81** | 52.07 | 61.1% | 8/8 | 32/32 |
| [M11.181 原主干，默认](docs/reports/qwen35/m11.md#m11181-在线程栈保留门控输入) | **30.89** | 54.03 | 57.2% | 8/8 | 32/32 |
| [M11.182 压缩实验](docs/reports/qwen35/m11.md#m11182-压缩主干复用查询和残差) | **38.09** | 54.56 | 69.8% | 7/8 | 31/32 |

`--scaled-linear` 在加载时调整 330 个投影的指数，包含 `--scaled-rows` 的 240 个投影。M11.285 让两核交替预读下一块权重。首 token 平均 104.75 ms，官方为 121.79 ms，后续每个 token 仍多用 9.59 ms。正式固定地址长测的 24 次输出及缓存均与历史对照一致，12 对中 10 对加速。初测有两次原版缓存偏差。[M11.260 常驻代码复测](docs/reports/qwen35/m11.md#m11260-分开核对预填充和解码缓存)的 48 次短请求中有一次最终缓存不同。该轮预填充缓存和 32 个选词均与各自对照相同，差异原因尚未查明。沿用 M11.189 的完整词表精度检查。`--two-rows` 在中文长输出中从第 136 个 token 开始分叉。默认配置的固定历史精度沿用 M11.172 的完整词表测试。压缩实验改变了中文首选词，未通过原精度要求。各配置的英文续写都有重复，中文长续写也可能偏题。固定历史样本参与了调参，仅供回归检查。

[各阶段流式测速](docs/benchmarks.md#qwen35-08b-单卡三方实测) · [卡内周期分布](docs/reports/qwen35/m11.md#m11190-共享缩放前后的卡内周期) · [复现独立编译包](docs/guides/compiler.md)

[M11.121 的 224 token 长输出复测](docs/reports/qwen35/m11.md#m11121-长输出流式复测)中，独立版为 **26.80 token/s**，官方为 **53.51 token/s**。首 token 分别为 125 和 127 ms，整次请求分别为 8.45 和 4.30 秒。双方均排除结束符并关闭前缀复用。

M11.125 在 M11.116 的参数上增加 `--ring-conv`。M11.116、M11.115 和 M11.109 的独立包测速启用 `--te-controls --early-vp --split-rms --device-greedy`，较早版本启用 `--te-controls --vp-update --vp-attention --split-rms --device-greedy`。此前有过驱动超时和重复性检查失败，向量选项默认关闭。[驱动跟踪](conversion/baselines/m198/trace.jsonl)显示独立包在 `/dev/xh2a_ipu0` 每步提交一次，主要时间花在设备执行与等待。

M10 缩小矩阵写回范围，按列分块，并融合前馈层的投影归并与激活。与同轮重测的 M9 独立编译包相比，Qwen3.5-0.8B 和 2B 的短文本解码分别提高 **19.4% 和 28.0%**，绑定显存分别减少 **17.6% 和 4.4%**。详见 [M10 实测与复现](docs/reports/qwen35/m10.md) 和 [同一 GGUF 的运行时对照](docs/benchmarks.md#同一份后摩-gguf)。

研究后摩生态可从[源码与二进制边界](docs/reports/runtime/openness.md)、[Astra 与 Intel 量化对照](docs/reports/moe/astra.md)和[完整实验索引](docs/reports/README.md)开始。
