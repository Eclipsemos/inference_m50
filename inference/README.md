# 在 M50 上运行后摩 GGUF

[首页](../README.md) / [文档](../docs/README.md) / 运行指南

用于包含预编译 HMM 图、FP16 词向量和分词器的单设备后摩包。先确认[模型构建版本](../docs/guides/models.md)。手里是 `.xh2` 时，请走[独立编译器入口](../docs/guides/compiler.md)。

## 1. 确认主机和设备

实测环境为 SatHex RK3588、Linux aarch64、LQ50-24GB、XH2A 驱动 1.5.0、固件 1.4.3、Python 3.10。以下命令都在仓库根目录运行。卡 0 应有以下三个设备节点，当前用户需能读写。卡 1 使用对应编号。

```bash
uname -m
python3 --version
ls -l /dev/xh2a_ipu0 /dev/xh2a_memory_allocator_device0_ddr /dev/xh2a_memory_transfer_device0
```

从[首页](../README.md#在-m50-上生成第一条回答)安装过依赖的用户直接进入第 2 步。新环境可用虚拟环境安装 CLI 和 HTTP 服务依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r inference/requirements.txt
./inference/run.sh --help
```

板端已有系统 NumPy 时也可以沿用原环境。实机曾使用 NumPy 1.21.5 和 tokenizers 0.22.2。`run.sh` 会优先加载 `inference/deps`，请避免混装不同架构或 Python 版本的二进制包。视觉模型还需能导入 `cv2`，测试机使用 `opencv-python-headless`。

## 2. 指定模型并生成

```bash
export M50_MODEL="/media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf"
test -r "$M50_MODEL"
./inference/run.sh --device 0 -n 32 '中国的首都是哪里？请只回答城市名称。'
```

使用完整仓库和默认驱动后端时，可为 Qwen3.5-0.8B 两核文本 GGUF 添加 `--device-greedy`。CLI 与 `--serve` 均可用。此选项需要仓库中的 `conversion` 包，仅支持已验证的连续 FP16 词表和单 token 解码布局。温度为零或 `top_k=1` 且无惩罚项时，后续每步只读回 256 字节候选。其他采样设置自动使用完整分数。详见[单卡实测](../docs/reports/qwen35/m11.md#m1173-在卡上筛选-gguf-词表)。

```bash
./inference/run.sh --device 0 --device-greedy --stream -n 64 '用一句话介绍北京。'
```

上面第一个问题的测试回答为“北京”。标准输出为回答，标准错误显示后端、设备、加载和生成耗时、token 数及停止原因。默认日志应包含 `Xh2Driver` 和 `runtime=xh2_runtime`。驱动调用失败会报错。

| 设置 | 作用 |
|---|---|
| `-m FILE` 或 `M50_MODEL` | 指定后摩 GGUF。命令行优先，脚本的默认文件名见上例 |
| `M50_PYTHON` | 指定解释器，默认 `python3` |
| `M50_RUNTIME` | 默认 `driver`。`vendor` 使用厂商 Python 绑定，`native` 使用[依赖 TCIM 的项目 C++ 扩展](../docs/reports/runtime/tcim-bindings.md) |
| `--managed-kv` | 由驱动后端或支持此功能的原生扩展预分配 KV，见[显存规划](../docs/reports/runtime/memory-plan.md) |
| `-n`、`--device` | 默认生成上限为 128 个新 token，默认使用卡 0。逗号分隔的多卡列表仅供 `--serve` 使用 |

## 3. 对话和采样

```bash
./inference/run.sh --chat --system '使用中文回答' --device 0
```

输入 `/clear` 清空历史并保留系统消息，`/exit` 退出。超出上下文时可清空历史。启动[常驻服务](../docs/guides/http.md)后，客户端需要自行提交历史。

```bash
./inference/run.sh --stream --temperature 0.8 --top-k 40 --top-p 0.9 \
  --repeat-penalty 1.1 --seed 42 -n 64 '写一段关于春天的短文'
```

温度默认 0，使用贪心解码。温度大于 0 时支持 Top-K 和 Top-P 联合采样。重复、存在和频次惩罚作用于当前回答已生成的 token。

## 出错时先检查什么

| 现象 | 下一步 |
|---|---|
| 缺少 `tokenizers` 或 NumPy | 在启动终端检查 `which python3` 和 `M50_PYTHON`，核对 `inference/deps` 的包版本 |
| `Unavailable XH2 device` 或权限错误 | 核对第 1 步的主机架构和节点。K3s 容器内检查容器自己的编号 |
| `Unsupported XH2 graph` | 用 `python3 -m inference.hmm "$M50_MODEL" --entry decoder.hmm` 离线检查，再对照[已验收模型](../docs/guides/models.md) |
| 显存不足 | 查看 `python3 -m inference.runtime_plan "$M50_MODEL" --summary` 的规划，确认卡上已有实例、模型上下文及缓存配置 |
| 8081 被占用 | 先访问 `/health` 和 `/v1/models` 核实已有服务，另开实例时指定不同的 `--port` 和可用设备 |

[源码导读](../docs/architecture.md) · [用户态运行时验证](../docs/reports/runtime/driver.md) · [同包性能对照](../docs/benchmarks.md)
