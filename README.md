# 后摩 M50 独立文本推理

M1 使用 Python 和后摩 TCIM Runtime 在 XH2 上运行 Qwen3.5-0.8B。程序从后摩 GGUF 中读取分词器和 FP16 词向量，按文件偏移加载预编译的 `prefill.hmm` 和 `decoder.hmm`。文本生成直接使用 `tcim_lite`，无需启动 llama.cpp 服务。

当前支持单轮纯文本、单设备、batch 1 和贪心解码。每次调用可通过 `--device` 选择一张卡。两卡可分别运行独立实例。35B 双芯模型的互连要求与实测结果见[后摩推理引擎分析](houmo-xh2-openness.md)。

## 在 XH2 主机运行

实测环境为 RK3588、Linux aarch64、LQ50-24GB、XH2 驱动及 TCIM Runtime 1.5.0、Python 3.10、NumPy 2.2.6 和 tokenizers 0.22.2。请先安装厂商驱动和带 `tcim_lite` 的 Python 运行时，并准备以下后摩模型文件。

```text
HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf
```

在仓库根目录执行。按实际安装位置调整前两个变量。

```bash
export M50_PYTHON="$HOME/cv-v1.5.0/.venv/bin/python"
export M50_MODEL="/media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf"
"$M50_PYTHON" -c 'import numpy, tcim_lite'
"$M50_PYTHON" -m pip install --target inference/deps --no-deps tokenizers==0.22.2
./inference/run.sh --device 0 -n 32 '中国的首都是哪里？请只回答城市名称。'
```

预期回答为“北京”。标准输出为回答，标准错误显示设备、耗时、token 数及停止原因。`-n` 限制新生成的 token 数，默认 128。脚本也接受 `-m` 指定模型文件。

## 实现与验证

- [容器读取](inference/houmo_gguf.py) 解析 GGUF v3 目录，校验 HMM 标识，使用内存映射访问词向量。
- [推理循环](inference/qwen35.py) 以 256 个 token 为一块执行预填充，解码阶段每次输入 1 个 token。两个模块在设备上共享 KV 缓存、卷积缓存和循环状态。
- 在两张 LQ50 上分别验证了中文问答和并发运行。545 个 token 的长输入跨越 3 个预填充块，模型成功复述开头的代号。对同一条太阳能问题，程序与官方 CLI 在关闭思考、贪心解码下输出一致。

参考后摩公开的 [Qwen3.5 ModelZoo 示例](https://github.com/houmo-ai/postmo-modelzoo/tree/release_xh2_v1.5.0/models/llm/qwen3.5) 和 [llama.cpp 适配层](https://github.com/houmo-ai/llama.cpp/tree/4a485c5270771a843f9801b949c2472ba82fb965/src/houmo)。
