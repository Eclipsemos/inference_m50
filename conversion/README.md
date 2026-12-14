# 在 XH2 转换镜像内构建 Qwen3.5-0.8B

目标是让 M1.5 从单卡、双核、Batch 1 的文本 GGUF 加载预填充图和解码图。采用后摩 1.5.0 示例默认的 AutoRound W8G64 配置。HMONNX 导出的上下文为 2048，编译时扩展到 262144，预填充块为 256。实际可用长度还需在 XH2 上验证。

## 构建环境

使用 x86_64 Linux 上的 XH2 v1.5.0 Ubuntu 24.04 转换镜像。在容器中挂载可写工作区到 `/hmdd`，提供 CUDA 设备和可写的 HOME。若手动映射驱动库，需同时提供运行时使用的 `libcuda.so.1` 和 Triton 编译时链接的 `libcuda.so`。实测 PyTorch 2.8.0+cu128。可先检查 GPU 和编译器。

```bash
python -c 'import torch; from triton.backends.nvidia.driver import CudaUtils; from tcim.builder.api import build_from_hmonnx; print(torch.cuda.get_device_name(0), CudaUtils())'
```

将本仓库的 `conversion` 和 `inference` 放在同一父目录下。准备以下输入。厂商工具和模型权重由使用者单独获取。

| 工作区路径 | 内容 |
|---|---|
| `/hmdd/houmo-examples-xh2` | 与转换镜像匹配的 ModelZoo。需含 hmatc、hmodel/xh2、hmodel/gptqmodel 和其中的 AutoRound |
| `/hmdd/Qwen3.5-0.8B` | ModelScope 上 Qwen/Qwen3.5-0.8B 的原始权重、索引、配置和分词器 |
| `/hmdd/gguf-tools` | 厂商 convert_hm_to_gguf.py 及对应 gguf-py，在此目录内将 readhmm 链接到镜像内的 /usr/local/houmo/bin/readhmm |
| `/hmdd/qwen-deps` | 下方安装的 Python 依赖，覆盖镜像默认版本，仅供本流程使用 |
| `/hmdd/cuda-12.8` | 仅 GPU 对照测试需要。若容器缺少 nvcc，将 NVIDIA CUDA 12.8.1 的 cuda_nvcc、cuda_cccl、cuda_cudart 三个 Linux x86_64 归档按官方清单校验并去掉首层目录后解压到这里，或将 CUDA_HOME 指向已有工具包 |

量化脚本从 `hmodel/xh2/data/calib_data/NeelNanda-pile-10k.jsonl` 读取校准集。实测 10000 行，SHA-256 为 `ed865c5bf9e4c7185c2f44e1ebd278b594226f9f7eed2b77f156febb55035abc`。本次配置指定 128 个样本、序列长度 2048、200 次迭代、种子 42。下载后按 ModelScope 文件清单逐一校验了原始权重、配置及分词器。

## 分阶段运行

在有网络的 Linux x86_64 Python 3.12 环境执行 `python3 -m pip download --only-binary=:all: --no-deps -r conversion/requirements.txt -d wheels`，将 wheels 放在工作区。以下命令在转换容器内、仓库根目录运行。默认输出到 `/hmdd/exp08`，可用 `M50_OUTPUT` 设置新的绝对路径。

```bash
python3 -m pip install --no-index --no-deps --target /hmdd/qwen-deps /hmdd/wheels/*.whl
bash conversion/qwen35.sh reference
bash conversion/qwen35.sh ptq
bash conversion/qwen35.sh compare
bash conversion/qwen35.sh build
bash conversion/qwen35.sh pack
```

- `reference` 保存 5 个固定提示的 BF16 贪心输出。关闭思考，每条最多 32 个新 token。原始模型可能答错问题，因此逐 token 一致率仅描述输出的一致性。
- `ptq` 先量化，再导出 HMONNX。若量化已完成而导出失败，在排除故障后单独执行 `bash conversion/qwen35.sh export`。它从 `qwen3.5_quant` 读取检查点，使用新的临时目录。
- `compare` 用 GPU 上的 HMONNX 解释器运行相同提示，在 `comparison.json` 记录结果。该测试无法验证 XH2 编译器和板端执行。
- `build` 仅将文本图传给厂商 build.py，使用 6 个编译任务，分别保存 HMM 和 readhmm 输入输出描述。官方量化流程还会导出视觉图，当前 GGUF 不带视觉投影器。
- `pack` 复用预填充图和解码图的共享权重。保留原始 HMM，校验分词器、模型配置和两份封装图的字节内容，生成 SHA256SUMS。

本次在 GPU 上比较 BF16 和 HMONNX，5 条输入共生成 43 个 token（含停止标记），输出序列逐条一致。最长输入为 546 个 token。算术题 `17 + 25` 的两个输出均为错误的 `52`。这组测试用于发现转换差异，不能据此推断通用准确率。

## 首次构建记录

| 文件 | 字节数 |
|---|---:|
| 预填充 HMM | 982904096 |
| 完整解码 HMM | 922401992 |
| 共享权重后的解码 HMM | 155443328 |
| Qwen3.5-0.8B-xh2-w8a16-256k.gguf | 1680813248 |

`hmmstrip` 标记了 1022 个可共享权重头。还原后的文件比原始解码图多 312 字节，文件头布局有变化。两个方向的权重清单中 1046 项的哈希、大小和顺序都一致，`readhmm --input --output` 结果相同。封装后的两个图与封装输入逐字节一致。首次构建的 GGUF SHA-256 为 `e8f35c9501cf1b77df8788f7e4ebade76ec859cf7c2c20506156463e4df30a3c`。转换时间写入了元数据，再次构建需使用新生成的校验清单。

## 板端验收

切换回 XH2 网络前，复制 GGUF、SHA256SUMS、reference.json、comparison.json 及更新后的推理代码。新解码器名为 `qwen3.5-0.8b_decode`。板端尚未验证。将文件放在同一目录后运行以下命令，按实际路径设置 `MODEL_DIR`。

```bash
set -e
(cd "$MODEL_DIR" && sha256sum -c SHA256SUMS)
model="$MODEL_DIR/Qwen3.5-0.8B-xh2-w8a16-256k.gguf"
./inference/run.sh -m "$model" --device 0 -n 32 '中国的首都是哪里？请只回答城市名称。'
PYTHONPATH="$PWD/inference/deps" "${M50_PYTHON:-$HOME/cv-v1.5.0/.venv/bin/python}" \
    inference/check_qwen35.py "$model" --device 0
```

对照脚本逐条比较生成的 token，忽略推理引擎不返回的停止标记。可在转换镜像里增加 `--inputs-only` 仅检查提示长度和参考答案解码。两种模式均需安装 tcim_lite、NumPy 和 tokenizers。
