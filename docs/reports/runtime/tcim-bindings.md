# M4.4 自研 Python 绑定与板端验证

[文档首页](../../README.md) / [实验报告](../README.md) / 格式与运行时 · [当前运行方式](../../../inference/README.md)

项目引擎现在可以在没有后摩 Python 包的情况下运行。设置 `M50_RUNTIME=native` 后，[绑定选择器](../../../inference/m50_runtime.py)加载项目编译的 [C++ 扩展](../../../inference/m50_native.cpp)。加载失败时直接报错。省略变量或使用 `M50_RUNTIME=vendor` 走原有 `tcim_lite.runtime` 路径。CLI、HTTP 服务、视觉投影器、MatMul 和卷积基准共用这个设置。

```text
项目 Python 引擎 → _m50_native → libtcim_runtime_lite.so
                             → libtcimblas.so / libhal_xh2a.so → 驱动 → M50
```

扩展使用 SDK 头文件 `tcim/tcim_runtime.h`。板端检查了 ELF 的直接依赖和推理进程加载的动态库。原生路径仍需要后摩的 C++ 运行库、算子库、HAL、内核驱动和预编译 HMM。M4.3 的独立封装可与此路径配合，原始权重的图编译仍依赖后摩工具链。

## 构建和运行

在 XH2 主机的仓库根目录执行。使用与运行推理相同的 Python、开发头文件、NumPy、pybind11 和支持 C++17 的编译器。实测为 Linux AArch64、TCIM Runtime 1.5.0、GCC 11.4、Python 3.10、pybind11 3.1.0、NumPy 2.2.6。按实际路径修改前三个变量。

```bash
export M50_PYTHON="$HOME/cv-v1.5.0/.venv/bin/python"
export SDK="$HOME/cv-v1.5.0/houmo_tcim_runtime_xh2_linux_aarch64-1.5.0"
export M50_MODEL="/media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf"
"$M50_PYTHON" -m pip install --target inference/deps --no-deps tokenizers==0.22.2
bash inference/build_native.sh "$SDK"
M50_RUNTIME=native ./inference/run.sh --device 0 -n 16 'Answer with only the number. 6 times 7 ='
```

[构建脚本](../../../inference/build_native.sh)将扩展写到 `inference/`，在扩展中记录 SDK 的 `lib` 目录。换 Python ABI、SDK 版本或 SDK 路径后重新构建。确认启动日志含 `runtime=_m50_native`。启动 HTTP 服务时可在原命令前加同样的环境变量，已运行的服务不会切换。

## 接口范围

- 每个引擎选择一张卡，按 GGUF 成员偏移加载图，支持共享权重、延迟加载和外部 KV 绑定。双卡服务运行两个独立实例。
- 暴露输入输出信息、设备张量绑定、清零、克隆和复制，支持前缀缓存恢复。主机 ND 输入检查形状和类型，可从带步长的 NumPy 数组复制。输出视图持有主机张量。直接读写设备缓冲区要求连续数值数组，校验字节偏移和长度。
- 支持同步和异步运行、流绑定及等待。加载、运行和等待时释放 Python GIL。XH2 的流在绑定模块时初始化。
- 只覆盖本项目使用的接口。尚未覆盖完整厂商 Python API、任意张量布局或 HMMS 双设备联合执行。

## 可复现的对照

[对照脚本](../../../inference/check_runtime.py)需要同时装有两套绑定。两个子进程依次加载同一份模型，原生进程禁止导入 `tcim_lite` 和 `pytcim`。脚本比较设备后端、预填充 logits 的 SHA-256、逐个生成的 token ID 和缓存命中长度。命令成功时打印 `Exact match`。

```bash
export PYTHONPATH="$PWD/inference/deps${PYTHONPATH:+:$PYTHONPATH}"
"$M50_PYTHON" inference/check_runtime.py "$M50_MODEL" --device 0 --tokens 32
"$M50_PYTHON" inference/check_runtime.py /path/to/Intel-Instruct-2507-M50-adapted-16384.gguf --device 1 --tokens 16
```

固定提示为“请简要介绍太阳系的八颗行星。”。两组实测均通过关闭缓存、首次写入、完整命中三个场景。表中为两套绑定共同的结果。

| 模型 | 卡号 | 输入与完整命中 token 数 | FP16 logits 元素数 | 逐个相同的生成 token 数 |
|---|---:|---:|---:|---:|
| 官方 Qwen3.5 0.8B 256K | 0 | 21 | 248320 | 32 |
| Intel Instruct 30B 适配版 b1 16K | 1 | 23 | 151936 | 16 |

- 0.8B 的 logits SHA-256 为 `d975c9bf8314b482da36ae1576e99dfd211b15a05fd5eba495b1f3949e9c4dde`。
- 30B 的 logits SHA-256 为 `17346a274a70222106baf37017babbe53754b9bb33167920d11f5168d53b191d`。同一模型在 `stock`、`fast`、`direct`、`overlap` 四种模式下的贪心结果一致。

## 其他板端验收

| 项目 | 结果 |
|---|---|
| Qwen3-VL-8B 与 448 投影器 | 0 号卡，同一张纯红图、219 个输入 token，两套绑定均回答 `Red` |
| 双卡 HTTP | 另起本机临时服务，每张卡加载一个 0.8B 实例。部分缓存块、长前缀复用、并发流式请求三项通过 |
| 2048 MatMul | 双核 G32E8 图、FP16 输入输出，通过 FP32 抽样对照。异步单位矩阵乘转置输入最大误差为 0。形状、类型、越界拒绝以及释放模块后输出视图的测试通过 |

矩阵测试需要同名的 `.hmm` 和 `.json` 校验报告。HTTP 测试需指定独立的双卡 0.8B 服务地址。

```bash
M50_TEST_MATMUL=/path/to/matmul_2048.hmm M50_TEST_DEVICE=1 \
  "$M50_PYTHON" -m unittest discover -s tests -p test_runtime.py
M50_TEST_URL=http://127.0.0.1:8082/v1 \
  "$M50_PYTHON" -m unittest discover -s tests -p test_chat_api.py
```

保留原有服务时每张卡约有 20,110 MiB 空闲，低于 27B 128K MTP 图所需的约 22 GiB，本轮未验证该模型。以上记录验证了指定输入和路径的功能一致性，未测量绑定对吞吐量的影响。
