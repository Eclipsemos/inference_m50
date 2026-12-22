# M50 单卡算力验证

[文档首页](../../README.md) / [实验报告](../README.md) / 硬件与算子

## 160 TOPS 的测试口径

[产品规格](https://www.houmoai.com/48/6/Product.html)给出的是单卡 INT8 峰值。v1.5.0 ModelZoo 的 `tools/computing_perf/README.MD` 和 `computing_perf.py` 提供了一个可复现的卷积基准。下表来自随 SDK 提供的 README，**均为厂商样例**。本项目的两张 LQ50 在之前的板端采样中均为 1.3 GHz。

| 时钟 | 计时范围 | 厂商 INT8 示例 | 厂商 bFP16 示例 |
|---|---|---:|---:|
| 1.3 GHz | 仅保留张量引擎相关算子 | 97.74 TOPS | 90.57 TFLOPS |
| 1.4 GHz | 完整图 | 94.93 TOPS | 79.61 TFLOPS |
| 1.7 GHz | 仅保留张量引擎相关算子 | 128.20 TOPS | 119.60 TFLOPS |

厂商 INT8 脚本设置了 `PEAK_TOPS = 160.0`。实际吞吐公式使用总运算量和实测时间，没有用这个常量代入结果。脚本指定 `ncore=1`，用 4 个进程并发向同一个设备提交任务。读出的 HMM 均为单核图，不能把单进程结果直接乘以核数。脚本要求 INT8 测试使用 V2 芯片，并设置 `RUN_ON_SUBTARGET=2`。设置环境变量本身不能证明芯片修订号。

## 如何区分三种图

从 64 层卷积、batch 1、步长 1、输入输出各 256 通道、3×3 卷积核，按每乘加两次操作计算。以下为编译和审计结果。

| 文件名前缀 | 来源 | 特征图 | 稀疏开关 | 每个样本的等效运算次数 |
|---|---|---|---|---:|
| `xh2_conv_int8` | 厂商 INT8 | 128×128 | 开 | 1,236,950,581,248 |
| `xh2_conv_dense` | 本项目的同尺寸对照 | 128×128 | 关 | 1,236,950,581,248 |
| `xh2_conv` | 厂商 bFP16 | 64×64 | 关 | 309,237,645,312 |

- 每组有完整图和带 `_no_load_store` 后缀的图。后者只保留张量引擎相关算子，仅供计时，不能用于验证推理输出。厂商每次构图随机生成权重，完整图和精简图的 ONNX 哈希不同。相同后缀的 INT8 和 dense 共享同一个 ONNX，哈希一致。
- 完整图具有 FP16 输入输出，生成的 C++ 中均包含 G32E8 转换。128×128 两组各有 506 处流水卷积调用，INT8 的 `sparseEnabled` 均为 1，dense 均为 0。这些是分块后的调用点数。运算量只按 64 层计算，稀疏组仍按原始稠密卷积计数。
- v1.5.0 XH2 前端对标准 ONNX `MatMulInteger`、`QLinearMatMul`、`ConvInteger` 都返回 `NotImplementedError`。给厂商 MatMul 直接输入未打包的 `tensor<1x256x256xsi8>` 也未通过校验，编译器要求 HMBFP 打包格式。现有证据支持复测厂商的稀疏卷积口径，无法证明纯整数 INT8×INT8→INT32 的稠密矩阵峰值。此前的[单卡矩阵测试](../qwen35/vendor-variants.md#单卡矩阵乘法基准)为另一个独立负载。

## 在转换容器构建

使用[转换环境](../../guides/vendor-build.md)，在仓库根目录运行。厂商脚本按 x86_64 生成 HMM，跳过运行。使用新的输出目录，避免混入以往构建。

```bash
set -e
export HOUMO_TARGET=xh2
tool=/hmdd/houmo-examples-xh2/tools/computing_perf/computing_perf.py
out=/hmdd/perf-m50
for mode in int8 bfp16; do
    python "$tool" --compute-mode "$mode" --skip-run --work-dir "$out"
    python "$tool" --compute-mode "$mode" --skip-run --work-dir "$out" --no-load-store
done
python conversion/prepare_conv.py "$out/xh2" --build-dense
python conversion/probe_integer.py "$out/integer-ops"
```

`prepare_conv.py` 校验 readhmm 的设备、核数、输入输出，以及模型中记录的运算量、生成代码里的稀疏标识和转换调用。已构建 dense 后可改用 `--include-dense` 重新审计。将六个 HMM 和同名 JSON 复制到板端同一目录，不需要传输 ONNX 或编译中间文件。

`probe_integer.py` 在独立目录检查三个标准整数算子。每个模型先通过 ONNX 的完整检查，再单独调用 XH2 编译器。脚本区分前端明确不支持与其他编译错误，输出每个算子的日志。只有实际生成 HMM 后才能继续核对整数路径。

## 在板端执行

先从驱动的 Python 接口读取目标卡修订号，核实是否为 V2。若驱动未给出有效值，先运行不依赖 V2 的对照组。沿用项目的 TCIM Lite 运行环境，将 `CONV_DIR` 指向已复制的目录。

```bash
py=${M50_PYTHON:-$HOME/cv-v1.5.0/.venv/bin/python}
PYTHONPATH="$HOME/houmo-drv-xh2_v1.5.0/hal/export/python:${PYTHONPATH:-}" "$py" - <<'PY'
from postmo_smi import PostmoSmi
with PostmoSmi() as smi:
    for device in smi.devices():
        identity = smi.get_identity(device)
        print(identity.logic_id, identity.chip_revision)
PY
```

确认两张卡都符合要求后，按顺序在一张卡上运行一个测试，保留每轮原始时间。避免同时进行其他推理请求。

```bash
set -e
for dev in 0 1; do
    for name in xh2_conv xh2_conv_dense xh2_conv_int8; do
        for suffix in '' _no_load_store; do
            "$py" inference/bench_conv.py "$CONV_DIR/$name$suffix.hmm" --device "$dev" \
                >"card-$dev-$name$suffix.json"
        done
    done
done
```

板端脚本只依赖 NumPy 和 TCIM Lite。按厂商测试方法，一张卡启动 4 个进程，每个进程一条流。先独立预热，每个进程运行 1 次。再计时 3 轮，每轮 512 个样本，每进程 128 次异步提交，最后同步。每轮计时从屏障后最早的提交前时间开始，排除模型加载和输入上传。主指标计至进程退出，另给出计至最后一个进程完成设备同步的结果。使用单调时钟，报告逐轮吞吐的中位数。进程异常退出、缺失时间戳、校验失败或超时都会中止。与厂商 x86_64 示例相比，本脚本在各子进程中独立初始化设备并使用 spawn 启动，主机开销可能有差异。
