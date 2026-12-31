# SatHex 单卡视觉与语言测试

[实测结果](../../docs/reports/hardware/board.md) · [原始记录](../../conversion/baselines/board-20261225/)

在仓库根目录运行。下文使用 Linux Bash，文件名用变量表示。设 `SDK` 为与驱动匹配的 TCIM Lite 1.5.0 目录，`PY` 为安装其 Python 包、NumPy、OpenCV、tokenizers 和 pycocotools 的解释器。`RES`、`DET`、`SEG` 指向对应的单核 HMM。三者均为单张输入的静态 YUV420SP 模型。验证模型和来源后再执行，工作目录需可写。所有测试依次使用卡 0。

## 合成输入

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O2 -pthread -std=c++17 -I"$SDK/include" tools/board_bench/native.cpp \
  -L"$SDK/lib" -Wl,-rpath,"$SDK/lib" -ltcim_runtime_lite -o native
./native "$RES" "$DET" "$SEG" > cpp.jsonl
"$PY" tools/board_bench/native.py "$RES" "$DET" "$SEG" > native.jsonl
"$PY" tools/board_bench/native.py --pin --seconds 5 "$RES" "$DET" "$SEG" > pin.jsonl
```

每线程独立加载一个模块。输入只设一次，预热 10 次，在计时结束后读回。C++ 校验第一个输出的字节，Python 校验全部输出且检查有限值。两个程序随机数生成方式不同，校验值只能在各自的轮次间比较。`--pin` 让第 i 个线程使用 i 对 2 取余对应的核心。

## COCO 和本机 HTTP

按后摩示例 v1.5.0 的模型路径，使用 [检测 HMM](https://llmoss.houmoai.com/Dadao/models/xh2-v1.5.0/yolov8m/yolov8m_xh2_b1_1core_O2_v1.5.0.tar.xz)、[分割 HMM](https://llmoss.houmoai.com/Dadao/models/xh2-v1.5.0/yolov8m-seg/yolov8m-seg_xh2_b1_1core_O2_v1.5.0.tar.xz)、[检测 ONNX](https://llmoss.houmoai.com/Dadao/models/raw/onnx/yolov8m_640x640.onnx) 和 [分割 ONNX](https://llmoss.houmoai.com/Dadao/models/raw/onnx/yolov8m-seg.onnx)。文件版本见[校验清单](../../conversion/baselines/board-20261225/manifest.json)。

`ANN` 指向 [COCO](https://cocodataset.org/#download) 的 `instances_val2017.json`，`IMAGES` 指向对应的 val2017 目录，至少包含按 ID 升序的前 512 张原图，保留原始 12 位文件名。`OUT` 为新目录。评估时使用类别内 NMS，分数阈值 0.001，IoU 阈值 0.7，每图最多保留 100 个结果。原图等比居中补灰缩放到 640，板端输入全范围 NV12，CPU 输入原始 RGB 除以 255。CPU 对照同时包含输入格式转换和量化的影响。

```bash
"$PY" tools/board_bench/coco.py "$IMAGES" "$ANN" "$DET" bbox bbox.jsonl
"$PY" tools/board_bench/coco.py "$IMAGES" "$ANN" "$SEG" segm segm.jsonl
"$PY" tools/board_bench/online.py "$IMAGES" "$ANN" "$DET" "$OUT"
```

CPU 对照可在另一个主机执行，用安装了 ONNX Runtime、OpenCV、NumPy 和 pycocotools 的 Python，把上述前两条命令的 HMM 改成对应的 `.onnx`，输出路径改为 `cpu-box.jsonl` 和 `cpu-seg.jsonl`。

HTTP 客户端和服务端是同一台机器的两个进程。仅绑定回环随机端口。四个模型实例，最多 32 个处理线程，排队后检查连接是否仍有效。先逐图检查 AP，随后每次请求新建连接，发送内存中的原始 JPEG，接收并解析完整 JSON。客户端最多 32 个在途请求，按计划时隙发送，满额则跳过。每次 socket 操作超时 1 秒，完整请求耗时超过 1 秒也记超时。每档 60 秒，档间暂停 2 秒。P99 只含成功请求。`group_*_ms` 依次为排队、解码 JPEG、设置输入与执行和读回、预处理与后处理、剩余时间、客户端总时长。分位数按逐请求汇总后计算。

## 语言模型

[后摩 Qwen3-8B 8K](https://www.modelscope.cn/models/Houmo/xh2_qwen3_8b_8k) 使用 `qwen3_prefill.hmm`、`qwen3_decode.hmm` 和 `hmquant/quant_embedding.pt`。将三者和 [Qwen3-8B](https://www.modelscope.cn/models/Qwen/Qwen3-8B) 的 `tokenizer.json` 放入同一目录 `Q8`。需在 `/dev/shm` 预留 4.5 GB 保存两张图的临时拼接文件。只映射已知布局的 FP16 嵌入表，无需 PyTorch。`VL` 和 `PROJ` 使用 v1.3.0 Qwen3-VL-8B 32K GGUF 与配套 448×448 投影器。

```bash
export M50_RUNTIME=driver PYTHONPATH="$PWD/inference:$PYTHONPATH"
"$PY" tools/board_bench/language.py "$Q8" > text.jsonl
"$PY" tools/board_bench/language.py "$VL" --projector "$PROJ" \
  --image "$IMAGES/000000000285.jpg" > vl.jsonl
```

固定长度工况截取重复中文句子的 token ID，贪心生成，禁用前缀复用和提前结束。视觉模型固定长度工况只测语言部分。真实问答遇到结束标志停止。输入分词及最终文本解码在计时区间外。问答的总耗时含结束标志判断，TPOT 只计首个到最后一个可见 token 之间的时间。每个进程先用 256 入 12 出预热一次，再执行三轮。固定工况每次解码 255 步。

## YOLOv8m 端到端 C++ 服务

[实测报告](../../docs/reports/hardware/board.md#端到端复测)使用同一 Python 客户端、JPEG、检测阈值和精度评估方法。服务仅在本机回环地址上运行。需要 RK3588 类 ARM64 主机、libevent 2、libjpeg-turbo 及其开发头文件，编译环境与上文 TCIM Lite 相同。服务针对本次单核 YOLOv8m 检测 HMM，检查 640×640 NV12 输入及先分数后距离的两个 FP16 输出，分割模型不适用。

```bash
g++ -Wall -Wextra -O3 -std=c++17 -pthread -march=armv8.2-a+fp16 \
  -isystem "$SDK/include" tools/board_bench/detector.cpp \
  -L"$SDK/lib" -Wl,-rpath,"$SDK/lib" -ltcim_runtime_lite -ljpeg -levent -o detector
"$PY" tools/board_bench/end_to_end.py "$IMAGES" "$ANN" "$DET" cpp-run \
  --server ./detector --workers 4 --cpus 4-7 --spin-ms 200
"$PY" tools/board_bench/verify_http.py ./detector "$DET" "$IMAGES" cpp-run/concurrent.jsonl
```

`cpp-run` 需为新路径。`end_to_end.py` 在精度检查后按顺序执行四档，每档 60 秒。`--quick` 跳过 AP 检查，只适用于调试。`--spin-ms` 控制每个线程处理完请求后主动等待的最长毫秒数，缺省为 0。200 ms 会在连续负载时占用额外 CPU，测试结束后服务自动退出。没有更改系统调频策略。`verify_http.py` 独立启动相同服务，串行与八并发各发送 512 张 JPEG，第二遍切换顺序，逐图比较解析后的分类、分数、框坐标和顺序，忽略计时。

每个请求均重新解码 JPEG，直接使用 YCbCr 分量，缩放居中填充后生成 NV12。每个工作线程持有一个独立模型，运行后按设备行跨度读回两个张量。NEON 比较非负 FP16 分数，保留每个位置的最高分类。使用 0.001 分数阈值和 0.7 类别内 NMS，每图至多 100 个框。结果序列化为 JSON，再由 libevent 发送。客户端按完整响应计时，不复用连接。`stage_*_ms` 的顺序为接收请求体后的拷贝和排队、JPEG 解码、图像预处理、设置输入、同步运行、读回、后处理和检测项序列化。前端接收请求头和请求体、返回响应、客户端调度和 JSON 解析等均纳入端到端时间。

## P06 船舶检测

[精度与本地文件流水线](../../docs/reports/hardware/ship.md) · [汇总及校验值](../../conversion/baselines/board-20261229-p06/)

在仓库根目录操作。`D` 指向可写目录，`T` 指向工具目录，换机器后重新设置绝对路径。CPU 端用 Python 3.11、torch 2.8.0 CPU、torchvision 0.23、ultralytics 8.4.26、onnx 1.19.1、onnxruntime 1.31.0、pycocotools 2.0.11、NumPy 2.4.6、OpenCV 5.1 和 requests。`ship_data.py` 按固定版本取 687 张测试 BMP、32 张训练 BMP、标注和两类权重，验证文件名、尺寸、训练测试隔离及权重摘要。请遵守[数据源的使用条款](https://huggingface.co/datasets/mark000071/dual-swin-satellite-jscc/tree/e5893a0971cd86eef6ddbde2eb6a1b46b701a302)。

```bash
D="$PWD/build/p06"
T="$PWD/tools/board_bench"
A="$D/ShipImageNet_test_bnbox_level_0.json"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 YOLO_OFFLINE=true
python "$T/ship_data.py" "$D"
python "$T/ship_export.py" "$D/yolov12n_shiprs.pt" "$D/ship.onnx" --clip "$D/ship_clip.onnx"
# COCO_ONNX 指向上文后摩检测 ONNX
python "$T/ship.py" coco-onnx "$D/images" "$A" "$COCO_ONNX" "$D/coco-onnx.jsonl"
python "$T/ship.py" torch "$D/images" "$A" "$D/yolov12n_shiprs.pt" "$D/torch.jsonl"
python "$T/ship.py" onnx "$D/images" "$A" "$D/ship.onnx" "$D/onnx.jsonl"
python "$T/ship.py" clip-onnx "$D/images" "$A" "$D/ship_clip.onnx" "$D/clip-onnx.jsonl"
```

在 x86 开发镜像 Dadao XH2 v1.5.0 内，工作目录放入 `ship_clip.onnx`、`train/`、[ship.yml](ship.yml)。如容器 UID 未注册，先设置 `USER` 和 `LOGNAME`。运行下列命令。日志提示 `calib_num` 在此版本被忽略，实际只用 1 张。

```bash
hmatc quant -c ship.yml -t xh2
hmatc build -c ship.yml -t xh2
find output -name '*.hmm'
```

在 SatHex 上放置相同标注和原图，`DET` 指向后摩 YOLOv8m HMM，`SHIP` 指向上述单核 HMM。使用前述 TCIM Lite Python 环境。输出文件必须不存在。板端完成后将两份 JSONL 放回 CPU 端 `D` 目录，再执行最后一条评估命令。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4-7 "$PY" "$T/ship.py" coco-m50 "$D/images" "$A" "$DET" "$D/coco-m50.jsonl"
taskset -c 4-7 "$PY" "$T/ship.py" ship-m50 "$D/images" "$A" "$SHIP" "$D/ship-m50.jsonl"
python "$T/ship_eval.py" "$A" "$D/summary.json" "$D"/{coco-m50,coco-onnx,torch,onnx,clip-onnx,ship-m50}.jsonl
```

各文件依标注顺序每图一行，含文件摘要、耗时和原始检测框。评估器校验所有轮次输入一致。文件名前缀 `coco-` 触发通用模型分数门槛扫描，保持默认文件名以复核汇总。阈值扫描复用同一批预测。

板端每个模型共跑三轮，顺序为通用、专用、专用、通用、通用、专用。后两轮分别把输出名改为 `coco-m50-2.jsonl`、`ship-m50-2.jsonl` 与 `coco-m50-3.jsonl`、`ship-m50-3.jsonl`。集齐后在 CPU 端执行 `python "$T/ship_repeats.py" "$D" "$D/repeats.json"`。该步骤忽略计时字段，要求同一模型的输入、检测框、类别、顺序和分数逐图完全一致，再合并三轮延迟。

## 双卡带宽与 HTTP 负载

[测试报告](../../docs/reports/hardware/dual.md)和[逐轮记录](../../conversion/baselines/board-20261229-dual/)。在 SatHex 仓库根目录运行。使用上文的 `SDK`、`PY`、`IMAGES` 和 `DET`。先按上文重新编译 `native` 和 `detector`。驱动传输测试使用系统 Python 和 NumPy，HTTP 客户端使用装有 OpenCV 的解释器。保留默认调频策略。按顺序运行，避免不同测试争用同一张卡。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m tools.board_bench.fabric > fabric.jsonl
taskset -c 4-7 ./native --dual "$DET" > native.jsonl
run_dual_http() {
  "$PY" tools/board_bench/dual_http.py ./detector "$DET" "$IMAGES" "$@"
}
run_dual_http --seconds 12 > http.jsonl
run_dual_http --skip-check --devices 0 01 --seconds 12 --rounds 1 --rates 150 200 --spin-ms 200 > http-spin.jsonl
run_dual_http --skip-check --devices 01 --seconds 12 --rounds 1 --rates 150 200 --workers 8 > http-eight.jsonl
for n in 4 8; do
  run_dual_http --skip-check --devices 0 01 --seconds 12 --rounds 1 --rates 200 --workers "$n" > "http-200-$n.jsonl"
done
run_dual_http --devices 0 01 --seconds 60 --rounds 1 --rates 200 --workers 8 > http-long.jsonl
```

`detector MODEL WORKERS SPIN_MS [0|1|01]` 缺省使用卡 0。`01` 让线程按序交替绑定两张卡，从同一队列领取独立请求。返回值增加 `device` 字段。`dual_http.py` 在首轮对每种卡组合各检查 512 张图的串行和八并发结果，再按档位压测。`--skip-check` 仅用于同模型补测。每轮反转卡组合与负载顺序，`devices_used` 统计成功请求的执行卡。`sensor_median`、`sensor_max` 依次为 DMC 频率（Hz）、CPU 4 和 6 所在簇的频率（kHz）、SoC 温度（毫摄氏度），约每 250 ms 采一次。`server_cpu_s` 是服务进程在整个测试期间累计的 CPU 秒数，包含最后一批请求完成的时间。有效吞吐沿用 33 ms 内完成数除以计划持续秒数。

`fabric.py` 需要 Linux CPU 0、4–7 及双 M50。读取 PCIe 与调频 sysfs，使用现有 XH2 驱动接口。`gbps` 单位是十进制 GB/s，每次按有效载荷只计一次，双卡以最早开始到最后结束为分母。首尾记录含拓扑和剩余显存。主机和设备复制均对最终目标缓冲区逐字节校验，校验不计时。

## 双卡流水线与输出筛选

[实验报告](../../docs/reports/hardware/pipeline.md) · [原始数据](../../conversion/baselines/board-20261229-opt/)。沿用双卡测试的环境和 C++ 编译命令，重新编译 `detector`。`M50_ASYNC` 设为任意值时开启双缓冲，关闭请用 `unset`。`M50_PICK` 为可选的卡上分类筛选 HMM 绝对路径。两项默认关闭。双卡异步版使用 8 个模型实例，4 个生产线程和 8 个完成线程，CPU 亲和性仍为 4–7。

在 x86 Dadao 1.5.0 开发镜像中运行 `python /path/to/build_pick.py`，在当前目录生成 `pick.hmm`，复制到板上并命名为 `reduce.hmm`。若要复核慢速 TopK 对照，在另一个空目录加 `--topk` 单独生成。该图会占用额外 NPU 时间，高负载会导致超时。输入与 YOLOv8m 第一输出必须具有相同的数据类型、形状和字节跨度，启动时检查。控制机和板端均无需重启服务。

```bash
export PY DET IMAGES OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T="$PWD/tools/board_bench"
run_variant() {
  "$PY" "$T/dual_http.py" ./detector "$DET" "$IMAGES" \
    --devices 01 --workers 8 --rounds 1 --seconds 60 --rates 200
}
unset M50_PICK M50_ASYNC
run_variant > plain-full.jsonl
M50_ASYNC=1 run_variant > async-full.jsonl
M50_ASYNC=1 M50_PICK="$PWD/reduce.hmm" run_variant > both-full.jsonl
M50_PICK="$PWD/reduce.hmm" run_variant > reduce-full.jsonl
bash "$T/bench_variants.sh" > pairs.jsonl
g++ -O3 -std=c++17 -pthread -march=armv8.2-a+fp16 -isystem "$SDK/include" \
  "$T/input_bench.cpp" -L"$SDK/lib" -Wl,-rpath,"$SDK/lib" \
  -ltcim_runtime_lite -ljpeg -levent -o input_bench
taskset -c 4 ./input_bench "$DET" "$IMAGES" > input.jsonl
python3 "$T/verify_variants.py" conversion/baselines/board-20261229-opt
```

上面的命令为独立复测顺序。已提交的早期 `base-long` 与 `reduce-long` 使用 `--skip-check`。反向长测 `plain-reverse` 和 `async-reverse` 同样跳过重复精度检查。筛选精度检查单独保存在 12 秒短测 `reduce.jsonl` 中。`pick.jsonl` 和 `async.jsonl` 分别是 TopK 和异步加 ReduceMax 的 12 秒短测。`verify_variants.py` 用于核对提交的数据集，检查各组计数、设备分布、512 张图的检测摘要及配对顺序。

### RGA 单项实验

在可访问 `/dev/rga` 的普通账号下，使用 [Rockchip librga 固定版本](https://github.com/airockchip/librga/tree/2b32edcb97b601b25683e2941d888c8515da6d55) 的头文件和 ARM64 GNU/Linux 动态库。`RGA` 指向该仓库根目录，`PY` 安装了 OpenCV 和 NumPy。用先前的 COCO 子集，脚本只取排序最前的 16 张。

```bash
LIB="$RGA/libs/Linux/gcc-aarch64"
g++ -O3 -std=c++17 -fPIC -shared -I"$RGA/include" "$T/rga_resize.cpp" \
  -L"$LIB" -Wl,-rpath,"$LIB" -lrga -o scale.so
taskset -c 4 "$PY" "$T/rga_resize.py" "$IMAGES" | grep '^{' > rga.jsonl
```

`p50_ms` 和 `p99_ms` 依次为单线程 CPU、RGA 直接使用虚拟地址、RGA 预注册地址。导入和帧准备不计时，补边、缩放和同步等待计时。RGA 两种输出逐字节核对，另列与 CPU 的像素误差。

## P06 小船召回与切片

[完整数据](../../conversion/baselines/board-20261230-ship/recall.json) · [方法和局限](../../docs/reports/hardware/ship.md#小船召回与切片)

沿用上文 P06 的变量、单卡环境和 687 张图的 `ship-m50.jsonl`。检测器权重保持不变。前两条命令在 SatHex 板上执行，最后一条可在装有 pycocotools 的 CPU 环境运行。脚本逐图核对重新执行的整图预测和输入摘要。计时从读文件开始，到五次前向和框合并结束，排除摘要校验及写盘。

```bash
taskset -c 4-7 "$PY" "$T/ship_tiles.py" "$D/images" "$A" "$SHIP" "$D/ship-m50.jsonl" "$D/tiles-m50.jsonl"
taskset -c 4-7 "$PY" "$T/ship_tiles.py" --preserve "$D/images" "$A" "$SHIP" "$D/ship-m50.jsonl" "$D/preserve-m50.jsonl"
python "$T/ship_recall.py" "$A" "$D/recall.json" "$D"/{ship-m50,tiles-m50,preserve-m50}.jsonl
```
