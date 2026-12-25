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
