# 独立编译与运行 Qwen3.5

[文档首页](../README.md) / [编译入口](../../conversion/README.md) / 独立编译器

这条路径从 Qwen3.5 原始 BF16 权重生成项目的 `.xh2` 文本程序包。编译使用 Python 和 NumPy，推理使用项目运行时和 M50 驱动。要用 `inference/run.sh` 部署 GGUF，请改看[后摩工具链](vendor-build.md)。

## 运行已有程序包

在已安装 XH2A 驱动的 Linux ARM64 主机上，从仓库根目录执行。使用与模型匹配的原始 `tokenizer.json`。如果只在 `inference/deps` 安装过分词器，先运行 `export PYTHONPATH="$PWD/inference/deps${PYTHONPATH:+:$PYTHONPATH}"`。也可以使用[首页的虚拟环境](../../README.md#在-m50-上生成第一条回答)。

```bash
export MODEL=/path/to/Qwen3.5-0.8B
export PACKAGE=/path/to/m10-08.xh2
export OPENBLAS_NUM_THREADS=1
python3 -m conversion.qwen35 run "$PACKAGE" "$MODEL/tokenizer.json" \
  'The capital of France is' --device 0 --count 3 --parallel-attention
```

从 M10 的 0.8B 包执行 `python3 -m conversion.qwen35_layout m10-08.xh2 -o m114-08.xh2`，可生成预先重排的 M11.4 包。将 `PACKAGE` 指向新包即可运行。

可用 `python3 -m conversion.qwen35_head m114-08.xh2 -o m124b-08.xh2` 生成可选的[混合精度词表包](../reports/qwen35/m11.md#m1114-混合精度词表)。该包会改变部分词元分数。

继续压缩输出投影时，直接从 M11.4 包生成 [M11.31](../reports/qwen35/m11.md#m1131-缩小混合精度词表)。在上面的 0.8B 模型目录和分词器环境下运行以下命令。这个版本在八步 CPU 参考上的最大 RMSE 为 0.02901，接近 0.03 的上限。

```bash
python3 -m conversion.qwen35_head m114-08.xh2 --compact -o m141-08.xh2
python3 -m conversion.qwen35 run m141-08.xh2 "$MODEL/tokenizer.json" \
  'The capital of France is' --device 0 --count 32 \
  --device-greedy --split-rms --te-controls --batched-history
```

在容量为 256 的单卡包上，可以从 M11.31 继续生成[校准词表包](../reports/qwen35/m11.md#m11105-保留首个词表分片的精度)。先在 M50 上采集校准数据，再用 NumPy 重排权重。已有同名输出时请另选文件名。以下命令使用[提前向量计算](../reports/qwen35/m11.md#m11108-提前使用向量注意力和历史加权)，从位置 8 开始使用向量注意力，从位置 14 开始使用向量历史加权。它会改变浮点舍入，切换时要重建会话。保留原切换点时将 `--early-vp` 换成 `--vp-update --vp-attention`。向量路径的已知限制见下文。

```bash
export M50_RUNTIME=driver
python3 -m conversion.calibrate_head m141-08.xh2 "$MODEL/tokenizer.json" -o m177cal.npy
python3 -m conversion.qwen35_calibrated m141-08.xh2 m177cal.npy --gptq --shards 7 -o m242-08.xh2
python3 -m conversion.qwen35 run m242-08.xh2 "$MODEL/tokenizer.json" \
  'The capital of France is' --device 0 --count 32 \
  --device-greedy --split-rms --te-controls --early-vp
```

复现 [M11.141](../reports/qwen35/m11.md#m11141-按词表分片调整-gptq-阻尼) 可复用上面的校准数据。`--shard-damp` 仅在启用 GPTQ 时生效，可为 `--shards` 选中的不同分片分别指定一次，范围为 (0, 1]。未指定的分片沿用 0.55。

```bash
OPENBLAS_NUM_THREADS=1 python3 -m conversion.qwen35_calibrated m141-08.xh2 m177cal.npy \
  --gptq --shards 5 6 7 --shard-damp 5 0.05 -o paired567-d005.xh2
python3 -m conversion.qwen35 run paired567-d005.xh2 "$MODEL/tokenizer.json" \
  'The capital of France is' --device 0 --count 32 \
  --device-greedy --split-rms --te-controls --early-vp --ring-conv
```

在上面的 0.8B 命令末尾加 `--two-rows` 可复现 [M11.184](../reports/qwen35/m11.md#m11184-两行累加扩展至前馈门控和上投影)。该实验开关也适用于 `conversion.serve_qwen35` 和 `conversion.compare_m50`。保留 `--split-rms --te-controls --early-vp --ring-conv --device-greedy`，使用原主干，省略配对主干权重选项。模型文件无需重建。它改变浮点累加顺序，长输出可能分叉，切换时请新建会话。

```bash
M50_RUNTIME=driver OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 -m conversion.compare_m50 \
  "$VENDOR_SERVER" "$VENDOR_GGUF" paired567-d005.xh2 --te-controls --ring-conv \
  --early-vp --split-rms --device-greedy --text --tokenizer "$MODEL/tokenizer.json" \
  --rounds 5 --tokens 32 --two-rows -o two-rows-stream.json
```

将上面命令的 `--two-rows` 换成 `--scaled-rows`，输出另存为 `scaled-rows-stream.json`，可复测 [M11.187](../reports/qwen35/m11.md#m11187-预填充和解码共用调整后的权重)。该选项也适用于 `conversion.qwen35 run` 和 `conversion.serve_qwen35`。加载时会额外处理 240 个投影的指数，预填充和解码共享变换后的权重，磁盘模型不变。不同设置的缓存不可混用。两个开关单独使用即可。

进一步改为 `--scaled-linear` 可启用 [M11.189](../reports/qwen35/m11.md#m11189-线性注意力共享缩放的单卡验收)，包含 `--scaled-rows` 的全部优化，再扩展到 18 个线性注意力层。保留示例中的 `--ring-conv` 和 `--te-controls`。两种共享缩放配置都要求原始 0.8B 主干，遇到无法精确调整的非零权重组会拒绝加载。两者对磁盘模型均只读，可去掉选项恢复原版。

在 `--scaled-linear` 下，加载时还会在 48 块前馈权重的原有空隙内保留一份副本。设备贪心解码在核对布局后，将两个 128 KiB 的读取合并为一次 256 KiB 读取。预填充和完整词表计算继续使用原地址。以下命令用相同权重分别测量两种读取方式，交替运行中英文提示，检查每轮生成 ID 和最终缓存摘要。若结果不符，工具会报出轮次及变化的状态。

```bash
M50_RUNTIME=driver OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 -m conversion.verify_decode_plans \
  paired567-d005.xh2 --compact-mlp --rounds 6 --tokens 144 -o compact-mlp.json
```

[M11.278](../reports/qwen35/m11.md#m11278-投影期间并行计算卷积历史项的整模验收) 在启用 `--scaled-linear` 的设备贪心解码中，利用投影期间空闲的线程预计算卷积历史项。只有四块投影与卷积位于同一段、历史输入与投影输出没有地址重叠且后续内积可提前计算时才启用。下面的命令比较原调度和新调度，第二条命令另外核对已有长测。使用相同模型包和 144 个输出才适合与该记录比较。

```bash
python -m conversion.verify_decode_plans paired567-d005.xh2 --overlap-history --rounds 4 --tokens 144 -o overlap.json
python -m conversion.compare_decode_rounds conversion/baselines/m432/long.jsonl overlap.json
```

启用 `--scaled-linear` 的单步设备选词会在确认前馈权重尾部连续后，让两个核轮流推迟下一块预读。下面的对照只改变权重搬运的发令时机。每组生成 144 个 token，固定代码起始地址并核对生成 ID 和末尾缓存。预填充与完整词表路径沿用原时序。

```bash
python -m conversion.verify_decode_plans paired567-d005.xh2 --alternate-reads --rounds 6 --tokens 144 -o reads.json
python -m conversion.compare_decode_rounds conversion/baselines/m432/long.jsonl reads.json
```

在同一独立包上可用 `--merge-vocab` 测试合并相邻词表分片的实验调度。它保留双核交替预读，只替换词表所在的最后一段，要求匹配六对分片。长测曾出现输出 ID 相同但缓存摘要不同，日常生成默认关闭。若任一对结果不同，首条命令报错退出，不生成成功记录。

```bash
M50_RUNTIME=driver OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 -m conversion.verify_decode_plans \
  paired567-d005.xh2 --merge-vocab --rounds 6 --tokens 144 -o merge-vocab.json
python3 -m conversion.compare_decode_rounds conversion/baselines/m432/long.jsonl merge-vocab.json
```

同一包可用[固定地址对照](../../conversion/verify_decode_plans.py)检查连续两对下投影的预读。`--pair-streams` 让第一组分别执行两对，第二组用双缓冲区。两组均使用相同的设备选词和分段边界，每对检查完整输出 ID 和缓存摘要。`starts` 记录每段内成功合并的起始下标。结果是直接解码时间，未包含 HTTP。测量见 [M11.172](../reports/qwen35/m11.md#m11172-双核下投影的双缓冲)。

```bash
M50_RUNTIME=driver OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 -m conversion.verify_decode_plans \
  paired567-d005.xh2 --pair-streams --rounds 4 --tokens 96 -o pair-streams.json
```

将上例的 `--pair-streams` 换成 `--packed-qk` 并指定新的输出文件，可以复测 [M11.177](../reports/qwen35/m11.md#m11177-卷积归一化时打包历史查询)。第一组在历史更新中打包 Q/K，第二组在循环卷积归一化时打包。对照要求全部 18 层匹配。常规设备选词会自动启用符合条件的层。

使用 `--local-residuals` 可以单独比较 [M11.179](../reports/qwen35/m11.md#m11179-在线程栈保留归一化输入) 的残差复用。第一组从全局内存读取，第二组在同一启动段内复用线程栈。输出中的 `starts` 按段列出归并算子的起始下标。

使用 `--local-values --rounds 4 --tokens 144` 可以复测 [M11.180](../reports/qwen35/m11.md#m11180-在线程栈传递卷积输出-v)。两组都在卷积中打包 Q/K 并保留局部残差。第二组另外在同段卷积与历史更新之间通过线程栈传递 V。该对照两组都关闭门控输入复用。

使用 `--local-gates --rounds 4 --tokens 144` 复测 [M11.181](../reports/qwen35/m11.md#m11181-在线程栈保留门控输入)。两组均启用 M11.180，第二组额外保留各线程计算的 64 个历史输出用于相邻门控。各对照选项互斥，请分别运行并使用不同输出文件。

三种主干权重转换器 `conversion.qwen35_paired_mlp`、`conversion.qwen35_paired_qkv` 和 `conversion.qwen35_combined` 都支持 `--damp`。它指定 GPTQ 阻尼系数，范围为 (0, 1]，默认 0.15。仅在离线生成权重时使用，运行时仍传入对应的 NPZ。请记录各文件使用的阻尼和模型来源，文件名与形状无法确认这些信息。下例复测[主干阻尼实验](../reports/qwen35/m11.md#m11156-配对主干的-gptq-阻尼)。三份校准数组已生成时可跳过采集。三组都调整到 1.0 的版本未通过原精度要求。

```bash
python3 -m conversion.calibrate_head m141-08.xh2 "$MODEL/tokenizer.json" --mlp -o m178cal.npy
python3 -m conversion.calibrate_head m141-08.xh2 "$MODEL/tokenizer.json" --qkv -o m188cal.npy
python3 -m conversion.calibrate_head m141-08.xh2 "$MODEL/tokenizer.json" --combined -o m189cal.npy
python3 -m conversion.qwen35_paired_mlp m141-08.xh2 m178cal.npy --damp 1 -o mlp-d1.npz
python3 -m conversion.qwen35_paired_qkv m141-08.xh2 m188cal.npy --damp 1 -o qkv-d1.npz
python3 -m conversion.qwen35_combined m141-08.xh2 m189cal.npy --damp 1 -o combined-d1.npz
```

[M11.182 压缩主干](../reports/qwen35/m11.md#m11182-压缩主干复用查询和残差)使用上述校准数据，将三条权重生成命令的 `--damp` 均改为 `0.15`，另存为 `m178weights.npz`、`m188qkv.npz` 和 `m189out.npz`。设备选词自动识别配对布局。该版本仍未通过原精度检查。将 `VENDOR_SERVER` 和 `VENDOR_GGUF` 指向官方服务程序和对应 0.8B 模型文件后执行以下命令。

```bash
M50_RUNTIME=driver OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 -m conversion.compare_m50 \
  "$VENDOR_SERVER" "$VENDOR_GGUF" paired567-d005.xh2 --te-controls --ring-conv \
  --early-vp --split-rms --device-greedy --text --tokenizer "$MODEL/tokenizer.json" \
  --rounds 5 --tokens 32 --paired-mlp m178weights.npz --paired-qkv m188qkv.npz \
  --combined m189out.npz -o paired-stream.json
```

[按层配对实验](../reports/qwen35/m11.md#m11152-分层压缩误差与投影选择)允许单独压缩线性注意力层的 Q/K 和 V/门控权重。层号从 0 开始，跳过全注意力层 3、7、11、15、19、23。校准数据仍需包含全部 18 个线性注意力层。省略 `--layers` 会生成全部 36 个权重块，与已有文件格式相同。显式选层的 NPZ 还保存一个 int32 的 `layers` 数组，加载时核对清单与权重键。请使用同一个检查点生成的校准数据和模型包。以下例子仅配对第 9 层。

```bash
python3 -m conversion.calibrate_head m141-08.xh2 "$MODEL/tokenizer.json" --qkv -o m188cal.npy
OPENBLAS_NUM_THREADS=1 python3 -m conversion.qwen35_paired_qkv m141-08.xh2 m188cal.npy --layers 9 -o q9.npz
python3 -m conversion.qwen35 run paired567-d005.xh2 "$MODEL/tokenizer.json" \
  'The capital of France is' --device 0 --count 32 --paired-qkv q9.npz \
  --device-greedy --split-rms --te-controls --early-vp --ring-conv
```

在 0.8B 单卡包上，`conversion.qwen35 run`、`conversion.serve_qwen35` 和 `conversion.compare_m50` 支持 `--ring-conv`。它会启用链接执行，在 18 层卷积中循环覆盖最旧的历史值，预填充和解码共用当前位置。历史张量大小不变，物理顺序不同。切换时请新建会话，不要跨布局恢复原始缓存。详见[卷积历史实测](../reports/qwen35/m11.md#m11125-循环更新卷积历史)。

0.8B 模型的链接执行默认将持久缓存分配在连续的设备内存中，每次重置都完整清零。若卡上无法分配这么大的连续空间，Python 接口可用 `TextModel(..., packed_cache=False)` 恢复逐张量分配。详见[首 token 对照](../reports/qwen35/m11.md#m11116-一次清零全部解码缓存)。

单卡可选用[校准前馈压缩](../reports/qwen35/m11.md#m1168-校准前馈门控与上投影)。仅限实验，八步 CPU 对照的最大 RMSE 为 0.06368，超过 0.03 门槛。请用同一个模型包完成校准、权重生成和推理。下例同时开启两项实验向量优化，曾有设备超时记录。

```bash
python3 -m conversion.calibrate_head m141-08.xh2 "$MODEL/tokenizer.json" --mlp -o m178cal.npy
python3 -m conversion.qwen35_paired_mlp m141-08.xh2 m178cal.npy -o m178weights.npz
python3 -m conversion.qwen35 run m141-08.xh2 "$MODEL/tokenizer.json" \
  'The capital of France is' --device 0 --count 3 --device-greedy --split-rms \
  --te-controls --vp-update --vp-attention --paired-mlp m178weights.npz
```

[批量计算历史内积](../reports/qwen35/m11.md#m1133-批量计算历史内积)可在单卡 `run` 或独立服务中用 `--batched-history` 启用。它包含 `--history`，会改变 FP32 舍入。M11.35 在此模式下自动[共享衰减系数](../reports/qwen35/m11.md#m1135-共享衰减系数与扩大历史更新列数)，无需重新编译模型。原型曾出现设备超时，默认关闭。保留原有计算顺序时，将示例中的 `--batched-history` 换成 `--history`。

在同一 0.8B 包上，改用 `--half-history` 可进一步[缩小线性注意力历史缓存](../reports/qwen35/m11.md#m1142-压缩线性注意力历史缓存)。该选项包含 `--batched-history`，将历史键和更新量存为 FP16，保持 FP32 累加。它可能改变生成结果，默认关闭，适用于单卡运行和独立服务。

在同一包和命令中也可用 `--vp-history` 代替 `--batched-history`，自动启用 FP16 历史，并用 M50 向量处理器计算历史内积。当前 Q、K 参与历史内积前会舍入为 FP16，当前 Q·K 仍用 FP32。容量需要是 16 的倍数，最大为 256。缓存布局有变化，切换选项时需重新建模并清空缓存。短请求的收益有限，原型曾触发驱动超时，默认关闭。详见 [M11.50 实测](../reports/qwen35/m11.md#m1150-并行计算当前内积)。

容量为 256 的同一单卡包还可用 `--vp-update`，自动包含 `--vp-history`。位置 28 起用向量处理器计算历史加权和，系数转为 FP16。切换时要重新加载并清空缓存。[M11.56 实测](../reports/qwen35/m11.md#m1156-向量化历史加权求和)中，192 token 请求提速约 11%，32 token 请求基本持平。中文长输出有变化，固定输入回放出现过驱动超时，该选项默认关闭。

[M11.57](../reports/qwen35/m11.md#m1157-向量化分组查询注意力) 增加 `--vp-attention`，在容量 256 的 0.8B 单卡包上从位置 24 起用向量处理器计算六层分组查询注意力。该选项自动启用 `--vp-history`，复现实测组合需显式加上 `--vp-update`。KV 缓存布局改变，切换时重新加载并清空缓存。测试中曾出现驱动超时和重复性检查失败，默认关闭。

[M11.59](../reports/qwen35/m11.md#m1159-跳过前馈投影的填充列) 在单位置链接执行时默认跳过符合条件的前馈投影填充列。已有包可直接使用。用 `TextModel(..., trim_mlp=False)` 恢复原调度，用 `conversion.projection_bytes --padded-mlp` 复核旧版权重请求量。

[M11.60](../reports/qwen35/m11.md#m1160-合并解码输入上传) 在链接图的设备选词路径中，把 token、位置和旋转位置编码合并成一次上传。传 `TextModel(..., packed_inputs=False)` 可恢复三次上传。完整词表和分块预填充沿用各自的输入流程。

[M11.61](../reports/qwen35/m11.md#m1161-按线程号直接跳转) 在开启分段读取权重的链接图上默认按线程号直接跳转到相应代码。传 `TextModel(..., indexed=False)` 恢复逐个判断线程号。

[M11.62](../reports/qwen35/m11.md#m1162-复用投影填充区) 在同一次分段投影内复用填充区。重新绑定时生效，权重和模型包格式不变。

对于 M10、M11.4、M11.14 和 M11.31 的 0.8B 包，在 `run` 或独立服务命令后增加 `--linked` 可试用[一次提交的解码图](../reports/qwen35/m11.md)。该选项包含并行注意力，单卡使用。与官方 GGUF 共卡时请注意报告中的加载顺序限制。

短提示可用 `--history` 自动启用链接解码和[增量历史](../reports/qwen35/m11.md#m118-短上下文增量历史)。此项限制编译容量不超过 256，浮点舍入会变，运行时间随当前位置增长。长请求请使用 `--linked`。

`--split-rms` 对 0.8B 的 48 处隐藏层归一化分段求和，自动启用链接解码。M11.109 起，匹配四块残差投影时，末层归一化也使用分段求和。此项改变浮点舍入，详见[分段归一化测试](../reports/qwen35/m11.md#m1116-分段归一化)。

`--te-controls` 在匹配的 0.8B 图中复用 QKV 的输入，让张量引擎计算线性注意力的衰减和门控投影。此选项自动启用链接解码。M11.14 包上实测增加约 34 MiB 显存，舍入和缓存数值有变化。详见[张量引擎控制投影](../reports/qwen35/m11.md#m1124-张量引擎控制投影)。

0.8B 的 `run` 和独立服务可加 `--device-greedy` 在设备上选词，只读回最终 ID。它自动启用链接解码，可与 `--history` 分开使用。详见[同包验证](../reports/qwen35/m11.md#m1110-设备侧贪心选词)。

`run` 使用给定文本直接续写，不套用聊天模板。受控样例的前三个输出解码为 ` Paris.\n`。这里使用逐位置预填充，下面的配对基准会使用分块预填充。只加载可信产物，包内含设备可执行代码。

## 从原始权重构建

准备 Python 3.10 或更高版本和 NumPy。输入目录需要 `config.json`、对应 `tokenizer.json` 和**恰好一份**未分片的 `*.safetensors`。编译器读取 `model.language_model.` 下的文本权重。输入版本和校验值见 [0.8B](../reports/qwen35/text-compiler.md#编译和执行) 与 [2B](../reports/qwen35/m7.md#m78-扩展至-qwen35-2b)。

以下示例从 M9 的高精度路径升级到 M10。每步写入新文件，保留中间包便于比较。编译主机需有足够空间同时存放原始权重、中间包和最终产物。2B 的窄行图、调度包和 M9 中间包合计约 22 GB。分开编译和推理时，只需将最终包及匹配的分词器送到板端。

### 0.8B

```bash
export MODEL=/path/to/Qwen3.5-0.8B
export PACKAGE=build/08/m10-08.xh2
mkdir -p build/08
python3 -m conversion.qwen35 compile "$MODEL" --narrow --capacity 256 -o build/08/narrow.xh2
python3 -m conversion.qwen35 optimize build/08/narrow.xh2 -o build/08/fast.xh2
python3 -m conversion.qwen35 schedule build/08/fast.xh2 -o build/08/m83.xh2
python3 -m conversion.qwen35_prepack build/08/m83.xh2 -o build/08/m9-08.xh2
python3 -m conversion.qwen35_tiles build/08/m9-08.xh2 -o "$PACKAGE"
```

### 2B

已发布的 2B 基线在 `compile --narrow` 后直接执行 `schedule`。保留这条顺序可与留档的 2,036 步图对照。

```bash
export MODEL=/path/to/Qwen3.5-2B
export PACKAGE=build/2b/m10-2b.xh2
mkdir -p build/2b
python3 -m conversion.qwen35 compile "$MODEL" --narrow --capacity 256 -o build/2b/narrow.xh2
python3 -m conversion.qwen35 schedule build/2b/narrow.xh2 -o build/2b/m83.xh2
python3 -m conversion.qwen35_prepack build/2b/m83.xh2 -o build/2b/m9-2b.xh2
python3 -m conversion.qwen35_tiles build/2b/m9-2b.xh2 -o "$PACKAGE"
```

| 步骤 | 改变了什么 |
|---|---|
| [compile --narrow](../../conversion/qwen35.py) | 将文本塔编译为带四行投影的融合图，同时启用张量引擎 |
| [optimize](../reports/qwen35/m7.md#m75-融合残差与门控) | 合并残差和门控，0.8B 的执行步骤从 1,152 降到 1,098 |
| [schedule](../../conversion/qwen35_schedule.py) | 对独立投影排序，提前合并词表分片，重新规划临时显存 |
| [prepack](../../conversion/qwen35_prepack.py) | 把已识别的窄行投影权重离线转换为 G32E8，运行时直接读取 |
| [tiles](../../conversion/qwen35_tiles.py) | 从 M9 包升级到 M10，裁剪行缓冲、预排片间交换并融合前馈层。已有 M9 包只需执行本步骤 |

`--compact` 是另一组低位宽实验。它与 `--narrow` 互斥，不能沿用上面的预布局流程。请先看[量化误差](../reports/qwen35/m8.md#m82-整模编译与精度筛选)。

## 独立 HTTP 服务

环境变量沿用上面选定的一组 `MODEL`、`PACKAGE`。使用融合窄行图，每卡一个实例。双卡改用 `--devices 0 1`。

```bash
python3 -m conversion.serve_qwen35 "$PACKAGE" "$MODEL/tokenizer.json" --devices 0 --port 18068
```

在另一终端先查模型 ID。示例使用 0.8B，2B 换成 `qwen3.5-2b-xh2`。

```bash
curl -fsS http://127.0.0.1:18068/v1/models
curl -fsS http://127.0.0.1:18068/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b-xh2","messages":[{"role":"user","content":"中国的首都是哪里？只回答城市名。"}],"max_tokens":3}'
```

服务绑定回环地址，`/v1/chat/completions` 只接受单条 user 消息，`/v1/completions` 可用 `prompt` 续写。仅支持 `temperature=0`、`n=1`、`stream=false`。总长度受编译时容量限制。早期独立服务的验证范围见[服务报告](../reports/qwen35/serving.md)，M9 和 M10 整模基准使用进程内调用。

## 核对输出与耗时

对 0.8B 的两个已编译包交替测试。测试会同时绑定两个实例，运行前请确认所选设备的可用显存。2B 对应换成 `build/2b` 目录里的两个包并使用 `--tokens 4`。

```bash
OPENBLAS_NUM_THREADS=1 python3 -m conversion.compare_schedule \
  build/08/m9-08.xh2 build/08/m10-08.xh2 --device 0 --tokens 6 -o build/08/paired.json
```

要独立检查精度，先在具备 PyTorch、Transformers、safetensors 和 tokenizers 的 CPU 环境生成参考，再将 NPZ 放到板端。版本与其他样例见 [CPU 对照步骤](../reports/qwen35/text-compiler.md#复测)。

```bash
python3 -m conversion.qwen35_reference "$MODEL" english.npz --prompt 'The capital of France is' --count 3
python3 -m conversion.verify_qwen35 "$PACKAGE" english.npz --device 0 --chunk-size 4 -o checked.json
```

常规检查要求每步贪心 token 相同、全词表余弦相似度 ≥ 0.9999、RMSE ≤ 0.03。`--teacher-forcing` 用于分析偏差。完整配对流程、样本及局限见 [M10 报告](../reports/qwen35/m10.md)。
