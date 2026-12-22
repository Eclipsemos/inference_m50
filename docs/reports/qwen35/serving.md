# M6.4 至 M6.9 · 独立文本推理

[文档首页](../../README.md) / [实验报告](../README.md) / Qwen3.5 · [当前编译步骤](../../guides/compiler.md)

本阶段使用 SatHex 两张独立的 M50、原始 Qwen3.5-0.8B 文本权重和自研运行时。按顺序验证小行数矩阵乘法、整模解码、分块预填充、前缀复用、独立 HTTP 接口和双卡连续请求。原有 8081 服务独立保留。

## M6.4 小行数矩阵乘法

[生成器](../../../conversion/build_te.py)支持 G32E8 物理块 2048、逻辑行数 1、4、8、16、32、64。单行可计算向量乘矩阵。M6.3 的解码一次用四行分别计算主值和残差组合。新调度只改变 128 个计算指令组的第 4 个操作数，保持输入转换、工作区、输出分配和数据搬运命令。只读逻辑行，物理填充区的结果没有定义。另一种缩短输出存储范围的试验导致卡 0 等待超时，驱动自动恢复后 8081 三项对话测试通过，已排除该改动。

[实测记录](../../../conversion/baselines/m64/sathex.jsonl)覆盖每张卡 9 种形状。整数输入与 CPU 精确对照，小数输入逐位对照 M5.4，反复执行后再次比对并检查全部输入、输出和工作区的前后保护区。每组热身 3 次，交替执行 31 次，计时包含提交与等待。4×2048 乘 2048×2048 的中位时间在卡 0 从 1.078 降至 0.881 毫秒，卡 1 从 1.086 降至 0.895 毫秒。该结果仅代表单次算子。

```bash
python3 -m conversion.build_te --narrow --shape 4 2048 2048 -o narrow.hmm
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_narrow --device 0
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_narrow --device 1
```

## M6.5 整模解码

[编译器](../../../conversion/qwen35.py)可用 `compile "$MODEL" --narrow -o narrow.xh2` 从原始权重编译，也可从 M6.3 的可信程序包升级。升级时逐一匹配已知投影代码，替换 458 处四行乘法，重新验证所有内存布局，继续使用原有权重与 48 个缓存。

```bash
python3 -m conversion.qwen35 specialize fused.xh2 -o narrow.xh2
export OPENBLAS_NUM_THREADS=1
python3 -m conversion.verify_qwen35 narrow.xh2 english.npz expected.npz chat62.npz --device 0 -o m65-0.json &
pid=$!
python3 -m conversion.verify_qwen35 narrow.xh2 expected.npz english.npz chat62.npz --device 1 -o m65-1.json
wait "$pid"
```

[双卡记录](../../../conversion/baselines/m65/sathex.jsonl)与 [M6.3](fusion.md) 采用相同输入及顺序。16 步贪心输出和每步对 CPU 的误差指标相同。短输入的 12 次完整前向平均从 1.194 降至 1.104 秒，去掉首 token 的 8 步从 0.834 提高到 0.915 token/s。22 个输入 token 的对话首 token 分别用时 23.29 和 23.73 秒。程序包仍为 3,568,495,795 字节。

## M6.6 分块预填充

[预填充调度](../../../conversion/qwen35_prefill.py)按层处理 4 个连续位置，每个位置的主值与残差占四行，合并为 16 行。每块的矩阵乘法从 1,344 次降到 336 次，卷积、递推和注意力按位置更新。共享只读内核和权重，预建参数表，每个位置独立复用临时张量槽位。尾部不足四个位置时逐个执行。沿用 M6.5 的验证命令并增加 `--chunk-size 4`，默认逐位置模式仍可用。

[最终双卡记录](../../../conversion/baselines/m66/sathex.jsonl)中，16 步输出及逐步误差指标与 M6.5 相同。22 token 对话的首 token 用时降至 16.52 和 16.48 秒，平均缩短约 30%。短输入去掉首 token 的 8 步为 0.888 token/s。首 token 统计不含加载和绑定，后者分别用时 10.76 和 14.25 秒。

早期逐个分配内核和临时张量的实现中，卡 0 在分组上限 8、4、1 和单卡试验均出现过驱动超时。另有一次卡 1 上两项验证重叠，其中一项超时，另一项被取消。驱动自动恢复。采用上述内存复用并避免同卡重叠后两卡并行通过整轮，尚未定位超时根因。

## M6.7 前缀复用

[前缀缓存](../../../conversion/qwen35_cache.py)以完整 token ID 序列匹配已保存的最长前缀，保留最后一个输入用于首步打分。每份快照在主机内存占用 26,492,928 字节，包含卷积、递推、K 和 V 共 48 个张量。每个模型独立持有，默认保留两份，按最近使用顺序淘汰，设为 0 可禁用。

```bash
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_prefix narrow.xh2 english.npz expected.npz --device 0 -o prefix0.json
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_prefix narrow.xh2 english.npz expected.npz --device 1 -o prefix1.json
```

[两张卡各自完成的验证](../../../conversion/baselines/m67/sathex.jsonl)覆盖首次、重复、延长、无关输入和淘汰后重算。重复请求复用 4 个位置，首 token 从 3.99 和 4.18 秒降至 1.06 和 1.24 秒。重复和延长请求的对应词表分数及最终四类状态摘要与重算逐字节一致。测量含快照传输，不含额外的校验读回。此前两卡在分组上限 4 时均出现驱动超时，改回默认上限 8 后卡 1 也有一次超时。表中只记录完成校验的轮次，不能用来估算稳定性。

## M6.8 独立 HTTP 服务

[本地服务](../../../conversion/serve_qwen35.py)使用自研编译产物、XH2 用户态运行时、M50 内核驱动和原始 tokenizer.json。运行环境为 Linux AArch64、Python 3.10、NumPy 和 tokenizers 0.22.2。仅绑定回环地址，使用可信模型文件。与 8081 原有服务分开运行。重新编译可在并行标量内核发送完成事件前增加一次同步。预填充也能识别旧版投影内核，旧包的逐 token 内核仍保留旧代码。

```bash
python3 -m conversion.qwen35 compile "$MODEL" --narrow -o guarded.xh2
python3 -m conversion.serve_qwen35 guarded.xh2 "$MODEL/tokenizer.json" --devices 0 --port 18068
```

```bash
curl -s http://127.0.0.1:18068/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b-xh2","messages":[{"role":"user","content":"中国的首都是哪里？只回答城市名。"}],"max_tokens":3}'
```

支持 `/health`、`/v1/models`、`/v1/completions` 的字符串 prompt 和 `/v1/chat/completions` 的单轮用户文本。限定贪心、非流式、单条结果，默认最多生成 16 token，验证包上下文容量为 256。响应的 xh2 字段包含卡号、缓存命中长度、生成 ID 和引擎耗时。每张卡独占执行一次请求，优先分配已保存最长前缀的空闲卡。无空闲卡返回 503。计算异常返回 500 并停用对应卡，需要检查驱动状态后重启该服务。缓存限单机可信环境使用，可用 `--entries 0` 关闭。

早期卡 0 的对话请求出现驱动超时并返回 500。增加同步并重新编译后，[逐卡 HTTP 验证](../../../conversion/baselines/m68/sathex.jsonl)均通过，英文续写和两次中文问答的输出 ID 均与 CPU 样本一致。中文首 token 从 16.65 和 16.91 秒降至重复请求的 1.44 和 1.46 秒。服务用时不含装载、HTTP 处理和分词。验证命令为 `python3 -m conversion.verify_service guarded.xh2 tokenizer.json --device 0 -o service0.json`，另一张卡改用 1 和独立输出文件。临时端口在测试结束时关闭。

## M6.9 双卡连续请求

同一服务的每张卡各驻留一份模型，各自维护前缀缓存。每个请求独占一张卡，单条序列的容量和速度仍受单卡限制。启动时使用 M6.8 新编译的程序包。

```bash
python3 -m conversion.serve_qwen35 guarded.xh2 tokenizer.json --devices 0 1 --port 18068
```

[双卡测试](../../../conversion/verify_dual.py)自行启动临时服务。先停止上述手工启动的实例，避免同卡竞争。原有 8081 无需停止。

```bash
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_dual guarded.xh2 tokenizer.json --rounds 4 -o dual.json
```

[实测明细](../../../conversion/baselines/m69/sathex.jsonl)中，4 轮共 8 对并发请求，每对各占用卡 0 和卡 1。每轮先英文续写再中文问答。第一轮两卡都未命中缓存，后三轮各自复用 4 和 21 个位置。16 次请求全部返回预期文本和 ID，每轮结束后健康检查均保留两张卡。首轮两条中文问答共用 19.60 秒，后续三对各用 2.99、2.86 和 2.83 秒。

整个请求阶段耗时 46.76 秒，生成 40 个 token（含 8 个结束符），合计 0.855 token/s。仅计后 6 对缓存命中的 HTTP 请求，合计 1.518 token/s。这两个数包含预填充和 HTTP 开销，排除了模型装载。每卡可用显存从 21,087,363,072 字节降到 16,513,114,112 字节，退出后均恢复到初始值。

另用最终同步版本的程序包执行 M6.6 的同一组[完整词表对照](../../../conversion/baselines/m69/scores.jsonl)。16 步的贪心 token、RMSE、峰值误差和余弦相似度与 M6.6 一致。短输入去掉首 token 后的 8 步为 0.885 token/s，中文对话首 token 分别用时 16.78 和 16.50 秒。同步改动后，本轮逐卡 HTTP 测试、双卡并发和词表对照期间均未观察到新的驱动超时。当前证据只覆盖短样本和有限轮次，无法确认早期超时已根治，长时间运行和长上下文仍待验证。
