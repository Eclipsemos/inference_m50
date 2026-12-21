# M6.4 至 M6.9 · 独立文本推理

本阶段使用 SatHex 两张独立的 M50、原始 Qwen3.5-0.8B 文本权重和自研运行时。按顺序验证小行数矩阵乘法、整模解码、分块预填充、前缀复用、独立 HTTP 接口和双卡连续请求。原有 8081 服务独立保留。

## M6.4 小行数矩阵乘法

[生成器](build_te.py)支持 G32E8 物理块 2048、逻辑行数 1、4、8、16、32、64。单行可计算向量乘矩阵。M6.3 的解码一次用四行分别计算主值和残差组合。新调度只改变 128 个计算指令组的第 4 个操作数，保持输入转换、工作区、输出分配和数据搬运命令。只读逻辑行，物理填充区的结果没有定义。另一种缩短输出存储范围的试验导致卡 0 等待超时，驱动自动恢复后 8081 三项对话测试通过，已排除该改动。

[实测记录](baselines/m64/sathex.jsonl)覆盖每张卡 9 种形状。整数输入与 CPU 精确对照，小数输入逐位对照 M5.4，反复执行后再次比对并检查全部输入、输出和工作区的前后保护区。每组热身 3 次，交替执行 31 次，计时包含提交与等待。4×2048 乘 2048×2048 的中位时间在卡 0 从 1.078 降至 0.881 毫秒，卡 1 从 1.086 降至 0.895 毫秒。该结果仅代表单次算子。

```bash
python3 -m conversion.build_te --narrow --shape 4 2048 2048 -o narrow.hmm
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_narrow --device 0
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_narrow --device 1
```

## M6.5 整模解码

[编译器](qwen35.py)可用 `compile "$MODEL" --narrow -o narrow.xh2` 从原始权重编译，也可从 M6.3 的可信程序包升级。升级时逐一匹配已知投影代码，替换 458 处四行乘法，重新验证所有内存布局，继续使用原有权重与 48 个缓存。

```bash
python3 -m conversion.qwen35 specialize fused.xh2 -o narrow.xh2
export OPENBLAS_NUM_THREADS=1
python3 -m conversion.verify_qwen35 narrow.xh2 english.npz expected.npz chat62.npz --device 0 -o m65-0.json &
pid=$!
python3 -m conversion.verify_qwen35 narrow.xh2 expected.npz english.npz chat62.npz --device 1 -o m65-1.json
wait "$pid"
```

[双卡记录](baselines/m65/sathex.jsonl)与 [M6.3](qwen35_fused.md) 采用相同输入及顺序。16 步贪心输出和每步对 CPU 的误差指标相同。短输入的 12 次完整前向平均从 1.194 降至 1.104 秒，去掉首 token 的 8 步从 0.834 提高到 0.915 token/s。22 个输入 token 的对话首 token 分别用时 23.29 和 23.73 秒。程序包仍为 3,568,495,795 字节。

## M6.6 分块预填充

[预填充调度](qwen35_prefill.py)按层处理 4 个连续位置，每个位置的主值与残差占四行，合并为 16 行。每块的矩阵乘法从 1,344 次降到 336 次，卷积、递推和注意力按位置更新。共享只读内核和权重，预建参数表，每个位置独立复用临时张量槽位。尾部不足四个位置时逐个执行。沿用 M6.5 的验证命令并增加 `--chunk-size 4`，默认逐位置模式仍可用。

[最终双卡记录](baselines/m66/sathex.jsonl)中，16 步输出及逐步误差指标与 M6.5 相同。22 token 对话的首 token 用时降至 16.52 和 16.48 秒，平均缩短约 30%。短输入去掉首 token 的 8 步为 0.888 token/s。首 token 统计不含加载和绑定，后者分别用时 10.76 和 14.25 秒。

早期逐个分配内核和临时张量的实现中，卡 0 在分组上限 8、4、1 和单卡试验均出现过驱动超时。另有一次卡 1 上两项验证重叠，其中一项超时，另一项被取消。驱动自动恢复。采用上述内存复用并避免同卡重叠后两卡并行通过整轮，尚未定位超时根因。

## M6.7 前缀复用

[前缀缓存](qwen35_cache.py)以完整 token ID 序列匹配已保存的最长前缀，保留最后一个输入用于首步打分。每份快照在主机内存占用 26,492,928 字节，包含卷积、递推、K 和 V 共 48 个张量。每个模型独立持有，默认保留两份，按最近使用顺序淘汰，设为 0 可禁用。

```bash
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_prefix narrow.xh2 english.npz expected.npz --device 0 -o prefix0.json
OPENBLAS_NUM_THREADS=1 python3 -m conversion.verify_prefix narrow.xh2 english.npz expected.npz --device 1 -o prefix1.json
```

[两张卡各自完成的验证](baselines/m67/sathex.jsonl)覆盖首次、重复、延长、无关输入和淘汰后重算。重复请求复用 4 个位置，首 token 从 3.99 和 4.18 秒降至 1.06 和 1.24 秒。重复和延长请求的对应词表分数及最终四类状态摘要与重算逐字节一致。测量含快照传输，不含额外的校验读回。此前两卡在分组上限 4 时均出现驱动超时，改回默认上限 8 后卡 1 也有一次超时。表中只记录完成校验的轮次，不能用来估算稳定性。
