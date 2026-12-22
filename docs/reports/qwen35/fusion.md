# M6.3 · Qwen3.5-0.8B 算子融合与分组执行

[文档首页](../../README.md) / [实验报告](../README.md) / Qwen3.5 · [当前编译步骤](../../guides/compiler.md)

在 [M6.2](tensor-engine.md) 的 G32E8 投影基础上，编译时使用 `--fused` 生成融合程序包。M6.1 和 M6.2 的编译选项、旧包和逐项执行方式仍然可用。当前版本只在独立命令行验证，8081 服务沿用原有模型。

## SatHex 双卡结果

[本轮记录](../../../conversion/baselines/m63/sathex.jsonl)沿用 [M6.2 的参考输入和顺序](../../../conversion/baselines/m62/sathex.jsonl)。两卡同时运行，各自加载一份完整模型，交叉执行中英文续写并重置状态，再运行 22 个输入 token 的中文问答。模型加载、分词和 CPU 比对不计时。两张卡的吞吐单独计算，表中未叠加卡间并发。

| 指标 | M6.2 | M6.3 |
|---|---:|---:|
| 中英文短输入，卡 0 的 6 步完整前向均值 | 1.902 秒 | 1.176 秒 |
| 中英文短输入，卡 1 的 6 步完整前向均值 | 1.957 秒 | 1.213 秒 |
| 两卡 12 步完整前向均值，含首 token 和 logits 回读 | 1.930 秒 | 1.194 秒 |
| 去掉首 token 的 8 步，步数除以累计耗时 | 0.524 token/s | 0.834 token/s |
| 每条短输入的前缀处理与 3 步生成，4 次平均 | 10.90 秒 | 6.77 秒 |
| 中文问答首 token，卡 0 / 卡 1 | 38.35 / 38.81 秒 | 24.56 / 24.30 秒 |
| 完整前向的内核启动次数 | 1,541 | 1,152 |
| 完整前向的同步执行组数 | 1,541 | 400 |
| 跳过输出头时的同步执行组数 | 1,279 | 368 |
| 每次完整前向调用张量引擎 | 458 | 458 |
| 激活复用区 | 70,705,152 字节 | 102,846,464 字节 |

短输入完整前向约快 **1.62 倍**，首 token 后的生成速度约快 **1.59 倍**。分组减少了创建、执行等待和销毁操作，每个内核仍需要一次启动调用。固定容量 256，逻辑常量 3,567,283,968 字节，持久状态 26,492,928 字节，均与上版相同。一次保留多个矩阵乘法结果使激活区增加约 30.7 MiB。

两张卡各生成 ` Paris.\n`、`哪个城市？` 和 `北京` 加对话结束标记。三条输入共 16 步贪心输出均与独立 CPU 参考一致，每步比较全部 248,320 个词表分数，最大 RMSE 小于 0.003254，最大绝对误差小于 0.016783，余弦相似度大于 0.99999946。两张卡测试前和模型释放后的可用显存均为 21,087,363,072 字节。卡 1 又做了[六条连续请求](../../../conversion/baselines/m63/repeat.jsonl)，18 步全部通过。样本较短，尚未验证长上下文质量和长期并发稳定性。

## 同卡对照

[对照脚本](../../../conversion/verify_fused.py)在卡 0 依次加载两个程序包。各预热一次，再逐项和分组各跑一次。每次清空缓存，按相同的英文输入顺序，在 5 个位置分别计算完整词表。下表与前面的生成基准采用不同计时方式。测试期间卡 1 也有独立任务，主机调度和频率变化会影响结果。

| 程序 | 每组上限 | 实际执行组数 | 每个位置平均耗时 |
|---|---:|---:|---:|
| M6.2 | 1 | 1,541 | 1.743 秒 |
| M6.2 | 8 | 1,004 | 1.711 秒 |
| M6.3 | 1 | 1,152 | 1.475 秒 |
| M6.3 | 8 | 400 | 1.226 秒 |

[四组记录](../../../conversion/baselines/m63/comparison.jsonl)中的完整 logits 字节流 SHA-256 相同。处理完第五个位置后，48 个持久张量按卷积历史、递推矩阵、K 和 V 四类分别计算摘要，四组结果也完全一致。和 M6.2 逐项执行相比，同卡对照的融合加分组版本约快 1.42 倍。

## 实现与运行边界

- [图编译](../../../conversion/qwen35.py)复用相同输入的激活打包结果，打包从 247 次降至 193 次。[投影](../../../conversion/qwen35_te.py)一次归并最多 8 个相邻输出块，直接写入拼接后的 FP32 结果，最终归一化和词表输出头从 262 步降到 143 步。
- [融合内核](../../../conversion/qwen35_fused.py)用 32 个硬件线程完成 QKV 分离、Q/K 归一化和 V 复制。普通 RMSNorm 沿行和输出列分配工作，同行线程按原有顺序各自求平方和。点运算并行化，深度卷积直接输出 SiLU 结果。[递推内核](../../../conversion/qwen35_kernels.py)将内循环展开 8 次，重新计算衰减值以省去中间矩阵写回。
- [执行器](../../../conversion/block.py)只将相邻、核数相同且执行引擎相同的任务编组。[运行时](../../../inference/xh2_runtime.py)保留每个任务的启动参数、代码和工作区直到同步完成。分组路径给整组分配约 8 秒的驱动超时预算。旧的逐项和重复执行路径沿用原来的每次超时设置。
- 早期每组上限 32、允许混合控制核与张量引擎的实验中，两张卡先后卡在驱动等待。确认没有在途服务请求后逐卡重置 IPU，原服务进程保留，实际对话测试通过。未确定硬件等待的唯一原因。最终图执行器限制为 1 至 8，并在执行引擎切换时拆组。以上成绩只使用最终配置。出现执行失败时不应从中途重放有状态的递推，可以用新进程加 `--group-size 1` 从原输入重新对照。

## 复测

按 [M6.2 说明](tensor-engine.md#复测)准备原始模型、`te.xh2` 和三个 NPZ 参考文件。编译和验收均可在 SatHex 上运行。使用可信的程序包及新的输出路径。

```bash
MODEL=/path/to/Qwen3.5-0.8B
python3 -m conversion.qwen35 compile "$MODEL" --fused --capacity 256 -o fused.xh2
python3 -m conversion.qwen35 run fused.xh2 "$MODEL/tokenizer.json" "The capital of France is" --device 0 --count 2

export OPENBLAS_NUM_THREADS=1
python3 -m conversion.verify_qwen35 fused.xh2 english.npz expected.npz chat62.npz --device 0 -o safe0.json &
p0=$!
python3 -m conversion.verify_qwen35 fused.xh2 expected.npz english.npz chat62.npz --device 1 -o safe1.json
wait "$p0"
python3 -m conversion.verify_fused te.xh2 fused.xh2 --device 0 -o comparison.jsonl
python3 -m conversion.verify_qwen35 fused.xh2 english.npz expected.npz english.npz expected.npz english.npz expected.npz --device 1 -o repeat.json
```

SatHex 实测包为 3,568,495,795 字节，SHA-256 为 `2d4fadd1f67adfe6ffd1c89d77ae9576d17a0ea54c433b89dab4d8b9b4e850e2`。仓库只存代码、测试和结果摘要。
