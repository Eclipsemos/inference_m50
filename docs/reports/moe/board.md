# M3.4 · Qwen3-30B-A3B 2507 单卡实测

[文档首页](../../README.md) / [实验报告](../README.md) / 30B 与量化

在同一张 M50 上，单请求生成 256 个 token，Intel Instruct 适配包的解码速度是后摩官方包的 **1.95 倍**。适配包每个输出 token 约省 47 毫秒，预填充则更慢。短提示、长回答优先考虑适配包。对长文只提取几个字时，要同时看预填充和解码的总耗时。

## 对照范围

- 官方包为 `HiModel-Qwen3_2507-30b_a3b-p256-16K-b4-2core-1d-xh2-v1.4.0-20260527184720.gguf`，16.25 GiB。模板和生成配置与 Instruct 匹配，无法确认原始权重完全相同。
- `Intel-Instruct-2507-M50-adapted-16384.gguf` 为 [Intel Instruct 混合 INT4/INT8 的 48 层适配包](export.md)，16.78 GiB。XH2 v1.5.0，b1。转换时约 0.936% 的量化整数码发生截断，门控和输出头也转为 W8。
- 两个部署包的编译批次、工具链版本、权重处理都存在差异。此次只测单请求，无法分离各因素对速度的贡献，也不能推断 b4 多并发吞吐量。Intel Thinking 和 Qwen Thinking BF16 未参加本次测试。

## 环境与计时

RK3588，LQ50-24GB 卡 0，双核 1300 MHz，驱动 V1.5.0，固件 V1.4.3。两个模型依次使用同一 HLIELLama 的 llama-server，服务指纹 `b6043-4a485c527`，16,384 上下文，单槽。已有双卡 8081 服务保持常驻，独立测试只访问本机 18084 的推理接口。

请求使用温度 0、非流式、`cache_prompt=false`。启动日志分别显示官方包 `thinking = 0` 和适配包 `thinking = 1`。用 `/apply-template` 和 `/tokenize` 验证了[卫星通信请求](../../../conversion/baselines/qwen30b-m50/official/run0/request-meta.json)，两个模板渲染文本与全部 29 个 token ID 一致，均未插入思考标签。每版预热 1 轮，再取 5 轮中位数，全部 29 输入、256 输出、缓存命中为零。各包内部五轮输出文本哈希一致，两包之间不同。

| 指标 | 后摩官方 b4 | Intel 适配 b1 | 适配版相对变化 |
|---|---:|---:|---:|
| 预填充 | 191.11 ms | 206.87 ms | +8.24% |
| 解码 | 10.31 token/s | 20.11 token/s | +95.12% |
| 解码每 token 耗时 | 97.01 ms | 49.72 ms | −48.75% |
| 服务端合计 | 25.02 s | 12.93 s | −48.31% |
| 含预填充的输出吞吐量 | 10.23 token/s | 19.79 token/s | +93.44% |
| 本机 HTTP 请求耗时 | 25.05 s | 13.01 s | −48.08% |

服务端合计为每轮 `prompt_ms + predicted_ms`，解码吞吐按 `predicted_n / predicted_ms × 1000` 计算。预填充计时不能用于推断客户端流式首字延迟。两次加载时的磁盘缓存和传输条件不同，不比较冷启动耗时。

| 解码 token/s | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
|---|---:|---:|---:|---:|---:|
| 官方 | 10.278 | 10.291 | 10.308 | 10.318 | 10.399 |
| 适配 | 20.133 | 19.967 | 20.116 | 20.113 | 20.020 |

两版加载前卡 0 都有 22,274.3 MiB 可用。用 `hm_smi -a` 轮询，五轮内分别取得 87 和 45 个样本。可用 DDR 最小值分别为 3,188.40 和 4,933.96 MiB，按差值估算额外占用 **18.64 和 16.93 GiB**，适配包约省 1.70 GiB。卡 0 平均板功率分别为 7.73 和 8.67 W，包含板卡常驻消耗。卡 1 的利用率采样均为 0。两次退出后可用 DDR 均恢复到加载前水平。采样可能遗漏瞬时峰值。

## 长文检索

在重复中文材料约三分之一处放入一个六位编号，每档只替换编号，要求只返回数字。每档三次，均无缓存命中，计时为服务端中位数。官方包在传输期间的初测已排除，表格采用传输结束后的复测。

| 输入 token | 官方预填充 | 适配预填充 | 官方合计 | 适配合计 | 官方 / 适配命中 |
|---:|---:|---:|---:|---:|---:|
| 995 | 1.004 s | 1.091 s | 1.611 s | 1.408 s | 3/3、3/3 |
| 3,947 | 4.136 s | 4.487 s | 4.806 s | 4.838 s | 3/3、3/3 |
| 15,323 | 20.869 s | 22.443 s | 21.543 s | 22.814 s | 3/3、3/3 |

每次只生成 7 个 token。15,323 token 场景中，适配包解码省下的时间不足以抵消预填充开销，合计慢约 1.27 秒。不同任务不能直接套用短提示的加速比。

## 输出抽查

两版都回答了 Paris。算术题在 24 token 上限下均被截断，放宽后均算出 1008，但都附带了算式，未遵循只给数字的要求。两版在 512 token 上限内写完了斐波那契函数，未执行生成代码。这些抽查及重复模板检索无法评估通用准确率或量化质量损失。

## 项目引擎验证

项目的 Python 引擎已支持适配包图名 `qwen3_30b_a3b_decode`。关闭厂商测试服务后，直接使用 TCIM 在卡 0 加载同一适配包。预填充块长 256，解码块长 1。使用相同的 29 个输入 token 贪心生成，首选为“一”（14777）。首个位置的前十候选与 [CPU 端适配权重参考](../../../conversion/baselines/qwen30b-20261207/instruct-weight-check.json)集合一致，顺序不同。生成 256 个 token 后的文本与厂商服务适配包第 1 轮完全相同。

重复短提示，第一次建立缓存，第二次复用 29 个输入 token，两次生成的前 32 个 token 都与关闭缓存时一致。各档长文另测第一个编号，三次均返回 785143。以上为独立功能检查，未计入厂商服务的性能表。

## 复算与复测

[汇总与检索明细](../../../conversion/baselines/qwen30b-m50/summary.json)保留模板、输入 ID、简单问答、计时和采样摘要。`official/run*` 与 `adapted/run*` 中是短提示逐轮请求参数与响应摘录。在仓库根目录运行以下 Bash 命令即可离线复算。

```bash
D=conversion/baselines/qwen30b-m50
python inference/compare_30b.py --baseline "$D"/official/run? --candidate "$D"/adapted/run?
```

在板端将 `GGUF` 设为对应模型的绝对路径，分别启动两个包，上一实例退出后再启动下一实例。在厂商 HLIELLama 目录执行。

```bash
export LLAMA_ENABLE_LAZY_MODE=1
export LD_LIBRARY_PATH="$PWD/lib:$PWD/bin:${LD_LIBRARY_PATH:-}"
bin/llama-server -m "$GGUF" --port 18084 --host 127.0.0.1 --device 0 --parallel 1 --cache-ram 0
```

另开终端在仓库根目录执行。将 `NAME` 设为 `/v1/models` 返回的模型 ID，`OUT` 设为该包独立的空目录。记录板端内存时，分别在启动前、请求期间和服务退出后执行 `hm_smi -a`。

```bash
URL=http://127.0.0.1:18084/v1
D=conversion/baselines/qwen30b-m50
python3 inference/retrieve_30b.py --url "$URL" --model "$NAME"
python3 inference/compare_30b.py --baseline "$D"/official/run? \
    --url "$URL" --model "$NAME" --save "$OUT/warmup" --runs 1
python3 inference/compare_30b.py --baseline "$D"/official/run? \
    --url "$URL" --model "$NAME" --save "$OUT/measured" --runs 5
```
