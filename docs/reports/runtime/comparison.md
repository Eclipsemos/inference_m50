# M4.8 两套用户态运行时的性能与稳定性

[文档首页](../../README.md) / [实验报告](../README.md) / 格式与运行时 · [当前运行方式](../../../inference/README.md)

测试于 2026-12-21 在 SatHex RK3588 的两张 LQ50-24GB 上完成。主机运行 Linux 5.10.198，使用 XH2A 驱动 1.5.0 和固件 1.4.3。每组对照都在同一张卡上串行执行。后摩组使用 TCIM Runtime Lite 的 Xh2HalBackend，自研组使用 Xh2Driver。两边共用项目的 QwenEngine、Python 3.10、NumPy 2.2.6、分词器、模型和 CPU 4–7。每次切换后端都启动新进程。主机 8081 和 K3s 服务保持在线。

## 计时方式

[对照程序](../../../inference/compare_runtime.py)采用默认解码方式，关闭 Astra 加速。分词和模型加载单独处理。每个进程用两个长度各预热一次，随后交替测短提示和超过 256 token 的长提示。每条固定生成 64 个 token，忽略提前停止标记。首 token 耗时从开始调用生成器到收到第一个 token，解码速度为后续 63 个 token 除以其用时。表中给出中位数。每个样本保存完整 token 序列的 SHA-256，并验证两后端逐请求的输出摘要和缓存命中长度。

| 模型和输入 | 后摩首 token ms | 自研首 token ms | 后摩 token/s | 自研 token/s | 解码变化 |
|---|---:|---:|---:|---:|---:|
| 0.8B，21 token | 97.64 | 78.91 | 51.34 | 54.42 | +6.0% |
| 0.8B，277 token | 136.70 | 128.92 | 51.58 | 54.07 | +4.8% |
| Intel 30B，23 token | 188.90 | 188.37 | 23.24 | 23.71 | +2.1% |
| Intel 30B，343 token | 483.27 | 480.70 | 23.14 | 23.35 | +0.9% |

[0.8B 原始记录](../../../conversion/baselines/m48/small.json)在卡 0 上按后摩、自研、自研、后摩执行，每种长度每个后端共 10 次。后摩两次加载用时 4.14 和 3.79 秒，自研分别为 7.79 和 3.45 秒。未清理系统页缓存，加载耗时包含磁盘读取和上传。

[Intel 30B 首轮记录](../../../conversion/baselines/m48/intel-first.json)使用卡 1 上的 Instruct 16K b1 适配包。输入 23 和 343 token，后摩分别为 23.33 和 23.12 token/s，自研为 23.59 和 23.20 token/s。首轮后摩加载 50.01 秒，自研加载 84.33 秒。该轮自研执行期间对旧 K3s 副本发起了额外推理，整卡可用显存下降 1,622,519,808 字节。读数包含其他进程分配，故保留该轮数据并在新副本预热后独立复测。

表中 30B 采用[预热服务后复测记录](../../../conversion/baselines/m48/intel-repeat.json)，每种长度每个后端 5 次。厂商组加载 44.87 秒，自研组加载 84.45 秒。两轮都是厂商在前、自研在后。解码差距较小，加载耗时是自研路径的主要短板。当前实验没有分离存储、映射和 DMA 的耗时，不能确定加载差异的来源。

## 稳定性检查

压力请求每条生成 16 个 token，交替执行短提示、相同短提示、长提示、相同长提示。每次从一种提示切换到另一种时要求缓存命中为零，重复时要求命中完整提示。每次记录 RSS 和整卡可用显存，比较第 4 次和最后一次同类请求，并检查进程退出后显存是否回到加载前。该测试覆盖连续请求、缓存切换和重复装卸，没有覆盖长时间满载或设备故障恢复。

每个后端在 0.8B 上完成 48 次压力请求，30B 首测和复测各 20 次。所有记录的输出摘要和缓存命中长度在后端间一致。各进程第 4 条与末条压力请求的 RSS 和空闲显存差值均为零。0.8B 四个进程和 30B 复测两个进程退出后，整卡空闲显存均回到初值，30B 复测为 22,720,204,800 字节。首轮 30B 的显存变化未复现。主机显存统计为整卡共享读数。

## 复测

在板端仓库根目录执行。为使对照条件一致，两边使用同一套带有厂商包的 Python 环境。自研组检查进程映射、模块和设备句柄。生产镜像不包含该厂商环境。

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD/inference/deps"
py="$HOME/cv-v1.5.0/.venv/bin/python"
small=/media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf
intel=/media/$USER/ssd/inference_m50/Intel-Instruct-2507-M50-adapted-16384.gguf
taskset -c 4-7 "$py" inference/compare_runtime.py "$small" --abba > small.json
taskset -c 4-7 "$py" inference/compare_runtime.py "$intel" --device 1 --rounds 5 --stress 20 > intel.json
```

## M4.9 服务换版

[部署步骤](../../../deploy/sathex/README.md)保留了现有模型、Service、资源限制和无前缀缓存设置。镜像从 126.6 MiB 减到 86.1 MiB。新镜像使用系统 NumPy 1.21.5，容器内只包含项目运行时代码及通用依赖。两个副本都通过了设备号和进程库检查。集群内只使用 0.8B 模型，30B 作为主机上的对照测试。

最终验收时，两个副本均为 Ready，重启次数均为 0。各直连两次，另经 Service 并发请求 100 次，普通和流式响应均为“北京”，104 次全部通过。两个进程的内存映射均无 TCIM 和 HAL，PID 1 的 IPU、分配器和传输设备号分别匹配主机物理卡 0、1。两副本运行相同的镜像 ID `sha256:71bed159f621251f7d439029f98cb1d26b36a3760a40fe34690c1342e27b4336`。节点上的 `/opt/sathex-k3s/m49/verification.log` 保存本次验收输出，原配置保存在 `/opt/sathex-k3s/m50-rollout.TZICiSLM/`。主机 8081 继续使用旧服务。

[换版前](../../../conversion/baselines/m49/before.json)和[换版后](../../../conversion/baselines/m49/after.json)都向 qwen ClusterIP 发起 4 条串行预热和 16 条正式流式请求，并发度 4，输入 21 token，输出 64 token，缓存命中 0。总吞吐和首 token 等待时间包含网络及排队。旧版和新版运行环境也有差异，这组数据反映整套服务的变化。

| K3s 服务 | 总吞吐 token/s | 平均首 token ms | 总耗时中位 ms | 最慢请求 ms |
|---|---:|---:|---:|---:|
| 旧镜像 0.8b-1 | 53.56 | 2521.97 | 3480.25 | 7080.48 |
| 新镜像 driver-m49-1 | 55.51 | 2483.75 | 3746.34 | 11587.91 |

这次短测吞吐提高约 3.6%，请求耗时中位数和最大值都有增加。样本不足以判断长期尾延迟。

同时直连两个新副本，每个副本 2 并发，预热 2 次后各测 8 次，输出仍固定为 64 token。[物理卡 0](../../../conversion/baselines/m49/pod0.json) 为 37.73 token/s，最慢 3.54 秒。[物理卡 1](../../../conversion/baselines/m49/pod1.json) 为 37.42 token/s，最慢 3.47 秒。未观察到单张卡持续偏慢。Service 请求的排队和分配情况仍需更多样本才能解释。

```bash
ip=$(sudo kubectl -n sathex-m50 get svc qwen -o jsonpath='{.spec.clusterIP}')
NO_PROXY='*' python3 inference/bench.py --url "http://$ip:8080/v1" --model qwen \
  --requests 16 --concurrency 4 --warmup 4 -n 64
```
