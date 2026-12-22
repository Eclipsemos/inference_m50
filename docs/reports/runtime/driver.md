# M4.7 独立 XH2A 用户态运行时

[文档首页](../../README.md) / [实验报告](../README.md) / 格式与运行时 · [当前运行方式](../../../inference/README.md)

本阶段把项目默认推理路径改为 `M50_RUNTIME=driver`。`inference/xh2_device.py` 只使用 Python 标准库、NumPy 和 Linux 的 `fcntl.ioctl`，直接访问 XH2A 1.5.0 内核驱动。它实现 DDR 分配与释放、主机和卡间传输、设备内复制、清零、IPU 分组创建、HMM 提交和同步。没有导入 `tcim_lite`、`pytcim`、`_m50_native`，也没有链接 TCIM、HAL 或 SDK 动态库。

`inference/xh2_runtime.py` 从 GGUF 的两个 HMM0 图读取内核 ELF、张量布局、工作区和去重权重段。它复用了项目已有的 HMM0 解析器和 HSCD/HMPM 描述格式，向预编译内核提交单图执行。权重按连续段分块上传，跨图共享段按设备地址表复用。KV arena、流、MTP、视觉投影器和 HTTP 双卡调度均沿用项目上层代码。

## 适用边界

运行仍需要 Linux aarch64、XH2A 内核驱动、匹配固件和可读写的 `/dev/xh2a_*` 节点。HMM 图是设备相关的预编译代码，项目没有重新编译 HMM，也没有移除内核驱动或固件依赖。当前已验收的图包括 Qwen3.5 0.8B、Qwen3 30B b4、Intel Instruct 30B b1、Qwen3.6 27B MTP 128K 和 Qwen3-VL 8B。

## 验收结果

测试机是 SatHex RK3588，Ubuntu 22.04.5，Linux 5.10.198，XH2A 驱动 V1.5.0，固件 V1.4.3。系统 Python 3.10.12 和 NumPy 1.21.5 在不含厂商模块的环境下运行。

| 项目 | 结果 |
| --- | --- |
| 0.8B 预填充 logits、32 token 和前缀缓存 | 与 `refs/vendor-small.json` 完全一致 |
| Intel Instruct 30B 预填充 logits、16 token、stock/fast/direct/overlap | 与 `refs/vendor-intel.json` 完全一致 |
| Qwen3.6 27B MTP 128K | 29 个候选接受 9 个，关闭 MTP 后 18 个 token 逐个一致 |
| Qwen3-VL 8B | 合成纯红图回答 `Red` |
| 双卡 0.8B HTTP 服务 | 两个实例、流式请求、共享块和前缀池测试通过 |
| XH2 卷积 int8 回归 | 输出 SHA-256 与已有基线一致，4 worker 约 42.01 TOPS |
| MatMul 与驱动生命周期测试 | 通过，包含失败清理、边界和异步错误排空 |

可用的独立验收命令如下。

```bash
export M50_RUNTIME=driver
python3 inference/check_runtime.py /media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf \
  --tokens 32 --reference conversion/baselines/m47/vendor-small.json
python3 inference/check_runtime.py /media/$USER/ssd/inference_m50/Intel-Instruct-2507-M50-adapted-16384.gguf \
  --device 1 --tokens 16 --reference conversion/baselines/m47/vendor-intel.json --managed-kv
python3 inference/check_mtp.py /media/$USER/ssd/*27b*mtp*128K*gguf \
  --device 1 --reference conversion/baselines/m47/driver-27.json
```

这些命令中的 `--reference` 只读取已保存的厂商结果，不会启动厂商运行时。要在本机重新生成厂商基线，去掉 `--reference` 并使用带 `tcim_lite` 的隔离环境。

## 仍保留的兼容入口

`M50_RUNTIME=vendor` 和 `M50_RUNTIME=native` 仍可用于历史对照。它们不是默认路径，仍需要后摩用户态组件。项目的直接后端目标是脱离这些组件运行，设备驱动和 HMM 预编译产物仍是必要条件。
