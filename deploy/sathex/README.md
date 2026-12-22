# SatHex 双 M50 的 K3s 部署

[文档首页](../../docs/README.md) / [GGUF 服务](../../docs/guides/http.md) / K3s 部署

这套配置面向 SatHex RK3588 上已有的 K3s、Docker 和 `sathex.io/m50` 设备插件。节点为 Ubuntu 22.04 arm64，已安装 XH2A 驱动 1.5.0、系统 Python 3.10 和 NumPy 1.21.5。设备插件分配物理卡 0、1，在各自容器内均映射为本地卡 0。请确认模型路径、节点名和用户组与 [m50.yaml](m50.yaml) 一致。镜像只提供 0.8B 文本服务，模型由主机只读挂载。

## 离线构建

从仓库根目录执行。准备好 arm64 版 tokenizers 0.22.2，解包到 `inference/deps/tokenizers`。脚本从节点的系统 Python、系统 NumPy、分词器和仓库 Python 文件构造独立根文件系统。只打包所需的系统动态库，不复制旧容器、SDK、TCIM、HAL 或 C++ 扩展。构建完成后会在无网络、只读容器中验证导入并导入 K3s 的 containerd。每次重建使用新标签，避免本地缓存复用旧镜像。

```bash
sudo kubectl get node sathex-rk3588 -o jsonpath='{.status.allocatable}'
sudo bash deploy/sathex/build.sh inference sathex-m50:driver-m49-1
```

## 发布与检查

已有的 `sathex-m50/m50` StatefulSet 使用以下命令升级。脚本在 `/opt/sathex-k3s/m50-rollout.*` 保存旧镜像名和 StatefulSet 快照。它先将 partition 设为 1，仅替换 m50-1。该副本通过设备映射、动态库、普通对话和流式对话检查后才替换 m50-0。发布期间保留一个就绪副本，单个旧副本上的在途请求可能中断。验收失败时脚本尝试回滚镜像。

```bash
image=docker.io/library/sathex-m50:driver-m49-1
sudo bash deploy/sathex/rollout.sh "$image"
sudo python3 deploy/sathex/verify.py "$image" --requests 100
```

首次部署到已装好设备插件的空集群时，可用 `sudo kubectl apply -f deploy/sathex/m50.yaml` 创建命名空间、服务和 StatefulSet，等待两个副本就绪后执行上述 verify 命令。现有集群升级用 rollout 脚本。手动回退到本次升级前的镜像可执行以下命令。

```bash
sudo kubectl -n sathex-m50 patch sts m50 --type=strategic -p \
  '{"spec":{"updateStrategy":{"rollingUpdate":{"partition":0}},"template":{"spec":{"containers":[{"name":"qwen","image":"docker.io/library/sathex-m50:0.8b-1"}]}}}}'
sudo kubectl -n sathex-m50 rollout status sts/m50 --timeout=180s
```

## 服务边界

集群内请求地址为 `http://qwen.sathex-m50.svc.cluster.local:8080/v1/chat/completions`，模型名为 `qwen`。保留现有两个独立模型实例、每副本一张卡和 `--no-cache` 行为。单个副本使用 UID 1001、只读根目录和默认 seccomp，禁用提权和服务账号令牌挂载。容器启动时固定使用 driver 后端。两个响应都可能带有 `X-M50-Device: 0`，核对物理分配请使用 verify 脚本。该脚本将 PID 1 打开的三类设备号与主机对应节点逐一比对，并检查进程映射、就绪条件、镜像和重启次数。

独立的主机 8081 服务不在此 StatefulSet 中。上线和回退都不改变它。
