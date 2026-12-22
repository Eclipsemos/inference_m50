# 开发与回归检查

[项目首页](README.md) / [源码导读](docs/architecture.md) / 开发指南

从仓库根目录执行。`inference/` 包含运行时和 GGUF 入口，`conversion/` 包含两种编译流程、算子和验证工具。它们共享部分代码，请保留同级目录关系。厂商转换镜像依赖见[独立说明](docs/guides/vendor-build.md)。

## 本地检查

使用 Python 3.10 或更高版本。在 Windows PowerShell 中用 `.\.venv\Scripts\Activate.ps1` 激活虚拟环境。Linux 命令如下。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests
ruff check inference conversion tests deploy tools
python tools/check_docs.py
git diff --check
```

[开发依赖](requirements-dev.txt)包含推理依赖、MoE 测试所需的 requests 和 ONNX，以及 Ruff。`unittest` 默认覆盖解析、运行时选择、编译、布局、调度和实测数据一致性。未提供板端环境变量时，硬件和在线服务测试会跳过。这里的离线记录检查不会重新运行设备基准。

只修改一部分时，可先运行对应测试。例如预布局图的保存、重载和历史配对数据由以下命令检查。

```bash
python -m unittest discover -s tests -p 'test_qwen35_prepack.py'
```

## 实机验证

- **HTTP**。按[双卡服务说明](docs/guides/http.md#压测与回归)准备两个 0.8B 实例，别名 `qwen`，开启缓存。`M50_TEST_URL` 要包含 `/v1`。
- **设备运行时**。使用已验证的 2048 方阵 HMM，检查 `M50_TEST_DEVICE` 指向可用卡。生成和核验方法见[矩阵乘报告](docs/reports/hardware/tensor-engine.md)。
- **独立编译器**。按[同卡配对流程](docs/guides/compiler.md#核对输出与耗时)验证 token、词表和缓存。增加硬件调度时先在单卡核对小样本、保护区和显存释放，再扩大覆盖范围。

```bash
M50_TEST_URL=http://127.0.0.1:8081/v1 python tests/test_chat_api.py
M50_RUNTIME=driver M50_TEST_DEVICE=0 M50_TEST_MATMUL=/path/to/matmul_2048.hmm \
  python -m unittest discover -s tests -p 'test_runtime.py'
```

## 代码和文档放在哪里

| 改动 | 同步检查 |
|---|---|
| CLI 选项、模型和 HTTP 行为 | [运行指南](inference/README.md)、[模型清单](docs/guides/models.md)、[HTTP 示例](docs/guides/http.md) |
| 构建流程或独立模型接口 | [编译入口](conversion/README.md)和 [docs/guides](docs/guides) |
| 模块分工、数据格式、设备接口 | [架构页](docs/architecture.md)和相关测试 |
| 新实验 | 在 [docs/reports](docs/reports/README.md) 选主题，补入索引，并关联[原始记录](conversion/baselines/README.md)和复测命令 |

保持首页以选择入口和首次运行步骤为主。实验报告注明硬件、软件、模型、对照条件、统计口径和已知限制。历史报告保留原测量，新结果另存。`tools/check_docs.py` 在 Git 工作树中检查 Markdown 相对链接、大小写、标题锚点和从首页能否到达每篇文档，不访问外网。

本地构建输出可放在 `build/`。提交前核对 `git status --short` 和 `git diff --cached --check`。模型、分词器快照、SDK、设备镜像、签名下载链接和登录信息请留在仓库之外。
