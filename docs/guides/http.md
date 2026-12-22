# GGUF 常驻服务与双卡并发

[文档首页](../README.md) / [运行指南](../../inference/README.md) / HTTP

先按运行指南设置 `M50_MODEL` 并验证一次单卡生成。以下示例使用两张都能装下完整模型的卡。单卡将 `--device 0,1` 改成 `--device 0`。已有服务时先做健康检查，避免重复加载。`.xh2` 用户请看[独立服务](compiler.md#独立-http-服务)。

## 启动与检查

```bash
./inference/run.sh --serve --device 0,1 --alias qwen --port 8081
```

默认绑定 `127.0.0.1`。等待所有实例加载完毕，在另一终端检查服务和模型别名。前台按 Ctrl+C 退出。该服务没有内置鉴权，请限制访问范围。

```bash
curl -fsS http://127.0.0.1:8081/health
curl -fsS http://127.0.0.1:8081/v1/models
```

两卡的健康响应应含 `"status": "ok"` 和 `"devices": [0, 1]`。`/v1/models` 返回的 ID 要和请求里的 `model` 一致。

## 普通回答

```bash
curl -i http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

回答在 `choices[0].message.content`，响应头 `X-M50-Device` 给出实际设备。多轮对话每次提交完整的 `system`、`user`、`assistant` 消息历史。

## 流式回答

```bash
curl -N http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"介绍太阳能"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":64}'
```

服务支持 OpenAI Chat Completions 的文本和[单图问答](models.md#单图问答)子集。流式响应使用 SSE。每次生成一条回答，请求体上限 16 MiB。暂不支持工具调用和结构化输出。

| 用途 | 请求字段 |
|---|---|
| 生成长度与停止 | `max_tokens` 或 `max_completion_tokens`、`stop` |
| 采样 | `temperature`、`top_p`、`top_k`、`seed` |
| 惩罚 | `presence_penalty`、`frequency_penalty`、`repeat_penalty` |

## 双卡调度与缓存

每卡驻留一份模型，同时处理一个请求。空闲设备中优先选择能复用最长前缀的卡，命中长度相同时轮转。两个独立请求可以并发，单条请求仍在一张卡上执行。单模型跨卡切分另见[双卡模式](models.md#双卡模式)。

文本服务与交互模式缓存最近提示及前一完整分块边界，复用时恢复循环状态、卷积状态和未填满的 V 缓存块。命中量见 `usage.prompt_tokens_details.cached_tokens`。启动时加 `--no-cache` 可关闭。视觉请求和多位置验证模型会重新预填充。

## 压测与回归

下列回归用例要求两张卡、0.8B、别名 `qwen` 和开启前缀缓存。它会向本地服务发送真实请求。

```bash
python3 inference/bench.py --model qwen --requests 4 --concurrency 2 --warmup 1 -n 32
M50_TEST_URL=http://127.0.0.1:8081/v1 python3 tests/test_chat_api.py
```

[基准工具](../../inference/bench.py)默认重复同一提示。首个非空文本片段到达时记录首 token 延迟，总吞吐为全部请求的输出 token 数除以并发测试墙钟时间，排除预热。关闭缓存后复测时请单独记录结果。

[性能口径](../benchmarks.md) · [SatHex K3s 部署与回退](../../deploy/sathex/README.md)
