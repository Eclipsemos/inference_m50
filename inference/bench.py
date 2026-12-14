"""Benchmark an M50 Chat Completions service using streaming requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import mean
from time import perf_counter
from urllib.request import Request, urlopen


def measure(args):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }
    request = Request(
        args.url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = perf_counter()
    first = None
    usage = None
    with urlopen(request, timeout=args.timeout) as response:
        device = response.getheader("X-M50-Device")
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            chunk = json.loads(line[6:])
            if (
                chunk["choices"]
                and chunk["choices"][0]["delta"].get("content")
                and first is None
            ):
                first = perf_counter()
            if chunk.get("usage"):
                usage = chunk["usage"]
        else:
            raise RuntimeError("Stream ended without [DONE]")
    finished = perf_counter()
    if not usage or first is None:
        raise RuntimeError("Expected a nonempty answer and final usage")
    count = usage["completion_tokens"]
    return {
        "device": device,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
        "output_tokens": count,
        "ttft_ms": round((first - started) * 1000, 2),
        "latency_ms": round((finished - started) * 1000, 2),
        "decode_tokens_per_s": round((count - 1) / (finished - first), 2)
        if count > 1
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8081/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="请简要介绍太阳系的八颗行星。")
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("-n", "--max-tokens", type=int, default=64)
    args = parser.parse_args()
    if (
        min(args.requests, args.concurrency, args.max_tokens, args.timeout) < 1
        or args.warmup < 0
    ):
        parser.error("Expected positive counts and nonnegative warmup")
    for _ in range(args.warmup):
        measure(args)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        started = perf_counter()
        futures = [pool.submit(measure, args) for _ in range(args.requests)]
        results = [job.result() for job in futures]
        duration = perf_counter() - started
    print(
        json.dumps(
            {
                "runs": results,
                "mean_ttft_ms": round(mean(row["ttft_ms"] for row in results), 2),
                "output_tokens_per_s": round(
                    sum(row["output_tokens"] for row in results) / duration, 2
                ),
                "requests_per_s": round(args.requests / duration, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
