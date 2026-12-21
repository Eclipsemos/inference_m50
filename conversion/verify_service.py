"""Run a temporary loopback endpoint and validate real HTTP completions."""

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from inference import xh2_runtime as rt
from .serve_qwen35 import build, CHAT, MODEL, RAW


def request(base, path, data=None, status=200):
    req = Request(
        base + path,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        response = urlopen(req, timeout=120)
    except HTTPError as error:
        response = error
    with response:
        if response.status != status:
            raise ValueError(f"Unexpected HTTP status {response.status} for {path}")
        return json.load(response)


@contextmanager
def temporary(model, tokenizer, devices):
    with build(model, tokenizer, devices, 0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def prompt(chat):
    if chat:
        return CHAT, dict(
            model=MODEL,
            messages=[dict(role="user", content="中国的首都是哪里？只回答城市名。")],
            max_tokens=3,
        )
    return RAW, dict(model=MODEL, prompt="The capital of France is", max_tokens=3)


def completion(base, chat):
    path, payload = prompt(chat)
    data = request(base, path, payload)
    choice = data["choices"][0]
    stats = data["xh2"]
    if chat:
        text = choice["message"]["content"]
        expected = "北京", [98116, 248046], 22, "stop"
    else:
        text = choice["text"]
        expected = " Paris.\n", [11751, 13, 198], 5, "length"
    if (
        text,
        stats["token_ids"],
        data["usage"]["prompt_tokens"],
        choice["finish_reason"],
    ) != expected:
        raise ValueError(f"Incorrect completion for {path}")
    if data["usage"]["total_tokens"] != expected[2] + len(expected[1]):
        raise ValueError("Invalid token usage")
    return dict(path=path, text=text, **stats)


def check(model, tokenizer, device):
    with temporary(model, tokenizer, [device]) as base:
        if (
            request(base, "/health")["devices"] != [device]
            or request(base, "/v1/models")["data"][0]["id"] != MODEL
        ):
            raise ValueError("Incorrect service identity")
        request(base, RAW, dict(model=MODEL, prompt="test", max_tokens=1000), 400)
        request(base, CHAT, dict(model=MODEL, stream=True), 400)
        request(base, "/missing", status=404)
        records = [completion(base, c) for c in [False, True, True]]
        if [s["cached_tokens"] for s in records] != [0, 0, 21] or any(
            s["device"] != device for s in records
        ):
            raise ValueError("Unexpected prefix reuse or device")
    return dict(device=device, samples=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    row = check(args.model, args.tokenizer, args.device)
    gc.collect()
    row.update(free_before=before, free_after=rt.free_bytes(args.device))
    if before != row["free_after"]:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
