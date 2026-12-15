"""Fetch only safetensors headers and selected linear layers at pinned revisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

import requests

from autoround import Checkpoint


def read_range(url, start, size):
    for attempt in range(3):
        try:
            return request_range(url, start, size)
        except requests.RequestException as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Range request failed: {type(exc).__name__}"
                ) from None
            time.sleep(2**attempt)


def request_range(url, start, size):
    end = start + size - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, timeout=(15, 60), stream=True) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not content_range.startswith(
            f"bytes {start}-{end}/"
        ):
            raise ValueError(
                f"Expected byte range, received HTTP {response.status_code}"
            )
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > size:
                raise ValueError("Oversized response")
        if len(data) != size:
            raise requests.ConnectionError("Truncated response")
        return bytes(data)


def fetch(directory, output, linears):
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8-sig"))
    repo, revision = meta["id"], meta["sha"]
    if not re.fullmatch(r"(Intel|Qwen)/[\w.-]+", repo) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise ValueError("Expected a pinned Intel or Qwen snapshot")
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    index = json.loads(
        (directory / "model.safetensors.index.json").read_text(encoding="utf-8-sig")
    )
    shards = sorted(set(index["weight_map"].values()))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "revision.txt"
    if not manifest.exists():
        if any(output.iterdir()):
            raise ValueError("Use an empty output directory for new downloads")
        manifest.write_text(base, encoding="utf-8")
    if manifest.read_text(encoding="utf-8") != base:
        raise ValueError("Snapshot mismatch")

    def header(shard):
        if not re.fullmatch(r"model-\d+-of-\d+\.safetensors", shard):
            raise ValueError("Unexpected shard name")
        path = output / (shard + ".header")
        if not path.exists():
            prefix = read_range(base + shard, 0, 8)
            size = int.from_bytes(prefix, "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("Invalid header length")
            data = read_range(base + shard, 8, size)
            json.loads(data)
            path.write_bytes(prefix + data)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(header, shards))
        checkpoint = Checkpoint(directory, output)

        def tensor(key):
            header_file, offset, size = checkpoint.locations[key]
            path = output / (key + ".bin")
            if not path.exists():
                data = read_range(base + header_file.stem, offset, size)
                path.write_bytes(data)

        keys = [
            f"{name}.{suffix}"
            for name in dict.fromkeys(linears)
            for suffix in checkpoint.layers[name].layout()
        ]
        list(pool.map(tensor, keys))
        for name in linears:
            checkpoint.layers[name].unpack(checkpoint.packed(name))
    print(repo, revision, len(shards), "headers,", len(keys), "sample tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--linear", action="append", default=[])
    args = parser.parse_args()
    fetch(args.directory, args.output, args.linear)
