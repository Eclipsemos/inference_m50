"""Check that every concurrent HTTP reply belongs to the original JPEG."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .online import client
else:
    from online import client


def compare(files, detect):
    def fetch(path):
        items = detect(path.read_bytes())["items"]
        data = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()

    reference = list(map(fetch, files))
    order = list(range(0, len(files), 2)) + list(range(1, len(files), 2))
    with ThreadPoolExecutor(8) as pool:
        actual = list(pool.map(fetch, (files[i] for i in order)))
    mismatch = [
        files[i].name for i, received in zip(order, actual) if received != reference[i]
    ]
    return dict(
        images=len(files),
        concurrency=8,
        mismatch=mismatch,
        ordered_sha256=hashlib.sha256("".join(reference).encode()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("server", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    files = sorted(args.directory.glob("*.jpg"))[:512]
    if len(files) != 512:
        raise ValueError("512 JPEGs required")
    server = subprocess.Popen(
        [
            "taskset",
            "-c",
            "4-7",
            str(args.server.resolve()),
            str(args.model),
            "4",
            "200",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        port = int(server.stdout.readline().split()[1])
        res = compare(files, lambda data: client(port, data))
        with args.output.open("x") as f:
            print(json.dumps(res), file=f)
        if res["mismatch"]:
            raise ValueError("concurrent detections differ")
        print(res)
    finally:
        server.terminate()
        server.wait(timeout=10)
