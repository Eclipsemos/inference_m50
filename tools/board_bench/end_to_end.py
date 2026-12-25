"""Check accuracy and time a loopback C++ service with the existing client."""

import argparse
import json
from pathlib import Path
import subprocess
from time import sleep

if __package__:
    from .online import client, evaluate, test
else:
    from online import client, evaluate, test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--rates", type=int, nargs="+", default=[25, 50, 100, 125])
    p.add_argument("--cpus", default="4-7")
    p.add_argument("--spin-ms", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    command = [str(a.server.resolve()), str(a.model), str(a.workers), str(a.spin_ms)]
    if a.cpus:
        command = ["taskset", "-c", a.cpus] + command
    files = sorted(a.directory.glob("*.jpg"))[:512]
    imgs = [x.read_bytes() for x in files]
    if len(imgs) != 512:
        raise ValueError("512 images required")
    service = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        line = service.stdout.readline()
        if not line.startswith("PORT "):
            raise RuntimeError("Could not start detector")
        port = int(line.split()[1])
        if not a.quick:
            evaluate(
                a.directory,
                a.annotations,
                a.model,
                "bbox",
                a.output / "ap.jsonl",
                lambda data: client(port, data),
            )
        else:
            for img in imgs[:16]:
                client(port, img)
        with (a.output / "metrics.jsonl").open("x") as log:
            for rate in a.rates:
                row = test(port, imgs, rate, a.seconds)
                row.update(workers=a.workers, cpus=a.cpus, spin_ms=a.spin_ms)
                print(json.dumps(row), file=log, flush=True)
                print(
                    rate,
                    row["completed"],
                    row["effective_rps"],
                    row.get("p50_ms"),
                    row.get("p99_ms"),
                    flush=True,
                )
                sleep(2)
    finally:
        service.terminate()
        try:
            code = service.wait(timeout=10)
        except subprocess.TimeoutExpired:
            service.kill()
            service.wait()
            raise
        if code:
            raise RuntimeError(f"Detector exited with {code}")


if __name__ == "__main__":
    main()
