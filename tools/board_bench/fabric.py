"""Measure host memory and verified synchronous M50 transfers on SatHex Linux."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier
from time import perf_counter, thread_time

import numpy as np


def read(path):
    return Path(path).read_text().strip()


def topology():
    base = Path("/sys/bus/pci/devices")
    links = {}
    for path in sorted(base.iterdir()):
        if read(path / "vendor") != "0x1f6b" or read(path / "device") != "0x0c00":
            continue
        for endpoint in (path.resolve().parent, path):
            links[endpoint.name] = {
                k: read(endpoint / k)
                for k in (
                    "current_link_speed",
                    "current_link_width",
                    "max_link_speed",
                    "max_link_width",
                )
            }
    policies = Path("/sys/devices/system/cpu/cpufreq")
    return dict(
        links=links,
        cpu={
            p.name: [read(p / "scaling_governor"), int(read(p / "scaling_max_freq"))]
            for p in sorted(policies.glob("policy*"))
        },
        dmc_governor=read("/sys/class/devfreq/dmc/governor"),
        dmc_max=int(read("/sys/class/devfreq/dmc/max_freq")),
    )


def measure(pool, mode, size, jobs, seconds):
    ready = Barrier(len(jobs), timeout=30)
    done = Barrier(len(jobs), timeout=30)

    def worker(job):
        index, core, action, check = job
        os.sched_setaffinity(0, {core})
        for _ in range(3):
            action()
        ready.wait()
        start = perf_counter()
        cpu = thread_time()
        count = 0
        while True:
            action()
            count += 1
            end = perf_counter()
            if end - start >= seconds:
                break
        used = thread_time() - cpu
        done.wait()
        check()
        return dict(
            index=index,
            core=core,
            count=count,
            start=start,
            end=end,
            thread_s=used,
            gbps=size * count / (end - start) / 1e9,
        )

    rows = list(pool.map(worker, jobs))
    first = min(r["start"] for r in rows)
    span = max(r["end"] for r in rows) - first
    for r in rows:
        r["start"] -= first
        r["end"] -= first
    return dict(
        mode=mode,
        size=size,
        workers=rows,
        seconds=span,
        gbps=sum(r["count"] for r in rows) * size / span / 1e9,
    )


def host(i, core, size):
    a = np.full(size, 37 + i, dtype=np.uint8)
    b = np.zeros_like(a)
    return i, core, lambda: np.copyto(b, a), lambda: np.testing.assert_array_equal(a, b)


def dma(dev, index, core, size, mode):
    src = np.random.default_rng(size + index).integers(0, 256, size, dtype=np.uint8)
    out = np.zeros_like(src)
    a, b = dev.allocate(size), dev.allocate(size)
    a.copy_from_host(src)
    b.zero()

    def check():
        if mode != "d2h":
            b.copy_to_host(out)
        np.testing.assert_array_equal(src, out)

    calls = {
        "h2d": lambda: b.copy_from_host(src),
        "d2h": lambda: a.copy_to_host(out),
        "d2d": lambda: a.copy_to(b),
    }
    return index, core, calls[mode], check


def main():
    from inference import xh2_runtime as rt

    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=0.5)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    if args.seconds <= 0 or args.rounds < 1:
        p.error("positive duration and rounds required")
    devices = [rt.DevManager([i]).device for i in (0, 1)]

    def snapshot():
        return dict(topology=topology(), free=[d.free_bytes() for d in devices])

    print(json.dumps(snapshot()), flush=True)
    with ThreadPoolExecutor(4) as pool:

        def emit(mode, size, jobs):
            row = measure(pool, mode, size, jobs, args.seconds)
            print(json.dumps(dict(row, round=r)), flush=True)

        for r in range(args.rounds):
            for cores in ((0,), (4,), (4, 5, 6, 7)):
                size = 64 << 20
                emit("host", size, [host(i, c, size) for i, c in enumerate(cores)])
            for size in (4096, 614400, 1411200, 8 << 20):
                for mode in ("h2d", "d2h", "d2d"):
                    order = [(0,), (1,), (0, 1)]
                    for ids in order[r % 3 :] + order[: r % 3]:
                        emit(
                            mode,
                            size,
                            [dma(devices[i], i, 4 + 2 * i, size, mode) for i in ids],
                        )
    print(json.dumps(snapshot()), flush=True)


if __name__ == "__main__":
    main()
