"""Synchronous single-card throughput. Run with the board TCIM Lite Python."""

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import tcim_lite as tcim


def load(path, device):
    module = tcim.runtime.load(str(path), tcim.runtime.Option(device))
    name = module.get_input_name(0)
    info = module.get_input_info(name)
    if info.format.name != "YUV420SP" or info.dtype != np.uint8:
        raise ValueError((info.format, info.dtype))
    return module, name, info


def run(path, device, workers, duration, seed, pin):
    barrier = threading.Barrier(workers, timeout=30)

    def worker(i):
        module, name, info = load(path, device)
        h, w = info.shape[-2:]
        pixels = np.random.default_rng(seed + i).integers(
            0, 256, h * w * 3 // 2, dtype=np.uint8
        )
        tensor = tcim.runtime.Tensor(info=info.ascontiguous(), array=pixels)
        module.set_input(name, tensor)
        opt = tcim.runtime.RunOption()
        if pin:
            opt.set_core_mask(1 << (i % 2))
        kwargs = {"run_option": opt} if pin else {}
        for _ in range(10):
            module.run(sync=True, **kwargs)
        barrier.wait()
        start = perf_counter()
        prev = start
        times = []
        while prev - start < duration:
            module.run(sync=True, **kwargs)
            now = perf_counter()
            times.append(1000 * (now - prev))
            prev = now
        barrier.wait()
        outputs = [
            module.get_output(module.get_output_name(j)).numpy()
            for j in range(module.get_num_outputs())
        ]
        if not all(np.isfinite(x).all() for x in outputs):
            raise ValueError("non-finite output")
        return (
            start,
            prev,
            times,
            hashlib.sha256(b"".join(x.tobytes() for x in outputs)).hexdigest(),
        )

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(worker, range(workers)))
    wall = max(r[1] for r in rows) - min(r[0] for r in rows)
    times = [x for r in rows for x in r[2]]
    return dict(
        pinned=pin,
        threads=workers,
        seconds=wall,
        counts=[len(r[2]) for r in rows],
        ips=len(times) / wall,
        p50_ms=np.median(times),
        p99_ms=np.percentile(times, 99),
        hashes=[r[3] for r in rows],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    for path in a.models:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        for r in range(a.rounds):
            for n in [1, 4] if r % 2 == 0 else [4, 1]:
                data = run(path, a.device, n, a.seconds, 20261225, a.pin)
                print(
                    json.dumps(
                        dict(
                            model=path.name,
                            sha256=sha,
                            device=a.device,
                            round=r,
                            runtime=tcim.__version__.splitlines()[0],
                            **data,
                        )
                    ),
                    flush=True,
                )
