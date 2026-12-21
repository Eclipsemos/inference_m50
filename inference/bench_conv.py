"""Time audited XH2 computing_perf models on one card with four processes."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
from time import perf_counter, sleep


WORKERS = 4


def check_model(path):
    report = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("HMM checksum mismatch")
    mode = report["mode"]
    side = {"int8": 128, "dense": 128, "bfp16": 64}[mode]
    name = "xh2_conv" + ("" if mode == "bfp16" else "_" + mode)
    if report["te_only"]:
        name += "_no_load_store"
    info = report["graph"]["info"]
    if (
        name != path.stem
        or info["name"] != name
        or info["core_num"] != 1
        or info["target"] != "xh2"
        or report["sparse"] != (mode == "int8")
        or report["ops"] != 2 * 64 * side**2 * 256**2 * 3**2
    ):
        raise ValueError("Inconsistent XH2 convolution metadata")
    return report


def worker(index, path, device, count, barrier, times):
    import numpy as np

    if __package__:
        from .m50_runtime import get_runtime
    else:
        from m50_runtime import get_runtime

    runtime = get_runtime()

    sleep(index * 0.1)
    devices = runtime.DevManager([device], getattr(runtime, "BACKEND", "Xh2HalBackend"))
    weights = runtime.WeightManager(devices)
    module = runtime.load(str(path), runtime.Option(weights))
    stream = runtime.Stream(True)
    module.set_stream(stream)
    info = module.get_input_info("input")
    data = np.random.default_rng(42).random(tuple(info.shape)).astype(np.float16)
    module.set_input("input", data)
    options = runtime.RunOption(1)
    barrier.wait()
    times[index * 2] = perf_counter()
    for _ in range(count):
        module.run(False, options)
    module.sync()
    times[index * 2 + 1] = perf_counter()


def run(path, device, samples, timeout):
    if samples < WORKERS or samples % WORKERS:
        raise ValueError("Sample count must be a positive multiple of four")
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(WORKERS, timeout=timeout)
    times = ctx.RawArray("d", WORKERS * 2)
    processes = []
    deadline = perf_counter() + timeout
    try:
        for i in range(WORKERS):
            process = ctx.Process(
                target=worker,
                args=(i, path, device, samples // WORKERS, barrier, times),
            )
            process.start()
            processes.append(process)
        while any(p.is_alive() for p in processes):
            if any(p.exitcode not in (None, 0) for p in processes):
                raise RuntimeError("Convolution worker failed")
            if perf_counter() >= deadline:
                raise TimeoutError("Convolution benchmark timed out")
            for p in processes:
                p.join(0.02)
        joined = perf_counter()
        if any(p.exitcode != 0 for p in processes) or min(times) <= 0:
            raise RuntimeError("Incomplete convolution benchmark")
        start = min(times[::2])
        return joined - start, max(times[1::2]) - start
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(2)
            if p.is_alive():
                p.kill()
                p.join()


def benchmark(path, device, samples, rounds, timeout):
    report = check_model(path)
    if report["sparse"]:
        os.environ["RUN_ON_SUBTARGET"] = "2"
    run(path, device, WORKERS, timeout)
    timings = [run(path, device, samples, timeout) for _ in range(rounds)]
    work = samples * report["ops"] / 1e12
    return dict(
        model=path.name,
        sha256=report["sha256"],
        device=device,
        workers=WORKERS,
        samples_per_round=samples,
        mode=report["mode"],
        sparse=report["sparse"],
        te_only=report["te_only"],
        ops_per_sample=report["ops"],
        seconds_to_join=[t[0] for t in timings],
        seconds_to_sync=[t[1] for t in timings],
        median_trillion_ops_per_s=median(work / t[0] for t in timings),
        median_trillion_ops_per_s_to_sync=median(work / t[1] for t in timings),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.samples < WORKERS or args.samples % WORKERS:
        parser.error("--samples must be a positive multiple of four")
    if min(args.rounds, args.timeout) < 1 or args.device < 0:
        parser.error("Expected positive rounds and timeout and nonnegative device")
    result = benchmark(args.model, args.device, args.samples, args.rounds, args.timeout)
    print(json.dumps(result, indent=2))
