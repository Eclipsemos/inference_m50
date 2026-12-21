"""Time synchronous single-card XH2 G32E8 MatMul, including device casts."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def check_output(a, b, y):
    """Check a uniform grid against FP32 without a full host-side GEMM."""
    n = a.shape[1]
    pos = np.linspace(0, n - 1, 32, dtype=int)
    expected = a[0][pos].astype(np.float32) @ b[0][:, pos].astype(np.float32)
    actual = y[0][np.ix_(pos, pos)].astype(np.float32)
    if not np.isfinite(y).all() or not np.allclose(actual, expected, atol=0.5, rtol=0):
        raise ValueError(
            f"Output check failed, max error {np.max(abs(actual - expected))}"
        )


def benchmark(path, device, warmup, repeats):
    if __package__:
        from .m50_runtime import get_runtime
    else:
        from m50_runtime import get_runtime

    runtime = get_runtime()

    report = json.loads(path.with_suffix(".json").read_text())
    if report["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("HMM checksum mismatch")
    if report["precision"] != "G32E8" or report["graph"]["info"]["core_num"] != 2:
        raise ValueError("Expected two-core G32E8 graph")
    n = report["n"]
    shape = (1, n, n)
    module = runtime.load(str(path), runtime.Option(device))
    for info in (
        module.get_input_info("a"),
        module.get_input_info("b"),
        module.get_output_info("y"),
    ):
        if tuple(info.shape) != shape or np.dtype(info.dtype) != np.float16:
            raise ValueError("Unexpected matrix shape or I/O dtype")
    rng = np.random.default_rng(42)
    a, b = (
        rng.integers(-1, 2, size=shape, dtype=np.int8).astype(np.float16)
        for _ in range(2)
    )
    module.set_input("a", a)
    module.set_input("b", b)
    for _ in range(warmup):
        module.run(sync=True)
    check_output(a, b, module.get_output("y").numpy())
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        module.run(sync=True)
        times.append(perf_counter_ns() - start)
    mid = median(times)
    return dict(
        device=device,
        n=n,
        operands="G32E8",
        io="FP16",
        samples=repeats,
        warmup=warmup,
        median_ms=mid / 1e6,
        effective_tops=2 * n**3 / mid / 1000,
        times_ns=times,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("Both warmup and repeats must be positive")
    print(
        json.dumps(
            benchmark(args.model, args.device, args.warmup, args.repeats), indent=2
        )
    )
