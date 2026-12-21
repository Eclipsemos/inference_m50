"""Measure useful XH2 operations, submission and transfer costs on one M50."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from inference import xh2_runtime as rt
from inference.bench_conv import benchmark
from .build_te import build_shape
from .verify_te import guarded, check_guards, digest
from .verify_matmul_ops import inputs


def sample(fn, repeats=21):
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn()
        times.append(perf_counter_ns() - start)
    return times


def transfer(device, n):
    dev = rt.DevManager([device]).device
    data = np.random.default_rng(n).integers(0, 256, n, dtype=np.uint8)
    out = np.zeros_like(data)
    a, b = dev.allocate(n), dev.allocate(n)
    h2d = sample(lambda: a.copy_from_host(data))
    d2d = sample(lambda: a.copy_to(b))
    d2h = sample(lambda: b.copy_to_host(out))
    np.testing.assert_array_equal(data, out)
    return dict(bytes=n, h2d=h2d, d2d=d2d, d2h=d2h)


def matmul(device, m, n, fixture):
    code = build_shape(m, n, n, narrow=m < n)
    mod = rt.load_bytes(code, rt.Option(device))
    regions = guarded(mod)
    a, b, target = fixture
    mod.set_input("a", a[:, :m])
    mod.set_input("b", b)
    one = sample(lambda: rt.run_group([mod]))
    np.testing.assert_array_equal(mod.get_output("y").numpy(), target[:, :m])
    eight = sample(lambda: rt.run_group([mod] * 8))
    y = mod.get_output("y").numpy()
    np.testing.assert_array_equal(y, target[:, :m])
    check_guards(regions)
    ops = 2 * m * n * n
    return dict(
        shape=[m, n, n],
        ops=ops,
        one=one,
        eight=eight,
        useful_tflops=ops * 8 / median(eight) / 1000,
        code=digest(code),
        output=digest(y.tobytes()),
    )


def run(device, conv_root):
    before = rt.free_bytes(device)
    dma = [transfer(device, n) for n in (4096, 1 << 20, 8 << 20)]
    products = []
    for n in (2048, 4096):
        fixture = inputs(n)
        for m in [1, 4, 16, 64, n] if n == 2048 else [n]:
            products.append(matmul(device, m, n, fixture))
    conv = [
        benchmark(conv_root / name, device, 64, 3, 120)
        for name in ("xh2_conv.hmm", "xh2_conv_int8.hmm")
    ]
    after = rt.free_bytes(device)
    if before != after:
        raise ValueError("M50 memory changed")
    return dict(
        device=device,
        free_before=before,
        free_after=after,
        transfer_ns=dma,
        products_ns=products,
        conv=conv,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conv_root", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    row = run(args.device, args.conv_root)
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
