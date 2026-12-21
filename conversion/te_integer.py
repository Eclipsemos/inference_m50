"""Exact W4A8/W8A8 via binary planes on the existing G32E8 TE schedule."""

from argparse import ArgumentParser
from pathlib import Path
import json
from time import perf_counter_ns
from statistics import median
import numpy as np

from inference import xh2_runtime as rt
from .build_te import build_shape
from .verify_te import guarded, check_guards, digest


def planes(x, bits):
    if (
        x.dtype != np.int8
        or bits not in (4, 8)
        or x.min() < -(1 << (bits - 1))
        or x.max() >= (1 << (bits - 1))
    ):
        raise ValueError("Expected signed low-bit integer values")
    return [((x >> i) & 1).astype(np.float16) for i in range(bits)]


def factors(bits):
    return np.array([1 << i for i in range(bits - 1)] + [-(1 << (bits - 1))], np.int32)


def measure(device, bits):
    # Binary dot products are in [0,2048] and exactly representable in FP16.
    rng = np.random.default_rng(704)
    k, n = 2048, 256
    a = rng.integers(-128, 128, (1, k), dtype=np.int8)
    bound = 1 << (bits - 1)
    b = rng.integers(-bound, bound, (k, n), dtype=np.int8)
    a[0, :32] = -128
    b[:, 0] = -bound
    b[:, 1] = bound - 1
    ref = a.astype(np.int32) @ b.astype(np.int32)
    option = rt.Option(device)
    code = build_shape(8, k, n, narrow=True)
    mod = rt.load_bytes(code, option)
    regions = guarded(mod)
    start = perf_counter_ns()
    mod.set_input("a", np.stack(planes(a, 8), axis=1))
    matrices = []
    for w in planes(b, bits):
        plane = mod.new_binding()
        plane.set_dev_input("a", mod.get_dev_input("a"))
        plane.set_input("b", w[None])
        matrices.append(plane)
    setup = perf_counter_ns() - start
    times = []
    for _ in range(10):
        start = perf_counter_ns()
        rt.run_group(matrices)
        times.append(perf_counter_ns() - start)
    start = perf_counter_ns()
    partials = np.stack([p.get_output("y").numpy()[0] for p in matrices])
    if not np.isfinite(partials).all() or np.any(partials != np.rint(partials)):
        raise ValueError("Invalid bit-plane product")
    out = np.einsum("i,j,ijn->n", factors(bits), factors(8), partials.astype(np.int32))
    combine = perf_counter_ns() - start
    np.testing.assert_array_equal(out, ref[0])
    check_guards(regions)
    return dict(
        bits=bits,
        shape=[1, k, n],
        setup_ns=setup,
        te_ns=median(times[3:]),
        read_and_combine_ns=combine,
        output=digest(out.tobytes()),
        peak=int(np.max(abs(out - ref))),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    rows = [measure(args.device, b) for b in (4, 8)]
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    free_before=before,
                    free_after=after,
                    results=rows,
                )
            ),
            file=f,
        )
