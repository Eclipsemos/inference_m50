"""Verify residual projection and partial RMS fusion on the M50."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_rms import partial
from .qwen35_wide import tile
from .verify_history import guarded, check_guards
from .xh2_link import Linked


def measure(device, count, chunk, row):
    rng = np.random.default_rng(148 + count + chunk + row)
    options = dict(residual=True, chunk=chunk, row=row)
    data = [
        tile(1024, count, **options),
        partial(),
        tile(1024, count, sums=True, **options),
    ]
    option = rt.Option(device)
    a, b, c = [rt.load_bytes(d, option) for d in data]
    guards = [g for m in (a, b, c) for g in guarded(m)]
    b.set_dev_input("x", a.get_dev_output("out"))
    repeat = 8
    seq = [
        Linked(data[:2] * repeat, [a, b] * repeat),
        Linked(data[2:] * repeat, [c] * repeat),
    ]
    times = [[], []]
    for r in range(12):
        for name, t in a.inputs.items():
            x = rng.normal(size=t.shape).astype(t.dtype)
            if r == 0:
                x.fill(0)
                x[..., 1::2] = -0.0
            elif r == 1:
                x[..., ::2] *= 128
            for m in (a, c):
                m.set_input(name, x)
        for j in (r % 2, 1 - r % 2):
            start = perf_counter_ns()
            seq[j].run()
            times[j].append((perf_counter_ns() - start) / repeat / 1000)
        for m, key in ((a, "out"), (b, "sums")):
            ref = m.get_output(key).numpy()
            if not np.isfinite(ref).all():
                raise ValueError("Invalid reference")
            np.testing.assert_array_equal(
                ref.view("u4"), c.get_output(key).numpy().view("u4")
            )
    check_guards(guards)
    return dict(
        count=count,
        chunk=chunk,
        row=row,
        median_us=[median(t[2:]) for t in times],
        bitwise=True,
        guards=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    tests = [
        measure(args.device, n, k, i)
        for n in (2, 4)
        for k in (1, 4, 8, 16)
        for i in sorted({0, k // 2, k - 1})
    ]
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
                    tests=tests,
                )
            ),
            file=f,
        )
