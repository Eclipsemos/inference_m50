"""Measure fused normalization and packing against two independent kernels."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_te import pack
from .qwen35_rms import scale, scale_pack
from .verify_history import guarded, check_guards
from .verify_te import PAD, FILL
from .xh2_link import Linked


def measure(device, chunk, row):
    rng = np.random.default_rng(153 + chunk + row)
    opts = dict(chunk=chunk, row=row)
    data = [scale(), pack(1024, 0, wide=True, sparse_write=True, **opts)]
    fused = scale_pack(**opts)
    option = rt.Option(device)
    norm, plain, m = [rt.load_bytes(d, option) for d in [*data, fused]]
    guards = [g for mod in [norm, plain, m] for g in guarded(mod)]
    b = m.device.allocate(m.workspace_size + 2 * PAD)
    b.copy_from_host(np.full(b.size, FILL, np.uint8))
    m.manager.workspace = b.slice(PAD, m.workspace_size)
    guards.append(b)
    for key in m.inputs:
        norm.set_dev_input(key, m.get_dev_input(key))
    plain.set_dev_input("x", norm.get_dev_output("y"))
    repeat = 12
    seq = [
        Linked(data * repeat, [norm, plain] * repeat),
        Linked([fused] * repeat, [m] * repeat),
    ]
    times = [[], []]
    for r in range(16):
        x = rng.normal(size=(1, 1024)).astype("f")
        w = rng.normal(size=1024).astype("f")
        if r == 0:
            x.fill(0)
            x[:, 1::2] = -0.0
        elif r in (1, 2):
            w.fill(1)
            x[:, (r - 1) * 32 :: 64] = -47
        elif r == 3:
            w *= 2**-24
        sums = (x * x).reshape(32, 32).sum(axis=1)
        for key, value in zip(m.inputs, (x, w, sums), strict=True):
            m.set_input(key, value)
        for j in (r % 2, 1 - r % 2):
            (plain, m)[j].get_dev_output("te_padded").set_zero()
            start = perf_counter_ns()
            seq[j].run()
            times[j].append((perf_counter_ns() - start) / repeat / 1000)
        a = plain.get_output("te_padded").numpy()
        y = m.get_output("te_padded").numpy()
        np.testing.assert_array_equal(a.view("u2"), y.view("u2"))
    check_guards(guards)
    return dict(
        chunk=chunk,
        row=row,
        median_us=[median(t[4:]) for t in times],
        bitwise=True,
        guards=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    tests = []
    for k in (1, 4, 8, 16):
        for i in sorted({0, k // 2, k - 1}):
            row = measure(args.device, k, i)
            tests.append(row)
            print(row, flush=True)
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
