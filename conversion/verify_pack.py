"""Check every byte of the sparse activation buffers and time linked M50 packing."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json

import numpy as np

from inference import xh2_runtime as rt
from .qwen35_te import pack
from .verify_history import guarded
from .verify_te import check_guards, digest
from .xh2_link import Linked


def test(device, k, start, chunk, row):
    data = [
        pack(k, start, row=row, sparse_write=True, chunk=chunk, wide=b)
        for b in (False, True)
    ]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    seq = [Linked([d] * 16, [m] * 16) for d, m in zip(data, mods)]
    times = [[], []]
    rng = np.random.default_rng(127 + k + row + start)
    for i in range(10):
        x = rng.normal(size=(1, k)).astype("f")
        if i == 0:
            x.fill(0)
            x[:, ::2] = -0.0
        elif i == 1:
            x[:] = np.resize(
                np.array([63.0, -63.0, -31.5, 0.5, 1.5, 2**-16, -(2**-17), 0.0], "f"),
                x.shape,
            )
        elif i == 2:
            x *= 2**-18
        for j in (i % 2, 1 - i % 2):
            m = mods[j]
            m.set_input("x", x)
            m.get_dev_output("te_padded").set_zero()
            t = perf_counter_ns()
            seq[j].run()
            times[j].append((perf_counter_ns() - t) / 16)
        a, b = [m.get_output("te_padded").numpy() for m in mods]
        np.testing.assert_array_equal(a.view("u2"), b.view("u2"))
    check_guards(guards)
    return dict(
        k=k,
        start=start,
        chunk=chunk,
        row=row,
        median_ns=[median(t[3:]) for t in times],
        sha256=digest(a.tobytes()),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    cases = [(k, s, 1, 0) for k in (1024, 2048, 3584) for s in range(0, k, 1024)]
    cases.extend([(1024, 0, c, c - 1) for c in (4, 8, 16)])
    rows = [test(args.device, *case) for case in cases]
    after = rt.free_bytes(args.device)
    if after != before:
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
