"""Compare four independent MLP packers with the single four-output kernel."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_te import pack, pack_down
from .verify_history import guarded, check_guards
from .xh2_link import Linked


def measure(device, chunk, row):
    rng = np.random.default_rng(149 + chunk + row)
    opts = dict(chunk=chunk, row=row)
    data = [
        pack(3584, s, wide=True, sparse_write=True, **opts)
        for s in range(0, 3584, 1024)
    ]
    fused = pack_down(**opts)
    option = rt.Option(device)
    *mods, m = [rt.load_bytes(d, option) for d in [*data, fused]]
    guards = [g for mod in [*mods, m] for g in guarded(mod)]
    for mod in mods:
        mod.set_dev_input("x", m.get_dev_input("x"))
    repeat = 16
    seq = [Linked(data * repeat, mods * repeat), Linked([fused] * repeat, [m] * repeat)]
    times = [[], []]
    for r in range(16):
        x = rng.normal(size=(1, 3584)).astype("f")
        if r == 0:
            x.fill(0)
            x[:, 1::2] = -0.0
        if r == 1:
            x[:] = np.resize(
                np.array([63.0, -63.0, 0.5, -1.5, 2**-16, -(2**-18)], "f"), x.shape
            )
        m.set_input("x", x)
        for j in (r % 2, 1 - r % 2):
            for mod in [m] if j else mods:
                for key in mod.outputs:
                    mod.get_dev_output(key).set_zero()
            start = perf_counter_ns()
            seq[j].run()
            times[j].append((perf_counter_ns() - start) / repeat / 1000)
        for mod, key in zip(mods, m.outputs, strict=True):
            a = mod.get_output("te_padded").numpy()
            b = m.get_output(key).numpy()
            np.testing.assert_array_equal(a.view("u2"), b.view("u2"))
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
