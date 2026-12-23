"""Compare full convolution outputs and state with and without the QKV join."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_conv import SIZES, packed_weights, projected_conv
from .qwen35_wide import conv4, join
from .verify_history import guarded, check_guards
from .xh2_link import Linked


def measure(device, chunk, row):
    rng = np.random.default_rng(154 + chunk + row)
    opts = dict(chunk=chunk, row=row)
    data = [join(SIZES, **opts), conv4()]
    fused = projected_conv(**opts)
    option = rt.Option(device)
    a, b, m = [rt.load_bytes(d, option) for d in (*data, fused)]
    guards = [g for mod in (a, b, m) for g in guarded(mod)]
    for key in a.inputs:
        a.set_dev_input(key, m.get_dev_input(key))
    b.set_dev_input("x", a.get_dev_output("out"))
    for mod in (b, m):
        mod.get_dev_output("conv_state").set_zero()
    repeat = 10
    plans = [
        [Linked(data * n, [a, b] * n), Linked([fused] * n, [m] * n)]
        for n in (1, repeat)
    ]
    times = [[], []]
    for r in range(20):
        for key, t in a.inputs.items():
            raw = rng.normal(size=t.shape).astype("f2")
            if r == 1:
                raw.fill(-0.0)
            a.set_input(key, raw)
        w = rng.normal(size=(6144, 4)).astype("f")
        w.view("u4")[:] &= np.uint32(0xFFFF0000)
        w.flat[::19] = -0.0
        w.flat[::37] = 2**-110
        b.set_input("w", w)
        m.set_input("w", packed_weights(w))
        for j in (r % 2, 1 - r % 2):
            start = perf_counter_ns()
            plans[int(r >= 6)][j].run()
            if r >= 6:
                times[j].append((perf_counter_ns() - start) / repeat / 1000)
        for key in b.outputs:
            x, y = [mod.get_output(key).numpy() for mod in (b, m)]
            if not np.isfinite(x).all():
                raise ValueError("Invalid reference")
            np.testing.assert_array_equal(x.view("u4"), y.view("u4"), err_msg=key)
    check_guards(guards)
    return dict(
        chunk=chunk,
        row=row,
        median_us=[median(t[2:]) for t in times],
        bitwise=True,
        guards=True,
    )


def measure_normalized(device, k, i, *, paired=False):
    from .qwen35_fused import qkv_norm
    from .qwen35_conv import normalized_conv

    opts = dict(chunk=k, row=i, paired=paired)
    blobs = (
        projected_conv(**opts),
        qkv_norm(wide=True, unit=True),
        normalized_conv(**opts),
    )
    option = rt.Option(device)
    a, b, m = mods = [rt.load_bytes(d, option) for d in blobs]
    guards = [g for q in mods for g in guarded(q)]
    for key in a.inputs:
        a.set_dev_input(key, m.get_dev_input(key))
    b.set_dev_input("qkv", a.get_dev_output("y"))
    b.set_input("weight", np.full(128, 128**-0.5, "f"))
    for q in [a, m]:
        q.get_dev_output("conv_state").set_zero()
    times = [[], []]
    rng = np.random.default_rng(230)
    plans = [
        [
            Linked(list(blobs[:2]) * r, [a, b] * r, indexed=True),
            Linked([blobs[-1]] * r, [m] * r, indexed=True),
        ]
        for r in (1, 12)
    ]
    for r in range(20):
        for key, t in m.inputs.items():
            if key == "w":
                w = rng.normal(size=(6144, 4)).astype("f")
                w.view("u4")[:] &= np.uint32(0xFFFF0000)
                w[::17] = 0
                x = packed_weights(w)
            else:
                x = rng.normal(size=t.shape).astype("f2")
                if r == 2:
                    x.fill(-0.0)
            m.set_input(key, x)
        for j in (r % 2, 1 - r % 2):
            start = perf_counter_ns()
            plans[int(r >= 4)][j].run()
            if r >= 6:
                times[j].append((perf_counter_ns() - start) / 12 / 1000)
        for key in m.outputs:
            y = m.get_output(key).numpy()
            x = (a if key == "conv_state" else b).get_output(key).numpy()
            if not np.isfinite(x).all():
                raise ValueError("Invalid reference")
            np.testing.assert_array_equal(x.view("u4"), y.view("u4"), err_msg=key)
    check_guards(guards)
    u = dict(
        chunk=k, row=i, median_us=[median(t) for t in times], bitwise=True, guards=True
    )
    return u


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--normalized",
        action="store_true",
        help="Compare fused Q/K normalization and V output",
    )
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    if args.paired and not args.normalized:
        p.error("--paired requires --normalized")
    before = rt.free_bytes(args.device)
    tests = []
    for k in (1, 4, 8, 16):
        for i in sorted({0, k // 2, k - 1}):
            row = (
                measure_normalized(args.device, k, i, paired=args.paired)
                if args.normalized
                else measure(args.device, k, i)
            )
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
                    normalized=args.normalized,
                    paired=args.paired,
                    free_before=before,
                    free_after=after,
                    tests=tests,
                )
            ),
            file=f,
        )
