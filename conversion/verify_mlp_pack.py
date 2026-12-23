"""Check fused MLP activations and the complete padded projection inputs."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_te import pack_down
from .qwen35_mlp import mlp_pack
from .qwen35_swiglu import swiglu
from .verify_history import guarded, check_guards
from .verify_te import PAD, FILL
from .xh2_link import Linked


def measure(device, chunk, row, *, paired=False):
    rng = np.random.default_rng(156 + chunk + row)
    opts = dict(row=row, chunk=chunk)
    data = [swiglu(3584, wide=True, interleaved=True, **opts), pack_down(**opts)]
    fused = mlp_pack(**opts, paired=paired)
    option = rt.Option(device)
    *mods, m = [rt.load_bytes(d, option) for d in [*data, fused]]
    guards = [g for mod in [*mods, m] for g in guarded(mod)]
    b = m.device.allocate(m.workspace_size + 2 * PAD)
    b.copy_from_host(np.full(b.size, FILL, np.uint8))
    m.manager.workspace = b.slice(PAD, m.workspace_size)
    guards.append(b)
    if not paired:
        for k in m.inputs:
            mods[0].set_dev_input(k, m.get_dev_input(k))
    mods[1].set_dev_input("x", mods[0].get_dev_output("ff"))
    repeat = 8
    seq = [
        [Linked(data * n, mods * n), Linked([fused] * n, [m] * n)] for n in (1, repeat)
    ]
    times = [[], []]
    for r in range(18):
        for key, info in m.inputs.items():
            x = rng.normal(size=info.shape).astype("f2")
            if r == 0:
                x.fill(-0.0)
            elif r in (1, 2):
                x[..., (r - 1) * 32 :: 64] = -47
            elif r == 3:
                x *= 2**-14
            m.set_input(key, x)
            if paired:
                # Each half is equivalent to one four-row product with zero
                # weight residuals. Preserve the row stride, including padding.
                for side in range(2):
                    y = np.zeros_like(x)
                    for j in range(0, x.shape[1], 4):
                        y[:, j : j + 2] = x[:, j + 2 * side : j + 2 * side + 2]
                    mods[0].set_input(f"part{int(key[-1]) + side * 2}", y)
        for mod in [mods[1], m]:
            for k in mod.outputs:
                mod.get_dev_output(k).set_zero()
        for j in (r % 2, 1 - r % 2):
            start = perf_counter_ns()
            seq[int(r >= 4)][j].run()
            if r >= 4:
                times[j].append((perf_counter_ns() - start) / repeat / 1000)
        for k in m.outputs:
            a = mods[1].get_output(k).numpy()
            y = m.get_output(k).numpy()
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite reference")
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
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    tests = []
    for k in (1, 4, 8, 16):
        for i in sorted({0, k // 2, k - 1}):
            row = measure(args.device, k, i, paired=args.paired)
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
                    paired=args.paired,
                    free_before=before,
                    free_after=after,
                    tests=tests,
                )
            ),
            file=f,
        )
