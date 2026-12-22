"""Compare scalar and four-column SwiGLU on identical device inputs."""

from argparse import ArgumentParser
from pathlib import Path
import json
from inference import xh2_runtime as rt
import numpy as np
from time import perf_counter_ns as now
from .verify_history import guarded, check_guards
from .qwen35_swiglu import swiglu
from .xh2_link import Linked
from statistics import median


def measure(chunk, row, device):
    rng = np.random.default_rng(132)
    data = [swiglu(3584, chunk=chunk, row=row, wide=i) for i in (False, True)]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    seq = [Linked([d] * 16, [m] * 16) for d, m in zip(data, mods)]
    for name, t in mods[0].inputs.items():
        x = rng.normal(size=t.shape).astype("f2")
        x[..., ::31] = 0
        x[..., 1::31] = -0.0
        x[..., 2::31] = 90.0
        x[..., 3::31] = -90.0
        for m in mods:
            m.set_input(name, x)
    times = [[], []]
    for r in range(10):
        for j in ((r % 2), 1 - r % 2):
            a = now()
            seq[j].run()
            times[j].append((now() - a) / 16e3)
        a, b = [m.get_output("ff").numpy() for m in mods]
        np.testing.assert_equal(np.isfinite(a).all(), True)
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
    check_guards(guards)
    return dict(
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
    measurements = [
        measure(k, i, args.device)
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
                    tests=measurements,
                )
            ),
            file=f,
        )
