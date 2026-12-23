"""Verify paired normalization reads and four-column writes on XH2."""

from argparse import ArgumentParser
from pathlib import Path
import json
from inference import xh2_runtime as rt
import numpy as np
from time import perf_counter_ns as now
from .verify_history import guarded, check_guards
from .qwen35_fused import qkv_norm, rms
from .xh2_link import Linked
from statistics import median


def measure(shape, device, *, unit=False):
    rng = np.random.default_rng(132)
    data = [
        rms(shape, paired=True, wide=i) if shape else qkv_norm(wide=i)
        for i in (False, True)
    ]
    if unit:
        data = [qkv_norm(wide=True, unit=i) for i in (False, True)]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    seq = [Linked([d] * 16, [m] * 16) for d, m in zip(data, mods)]
    for name, t in mods[0].inputs.items():
        x = rng.normal(size=t.shape).astype("f")
        if name == "weight" and unit:
            x.fill(128**-0.5)
        if name != "weight":
            x.reshape(-1)[:128] = 0
            x.reshape(-1)[1::17] = -0.0
        for m in mods:
            m.set_input(name, x)
    times = [[], []]
    for r in range(10):
        for j in ((r % 2), 1 - r % 2):
            a = now()
            seq[j].run()
            times[j].append((now() - a) / 16e3)
        for key in mods[0].outputs:
            a, b = [m.get_output(key).numpy() for m in mods]
            np.testing.assert_equal(np.isfinite(a).all(), True)
            np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
    check_guards(guards)
    return dict(
        shape="qkv_fixed" if unit else shape or "qkv",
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
        measure(shape, args.device)
        for shape in (None, (16, 128), (1, 1024), (1, 2048), (1, 8, 256), (1, 2, 256))
    ]
    measurements.append(measure(None, args.device, unit=True))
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
