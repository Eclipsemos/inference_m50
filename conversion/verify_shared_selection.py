"""Compare paired vocabulary workers sharing a code body on one M50."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_greedy import SIZES, top
from .qwen35_layout import product, format_weight
from .prepack_te import direct_weight, pack_weight
from .verify_te import guarded, check_guards
from .verify_history import guarded as protect
from .xh2_link import Linked


def measure(n, device):
    rng = np.random.default_rng(308)
    blobs = []
    mods = []
    option = rt.Option(device)
    guards = []
    for j in range(n):
        d = product(2048, resident=True, strided=True, burst=True)
        m = rt.load_bytes(d, option)
        guards.extend(guarded(m))
        w = rng.normal(size=(1, 2048, 2048)).astype("f2")
        m.set_input("b", format_weight(direct_weight(pack_weight(w), 2048), 2048))
        if j:
            m.set_dev_input("a", mods[0].get_dev_input("a"))
        mods.append(m)
        blobs.append(d)
    starts = (0, 16384, 81920, 229376)
    bs = []
    ms = []
    tops = []
    for start in starts:
        d = top(SIZES, start, paired=True)
        m = rt.load_bytes(d, option)
        guards.extend(protect(m))
        m._previous_top = (start, True)
        tops.append(m)
        bs.extend([d, *blobs])
        ms.extend([m, *mods])
    plans = []
    for flag in (False, True):
        plans.append(
            Linked(
                bs,
                ms,
                staged=True,
                indexed=True,
                stream_projections=True,
                reuse=True,
                share_selection=flag,
            )
        )
    assert all(p.overlapped == 4 for p in plans)
    times = [[], []]
    for r in range(28):
        mods[0].set_input("a", rng.normal(size=(1, 4, 2048)).astype("f2"))
        for m in tops:
            for key, info in m.inputs.items():
                x = rng.normal(size=info.shape).astype("f2")
                if r == 0:
                    x.fill(0)
                if r == 1:
                    x.fill(-1)
                if r == 2:
                    x.flat[0] = np.nan
                if r == 3:
                    x.flat[-1] = np.inf
                if r == 4:
                    x.flat[-1] = 1000
                m.set_input(key, x)
        results = [None, None]
        for j in (r % 2, 1 - r % 2):
            for m in tops:
                m.get_dev_output("best").set_zero()
            for m in mods:
                m.get_dev_output("y").set_zero()
            t = perf_counter_ns()
            plans[j].run()
            times[j].append((perf_counter_ns() - t) / 4000)
            results[j] = [m.get_output("best").numpy().copy() for m in tops] + [
                m.get_output("y").numpy().copy() for m in mods
            ]
        for a, b in zip(*results):
            assert np.isfinite(a).all() and a.any()
            np.testing.assert_array_equal(a.view("u1"), b.view("u1"))
        check_guards(guards)
    row = dict(
        n=n,
        starts=starts,
        guards=True,
        bitwise=True,
        median_us=[median(t[4:]) for t in times],
        bytes=[p.launch.code.size for p in plans],
    )
    print(row)
    return dict(**row, times_us=times)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.o.exists():
        parser.error("Output exists")
    before = rt.free_bytes(args.device)
    rows = [measure(n, args.device) for n in (4, 8)]
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=args.device, free_before=before, free_after=after, tests=rows
                )
            ),
            file=f,
        )
