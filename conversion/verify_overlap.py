"""Check overlapped selection against sequential selection and projection."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_layout import product, format_weight
from .prepack_te import direct_weight, pack_weight
from .verify_te import guarded, check_guards
from .xh2_link import Linked


def winners(best):
    """Compare the winning key and ID in each tile, regardless of lane split."""
    if best.shape != (32, 2) or not np.all(
        (best[:, 1] >= 16384) & (best[:, 1] < 32768)
    ):
        raise ValueError("Missing or invalid candidate")
    return [
        max((int(key), -int(idx)) for key, idx in tile)
        for tile in best.reshape(8, 4, 2)
    ]


def measure(device):
    from .verify_history import guarded as protect
    from .qwen35_greedy import top, SIZES

    rng = np.random.default_rng(150)
    blobs = []
    option = rt.Option(device)
    mods = []
    guards = []
    for i in range(8):
        n = 2048
        d = product(n, resident=True, strided=True, burst=True)
        blobs.append(d)
        m = rt.load_bytes(d, option)
        guards.extend(guarded(m))
        weights = rng.normal(size=(1, 2048, n)).astype("f2")
        m.set_input("b", format_weight(direct_weight(pack_weight(weights), n), n))
        if i:
            m.set_dev_input("a", mods[0].get_dev_input("a"))
        mods.append(m)
    tests = []
    for paired in (True, False):
        for n in (4, 8):
            d = top(SIZES, 16384, paired=paired)
            m = rt.load_bytes(d, option)
            guards.extend(protect(m))
            plans = []
            repetitions = 4
            for k in (0, 1):
                if k:
                    m._previous_top = (16384, paired)
                p = Linked(
                    [d, *blobs[:n]] * repetitions,
                    [m, *mods[:n]] * repetitions,
                    staged=True,
                    indexed=True,
                    stream_projections=True,
                    reuse=True,
                )
                if p.overlapped != k * repetitions:
                    raise ValueError("Missing overlap")
                plans.append(p)
            times = [[], []]
            for r in range(20):
                mods[0].set_input("a", rng.normal(size=(1, 4, 2048)).astype("f2"))
                for key, info in m.inputs.items():
                    x = rng.normal(size=info.shape).astype("f2")
                    if r == 0:
                        x.fill(0)
                    elif r == 1:
                        x.fill(-1)
                    elif r == 2:
                        x.flat[0] = np.nan
                    elif r == 3:
                        x.flat[-1] = np.inf
                    elif r == 4:
                        x.fill(-10)
                        x.flat[-1] = 1000
                    m.set_input(key, x)
                results = [None, None]
                for j in (r % 2, 1 - r % 2):
                    for mod in mods[:n]:
                        mod.get_dev_output("y").set_zero()
                    m.get_dev_output("best").set_zero()
                    start = perf_counter_ns()
                    plans[j].run()
                    times[j].append((perf_counter_ns() - start) / repetitions / 1000)
                    results[j] = [
                        m.get_output("best").numpy().copy(),
                        *[mod.get_output("y").numpy().copy() for mod in mods[:n]],
                    ]
                if winners(results[0][0]) != winners(results[1][0]):
                    raise ValueError("Different winning key or token")
                for a, b in zip(results[0][1:], results[1][1:], strict=True):
                    if not np.isfinite(a).all() or not a.any():
                        raise ValueError("Invalid reference")
                    np.testing.assert_array_equal(a.view("u1"), b.view("u1"))
                check_guards(guards)
            tests.append(
                dict(
                    paired=paired,
                    count=n,
                    median_us=[median(t[4:]) for t in times],
                    rounds=20,
                    projection_bitwise=True,
                    winner_equal=True,
                )
            )
            print(tests[-1], flush=True)
    return tests


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(0)
    tests = measure(0)
    after = rt.free_bytes(0)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=0,
                    tests=tests,
                    guards=True,
                    free_before=before,
                    free_after=after,
                )
            ),
            file=f,
        )
