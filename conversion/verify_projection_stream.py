"""Check pipelined full-width projections against independent staged products."""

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


def measure(device):
    rng = np.random.default_rng(150)
    d = product(2048, resident=True, strided=True, burst=True)
    option = rt.Option(device)
    mods = []
    guards = []
    for i in range(8):
        m = rt.load_bytes(d, option)
        guards.extend(guarded(m))
        weights = rng.normal(size=(1, 2048, 2048)).astype("f2")
        m.set_input("b", format_weight(direct_weight(pack_weight(weights), 2048), 2048))
        if i:
            m.set_dev_input("a", mods[0].get_dev_input("a"))
        mods.append(m)
    tests = []
    for count in (2, 4, 8):
        for reuse in (False, True):
            batch = mods[:count] * (24 // count if reuse else 1)
            plans = [
                Linked(
                    [d] * len(batch),
                    batch,
                    staged=True,
                    reuse=reuse,
                    stream_projections=b,
                )
                for b in (False, True)
            ]
            if plans[0].streams or plans[1].streams != {
                i: count for i in range(0, len(batch), count)
            }:
                raise ValueError("Unexpected stream schedule")
            times = [[], []]
            for r in range(20):
                mods[0].set_input("a", rng.normal(size=(1, 4, 2048)).astype("f2"))
                results = [None, None]
                for j in (r % 2, 1 - r % 2):
                    for m in mods[:count]:
                        m.get_dev_output("y").set_zero()
                    start = perf_counter_ns()
                    plans[j].run()
                    times[j].append((perf_counter_ns() - start) / len(batch) / 1000)
                    results[j] = [
                        m.get_output("y").numpy().copy() for m in mods[:count]
                    ]
                for a, b in zip(*results, strict=True):
                    if not np.isfinite(a).all() or not a.any():
                        raise ValueError("Invalid reference")
                    np.testing.assert_array_equal(a.view("u2"), b.view("u2"))
            test = dict(
                count=count,
                products=len(batch),
                reuse=reuse,
                code_bytes=[p.launch.code.size for p in plans],
                median_us=[median(t[4:]) for t in times],
                bitwise=True,
            )
            tests.append(test)
            print(test, flush=True)
    check_guards(guards)
    return tests


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    tests = measure(a.device)
    after = rt.free_bytes(a.device)
    if before != after:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=a.device,
                    tests=tests,
                    guards=True,
                    free_before=before,
                    free_after=after,
                )
            ),
            file=f,
        )
