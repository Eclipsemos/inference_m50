"""Check two independent narrow projections with one XH2 core each."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from time import perf_counter_ns
from statistics import median
from inference import xh2_runtime as rt
from .qwen35_layout import product, format_weight
from .prepack_te import direct_weight, pack_weight
from .verify_te import guarded, check_guards
from .xh2_link import Linked


def measure(device, n, chunk):
    rng = np.random.default_rng(n + chunk)
    mods = []
    guards = []
    opt = rt.Option(device)
    d = product(n, chunk, resident=True, strided=True, burst=True)
    for j in range(2):
        b = format_weight(
            direct_weight(pack_weight(rng.normal(size=(1, 2048, n)).astype("f2")), n), n
        )
        m = rt.load_bytes(d, opt)
        guards.extend(guarded(m))
        m.set_input("b", b)
        mods.append(m)
    single = Linked([d] * 16, mods * 8)
    dual = Linked([d] * 16, mods * 8, dual=True)
    if dual.pairs != 8 or single.pairs or Linked([d] * 2, [m] * 2, dual=True).pairs:
        raise ValueError("Incorrect core assignment")
    times = [[], []]
    for r in range(14):
        for m in mods:
            m.set_input("a", rng.normal(size=(1, 4 * chunk, 2048)).astype("f2"))
        results = [None, None]
        for j in (r % 2, 1 - r % 2):
            for m in mods:
                m.get_dev_output("y").set_zero()
            t = perf_counter_ns()
            (single, dual)[j].run()
            times[j].append((perf_counter_ns() - t) / 8e3)
            results[j] = [m.get_output("y").numpy().copy() for m in mods]
        for x, y in zip(*results, strict=True):
            np.testing.assert_equal(np.isfinite(x).all(), True)
            np.testing.assert_array_equal(x.view("u2"), y.view("u2"))
    check_guards(guards)
    return dict(
        n=n,
        chunk=chunk,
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
    tests = [measure(args.device, n, c) for n in (512, 1024) for c in (1, 4)]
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
