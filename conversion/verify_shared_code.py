"""Verify reuse of TE kernel bodies with alternating IO bindings."""

from argparse import ArgumentParser
from pathlib import Path
import json
from time import perf_counter_ns
from statistics import median
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_layout import product, format_weight
from .prepack_te import direct_weight, pack_weight
from .verify_te import guarded, check_guards
from .xh2_link import Linked


def measure(device, n, chunk, dual, *, staged=False):
    rng = np.random.default_rng(n + chunk)
    d = product(n, chunk, resident=True, strided=True, burst=True)
    mods = []
    guards = []
    option = rt.Option(device)
    for _ in range(4):
        m = rt.load_bytes(d, option)
        guards.extend(guarded(m))
        weights = rng.normal(size=(1, 2048, n)).astype("f2")
        m.set_input("b", format_weight(direct_weight(pack_weight(weights), n), n))
        mods.append(m)
    # All four destinations must be written. The last job stays inline.
    batch = mods * 4 + mods[: 1 + int(dual)]
    plans = [
        Linked(
            [d] * len(batch), batch, dual=dual, reuse=staged or b, staged=staged and b
        )
        for b in (False, True)
    ]
    sizes = [p.launch.code.size for p in plans]
    if (not staged and sizes[1] >= sizes[0]) or any(
        p.pairs != 9 * int(dual) for p in plans
    ):
        raise ValueError("Unexpected TE sharing")
    times = [[], []]
    for r in range(16):
        for m in mods:
            m.set_input("a", rng.normal(size=(1, 4 * chunk, 2048)).astype("f2"))
        results = [None, None]
        for j in (r % 2, 1 - r % 2):
            for m in mods:
                m.get_dev_output("y").set_zero()
            start = perf_counter_ns()
            plans[j].run()
            times[j].append((perf_counter_ns() - start) / len(batch) / 1000)
            results[j] = [m.get_output("y").numpy().copy() for m in mods]
        for x, y in zip(*results, strict=True):
            if not np.isfinite(x).all() or not x.any():
                raise ValueError("Invalid reference output")
            np.testing.assert_array_equal(x.view("u2"), y.view("u2"))
    check_guards(guards)
    return dict(
        cols=n,
        chunk=chunk,
        dual=dual,
        code_bytes=sizes,
        median_us=[median(t[3:]) for t in times],
        bitwise=True,
        guards=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--staged",
        action="store_true",
        help="Compare staged weight loads with reuse on both sides",
    )
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    tests = []
    for n in (2048, 1536, 1024, 512, 32) if args.staged else (2048, 1536, 1024, 512):
        for chunk in (1, 4):
            for dual in (False, True) if n in (512, 1024) else (False,):
                row = measure(args.device, n, chunk, dual, staged=args.staged)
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
                    staged=args.staged,
                )
            ),
            file=f,
        )
