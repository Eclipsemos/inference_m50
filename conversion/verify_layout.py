"""Compare original and preformatted G32E8 products in linked sequences."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_tiles import product as original
from .qwen35_layout import product, format_weight
from .prepack_te import direct_weight, pack_weight
from .verify_te import guarded, check_guards, digest
from .xh2_link import Linked


def measure(device, n, chunk, pin=False, strided=False, burst=False):
    rng = np.random.default_rng(n + chunk)
    a = rng.normal(size=(1, 4 * chunk, 2048)).astype("f2")
    b = direct_weight(pack_weight(rng.normal(size=(1, 2048, n)).astype("f2")), n)
    programs = []
    guards = []
    formatted = format_weight(b, n)
    base = (product(n, chunk), formatted) if pin else (original(n, chunk), b)
    if burst:
        strided = True
        base = (product(n, chunk, resident=True, strided=True), formatted)
    elif strided:
        base = (product(n, chunk, resident=True), formatted)
    for data, weight in [
        base,
        (
            product(n, chunk, resident=pin or strided, strided=strided, burst=burst),
            formatted,
        ),
    ]:
        mod = rt.load_bytes(data, rt.Option(device))
        guards.extend(guarded(mod))
        mod.set_input("a", a)
        mod.set_input("b", weight)
        programs.append((mod, Linked([data] * 16, [mod] * 16)))
    times = [[], []]
    for j in range(16):
        for i in (j % 2, 1 - j % 2):
            mod, seq = programs[i]
            start = perf_counter_ns()
            seq.run()
            if j >= 3:
                times[i].append((perf_counter_ns() - start) / 16)
        x, y = [mod.get_output("y").numpy() for mod, _ in programs]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite product")
        np.testing.assert_array_equal(x.view("u2"), y.view("u2"))
    check_guards(guards)
    return dict(
        cols=n,
        chunk=chunk,
        sha256=digest(x.tobytes()),
        median_ns=list(map(median, times)),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--burst", action="store_true")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--strided", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    cases = [(n, 1) for n in (1, 256, 257, 512, 1024, 1025, 1536, 2048)] + [
        (2048, c) for c in (4, 8, 16)
    ]
    rows = [
        measure(args.device, n, c, args.pin, args.strided, args.burst) for n, c in cases
    ]
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    pin=args.pin,
                    strided=args.strided or args.burst,
                    burst=args.burst,
                    free_before=before,
                    free_after=after,
                    results=rows,
                )
            ),
            file=f,
        )
