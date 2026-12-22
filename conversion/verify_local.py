"""Check and time narrow tensor kernels with resident activations and weights."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .build_te import build_shape
from .prepack_te import pack_weight, direct_weight
from .verify_te import guarded, check_guards, digest


def measure(device, m, k, n, prepacked=False, trim_rows=False, direct=False):
    modes = [{}, dict(local_rows=True)]
    if prepacked:
        modes.append(dict(local_rows=True, prepacked=True))
    if trim_rows:
        modes.append(dict(local_rows=True, prepacked=True, trim_rows=True))
    if direct:
        modes.append(dict(local_rows=True, prepacked=True, trim_rows=True, direct=True))
    mods = [
        rt.load_bytes(build_shape(m, k, n, narrow=True, **mode), rt.Option(device))
        for mode in modes
    ]
    guards = [guarded(mod) for mod in mods]
    rng = np.random.default_rng(91 + m + n + k)
    hashes = []
    for integer in (True, False):

        def data(shape):
            return (
                rng.integers(-2, 3, shape) if integer else rng.standard_normal(shape)
            ).astype("f2")

        a, b = data((1, m, k)), data((1, k, n))
        expected = (a.astype("f") @ b.astype("f")).astype("f2") if integer else None
        for i, mod in enumerate(mods):
            mod.set_input("a", a)
            weight = pack_weight(b) if modes[i].get("prepacked") else b
            mod.set_input(
                "b", direct_weight(weight, n) if modes[i].get("direct") else weight
            )
            rt.run_group([mod])
            y = mod.get_output("y").numpy()
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite product")
            if expected is None:
                expected = y
            np.testing.assert_array_equal(y.view("u2"), expected.view("u2"))
        hashes.append(digest(y.tobytes()))
    times = [[] for _ in mods]
    for j in range(24):
        for t in range(len(mods)):
            i = (j + t) % len(mods)
            group = [mods[i]] * 8
            start = perf_counter_ns()
            rt.run_group(group)
            if j >= 3:
                times[i].append((perf_counter_ns() - start) / 8)
    for i, mod in enumerate(mods):
        check_guards(guards[i])
        np.testing.assert_array_equal(
            mod.get_output("y").numpy().view("u2"), expected.view("u2")
        )
        if i:
            scratch = np.empty(mod.workspace_size, np.uint8)
            mod.manager.workspace.copy_to_host(scratch)
            if not (scratch == 0xA5).all():
                raise ValueError("Unexpected scratch write")
    return dict(
        **(
            {"row_bytes": [mods[-1].inputs["a"].size, mods[-1].outputs["y"].size]}
            if trim_rows
            else {}
        ),
        **({"weight_bytes": mods[-1].inputs["b"].size} if direct else {}),
        shape=[m, k, n],
        median_ns=list(map(median, times)),
        outputs=hashes,
        rounds=21,
    )


def run(device, prepacked=False, trim_rows=False, direct=False):
    before = rt.free_bytes(device)
    cases = [(m, 2048, 2048) for m in (1, 4, 8, 16, 32, 64)] + [
        (4, 2048, 512),
        (4, 2048, 1536),
        (4, 1024, 1024),
    ]
    if direct:
        cases.extend([(4, 2048, w) for w in (1, 256, 257, 769, 1025, 1793)])
    rows = [
        measure(
            device,
            *s,
            prepacked=prepacked or trim_rows or direct,
            trim_rows=trim_rows or direct,
            direct=direct,
        )
        for s in cases
    ]
    after = rt.free_bytes(device)
    if after != before:
        raise ValueError("Device memory changed")
    return dict(device=device, free_before=before, free_after=after, results=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--prepacked", action="store_true")
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--trim-rows", action="store_true")
    p.add_argument("--direct", action="store_true")
    args = p.parse_args()
    row = run(args.device, args.prepacked, args.trim_rows, args.direct)
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
