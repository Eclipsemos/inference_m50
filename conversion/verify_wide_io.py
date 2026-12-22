"""Check embedding, gate split and partial RoPE transfers on XH2."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now
import json
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_kernels import lookup, partial_rope, split_gate
from .verify_history import guarded, check_guards
from .xh2_link import Linked


def measure(name, make, device):
    rng = np.random.default_rng(144)
    data = [make(w) for w in (False, True)]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    seq = [Linked([d] * 16, [m] * 16) for d, m in zip(data, mods)]
    for key, t in mods[0].inputs.items():
        if key == "id":
            continue
        if key == "table":
            table = rng.permutation(65536).astype("u2").reshape(t.shape)
            x = table.view("i2")
        else:
            x = rng.normal(size=t.shape).astype("f")
            x.reshape(-1)[::17] = -0.0
        for m in mods:
            m.set_input(key, x)
    times = [[], []]
    cases = [-1, 64, *range(64)] if name == "embedding" else range(10)
    for r, token in enumerate(cases):
        for j in (r % 2, 1 - r % 2):
            if name == "embedding":
                mods[j].set_input("id", np.array([token], "i4"))
            a = now()
            seq[j].run()
            times[j].append((now() - a) / 16e3)
        for key in mods[0].outputs:
            a, b = [m.get_output(key).numpy().view("u4") for m in mods]
            np.testing.assert_array_equal(a, b)
            if name == "embedding":
                expected = table[token if 0 <= token < 64 else 0].astype("u4") << 16
                np.testing.assert_array_equal(b.reshape(-1), expected)
    check_guards(guards)
    return dict(
        name=name,
        cases=len(cases),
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
    tests = [
        measure(name, make, args.device)
        for name, make in [
            ("gate", lambda w: split_gate(threaded=True, wide=w)),
            ("q", lambda w: partial_rope(8, threaded=True, wide=w)),
            ("k", lambda w: partial_rope(2, threaded=True, wide=w)),
            ("embedding", lambda w: lookup(64, 1024, wide=w)),
        ]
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
                    tests=tests,
                )
            ),
            file=f,
        )
