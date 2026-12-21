"""Guarded bitwise and paired timing checks for XH2 small-row products."""

import argparse
import json
from statistics import median
from time import perf_counter_ns
import numpy as np
from .build_te import build_shape
from .verify_te import guarded, check_guards, digest
from inference import xh2_runtime as rt


def measure(device, m, k, n):
    data = [build_shape(m, k, n, narrow=flag) for flag in (False, True)]
    mods = [rt.load_bytes(blob, rt.Option(device)) for blob in data]
    guards = [guarded(mod) for mod in mods]
    rng = np.random.default_rng(m + 64)
    for integer in (True, False):

        def sample(shape):
            values = (
                rng.integers(-1, 2, shape) if integer else rng.standard_normal(shape)
            )
            return values.astype(np.float16)

        a, b = sample((1, m, k)), sample((1, k, n))
        ref = None
        if integer:
            ref = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
        for mod in mods:
            mod.set_input("a", a)
            mod.set_input("b", b)
            rt.run_group([mod])
            y = mod.get_output("y").numpy()
            if ref is None:
                ref = y
            if not np.isfinite(y).all():
                raise ValueError("Non-finite product")
            np.testing.assert_array_equal(y.view("u2"), ref.view("u2"))
    timings = [[], []]
    for i in range(34):
        for idx in (i % 2, 1 - i % 2):
            t = perf_counter_ns()
            rt.run_group([mods[idx]])
            dt = perf_counter_ns() - t
            if i >= 3:
                timings[idx].append(dt)
    for mod, regions in zip(mods, guards, strict=True):
        check_guards(regions)
        np.testing.assert_array_equal(
            mod.get_output("y").numpy().view("u2"), ref.view("u2")
        )
    return dict(
        shape=[m, k, n],
        baseline_ns=median(timings[0]),
        narrow_ns=median(timings[1]),
        rounds=len(timings[1]),
        kernel=digest(data[1]),
        output=digest(ref.tobytes()),
    )


def run(device):
    before = rt.free_bytes(device)
    cases = [(m, 2048, 2048) for m in (1, 4, 8, 16, 32, 64)] + [
        (4, 2048, 512),
        (4, 2048, 1536),
        (4, 1024, 1024),
    ]
    results = [measure(device, *s) for s in cases]
    after = rt.free_bytes(device)
    if before != after:
        raise ValueError("Device memory changed")
    return dict(device=device, free_before=before, free_after=after, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    print(json.dumps(run(parser.parse_args().device)))
