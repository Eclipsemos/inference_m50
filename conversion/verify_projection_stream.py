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


def measure(device, *, mlp=False, trim_mlp=False):
    mlp = mlp or trim_mlp
    rng = np.random.default_rng(150)
    blobs = []
    option = rt.Option(device)
    mods = []
    guards = []
    for i in range(4 if mlp else 8):
        n = 1536 if mlp and i % 2 else 2048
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
    for count in (4,) if mlp else (2, 4, 8):
        for reuse in (False, True):
            batch = mods[:count] * (24 // count if reuse else 1)
            plans = [
                Linked(
                    blobs[:count] * (len(batch) // count),
                    batch,
                    staged=True,
                    reuse=reuse,
                    stream_projections=mlp or b,
                    stream_mlp=trim_mlp or (mlp and b),
                    trim_mlp=trim_mlp and b,
                )
                for b in (False, True)
            ]
            expected = {i: count for i in range(0, len(batch), count)}
            if (
                plans[0].streams != (expected if trim_mlp else {})
                or plans[1].streams != expected
                or plans[0].trimmed
                or plans[1].trimmed != (set(expected) if trim_mlp else set())
            ):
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
                    # Only the old widened stream guarantees zero padding.
                    if mlp and j == (0 if trim_mlp else 1):
                        for mod in mods[1:count:2]:
                            raw = np.empty((4, 2048), "f2")
                            mod.get_dev_output("y").buffer().copy_to_host(raw)
                            if np.any(raw[:, 1536:]):
                                raise ValueError("Expected zero MLP padding")
                for a, b in zip(*results, strict=True):
                    if not np.isfinite(a).all() or not a.any():
                        raise ValueError("Invalid reference")
                    np.testing.assert_array_equal(a.view("u2"), b.view("u2"))
            test = dict(
                mlp=mlp,
                trim_mlp=trim_mlp,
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
    p.add_argument(
        "--mlp", action="store_true", help="Test mixed 2048/1536-column quartets"
    )
    p.add_argument(
        "--trim-mlp", action="store_true", help="Compare padded and trimmed MLP streams"
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    tests = measure(a.device, mlp=a.mlp, trim_mlp=a.trim_mlp)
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
