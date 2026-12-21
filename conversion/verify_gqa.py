"""Compare complete caches and all output channels, including the capacity edge."""

from argparse import ArgumentParser
from pathlib import Path
import json
from statistics import median
import numpy as np
from inference import xh2_runtime as rt
from .attention import build_attention
from .qwen35_attention import decode_attention
from .bench_xh2 import sample
from .verify_te import digest


def run(device):
    rng = np.random.default_rng(76)
    length = 256
    k, v = rng.standard_normal((2, length, 2, 256), dtype=np.float32)
    q = rng.standard_normal((1, 8, 256), dtype=np.float32)
    mods = [
        rt.load_bytes(code, rt.Option(device))
        for code in (build_attention(1, 8, 2, 256, length), decode_attention(length))
    ]
    rows = []
    for pos in (0, 1, 15, 63, 127, 255):
        expected = []
        for a in (k, v):
            cache = np.zeros_like(a)
            cache[:pos] = a[:pos]
            for mod in mods:
                mod.get_dev_output(
                    "keys" if a is k else "values"
                ).buffer().copy_from_host(cache)
            cache[pos] = a[pos]
            expected.append(cache)
        results = []
        times = []
        for mod in mods:
            for name, data in dict(
                q=q,
                k=k[pos : pos + 1],
                v=v[pos : pos + 1],
                position=np.array([pos], np.int32),
            ).items():
                mod.set_input(name, data)
            times.append(median(sample(lambda: rt.run_group([mod]), 5)))
            results.append(mod.get_output("y").numpy())
            for name, target in zip(("keys", "values"), expected, strict=True):
                np.testing.assert_array_equal(mod.get_output(name).numpy(), target)
        np.testing.assert_array_equal(*results)
        keys, values = [
            np.repeat(a[: pos + 1].astype(np.float64), 4, axis=1) for a in (k, v)
        ]
        scores = np.einsum("hd,thd->ht", q[0], keys) / 16
        prob = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        ref = np.einsum("ht,thd->hd", prob, values)
        np.testing.assert_allclose(results[1][0], ref, atol=4e-6, rtol=3e-6)
        rows.append(
            dict(
                length=pos + 1,
                single_ns=times[0],
                parallel_ns=times[1],
                peak=float(np.max(np.abs(results[1][0] - ref))),
                output=digest(results[1].tobytes()),
            )
        )
    for bad in (-1, length):
        mod.set_input("position", np.array([bad], np.int32))
        rt.run_group([mod])
        for name, target in zip(
            ("y", "keys", "values"), [results[1], *expected], strict=True
        ):
            np.testing.assert_array_equal(mod.get_output(name).numpy(), target)
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    rows = run(args.device)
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
                    results=rows,
                )
            ),
            file=f,
        )
