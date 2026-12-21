"""Compare host G32E8 bytes with the activation cast and test integer products."""

import argparse
import json
from pathlib import Path
import numpy as np
from inference import xh2_runtime as rt
from .build_te import build_shape
from .g32e8 import activation_bytes
from .verify_te import guarded, check_guards, digest


def cast(device):
    mod = rt.load_bytes(build_shape(64, 2048, 2048, narrow=True), rt.Option(device))
    guards = guarded(mod)
    x = np.arange(65536, dtype=np.uint16).view(np.float16)
    x[~np.isfinite(x)] = 0
    rng = np.random.default_rng(92)
    extra = rng.permutation(x)
    extra[:16384] = rng.standard_normal(16384)
    extra[16384:18432] = 0
    x = np.concatenate([x, extra]).reshape(64, 2048)
    mod.set_input("a", x[None])
    mod.set_input("b", np.zeros((1, 2048, 2048), np.float16))
    rt.run_group([mod])
    scratch = np.empty(mod.workspace_size, np.int8)
    mod.manager.workspace.copy_to_host(scratch)
    actual = scratch.reshape(4, 2048, 512)[:, :64]
    np.testing.assert_array_equal(actual, activation_bytes(x))
    check_guards(guards)
    return dict(
        finite_patterns=63488,
        checked_bytes=actual.size,
        sha256=digest(actual.tobytes()),
    )


def integer(device, bits):
    from .g32e8 import digits, combine
    from time import perf_counter_ns

    n = 256
    mod = rt.load_bytes(
        build_shape(32, 2048, n * (bits // 2), narrow=True, local_rows=True),
        rt.Option(device),
    )
    guards = guarded(mod)
    limit = 1 << (bits - 1)
    rng = np.random.default_rng(92)
    hashes = []
    for i in range(3):
        a = rng.integers(-128, 128, 2048, dtype=np.int8)
        b = rng.integers(-limit, limit, (2048, n), dtype=np.int8)
        if i < 2:
            a.fill((-128, 127)[i])
            b[:, ::2] = -limit
            b[:, 1::2] = limit - 1
        x, w = digits(a, b, bits)
        mod.set_input("a", x)
        mod.set_input("b", w)
        expected = a.astype(np.int32) @ b.astype(np.int32)
        times = []
        for j in range(24 if i == 2 else 1):
            t = perf_counter_ns()
            rt.run_group([mod])
            t1 = perf_counter_ns()
            y = combine(mod.get_output("y").numpy(), bits)
            if j >= 3:
                times.append([t1 - t, perf_counter_ns() - t1])
            np.testing.assert_array_equal(y, expected)
        hashes.append(digest(y.tobytes()))
    check_guards(guards)
    return dict(
        bits=bits,
        shape=[1, 2048, n],
        calls_per_product=1,
        outputs=hashes,
        median_te_read_combine_ns=np.median(times, axis=0).tolist(),
    )


def run(device):
    before = rt.free_bytes(device)
    raw = cast(device)
    products = [integer(device, b) for b in (4, 8)]
    after = rt.free_bytes(device)
    if before != after:
        raise ValueError("Device memory changed")
    return dict(
        device=device, free_before=before, free_after=after, cast=raw, products=products
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    row = run(args.device)
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
