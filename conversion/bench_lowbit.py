"""Compare exact packed integer and grouped FP32 projections across XH2 harts."""

import argparse
from pathlib import Path
import json
import numpy as np
from statistics import median
from inference import xh2_runtime as rt

from .bench_xh2 import sample
from .verify_te import digest
from .quant_linear import pack, Weights, build_linear


def measure(device, bits, m, k, n, g, integer):
    rng = np.random.default_rng(74 + bits)
    bound = 1 << (bits - 1)
    if integer:
        q = rng.integers(-bound, bound, (k, n), dtype=np.int8)
        x = rng.integers(-128, 128, (m, k), dtype=np.int8)
        x[0, :] = -128
        q[:, 0] = -bound
        args = dict(x=x, weight=pack(q, bits, g))
        ref = x.astype(np.int32) @ q.astype(np.int32)
    else:
        x = rng.standard_normal((m, k), dtype=np.float32)
        wt = Weights.quantize(rng.standard_normal((k, n), dtype=np.float32), bits, g)
        args = dict(x=x, weight=wt.packed, scale=wt.scales)
        ref = x @ wt.dequantize()
    times = []
    hashes = []
    for threaded in (False, True):
        mod = rt.load_bytes(
            build_linear(m, k, n, bits, g, integer=integer, threaded=threaded),
            rt.Option(device),
        )
        for name, v in args.items():
            mod.set_input(name, v)
        times.append(median(sample(lambda: rt.run_group([mod]), 7)))
        y = mod.get_output("y").numpy()
        if integer:
            np.testing.assert_array_equal(y, ref)
        else:
            np.testing.assert_allclose(y, ref, atol=3e-4, rtol=2e-5)
        hashes.append(digest(y.tobytes()))
    if hashes[0] != hashes[1]:
        raise ValueError("Parallel output mismatch")
    return dict(
        bits=bits,
        shape=[m, k, n],
        group=g,
        integer=integer,
        weight_bytes=args["weight"].nbytes,
        peak=float(np.max(np.abs(y - ref))),
        output=hashes[0],
        single_ns=times[0],
        parallel_ns=times[1],
    )


def run(device):
    before = rt.free_bytes(device)
    rows = [
        measure(device, b, *case, integer)
        for b in (4, 8)
        for case in [(3, 37, 64, 7), (1, 1024, 256, 64)]
        for integer in (True, False)
    ]
    after = rt.free_bytes(device)
    if before != after:
        raise ValueError("Device memory changed")
    return dict(device=device, free_before=before, free_after=after, results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    row = run(args.device)
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
