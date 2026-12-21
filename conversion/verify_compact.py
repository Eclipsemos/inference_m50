"""Check packed projections against dequantized and original references on M50."""

import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np

from inference import xh2_runtime as rt
from . import compact_te as te
from .bench_xh2 import sample
from .verify_te import guarded, check_guards, digest


def measure(device, k, n, bits):
    rng = np.random.default_rng(k + n)
    x = rng.standard_normal((1, k), dtype=np.float32)
    w = (rng.standard_normal((n, k), dtype=np.float32) * 0.02).view(np.int32)
    w = (w >> 16).astype(np.int16)
    original = x @ (w.astype(np.int32) << 16).view(np.float32).T
    ref = np.zeros_like(original)
    opt = rt.Option(device)
    mats = []
    regions = []
    size = 0
    for s in range(0, k, te.N):
        wt = te.quantize(w[:, s : s + te.N], bits)
        b = te.expand_weight(wt)
        size += wt.packed.nbytes + wt.scales.nbytes
        ref += x[:, s : s + te.N] @ wt.dequantize()
        m = rt.load_bytes(te.product(wt.k, n), opt)
        regions.extend(guarded(m))
        m.set_input("b", b)
        m.get_dev_input("a").set_zero()
        a = rt.load_bytes(te.pack(k, s), opt)
        a.set_input("x", x)
        a.set_dev_output("te_padded", m.get_dev_input("a"))
        rt.run_group([a])
        mats.append(m)
    out = rt.load_bytes(te.reduce(n, len(mats)), opt)
    for i, m in enumerate(mats):
        out.set_dev_input(f"y{i}", m.get_dev_output("y"))
    times = sample(lambda: rt.run_group(mats), 9)
    rt.run_group([out])
    y = out.get_output("out").numpy()
    check_guards(regions)
    err = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    full = float(np.linalg.norm(y - original) / np.linalg.norm(original))
    if (
        not np.isfinite(y).all()
        or not err < 0.03
        or not full < (0.14 if bits == 4 else 0.03)
    ):
        raise ValueError((k, n, bits, err, full))
    return dict(
        k=k,
        n=n,
        bits=bits,
        packed_bytes=size,
        products=len(mats),
        te_ns=median(times),
        relative_error=err,
        original_error=full,
        output=digest(y.tobytes()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    rows = [
        measure(args.device, k, n, b)
        for k, n in [(1024, 512), (2048, 2048), (3584, 1024), (6144, 2048)]
        for b in (4, 8)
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
                    results=rows,
                )
            ),
            file=f,
        )
