"""Compare new decoder kernels with the original ordered FP32 computations."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_kernels import partial_rope, split_gate, recurrent
from .qwen35_te import pack
from .verify_te import digest
from .bench_xh2 import sample


def measure(name, build, device):
    opt = rt.Option(device)
    rng = np.random.default_rng(83)
    mods = [rt.load_bytes(build(p), opt) for p in (False, True)]
    inputs = {
        k: rng.standard_normal(v.shape, dtype=np.float32)
        for k, v in mods[0].inputs.items()
    }
    if name.startswith("bf16_"):
        inputs["w"] = (inputs["w"].view("i4") >> 16).astype("i2")
    if name == "delta":
        inputs["decay"].fill(0.97)
        inputs["beta"].fill(0.6)
        inputs["k"] *= 0.05
    hashes = []
    times = []
    for mod in mods:
        for k, x in inputs.items():
            mod.set_input(k, x)
        for k in mod.outputs:
            mod.get_dev_output(k).set_zero()
        times.append(median(sample(lambda: rt.run_group([mod]), 11)))
        results = []
        for k in mod.outputs:
            a = mod.get_output(k).numpy()
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite output")
            results.append(digest(a.tobytes()))
        hashes.append(results)
    if hashes[0] != hashes[1]:
        raise ValueError(f"{name} changed output or persistent state")
    return dict(
        name=name, original_ns=times[0], scheduled_ns=times[1], hashes=hashes[0]
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--linear-wide", action="store_true")
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    cases = {
        "q": lambda p: partial_rope(8, threaded=p),
        "k": lambda p: partial_rope(2, threaded=p),
        "gate": lambda p: split_gate(threaded=p),
        "delta": lambda p: recurrent(unroll=8, block=4 if p else 1),
        "pack": lambda p: pack(1024, 0, sparse_write=p),
        "tail": lambda p: pack(3584, 3072, sparse_write=p),
    }
    if a.linear_wide:
        from .qwen35_wide import narrow_ab, wide_conv
        from .qwen35_kernels import projection, causal_conv

        cases = {
            "conv": lambda new: wide_conv() if new else causal_conv(silu=True),
            **{
                f"bf16_{k}": lambda new, k=k: narrow_ab(k) if new else projection(k, 32)
                for k in (1024, 2048)
            },
        }
    rows = [measure(name, build, a.device) for name, build in cases.items()]
    after = rt.free_bytes(a.device)
    if before != after:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=a.device, free_before=before, free_after=after, results=rows
                )
            ),
            file=f,
        )
