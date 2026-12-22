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


def compare_conv(device, *, interleaved=False):
    from time import perf_counter_ns
    from .verify_history import guarded
    from .verify_te import check_guards
    from .qwen35_wide import wide_conv, conv4
    from .xh2_link import Linked

    rng = np.random.default_rng(140)
    data = [wide_conv(), conv4() if interleaved else wide_conv(paired=True)]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    seq = [Linked([d] * 16, [m] * 16) for d, m in zip(data, mods, strict=True)]
    for m in mods:
        m.get_dev_output("conv_state").set_zero()
    times = [[], []]
    for r in range(24):
        inputs = {
            name: rng.normal(size=t.shape).astype("f")
            for name, t in mods[0].inputs.items()
        }
        for m in mods:
            for name, x in inputs.items():
                m.set_input(name, x)
        for j in (r % 2, 1 - r % 2):
            if r < 8:
                rt.run_group([mods[j]])
            else:
                start = perf_counter_ns()
                seq[j].run()
                times[j].append((perf_counter_ns() - start) / 16)
        for key in mods[0].outputs:
            a, b = [m.get_output(key).numpy() for m in mods]
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite reference output")
            np.testing.assert_array_equal(a.view("u4"), b.view("u4"), err_msg=key)
        if r < 8:
            current = mods[0].get_output("conv_state").numpy()
            np.testing.assert_array_equal(current[:, 2], inputs["x"][0])
    check_guards(guards)
    return dict(
        name="interleaved_conv" if interleaved else "paired_conv",
        median_ns=[median(t[3:]) for t in times],
        bitwise=True,
        guards=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("-o", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--linear-wide", action="store_true")
    group.add_argument("--paired-conv", action="store_true")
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
    rows = (
        [compare_conv(a.device)]
        if a.paired_conv
        else [measure(name, build, a.device) for name, build in cases.items()]
    )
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
