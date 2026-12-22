"""Compare fused feed-forward outputs with the original M9 device sequence."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .block import launch_groups
from .pointwise import build_pointwise
from .qwen35_te import reduce_tile, reduce_join, concatenate
from .qwen35_swiglu import SHAPES, swiglu
from .verify_te import PAD, FILL, check_guards, digest


def measure(device, width, chunk=1):
    row = chunk - 1
    opt = rt.Option(device)

    def load(data):
        return rt.load_bytes(data, opt)

    fused = load(swiglu(width, row=row, chunk=chunk))
    guards = []
    for outputs, infos in [(False, fused.inputs), (True, fused.outputs)]:
        for name, info in infos.items():
            b = fused.device.allocate(info.size + 2 * PAD)
            b.copy_from_host(np.full(b.size, FILL, np.uint8))
            guards.append(b)
            (fused.set_dev_output if outputs else fused.set_dev_input)(
                name, rt.Tensor(info, b.slice(PAD, info.size))
            )
    sizes, terms = SHAPES[width]
    chain = []
    final = load(build_pointwise("swiglu", (1, width), threaded=True))
    sources = []
    for port in final.inputs:
        if terms == 1:
            mod = load(reduce_join(sizes))
            sources.extend((mod, key) for key in mod.inputs)
        else:
            mod = load(concatenate(sizes))
            for key, n in zip(mod.inputs, sizes, strict=True):
                part = load(reduce_tile(n, terms))
                sources.extend((part, arg) for arg in part.inputs)
                chain.append(part)
                mod.set_dev_input(key, part.get_dev_output("out"))
        final.set_dev_input(port, mod.get_dev_output("out"))
        chain.append(mod)
    chain.append(final)
    groups = list(launch_groups(chain, 8))
    rng = np.random.default_rng(103)
    for (name, info), (mod, arg) in zip(fused.inputs.items(), sources, strict=True):
        a = rng.standard_normal(info.shape).astype("f2")
        a[:, 4 * row, ::13] = 0
        a[:, 4 * row, 1::13] *= 128
        fused.set_input(name, a)
        mod.set_input(arg, a[:, 4 * row :])
    times = [[], []]
    for j in range(24):
        for i in (j % 2, 1 - j % 2):
            start = perf_counter_ns()
            if i:
                rt.run_group([fused])
            else:
                for group in groups:
                    rt.run_group(group)
            if j >= 3:
                times[i].append(perf_counter_ns() - start)
        actual = fused.get_output("ff").numpy()
        expected = final.get_output("y").numpy()
        if not np.isfinite(actual).all():
            raise ValueError("Nonfinite gate")
        np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
    check_guards(guards)
    return dict(
        width=width,
        chunk=chunk,
        row=row,
        sha256=digest(actual.tobytes()),
        steps=[len(chain), 1],
        median_ns=list(map(median, times)),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("-o", type=Path, required=True)
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    results = [measure(a.device, w, c) for w in SHAPES for c in (1, 4, 8, 16)]
    after = rt.free_bytes(a.device)
    if before != after:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=a.device,
                    free_before=before,
                    free_after=after,
                    results=results,
                )
            ),
            file=f,
        )
