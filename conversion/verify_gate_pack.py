"""Check fused attention gates and the complete padded projection inputs."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_te import pack
from .qwen35_gate import gate_pack, gate4, tile
from .verify_history import guarded, check_guards
from .verify_te import PAD, FILL
from .xh2_link import Linked


def measure(device, chunk, row, op):
    rng = np.random.default_rng(155 + chunk + row)
    opts = dict(chunk=chunk, row=row)
    projected = op == "swiglu"
    data = [gate4(op)] + [
        pack(2048, k, wide=True, sparse_write=True, **opts) for k in (0, 1024)
    ]
    if projected:
        data.insert(0, tile(2048, 1, **opts))
    fused = gate_pack(op, **opts)
    option = rt.Option(device)
    *mods, m = [rt.load_bytes(d, option) for d in [*data, fused]]
    guards = [g for mod in [*mods, m] for g in guarded(mod)]
    b = m.device.allocate(m.workspace_size + 2 * PAD)
    b.copy_from_host(np.full(b.size, FILL, np.uint8))
    m.manager.workspace = b.slice(PAD, m.workspace_size)
    guards.append(b)
    gate = mods[-3]
    if projected:
        mods[0].set_dev_input("y0", m.get_dev_input("y0"))
        gate.set_dev_input("x", mods[0].get_dev_output("out"))
    else:
        gate.set_dev_input("x", m.get_dev_input("x"))
    gate.set_dev_input("b", m.get_dev_input("b"))
    for mod in mods[-2:]:
        mod.set_dev_input("x", gate.get_dev_output("y"))
    repeat = 8
    seq = [
        [Linked(data * n, mods * n), Linked([fused] * n, [m] * n)] for n in (1, repeat)
    ]
    times = [[], []]
    for r in range(18):
        for key, info in m.inputs.items():
            x = rng.normal(size=info.shape).astype("f2" if key == "y0" else "f")
            if r == 0:
                x.fill(-0.0)
            elif r in (1, 2):
                x[..., (r - 1) * 32 :: 64] = -47
            elif r == 3 and key == "b":
                x *= 2**-24
            m.set_input(key, x)
        for mod in [*mods[-2:], m]:
            for k in mod.outputs:
                mod.get_dev_output(k).set_zero()
        for j in (r % 2, 1 - r % 2):
            start = perf_counter_ns()
            seq[int(r >= 4)][j].run()
            if r >= 4:
                times[j].append((perf_counter_ns() - start) / repeat / 1000)
        for mod, k in zip(mods[-2:], m.outputs, strict=True):
            a = mod.get_output("te_padded").numpy()
            y = m.get_output(k).numpy()
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite reference")
            np.testing.assert_array_equal(a.view("u2"), y.view("u2"))
    check_guards(guards)
    return dict(
        op=op,
        chunk=chunk,
        row=row,
        median_us=[median(t[4:]) for t in times],
        bitwise=True,
        guards=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    tests = []
    for op in ("swiglu", "sigmoid_mul"):
        for k in (1, 4, 8, 16):
            for i in sorted({0, k // 2, k - 1}):
                row = measure(args.device, k, i, op)
                tests.append(row)
                print(row, flush=True)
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
