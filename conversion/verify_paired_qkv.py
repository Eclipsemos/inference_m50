"""Compare paired attention consumers against zero-residual four-row products."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_conv import projected_conv
from .qwen35_gate import gate_pack
from .verify_history import guarded, check_guards
from .verify_te import PAD, FILL
from .xh2_link import Linked


def verify(device, chunk, row, gate):
    opts = dict(row=row, chunk=chunk)
    codes = [
        gate_pack("swiglu", paired=paired, **opts)
        if gate
        else projected_conv(paired=paired, **opts)
        for paired in (False, True)
    ]
    option = rt.Option(device)
    a, b = [rt.load_bytes(d, option) for d in codes]
    guards = [g for mod in (a, b) for g in guarded(mod)]
    if b.workspace_size:
        work = b.device.allocate(b.workspace_size + 2 * PAD)
        work.copy_from_host(np.full(work.size, FILL, np.uint8))
        b.manager.workspace = work.slice(PAD, b.workspace_size)
        guards.append(work)
    runs = [Linked([d], [m]) for d, m in zip(codes, (a, b))]
    for mod in (a, b):
        for key in mod.outputs:
            mod.get_dev_output(key).set_zero()
    rng = np.random.default_rng(chunk * 100 + row)
    for _ in range(8):
        for key, info in b.inputs.items():
            x = rng.normal(size=info.shape)
            if key.startswith("y"):
                x = x.astype("f2")
                b.set_input(key, x)
                # Rows 0/1 and 2/3 are the two input corrections for a pair.
                for i in [3] if gate else ([0, 1] if key == "y0" else [2]):
                    shift = 2 * (i % 2)
                    y = np.zeros_like(x)
                    for j in range(0, x.shape[1], 4):
                        y[:, j : j + 2] = x[:, j + shift : j + shift + 2]
                    a.set_input("y0" if gate else f"y{i}", y)
            else:
                x = x.astype("f")
                if key == "w":
                    x = (x.view("u4") >> 16).astype("i2")
                for mod in (a, b):
                    mod.set_input(key, x)
        for run in runs:
            run.run()
        for key in a.outputs:
            u, v = [mod.get_output(key).numpy() for mod in (a, b)]
            if not np.isfinite(u).all():
                raise ValueError("Nonfinite reference")
            np.testing.assert_array_equal(u.view("u2"), v.view("u2"))
    check_guards(guards)
    return dict(chunk=chunk, row=row, gate=gate, bitwise=True, guards=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    tests = [
        verify(args.device, k, row, gate)
        for k in (1, 4, 8, 16)
        for row in sorted({0, k // 2, k - 1})
        for gate in (False, True)
    ]
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(dict(tests=tests, free_before=before, free_after=after)), file=f
        )
