"""Compare combined K tiles and residual sums with the original split graph."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_mlp import mlp_pack
from .qwen35_gate import gate_pack
from .qwen35_wide import tile
from .verify_history import guarded, check_guards
from .verify_te import PAD, FILL
from .xh2_link import Linked


def verify(device, chunk, row, op, paired):
    opts = dict(row=row, chunk=chunk)
    reduce = op in (1, 2)

    def build(combine):
        if reduce:
            return tile(
                1024,
                op if combine else op * 2,
                residual=True,
                sums=paired,
                combine=combine,
                **opts,
            )
        if op == "down":
            return mlp_pack(paired=paired, combine=combine, **opts)
        return gate_pack(op, paired=paired, combine=combine, **opts)

    codes = [build(False), build(True)]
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
    for _ in range(4):
        for key, info in b.inputs.items():
            x = rng.normal(size=info.shape).astype(info.dtype)
            b.set_input(key, x)
            if reduce and key != "residual":
                for off in (0, 1):
                    y = np.zeros_like(x)
                    for j in range(0, x.shape[1], 4):
                        y[:, j : j + 2] = x[:, j + off * 2 : j + off * 2 + 2]
                    a.set_input(f"y{int(key[1:]) * 2 + off}", y)
            else:
                a.set_input(key, x)
        for run in runs:
            run.run()
        for i, key in enumerate(b.outputs):
            v = b.get_output(key).numpy()
            if reduce:
                u = a.get_output(key).numpy()
            else:
                u = np.zeros_like(v)
                for off in (0, 1):
                    x = a.get_output(list(a.outputs)[2 * i + off]).numpy()
                    for j in range(0, x.shape[1], 4):
                        start = j + off * 2
                        k = off * 1024
                        u[:, start : start + 2, k : k + 1024] = x[:, j : j + 2, :1024]
            if not np.isfinite(u).all():
                raise ValueError("Nonfinite reference")
            np.testing.assert_array_equal(u.view("u2"), v.view("u2"))
    check_guards(guards)
    return dict(chunk=chunk, row=row, op=op, paired=paired, bitwise=True, guards=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    tests = []
    for k in (1, 4, 8, 16):
        for row in sorted({0, k // 2, k - 1}):
            for op in ("down", "swiglu", "sigmoid_mul", 1, 2):
                for paired in (False,) if op == "sigmoid_mul" else (False, True):
                    tests.append(verify(args.device, k, row, op, paired))
                    print(tests[-1])
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(dict(tests=tests, free_before=before, free_after=after)), file=f
        )
