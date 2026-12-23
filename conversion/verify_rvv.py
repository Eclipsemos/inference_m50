"""Verify scratchpad FP16 arithmetic and measure four-row reconstruction error."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from inference import xh2_runtime as rt
from .verify_history import guarded, check_guards
from .xh2_rvv import vector_tile


def reference(x):
    if x.shape[1] == 1:
        a = x[:, 0]
        return a + a * a
    a, b, c, d = x.transpose(1, 0, 2)
    return a + (b + (c + d / 64)) / 64


def run(device, rows):
    m = rt.load_bytes(vector_tile(rows), rt.Option(device))
    guards = guarded(m)
    rng = np.random.default_rng(215)
    result = []
    for i in range(12):
        x = rng.normal(size=(8, rows, 128)).astype("f2")
        if i == 0:
            x = (np.arange(x.size).reshape(x.shape) % 16 - 8).astype("f2")
        m.set_input("x", x.view("i2"))
        m.get_dev_output("y").set_zero()
        rt.run_group([m], prepared=True)
        y = m.get_output("y").numpy().view("f2")
        expected = reference(x)
        if expected.dtype != np.float16:
            raise ValueError("Reference unexpectedly widened")
        np.testing.assert_array_equal(y.view("u2"), expected.view("u2"))
        delta = y.astype("f") - reference(x.astype("f"))
        result.append(
            dict(peak=float(abs(delta).max()), rmse=float(np.sqrt(np.mean(delta**2))))
        )
    check_guards(guards)
    return dict(rows=rows, bitwise=True, guards=True, errors_vs_fp32=result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    before = rt.free_bytes(args.device)
    cases = [run(args.device, r) for r in (1, 4)]
    after = rt.free_bytes(args.device)
    if before != after:
        raise RuntimeError("Device memory changed")
    with args.output.open("x", encoding="utf-8") as f:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    free_before=before,
                    free_after=after,
                    tests=cases,
                )
            ),
            file=f,
        )


if __name__ == "__main__":
    main()
