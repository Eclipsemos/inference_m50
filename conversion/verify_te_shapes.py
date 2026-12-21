"""Check native padding, split-K reduction and tail tiles on a single M50."""

import argparse
import json
from math import prod

import numpy as np

from .te_matmul import MatMulPlan
from .verify_te import digest, guarded, check_guards
from inference import xh2_runtime as rt

CASES = (
    (1, 1, 1),
    (37, 127, 259),
    (257, 2048, 59),
    (2051, 2077, 73),
    (63, 4097, 97),
    (4099, 33, 41),
    (47, 53, 4101),
    (2051, 4099, 2053),
    (6145, 2049, 2049),
)


def sample(shape):
    """Use dense integer products or row selection for an exact CPU reference."""
    m, k, n = shape
    rng = np.random.default_rng(54)
    b = rng.integers(-3, 4, size=(n, k), dtype=np.int16).astype(np.float16).T
    if prod(shape) <= 30_000_000:
        a = rng.integers(-1, 2, size=(m, k), dtype=np.int16)
        if shape == (1, 1, 1):
            a[0, 0], b[0, 0] = -1, 3
        return (
            a.astype(np.float16),
            b,
            (a.astype(np.int32) @ b.astype(np.int32)).astype(np.float16),
        )
    a = np.zeros((m, k), np.float16)
    y = np.zeros((m, n), np.float32)
    # The first and last output rows exercise both ends of each K slice.
    for start in range(0, k, 2048):
        stop = min(k, start + 2048)
        index = rng.integers(start, stop, size=m)
        index[0], index[-1] = start, stop - 1
        a[np.arange(m), index] = 1
        y += b[index]
    return a, b, y.astype(np.float16)


def verify(shape, device):
    plan = MatMulPlan(*shape)
    op = plan.compile(device)
    guards = guarded(op.module)
    a, b, target = sample(shape)
    output = op(a, b)
    np.testing.assert_array_equal(output, target)
    check_guards(guards)
    # Change inputs and result on the same allocations to detect stale data.
    np.testing.assert_array_equal(op(-a, b[:, ::-1]), -target[:, ::-1])
    check_guards(guards)
    return dict(
        shape=shape,
        tile=plan.tile,
        grid=plan.grid,
        launches=prod(plan.grid),
        output_sha256=digest(output.tobytes()),
        elements=output.size,
    )


def run(device):
    before = rt.free_bytes(device)
    results = [verify(shape, device) for shape in CASES]
    after = rt.free_bytes(device)
    if before != after:
        raise ValueError("Device free memory changed")
    return dict(device=device, free_before=before, free_after=after, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    print(json.dumps(run(parser.parse_args().device)))
