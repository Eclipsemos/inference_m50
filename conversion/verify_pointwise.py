"""Pointwise kernel comparisons on M50."""

import numpy as np

from .pointwise import BINARY, UNARY, build_pointwise
from .check_kernels import check, report


def cases(device):
    x = np.linspace(-100, 100, 2053, dtype=np.float32)
    x[0:5] = [0, -0.0, -0.01, 0.02, -2.0]
    b = np.random.default_rng(56).uniform(0.1, 3, x.shape).astype(np.float32)
    sigmoid = 1 / (1 + np.exp(-x.astype(np.float64)))
    refs = dict(
        add=x + b,
        sub=x - b,
        mul=x * b,
        div=x / b,
        relu=np.maximum(x, 0),
        sigmoid=sigmoid,
        silu=x * sigmoid,
        swiglu=x * sigmoid * b,
    )
    for op in BINARY + UNARY:
        inputs = dict(x=x, b=b) if op in BINARY else dict(x=x)
        yield check(
            device,
            build_pointwise(op, x.shape),
            inputs,
            dict(y=refs[op].astype(np.float32)),
            rtol=2e-6,
            atol=2e-7,
        )


if __name__ == "__main__":
    report(cases)
