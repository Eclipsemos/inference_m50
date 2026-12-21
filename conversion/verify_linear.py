"""Exercise signed integer and scaled packed MatMul on both cards."""

import numpy as np

from .check_kernels import check, report
from .quant_linear import Weights, pack, build_linear


def cases(device):
    rng = np.random.default_rng(55)
    for bits in (4, 8):
        for m, k, n, g in [
            (1, 1, 1, 1),
            (3, 37, 13, 7),
            (4, 128, 32, 32),
            (2, 257, 17, 64),
        ]:
            limit = 1 << (bits - 1)
            q = rng.integers(-limit, limit, (k, n), dtype=np.int8)
            q.flat[0] = -limit
            a = rng.integers(-128, 128, (m, k), dtype=np.int8)
            a.flat[0] = -128
            shape = (m, k, n, bits, g)
            yield check(
                device,
                build_linear(*shape, integer=True),
                dict(x=a, weight=pack(q, bits, g)),
                dict(y=a.astype(np.int32) @ q),
            )
            w = rng.normal(size=(k, n)).astype(np.float32)
            w[:, 0] = 0
            wt = Weights.quantize(w, bits, g)
            x = rng.normal(size=(m, k)).astype(np.float32)
            yield check(
                device,
                build_linear(*shape),
                dict(x=x, weight=wt.packed, scale=wt.scales),
                dict(y=x @ wt.dequantize()),
                atol=3e-5,
                rtol=2e-5,
            )


if __name__ == "__main__":
    report(cases)
