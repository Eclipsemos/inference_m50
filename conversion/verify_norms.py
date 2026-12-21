"""Compare normalization, stable Softmax and split-half RoPE with CPU references."""

import numpy as np
from .norms import build_rms, build_softmax, build_rope, rotary_table
from .check_kernels import check, report


def cases(device):
    rng = np.random.default_rng(57)

    def run(data, x, target, **kw):
        return check(
            device,
            data,
            dict(x=x, **kw),
            dict(y=target.astype(np.float32)),
            atol=2e-6,
            rtol=3e-6,
        )

    for width in (1, 65, 1024):
        x = rng.normal(size=(4, width)).astype(np.float32)
        x[0] = 0
        x[1] *= 1e-5
        w = rng.normal(size=width).astype(np.float32)
        y = (
            x
            * w
            / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-6)
        )
        yield run(build_rms(x.shape), x, y, weight=w)
    for start in (0, 8191):
        x = rng.normal(size=(5, 3, 64)).astype(np.float32)
        phase = rotary_table(5, 64, start, 1e6)
        a, b = np.split(x.astype(np.float64), 2, axis=-1)
        radians = np.arange(start, start + 5)[:, None, None] / 1e6 ** (
            np.arange(32) / 32
        )
        z = (a + 1j * b) * np.exp(1j * radians)
        yield run(
            build_rope(*x.shape), x, np.concatenate([z.real, z.imag], -1), phase=phase
        )
    for shape, causal in [
        ((3, 1), False),
        ((3, 4, 129), False),
        ((5, 5), True),
        ((5, 37), True),
    ]:
        x = rng.normal(size=shape).astype(np.float32)
        x[0] = 10000
        x[1, ..., 0] = -10000
        v = x.astype(np.float64)
        if causal:
            v[np.triu_indices(shape[0], shape[1] - shape[0] + 1, shape[1])] = -np.inf
        p = np.exp(v - v.max(-1, keepdims=True))
        yield run(build_softmax(shape, causal=causal), x, p / p.sum(-1, keepdims=True))


if __name__ == "__main__":
    report(cases)
