"""Plan FP16 matrix products on one M50 using the project's native TE tiles."""

from dataclasses import dataclass
from math import prod
import numpy as np

from .build_te import build, build_shape
from inference import xh2_runtime as rt
from inference.xh2_te import N, LARGE


@dataclass(frozen=True)
class MatMulPlan:
    """Logical dimensions in A[M,K] @ B[K,N] order. One reusable device tile."""

    m: int
    k: int
    n: int

    def __post_init__(self):
        if any(type(d) is not int or d < 1 for d in self.shape):
            raise ValueError("Expected three positive integer dimensions")

    @property
    def shape(self):
        return (self.m, self.k, self.n)

    def _grid(self, size):
        return tuple((d + size - 1) // size for d in self.shape)

    @property
    def tile(self):
        # Prefer a single launch when possible. For larger products minimize
        # padded work, breaking ties in favor of fewer host round trips.
        if max(self.shape) <= LARGE:
            return N if max(self.shape) <= N else LARGE
        return min((LARGE, N), key=lambda t: prod(self._grid(t)) * t**3)

    @property
    def grid(self):
        return self._grid(self.tile)

    def compile(self, device=0):
        """Bind a reusable callable. Device allocations are independent of grid size."""
        data = build_shape(*self.shape) if prod(self.grid) == 1 else build(self.tile)
        return MatMul(self, rt.load_bytes(data, rt.Option(device)))


def _slices(length, size):
    for start in range(0, length, size):
        yield slice(start, min(start + size, length))


def _pad(block, size):
    rows, cols = block.shape
    if rows == cols == size:
        return block
    padded = np.zeros((size, size), np.float16)
    padded[:rows, :cols] = block
    return padded


class MatMul:
    def __init__(self, plan, module):
        self.plan = plan
        self.module = module

    def _product(self, a, b):
        self.module.set_input("a", a[None])
        self.module.set_input("b", b[None])
        self.module.run(sync=True)
        return self.module.get_output("y").numpy()[0]

    def __call__(self, a, b):
        """Synchronous FP16 product. Only the split-K reduction runs on the host."""
        m, k, n = self.plan.shape
        for x, shape in ((a, (m, k)), (b, (k, n))):
            if (
                not isinstance(x, np.ndarray)
                or x.shape != shape
                or x.dtype != np.float16
            ):
                raise ValueError(f"Expected a float16 matrix of shape {shape}")
        if prod(self.plan.grid) == 1:
            return self._product(a, b)
        size = self.plan.tile
        y = np.empty((m, n), np.float16)
        for rows in _slices(m, size):
            for cols in _slices(n, size):
                out = y[rows, cols]
                h, w = out.shape
                acc = np.zeros(out.shape, np.float32) if k > size else None
                for inner in _slices(k, size):
                    block = self._product(
                        _pad(a[rows, inner], size), _pad(b[inner, cols], size)
                    )[:h, :w]
                    if acc is None:
                        out[...] = block
                    else:
                        acc += block
                if acc is not None:
                    out[...] = acc
        return y
