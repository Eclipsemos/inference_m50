"""Prepare resident XH2 weights in the per-core, per-tile B layout."""

import numpy as np
from .g32e8 import encode


def pack_weight(b):
    if (
        b.dtype != np.float16
        or b.ndim != 3
        or b.shape[0] != 1
        or not all(1 <= d <= 2048 for d in b.shape[1:])
    ):
        raise ValueError("Expected a [1,K,N] half precision weight tile")
    _, k, n = b.shape
    x = np.zeros((2048, 2048), np.float16)
    x[:n, :k] = b[0].T
    return encode(x).reshape(2, 1024, 8, 4, 64).transpose(0, 3, 2, 1, 4).copy()
