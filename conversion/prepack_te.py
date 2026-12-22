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


def direct_weight(data, n):
    """Move the per-core four-tile transpose out of the execution path."""
    if (
        data.dtype != np.int8
        or data.shape != (2, 4, 8, 1024, 64)
        or type(n) is not int
        or not 1 <= n <= 2048
    ):
        raise ValueError("Expected an M9 B tile and 1..2048 columns")
    slabs = (n + 1023) // 1024
    # Input  [core, K_tile, K_group, N_group, N_tile, N_lane, K_lane].
    # Output [core, N_tile, K, N_group, N_lane].
    v = data[:slabs].reshape(slabs, 4, 8, 4, 4, 64, 64)
    return v.transpose(0, 4, 2, 1, 6, 3, 5).copy().reshape(slabs, 4, 2048, 4, 64)
