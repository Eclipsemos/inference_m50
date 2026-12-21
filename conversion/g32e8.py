"""Physical XH2 G32E8 representation observed at the BFP cast output."""

import numpy as np

# Each pair of 32-byte blocks uses the same exponent. Its eight bits occupy
# the low bits of even lanes in each block's second half.
LANES = np.r_[16:32:2, 48:64:2]


def encode(x):
    if (
        x.dtype != np.float16
        or x.ndim < 1
        or x.shape[-1] % 64
        or not x.size
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite FP16 groups of 64")
    a = np.ascontiguousarray(x).reshape(-1, 64)
    e = (
        np.maximum((a.view(np.uint16) & 0x7FFF).max(axis=1) >> 10, 1).astype(np.int32)
        + 106
    )
    scaled = np.ldexp(a.astype(np.float32), 127 - e[:, None])
    y = np.rint(scaled).clip(-128, 127).astype(np.int8)
    reduced = np.rint(scaled[:, LANES] * 0.5).clip(-64, 63).astype(np.int8) * 2
    tag = ((e[:, None] >> (np.arange(16) % 8)) & 1).astype(np.int8)
    y[:, LANES] = reduced | tag
    return y.reshape(x.shape)


def decode(data):
    if data.dtype != np.int8 or data.ndim < 1 or data.shape[-1] % 64 or not data.size:
        raise ValueError("Expected signed G32E8 bytes")
    y = data.reshape(-1, 64).copy()
    tags = np.packbits((y[:, LANES] & 1).astype(np.uint8), axis=1, bitorder="little")
    if np.any(tags[:, 0] != tags[:, 1]) or tags.min() < 107 or tags.max() > 136:
        raise ValueError("Invalid FP16-derived exponent")
    y[:, LANES] &= -2
    return np.ldexp(
        y.astype(np.float32), tags[:, 0, None].astype(np.int32) - 127
    ).reshape(data.shape)


def activation_bytes(x):
    if x.ndim != 2 or x.shape[1] != 2048:
        raise ValueError("Expected 2048 columns")
    return (
        encode(x)
        .reshape(len(x), 8, 4, 64)
        .transpose(2, 0, 1, 3)
        .reshape(4, len(x), 512)
    )


def digits(a, b, bits):
    """Pack one signed A8 vector and W4/W8 matrix into a single TE call."""
    if (
        bits not in (4, 8)
        or a.dtype != np.int8
        or b.dtype != np.int8
        or a.shape != (2048,)
        or b.ndim != 2
        or b.shape[0] != 2048
        or not 1 <= b.shape[1] <= 4096 // bits
    ):
        raise ValueError("Expected int8 vector and matrix fitting a 2048 tile")
    if bits == 4 and (b.min() < -8 or b.max() > 7):
        raise ValueError("Weights exceed signed INT4")
    # Four independent windows keep partials in [-1024,1536] for exact FP16.
    x = np.zeros((4, 8, 2048), np.float16)
    for j in range(4):
        s = slice(512 * j, 512 * (j + 1))
        x[j, :, s] = (a[s] >> np.arange(8)[:, None]) & 1
    parts = [(b >> i) & 3 for i in range(0, bits - 2, 2)] + [b >> (bits - 2)]
    return x.reshape(1, 32, 2048), np.concatenate(parts, axis=1).astype(np.float16)[
        None
    ]


def combine(y, bits):
    if (
        bits not in (4, 8)
        or y.dtype != np.float16
        or y.shape[:2] != (1, 32)
        or y.ndim != 3
        or not 0 < y.shape[-1] <= 2048
        or y.shape[-1] % (bits // 2)
    ):
        raise ValueError("Invalid TE digit output")
    z = y.reshape(4, 8, bits // 2, -1).sum(axis=0, dtype=np.int32)
    return np.einsum(
        "i,j,ijn->n",
        np.array([1, 2, 4, 8, 16, 32, 64, -128], np.int32),
        4 ** np.arange(bits // 2, dtype=np.int32),
        z,
    )
