"""Locate the earliest surviving byte changes in Qwen3.5-0.8B early VP caches."""

import numpy as np

from .qwen35_delta import CAP, EARLY_PREFIX
from .qwen35_vp import HEAD_ROW_BYTES
from .qwen35_vp_gqa import EARLY_START


def locate(name, offsets, length):
    """Map changed byte offsets to logical positions for 256-slot, ring-conv runs.

    A final snapshot cannot recover overwritten convolution samples. Report
    unused space separately, including the unused high end of the FP32 plane.
    """
    kind = name.rsplit(".", 1)[-1]
    ix = np.asarray(offsets)
    if (
        not 1 <= length <= CAP
        or ix.ndim != 1
        or ix.dtype.kind not in "iu"
        or not ix.size
    ):
        raise ValueError("Expected changed byte offsets and a valid sequence length")
    sizes = {
        "keys": 524288,
        "values": 524288,
        "state": 16 * CAP * HEAD_ROW_BYTES,
        "history": 6144 * 3 * 4,
    }
    if kind not in sizes or ix.min() < 0 or ix.max() >= sizes[kind]:
        raise ValueError("Invalid tensor or byte offset")
    ix = ix.astype(np.int64, copy=False)
    if kind == "history":
        slot = ix // 16 % 3
        # 512 groups per Q/K/V projection, each with three 16-byte slots.
        regions = ("query", "key", "value")
        group = ix // (512 * 48)
        t = length - 1 - (length - 1 - slot) % 3
        head = None
        valid = t >= 0
    elif kind == "state":
        head, x = np.divmod(ix, CAP * HEAD_ROW_BYTES)
        regions = ("key", "delta", "decay", "mirror")
        group = np.searchsorted([65536, 131072, 132096], x, side="right")
        delta = x - 65536
        mirror = x >= 132096
        t = np.select(
            [x < 65536, x < 131072, x < 132096],
            [x // 256, delta // 32768 * 128 + delta // 2 % 128, (x - 131072) // 4],
            default=(x - 132096) // 256,
        )
        valid = (t < length) & (~mirror | (t < EARLY_PREFIX))
    else:
        packed = ix >= 262144
        regions = ("fp32", "packed")
        group = packed
        tile, x = np.divmod(ix - 262144, 32768)
        head = np.where(packed, tile // 4, ix // 1024 % 2)
        row = (
            x // 256 % 64 * 4 + tile % 4
            if kind == "keys"
            else x // 16384 * 128 + x // 2 % 128
        )
        t = np.where(packed, row, ix // 2048)
        valid = (t < length) & (packed | (t < EARLY_START))

    result = dict(bytes=ix.size, unused=int(np.count_nonzero(~valid)))
    if valid.any():
        first = int(t[valid].min())
        mask = valid & (t == first)
        result.update(
            first=first,
            last=int(t[valid].max()),
            first_bytes=int(mask.sum()),
            first_regions={
                regions[i]: int(n) for i, n in enumerate(np.bincount(group[mask])) if n
            },
        )
        if head is not None:
            result["heads"] = np.unique(head[mask]).tolist()
    return result
