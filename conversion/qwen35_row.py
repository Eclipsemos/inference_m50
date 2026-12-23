"""Run the existing paired vocabulary weights as single-row W8A16 products."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .block import Step
from .build_linear_row import pack, K, LARGE
from .g32e8 import LANES
from .graph import plan
from .qwen35_head import paired_join
from .qwen35_kernels import Kernel, parallel, partition, tensor
from .qwen35_layout import product as original
from .qwen35_te import _half, N, pack as activation
from .qwen35_wide import out4
from .xh2_row import product, _row


def unpack(data):
    """Undo format_weight and direct_weight, restoring both logical K halves."""
    if data.shape != (2, 4, 2048, 4, 64) or data.dtype != np.int8:
        raise ValueError("Expected a paired vocabulary weight")
    a = data.reshape(-1, 2, 4, 1024, 64)
    b = np.empty_like(a)
    for i in range(0, 1024, 192):
        block = a[:, :, :, i : i + 192]
        b[:, :, :, i : i + 192] = (
            block.reshape(*a.shape[:3], 2, -1, 32).swapaxes(3, 4).reshape(block.shape)
        )
    x = b.transpose(0, 1, 3, 2, 4).copy().reshape(2, 4, 8, 4, 64, 4, 64)
    return x.transpose(0, 5, 1, 6, 2, 3, 4).reshape(N, 2, 16, 64).transpose(1, 0, 2, 3)


def repack(tiles):
    if len(tiles) != 4:
        raise ValueError("Expected a full paired vocabulary shard")
    x = np.stack([unpack(t) for t in tiles]).reshape(LARGE, 16, 64)
    tags = np.packbits((x[:, :, LANES] & 1).astype("u1"), axis=2, bitorder="little")
    if (
        not np.array_equal(tags[:, :, 0], tags[:, :, 1])
        or tags.min() < 107
        or tags.max() > 136
    ):
        raise ValueError("Invalid paired exponent")
    x[:, :, LANES] &= -2
    e = tags[:, :, :1].astype("i2") - 127
    return np.frombuffer(
        b"".join(pack(x.transpose(1, 2, 0), e.transpose(1, 2, 0))), "i1"
    )


@lru_cache(None)
def cast():
    c = Kernel([tensor("final", (1, K))], [_row("x", K)])
    partition(c, 10, 4 * K // 32)
    partition(c, 11, 2 * K // 32)
    with c.loop(6, K // 128):
        for j in range(4):
            c.load(10 + j, 10, 4 * j)
        for j in range(4):
            _half(c, 10 + j, 11)
            c.add(11, 2)
        c.add(10, 16)
    return parallel(c, "qwen35_te_pack")


def load4(c, ptr):
    for j in range(4):
        c.word((2 * j) << 20 | ptr << 15 | 5 << 12 | (22 + j) << 7 | 3, "lhu")
    for j in range(4):
        f = 11 + 4 * j
        c.word(122 << 25 | (22 + j) << 15 | f << 7 | 83, "fp_raw")
    for f in (11, 15, 19, 23):
        c.word(32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw")
    c.add(ptr, 8)


@lru_cache(None)
def expand():
    c = Kernel([_row("y", LARGE)], [tensor("out", (1, LARGE))])
    partition(c, 10, 2 * LARGE // 32)
    partition(c, 11, 4 * LARGE // 32)
    with c.loop(6, LARGE // 128):
        load4(c, 10)
        out4(c, 11, (11, 15, 19, 23))
    return parallel(c, "qwen35_te_reduce_join")


def upgrade(programs):
    """Keep the prefix, embedding, residual-split shards and merge order intact."""
    p = programs[0]
    weights = p.constants.copy()
    steps = p.steps.copy()
    uses = Counter(name for step in steps for name in step.inputs)
    starts = [i for i, s in enumerate(steps) if s.outputs == ("logits.a0",)]
    if len(starts) != 1 or steps[starts[0]] != Step(
        activation(K, 0, sparse_write=True, chunk=1, wide=True),
        ("final",),
        ("logits.a0",),
    ):
        raise ValueError("Expected the wide 0.8B vocabulary activation")
    indices = [i for i, s in enumerate(steps) if s.data == paired_join()]
    if not indices:
        raise ValueError("Expected paired vocabulary shards")
    for i in reversed(indices):
        leaf = steps[i]
        items = steps[i - 4 : i]
        if i <= starts[0] + 4 or leaf.inputs != tuple(s.outputs[0] for s in items):
            raise ValueError("Invalid paired vocabulary order")
        if len(leaf.outputs) != 1 or not leaf.outputs[0].startswith("logits.y"):
            raise ValueError("Expected a vocabulary join")
        row = int(leaf.outputs[0].removeprefix("logits.y")) - 7 * N
        if row < 0 or row % LARGE or row + LARGE > 248320:
            raise ValueError("Invalid paired vocabulary position")
        tiles = []
        for j, s in enumerate(items):
            n = row + 2 * j * N
            b = f"logits.b{n}_0"
            if (
                s.inputs != ("logits.a0", b)
                or s.outputs != (f"logits.te{n}_0",)
                or uses[b] != 1
                or uses[s.outputs[0]] != 1
                or s.data != original(N, resident=True, strided=True, burst=True)
            ):
                raise ValueError("Expected private paired vocabulary tiles")
            tiles.append(weights.pop(b))
        key = f"logits.w8_{row}"
        out = f"logits.row_{row}"
        weights[key] = repack(tiles)
        steps[i - 4 : i + 1] = [
            Step(product(LARGE), ("logits.x", key), (out,)),
            Step(expand(), (out,), leaf.outputs),
        ]
    steps.insert(starts[0], Step(cast(), ("final",), ("logits.x",)))
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "cache_bytes", "feeds")):
        raise ValueError("Changed decoder state interface")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}
