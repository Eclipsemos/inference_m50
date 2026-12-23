"""Mixed vocabulary projection for the preformatted, tied 0.8B text model."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .compile_graph import load, save
from .graph import plan
from .prepack_te import pack_weight, direct_weight
from .qwen35 import TABLE, VOCAB, fp32
from .qwen35_kernels import Kernel, tensor, parallel, partition
from .qwen35_layout import format_weight, product
from .qwen35_te import N, WIDTH, _rows, pack, reduce_join
from .qwen35_wide import out4

SIZES = (N,) * 8


def paired_weight(rows):
    """Put two sets of vocabulary columns in disjoint halves of the K axis."""
    if rows.shape != (2 * N, WIDTH) or rows.dtype != np.int16:
        raise ValueError("Expected two BF16 vocabulary tiles")
    w = fp32(rows).reshape(2, N, WIDTH).transpose(1, 0, 2).reshape(N, N)
    return format_weight(direct_weight(pack_weight(w.T[None].astype("f2")), N), N)


def reduce2(c, ptr, *, fused=False):
    """Return four FP32 logits in f11,15,19,23 from the next two FP16 rows."""
    c.r("add", 20, ptr, 22)
    c.i("ld", 23, ptr, 0)
    c.i("ld", 24, 20, 0)
    for j in range(4):
        for i in range(2):
            f = 10 + 4 * j + (1 - i if fused else i)
            c.word(122 << 25 | (23 + i) << 15 | f << 7 | 83, "fp_raw")
            if j < 3:
                c.i("srli", 23 + i, 23 + i, 16)
    for j in range(4):
        for i in range(2):
            f = 10 + 4 * j + i
            c.word(32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw")
    if fused:
        for f in (11, 15, 19, 23):
            c.fma(f, f - 1, 6)
    else:
        # Retain the serialized paired_join signature of existing checkpoints.
        for f in (11, 15, 19, 23):
            c.fp("mul", f, f, 6)
        for f in (11, 15, 19, 23):
            c.fp("add", f, f, f - 1)
    c.add(ptr, 8)


def stripe(c, i):
    # Each hart consumes N/32 columns. The next logical tile starts two
    # rows later, at the same column offset within its physical product.
    ptr = 10 + i // 2
    if i % 2:
        c.li(7, 4 * N - 2 * N // 32)
        c.r("add", ptr, ptr, 7)
    else:
        partition(c, ptr, N // 32 * 2)
    return ptr


@lru_cache(None)
def paired_join():
    c = Kernel([_rows(f"y{i}", N, 0, 1) for i in range(4)], [tensor("out", (1, 8 * N))])
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    partition(c, 14, N // 32 * 4)
    for i in range(8):
        ptr = stripe(c, i)
        with c.loop(6, N // 128):
            reduce2(c, ptr)
            out4(c, 14, (11, 15, 19, 23))
        c.li(7, 4 * N - 4 * N // 32)
        c.r("add", 14, 14, 7)
    return parallel(c, "qwen35_te_reduce_join")


def paired_shards(compact):
    """Each index covers 16384 consecutive IDs. Never pair the partial tile."""
    return (*range(1, 5), *range(8, 15)) if compact else tuple(range(8, 15))


def upgrade(programs, *, compact=False):
    if set(programs) != {0}:
        raise ValueError("Expected one decoder")
    p = programs[0]
    weights = p.constants.copy()
    table = weights[TABLE]
    if (
        table.shape != (VOCAB, WIDTH)
        or table.dtype != np.int16
        or p.outputs != ("logits",)
    ):
        raise ValueError("Expected a tied BF16 0.8B table")
    steps = p.steps.copy()
    uses = Counter(x for s in steps for x in s.inputs)
    indices = [i for i, s in enumerate(steps) if s.outputs == ("logits.a0",)]
    if (
        len(indices) != 1
        or steps[indices[0]].inputs != ("final",)
        or steps[indices[0]].data != pack(WIDTH, 0, sparse_write=True, chunk=1)
    ):
        raise ValueError("Expected the scheduled vocabulary activation")
    if len(steps) <= indices[0] + 9 * 15:
        raise ValueError("Incomplete vocabulary graph")
    # Compact also pairs four interior shards. The embedding is never modified.
    changes = []
    for shard in paired_shards(compact):
        start = indices[0] + 1 + 9 * shard
        items = steps[start : start + 8]
        leaf = steps[start + 8]
        if (
            leaf.data != reduce_join(SIZES, chunk=1)
            or leaf.inputs != tuple(s.outputs[0] for s in items)
            or leaf.outputs != (f"logits.y{(8 * shard + 7) * N}",)
        ):
            raise ValueError("Unexpected vocabulary join")
        for j, s in enumerate(items):
            row = (8 * shard + j) * N
            b = f"logits.b{row}_0"
            if (
                s.inputs != ("logits.a0", b)
                or s.outputs != (f"logits.te{row}_0",)
                or s.data != product(N)
                or uses[b] != 1
                or uses[s.outputs[0]] != 1
                or b not in weights
            ):
                raise ValueError("Expected private preformatted vocabulary tiles")
        changes.append((start, 8 * shard * N))
    for start, row in reversed(changes):
        leaf = steps[start + 8]
        for j in range(0, 8, 2):
            i = row + j * N
            weights[steps[start + j].inputs[1]] = paired_weight(table[i : i + 2 * N])
            del weights[steps[start + j + 1].inputs[1]]
        steps[start : start + 9] = [
            *steps[start : start + 8 : 2],
            replace(leaf, inputs=leaf.inputs[::2], data=paired_join()),
        ]
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "feeds", "cache_bytes")):
        raise ValueError("Decoder interface changed")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument(
        "--compact", action="store_true", help="Pair 11 rather than 7 vocabulary shards"
    )
    args = parser.parse_args()
    if args.o.exists():
        parser.error("Expected a fresh destination")
    programs = upgrade(load(args.model), compact=args.compact)
    save(programs, args.o)
    print(
        args.o.stat().st_size,
        {k: programs[0].plan[k] for k in ("steps", "constant_bytes", "arena_bytes")},
    )
