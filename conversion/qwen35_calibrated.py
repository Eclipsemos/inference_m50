"""Repack paired output weights using a calibrated order for the G32E8 lanes."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .block import Step
from .compile_graph import load, save
from .g32e8 import LANES
from .graph import plan
from .qwen35 import TABLE, VOCAB
from .qwen35_head import paired_weight, paired_join, paired_shards, SIZES
from .qwen35_kernels import Kernel, parallel, partition, tensor
from .qwen35_layout import product
from .qwen35_te import N, WIDTH, pack, reduce_join


def order(calibration):
    if (
        calibration.ndim != 2
        or calibration.shape[1] != WIDTH
        or not len(calibration)
        or calibration.dtype != np.float32
        or not np.isfinite(calibration).all()
    ):
        raise ValueError("Expected finite FP32 final normalization rows")
    importance = np.mean(calibration.astype("f8") ** 2, axis=0)
    indices = np.arange(WIDTH, dtype="i4")
    reduced = np.isin(indices % 64, LANES)
    small = np.argsort(importance, kind="stable")[: reduced.sum()]
    indices[~reduced] = np.setdiff1d(indices, small)
    indices[reduced] = np.sort(small)
    return indices


def gather():
    c = Kernel(
        [tensor("x", (1, WIDTH)), tensor("offset", (WIDTH,), "int32")],
        [tensor("out", (1, WIDTH))],
    )
    for ptr in (11, 12):
        partition(c, ptr, 4 * WIDTH // 32)
    with c.loop(6, WIDTH // (32 * 4)):
        for j in range(4):
            c.i("lw", 13 + j, 11, j * 4)
        for j in range(4):
            # Limit even a malformed offset to aligned words in this row.
            c.i("andi", 13 + j, 13 + j, -4)
            c.word(52 << 20 | (13 + j) << 15 | 1 << 12 | (13 + j) << 7 | 19, "slli")
            c.i("srli", 13 + j, 13 + j, 52)
            c.r("add", 13 + j, 10, 13 + j)
        for j in range(4):
            c.i("lw", 13 + j, 13 + j, 0)
        for j in range(4):
            c.store_word(13 + j, 12)
            c.add(12, 4)
        c.add(11, 16)
    return parallel(c, "qwen35_te_pack")


def upgrade(programs, calibration):
    """Modify a compact M11.31 vocabulary and keep the original input embedding."""
    if set(programs) != {0}:
        raise ValueError("Expected one decoder")
    perm = order(calibration)
    p = programs[0]
    weights = p.constants.copy()
    table = weights[TABLE]
    if (
        table.shape != (VOCAB, WIDTH)
        or table.dtype != np.int16
        or p.outputs != ("logits",)
    ):
        raise ValueError("Expected the 0.8B text model")
    steps = p.steps.copy()
    uses = Counter(k for s in steps for k in s.inputs)
    first = steps.index(
        Step(pack(WIDTH, 0, sparse_write=True, chunk=1), ("final",), ("logits.a0",))
    )
    offset = first + 1
    changes = []
    for shard in range(15):
        paired = shard in paired_shards(True)
        count = 4 if paired else 8
        if offset + count >= len(steps):
            raise ValueError("Incomplete vocabulary")
        leaf = steps[offset + count]
        items = steps[offset : offset + count]
        base = shard * 8 * N
        if leaf != Step(
            paired_join() if paired else reduce_join(SIZES, chunk=1),
            tuple(s.outputs[0] for s in items),
            (f"logits.y{base + 7 * N}",),
        ):
            raise ValueError("Expected compact vocabulary order")
        for j, s in enumerate(items):
            row = base + j * N * (2 if paired else 1)
            key = f"logits.b{row}_0"
            if (
                s != Step(product(N), ("logits.a0", key), (f"logits.te{row}_0",))
                or key not in weights
                or uses[key] != 1
                or uses[s.outputs[0]] != 1
            ):
                raise ValueError("Expected a private output tile")
        # Keep shards 0, 5 and 6 and the partial tail at residual precision.
        if paired or shard == 7:
            changes.append((offset, base, count))
        offset += count + 1
    for i, base, count in reversed(changes):
        items = steps[i : i + count]
        for s in items:
            del weights[s.inputs[1]]
        keep = []
        for j, s in enumerate(items[:: count // 4]):
            row = base + 2 * N * j
            key = s.inputs[1]
            weights[key] = paired_weight(table[row : row + 2 * N, perm])
            keep.append(replace(s, inputs=("logits.reordered", key)))
        steps[i : i + count + 1] = [
            *keep,
            Step(
                paired_join(),
                tuple(s.outputs[0] for s in keep),
                steps[i + count].outputs,
            ),
        ]
    weights["logits.offset"] = perm * 4
    steps[first:first] = [
        Step(gather(), ("final", "logits.offset"), ("logits.channels",)),
        Step(
            pack(WIDTH, 0, sparse_write=True, chunk=1, wide=True),
            ("logits.channels",),
            ("logits.reordered",),
        ),
    ]
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "feeds", "cache_bytes")):
        raise ValueError("Changed decoder interface")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    a = parser.parse_args()
    if a.o.exists():
        parser.error("Expected a new output path")
    save(upgrade(load(a.path), np.load(a.rows, allow_pickle=False)), a.o)
