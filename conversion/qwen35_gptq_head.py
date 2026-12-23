"""Calibrate the remaining full-width residual shards of the compact 0.8B head."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .block import Step
from .compile_graph import load, save
from .graph import plan
from .qwen35 import TABLE, VOCAB, fp32
from .qwen35_head import paired_join, paired_shards, SIZES
from .qwen35_layout import product
from .qwen35_paired_mlp import quant, pack
from .qwen35_te import N, WIDTH, reduce_join

SHARDS = tuple(i for i in range(15) if i not in paired_shards(True))


def validate(shards):
    if (
        not shards
        or any(type(s) is not int or s not in SHARDS for s in shards)
        or len(set(shards)) != len(shards)
    ):
        raise ValueError("Expected distinct residual vocabulary shards")


def prepare(table, calibration, *, shards=SHARDS):
    validate(shards)
    if table.shape != (VOCAB, WIDTH) or table.dtype != np.int16:
        raise ValueError("Expected tied 0.8B embeddings")
    for shard in shards:
        for j in range(4):
            row = (shard * 8 + j * 2) * N
            q = quant(fp32(table[row : row + 2 * N]), calibration)
            yield f"logits.b{row}_0", pack(q[:N], q[N:])


def upgrade(programs, packed, *, shards=SHARDS):
    """Use only complete calibrated shards. Keep the tail and input embedding."""
    if set(programs) != {0} or programs[0].outputs != ("logits",):
        raise ValueError("Expected a single text decoder")
    validate(shards)
    p = programs[0]
    weights = p.constants.copy()
    steps = p.steps.copy()
    uses = Counter(k for step in steps for k in step.inputs)
    uses.update(p.outputs)
    for shard in sorted(shards, reverse=True):
        base = shard * 8 * N
        names = [f"logits.te{base + j * N}_0" for j in range(8)]
        keys = [name.replace(".te", ".b") for name in names]
        output = (f"logits.y{base + 7 * N}",)
        leaf = Step(reduce_join(SIZES, chunk=1), tuple(names), output)
        end = steps.index(leaf)
        items = [
            Step(product(N), ("logits.a0", k), (n,))
            for k, n in zip(keys, names, strict=True)
        ]
        if (
            end < 8
            or steps[end - 8 : end] != items
            or any(uses[k] != 1 for k in (*names, *keys))
        ):
            raise ValueError("Expected eight private vocabulary products")
        for j, key in enumerate(keys):
            if key not in weights:
                raise ValueError("Missing residual vocabulary weights")
            if j % 2:
                del weights[key]
            else:
                if key not in packed:
                    raise ValueError("Missing calibrated vocabulary weights")
                tile = packed[key]
                if tile.dtype != np.int8 or tile.shape != (2, 4, 2048, 4, 64):
                    raise ValueError("Invalid calibrated vocabulary tile")
                weights[key] = tile
        steps[end - 8 : end + 1] = [
            *items[::2],
            Step(paired_join(), tuple(names[::2]), output),
        ]
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Changed decoder interface")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--shards", type=int, nargs="+", choices=SHARDS, default=SHARDS)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.o.exists():
        parser.error("Expected a new output path")
    programs = load(args.model)
    tiles = dict(
        prepare(
            programs[0].constants[TABLE],
            np.load(args.calibration, allow_pickle=False),
            shards=args.shards,
        )
    )
    save(upgrade(programs, tiles, shards=args.shards), args.o)
