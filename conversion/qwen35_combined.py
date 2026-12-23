"""Combine adjacent K slices in attention output and MLP down projections."""

from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from functools import lru_cache
from dataclasses import replace
import numpy as np

from .block import Step
from .graph import plan
from .qwen35_gate import gate_pack
from .qwen35_mlp import mlp_pack
from .qwen35_wide import tile
from .qwen35_layout import product
from .compile_graph import load
from .qwen35_paired_mlp import quant, weights, pack


@lru_cache(None)
def split_product():
    """Private 1024-column result in two 512-column bands at offsets 0 and 1024."""
    from .build_te import build_shape

    return build_shape(
        4,
        2048,
        1024,
        narrow=True,
        local_rows=True,
        prepacked=True,
        trim_rows=True,
        direct=True,
        formatted=True,
        resident=True,
        strided=True,
        burst=True,
        split_columns=True,
    )


def split_attention(program):
    """Change the producer and its sole reader together for linked greedy decode."""
    uses = Counter(k for s in program.steps for k in s.inputs)
    uses.update(program.outputs)
    original = product(1024, resident=True, strided=True, burst=True)
    opts = dict(residual=True, sums=True, combine=True)
    target = tile(1024, 1, **opts)
    changes = {}
    for i, step in enumerate(program.steps):
        if not i or step.data != target:
            continue
        prev = program.steps[i - 1]
        if (
            prev.data == original
            and prev.outputs == step.inputs[:1]
            and step.inputs[0].endswith(".attn.te0_0")
            and uses[step.inputs[0]] == 1
        ):
            changes[i - 1] = split_product()
            changes[i] = tile(1024, 1, **opts, split_columns=True)
    return changes


def selected_keys(family):
    if family not in ("all", "attention", "down"):
        raise ValueError("Unknown projection family")
    names = []
    if family != "down":
        names.append("attn.b0_0")
    if family != "attention":
        names.extend(("down.b0_0", "down.b0_2048"))
    return {f"layers.{layer}.{k}" for layer in range(24) for k in names}


def prepare(p, x, *, family="all", damp=0.15):
    selected = selected_keys(family)
    if x.ndim != 3 or x.shape[1:] != (144, 1024) or not len(x):
        raise ValueError("Expected 144 calibration slices")
    for j in range(72):
        layer, k = divmod(j, 3)
        prefix = f"layers.{layer}." + ("attn" if not k else "down") + ".b0_"
        start = 2 * max(k - 1, 0)
        if prefix + str(1024 * start) not in selected:
            continue
        tiles = []
        for h in (0, 1):
            w = p.constants[prefix + str(1024 * (start + h))]
            if w.shape != (1, 4, 2048, 4, 64):
                raise ValueError("Expected single-core weights")
            # Reuse the two-core permutation and keep only the first slab.
            q = quant(
                weights(np.concatenate([w, w]))[:1024],
                np.ascontiguousarray(x[:, 2 * j + h]),
                damp=damp,
            )
            tiles.append(np.concatenate([q, q]))
        yield prefix + str(1024 * start), pack(*tiles)[:1].copy()


def upgrade(programs, packed):
    if set(programs) != {0}:
        raise ValueError("Expected one decoder")
    selected = set(packed)
    if not any(
        selected == selected_keys(family) for family in ("all", "attention", "down")
    ):
        raise ValueError("Expected complete attention, down or combined weights")
    p = programs[0]
    w = p.constants.copy()
    uses = Counter(k for s in p.steps for k in s.inputs)
    uses.update(p.outputs)
    packs = {
        gate_pack(op, paired=pair): (2, gate_pack(op, paired=pair, combine=True))
        for op, pair in (("swiglu", True), ("swiglu", False), ("sigmoid_mul", False))
    }
    for pair in (False, True):
        packs[mlp_pack(paired=pair)] = (4, mlp_pack(paired=pair, combine=True))
    code = product(1024, resident=True, strided=True, burst=True)
    steps = []
    seen = set()
    i = 0
    while i < len(p.steps):
        s = p.steps[i]
        i += 1
        if s.data not in packs:
            steps.append(s)
            continue
        count, new = packs[s.data]
        prefix = s.outputs[0].removesuffix("a0")
        if prefix + "b0_0" not in selected:
            steps.append(s)
            continue
        acts = tuple(prefix + f"a{1024 * j}" for j in range(count))
        keys = [prefix + f"b0_{1024 * j}" for j in range(count)]
        dst = tuple(prefix + f"te0_{1024 * j}" for j in range(count))
        products = [
            Step(code, (a, key), (out,)) for a, key, out in zip(acts, keys, dst)
        ]
        if (
            s.outputs != acts
            or list(p.steps[i : i + count]) != products
            or i + count >= len(p.steps)
            or any(uses[k] != 1 for k in (*acts, *keys, *dst))
            or any(k not in w for k in keys)
        ):
            raise ValueError(f"Expected private output projections at {prefix}")
        last = p.steps[i + count]
        sums = len(last.outputs) == 2
        if last.inputs[:-1] != dst or last.data != tile(
            1024, count, residual=True, sums=sums
        ):
            raise ValueError(f"Expected residual sum at {prefix}")
        for k in keys[::2]:
            if k not in packed:
                raise ValueError("Missing combined weight")
            v = packed[k]
            if v.shape != (1, 4, 2048, 4, 64) or v.dtype != np.int8:
                raise ValueError("Invalid combined weight")
            w[k] = v
            seen.add(k)
        for k in keys[1::2]:
            del w[k]
        steps.append(Step(new, s.inputs, acts[::2]))
        steps.extend(products[::2])
        steps.append(
            Step(
                tile(1024, count // 2, residual=True, sums=sums, combine=True),
                (*dst[::2], last.inputs[-1]),
                last.outputs,
            )
        )
        i += count + 1
    if seen != selected:
        raise ValueError("Incomplete projection family")
    layout = plan(
        steps, w, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "cache_bytes", "feeds")):
        raise ValueError("Changed decoder interface")
    return {0: replace(p, steps=steps, constants=w, plan=layout)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument("--family", choices=("all", "attention", "down"), default="all")
    parser.add_argument(
        "--damp", type=float, default=0.15, help="GPTQ damping in (0, 1] (default 0.15)"
    )
    args = parser.parse_args()
    tiles = dict(
        prepare(
            load(args.model)[0],
            np.load(args.calibration, allow_pickle=False),
            family=args.family,
            damp=args.damp,
        )
    )
    with args.o.open("xb") as f:
        np.savez(f, **tiles)
