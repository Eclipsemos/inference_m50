"""Experimental paired Q/K and value/gate W8 projections for 0.8B linear attention."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .block import Step
from .compile_graph import load
from .graph import plan
from .qwen35_conv import projected_conv
from .qwen35_gate import gate_pack
from .qwen35_layout import product
from .qwen35_paired_mlp import pack, quant, weights

LAYERS = tuple(i for i in range(24) if i % 4 != 3)
NAMES = ("qkv.b0_0", "qkv.b2048_0", "qkv.b4096_0", "gate.b0_0")


def _layers(values):
    layers = tuple(values)
    if (
        not layers
        or any(type(i) is not int or i not in LAYERS for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("Expected distinct linear attention layer numbers")
    return layers


def prepare(p, x, *, layers=LAYERS, damp=0.15):
    layers = _layers(layers)
    if x.ndim != 3 or x.shape[1:] != (len(LAYERS), 1024) or not len(x):
        raise ValueError("Expected calibration for all 18 linear attention layers")
    for j, i in enumerate(LAYERS):
        if i not in layers:
            continue
        keys = [f"layers.{i}.{k}" for k in NAMES]
        for first, second in (keys[:2], keys[2:]):
            matrix = np.concatenate([weights(p.constants[k]) for k in (first, second)])
            q = quant(matrix, np.ascontiguousarray(x[:, j]), damp=damp)
            yield first, pack(*np.split(q, 2))


def upgrade(programs, packed):
    if set(programs) != {0}:
        raise ValueError("Expected one decoder")
    p = programs[0]
    weights_out = p.constants.copy()
    uses = Counter(name for s in p.steps for name in s.inputs)
    uses.update(p.outputs)
    keys = {f"layers.{i}.{k}" for i in LAYERS for k in NAMES[::2]}
    selected = keys
    if "layers" in packed:
        marker = packed["layers"]
        if marker.ndim != 1 or marker.dtype != np.int32:
            raise ValueError("Invalid layer selection")
        layers = _layers(marker.tolist())
        selected = {f"layers.{i}.{k}" for i in layers for k in NAMES[::2]}
        if set(packed) != selected | {"layers"}:
            raise ValueError("Missing or unexpected selected attention tiles")
    elif set(packed) != keys:
        raise ValueError("Expected exactly 36 paired attention tiles")
    data = product(2048, resident=True, strided=True, burst=True)
    steps = []
    pending = {}
    seen = set()
    for s in p.steps:
        if s.data == projected_conv():
            prefix = s.outputs[0].removesuffix("conv_silu")
            names = [prefix + k for k in NAMES]
            outputs = [k.replace(".b", ".te") for k in names]
            expected = [
                Step(data, (prefix + "qkv.a0", key), (out,))
                for key, out in zip(names, outputs)
            ]
            if (
                names[0] not in keys
                or names[0] in seen
                or steps[-4:] != expected
                or s.inputs != (*outputs[:3], prefix + "conv")
                or any(uses[k] != 1 for k in (*names, *outputs))
                or any(k not in weights_out for k in names)
            ):
                raise ValueError("Expected private QKV and gate projections")
            seen.update(names[::2])
            if names[0] not in selected:
                pending[outputs[3]] = None
                steps.append(s)
                continue
            for first, second in (names[:2], names[2:]):
                tile = packed[first]
                if tile.shape != (2, 4, 2048, 4, 64) or tile.dtype != np.int8:
                    raise ValueError("Invalid paired attention weight")
                weights_out[first] = tile
                del weights_out[second]
            steps[-4:] = expected[::2]
            pending[outputs[3]] = outputs[2]
            s = Step(
                projected_conv(paired=True),
                (outputs[0], outputs[2], s.inputs[3]),
                s.outputs,
            )
        elif s.data == gate_pack("swiglu"):
            if len(s.inputs) != 2 or s.inputs[0] not in pending:
                raise ValueError("Missing paired value and gate")
            value = pending.pop(s.inputs[0])
            if value is not None:
                s = Step(
                    gate_pack("swiglu", paired=True),
                    (value, s.inputs[1]),
                    s.outputs,
                )
        steps.append(s)
    if pending or seen != keys:
        raise ValueError("Incomplete paired linear attention graph")
    layout = plan(
        steps,
        weights_out,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "feeds", "cache_bytes")):
        raise ValueError("Changed linear attention interface")
    return {0: replace(p, steps=steps, constants=weights_out, plan=layout)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument(
        "--layers",
        type=int,
        choices=LAYERS,
        nargs="+",
        help="Pair only these linear attention layers (zero-based)",
    )
    parser.add_argument(
        "--damp", type=float, default=0.15, help="GPTQ damping in (0, 1] (default 0.15)"
    )
    args = parser.parse_args()
    layers = _layers(args.layers if args.layers is not None else LAYERS)
    tiles = dict(
        prepare(
            load(args.model)[0],
            np.load(args.calibration, allow_pickle=False),
            layers=layers,
            damp=args.damp,
        )
    )
    if args.layers is not None:
        tiles["layers"] = np.array(layers, np.int32)
    with args.o.open("xb") as f:
        np.savez(f, **tiles)
