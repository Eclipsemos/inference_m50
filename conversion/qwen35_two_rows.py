"""Fold weight corrections into two activation rows for Qwen3.5 decoding."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .g32e8 import LANES
from .graph import plan
from .qwen35_gate import gate_pack, normalized_gate
from .qwen35_layout import product
from .qwen35_mlp import mlp_pack
from .qwen35_rms import scale_pack
from .qwen35_wide import tile


def rescale(data):
    """Rebalance the two G32E8 halves without rounding any stored mantissa."""
    from .qwen35_row import unpack
    from .qwen35_paired_mlp import pack

    if data.shape not in ((1, 4, 2048, 4, 64), (2, 4, 2048, 4, 64)):
        raise ValueError("Expected one or two projection slabs")
    single = len(data) == 1
    x = unpack(np.concatenate([data, data]) if single else data).copy()
    tags = np.packbits((x[..., LANES] & 1).astype("u1"), axis=-1, bitorder="little")
    e = tags[..., 0].astype("i2")
    if not np.array_equal(e, tags[..., 1]) or e.min() < 107 or e.max() > 136:
        raise ValueError("Invalid projection exponent")
    e[0] += 2
    e[1] -= 4
    x[..., LANES] &= -2
    if np.any(x[(e < 107) | (e > 136)]):
        raise ValueError("Cannot rescale a nonzero projection group exactly")
    x[..., LANES] |= ((e.clip(107, 136)[..., None] >> (np.arange(16) % 8)) & 1).astype(
        "i1"
    )
    out = pack(*x)
    return out[:1].copy() if single else out


def fold(p, *, scaled_rows=False):
    """Change the packing and every reduction of each private product together."""
    uses = Counter(k for s in p.steps for k in s.inputs)
    uses.update(p.outputs)
    products = {
        product(n, resident=True, strided=True, burst=True): n
        for n in (1024, 1536, 2048)
    }
    opts = dict(two_rows=True, scaled_rows=scaled_rows)
    keys = []
    attention = {
        normalized_gate(): normalized_gate(**opts),
        gate_pack("sigmoid_mul"): gate_pack("sigmoid_mul", **opts),
    }
    steps = list(p.steps)
    changes = {}
    layers = 0

    def check(start, stop, widths, *, shared=False):
        src, dst = steps[start], steps[stop]
        group = steps[start + 1 : stop]
        if (
            tuple(products.get(t.data) for t in group) != widths
            or any(
                len(t.inputs) != 2
                or len(t.outputs) != 1
                or t.inputs[1] not in p.constants
                for t in group
            )
            or tuple(t.outputs[0] for t in group) != dst.inputs[: len(group)]
            or any(uses[t.outputs[0]] != 1 for t in group)
        ):
            raise ValueError("Expected private residual-split projections")
        if scaled_rows:
            for t in group:
                key = t.inputs[1]
                if uses[key] != 1:
                    raise ValueError("Expected private weights for exponent adjustment")
                keys.append(key)
        inputs = tuple(t.inputs[0] for t in group)
        expected = src.outputs * len(group) if shared else src.outputs
        if inputs != expected or any(uses[k] != n for k, n in Counter(inputs).items()):
            raise ValueError("Expected private projection inputs")

    for i, s in enumerate(steps):
        if s.data != mlp_pack():
            continue
        # Each block is attention gate, two products, residual, RMS pack,
        # four gate/up products, SwiGLU, four down products and residual.
        if (
            i < 9
            or i + 5 >= len(steps)
            or steps[i - 9].data not in attention
            or steps[i - 5].data != scale_pack()
        ):
            raise ValueError("Expected an unpaired 0.8B block with fused RMS packing")
        check(i - 9, i - 6, (1024, 1024))
        check(i - 5, i, (2048, 1536, 2048, 1536), shared=True)
        check(i, i + 5, (1024,) * 4)
        for j, n in ((i - 6, 2), (i + 5, 4)):
            if steps[j].data != tile(1024, n, residual=True, sums=True):
                raise ValueError("Expected residual reduction with RMS partials")
            changes[j] = tile(1024, n, residual=True, sums=True, two_rows=True)
        changes[i - 9] = attention[steps[i - 9].data]
        changes[i - 5] = scale_pack(**opts)
        changes[i] = mlp_pack(**opts)
        layers += 1
    if layers != 24 or len(changes) != 120:
        raise ValueError("Two-row decoding requires 24 original 0.8B layers")
    for i, data in changes.items():
        steps[i] = replace(steps[i], data=data)
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    constants = p.constants
    if scaled_rows:
        constants = constants.copy()
        for key in keys:
            constants[key] = rescale(constants[key])
    return replace(p, steps=steps, plan=layout, constants=constants)
