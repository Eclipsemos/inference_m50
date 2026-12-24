"""Fold weight corrections into two activation rows for Qwen3.5 decoding."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .graph import plan
from .qwen35_gate import gate_pack, normalized_gate
from .qwen35_layout import product
from .qwen35_mlp import mlp_pack
from .qwen35_rms import scale_pack
from .qwen35_wide import tile


def rescale(data):
    """Scale both K halves without unpacking or changing the mantissas."""
    if data.dtype != np.int8 or data.shape not in (
        (1, 4, 2048, 4, 64),
        (2, 4, 2048, 4, 64),
    ):
        raise ValueError("Expected one or two signed projection slabs")
    out = data.copy()
    # Each of format_weight's 192- or 64-row slices places 32 columns
    # together. The K groups of 64 rows never cross a slice boundary.
    # A half contains four 64 KiB blocks of 32-byte rows.
    groups = out.view("u1").reshape(-1, 2, 128, 64, 32)
    slots = groups[..., 16:32:2, :]
    other = groups[..., 48::2, :]
    if np.any((slots ^ other) & 1):
        raise ValueError("Inconsistent projection exponent")
    tags = np.packbits(slots & 1, axis=-2, bitorder="little")
    if tags.min() < 107 or tags.max() > 136:
        raise ValueError("Invalid projection exponent")
    # The two halves store 4w and s/16 respectively. Only encoded
    # zeros may cross the FP16-derived exponent limits.
    tags[:, 0] += 2
    tags[:, 1] -= 4
    slots &= 254
    other &= 254
    invalid = (tags < 107) | (tags > 136)
    if invalid.any() and groups.swapaxes(-1, -2)[invalid.squeeze(-2)].any():
        raise ValueError("Cannot rescale a nonzero projection group exactly")
    bits = np.unpackbits(tags.clip(107, 136), axis=-2, bitorder="little")
    slots |= bits
    other |= bits
    return out


def _linear(steps, changes, keys, uses, constants):
    from .qwen35_conv import normalized_conv
    from .qwen35_controls import controls

    full, small = (
        product(n, resident=True, strided=True, burst=True) for n in (2048, 32)
    )
    count = 0
    for i, s in enumerate(steps):
        if s.data != normalized_conv(ring=True):
            continue
        if i < 5 or i + 4 >= len(steps):
            raise ValueError("Incomplete linear attention block")
        source = steps[i - 5]
        group = [*steps[i - 4 : i], steps[i + 1]]
        gate = steps[i + 4]
        ctrl = steps[i + 2]
        if (
            source.data != scale_pack()
            or len(source.outputs) != 1
            or not source.outputs[0].endswith(".qkv.a0")
            or uses[source.outputs[0]] != 5
            or [t.data for t in group] != [full] * 4 + [small]
            or any(
                len(t.inputs) != 2
                or t.inputs[:1] != source.outputs
                or t.inputs[1] not in constants
                or uses[t.inputs[1]] != 1
                or len(t.outputs) != 1
                or uses[t.outputs[0]] != 1
                for t in group
            )
            or s.inputs[:3] != tuple(t.outputs[0] for t in group[:3])
            or gate.inputs[:1] != group[3].outputs
            or gate.data != normalized_gate()
            or i + 4 not in changes
            or ctrl.data != controls()
            or ctrl.inputs[:1] != group[4].outputs
        ):
            raise ValueError("Expected private QKV, gate and control projections")
        keys.extend(t.inputs[1] for t in group)
        changes[i - 5] = scale_pack(two_rows=True, scaled_rows=True)
        changes[i] = normalized_conv(ring=True, folded=True)
        changes[i + 2] = controls(folded=True)
        changes[i + 4] = normalized_gate(two_rows=True, scaled_rows=True, folded=True)
        count += 1
    if count != 18:
        raise ValueError("Expected 18 ring convolutions with TE controls")


def _tail_regions(weight):
    """Return the gap and the next live 128 KiB in each tile of slab 1."""
    if weight.dtype != np.int8 or weight.shape != (2, 4, 2048, 4, 64):
        raise ValueError("Expected two formatted projection slabs")
    blocks = weight[1].reshape(4, 4, 128 << 10)
    return blocks[:, 1], blocks[:, 2]


def compact_tails_ready(p):
    """Check all 1536-column weights before switching a greedy decoder's DMA."""
    if not any(s.data == mlp_pack(two_rows=True, scaled_rows=True) for s in p.steps):
        return False
    tail = product(1536, resident=True, strided=True, burst=True)
    keys = [s.inputs[1] for s in p.steps if s.data == tail]
    if len(keys) != 48 or len(set(keys)) != 48:
        return False
    return all(
        k in p.constants and np.array_equal(*_tail_regions(p.constants[k]))
        for k in keys
    )


def fold(p, *, scaled_rows=False, linear=False):
    """Change the packing and every reduction of each private product together."""
    uses = Counter(k for s in p.steps for k in s.inputs)
    uses.update(p.outputs)
    products = {
        product(n, resident=True, strided=True, burst=True): n
        for n in (1024, 1536, 2048)
    }
    opts = dict(two_rows=True, scaled_rows=scaled_rows)
    keys = []
    tails = set()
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
        if linear:
            tails.update((steps[i - 3].inputs[1], steps[i - 1].inputs[1]))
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
    if linear:
        if not scaled_rows:
            raise ValueError("Linear folding requires rescaled weights")
        _linear(steps, changes, keys, uses, p.constants)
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
            if key in tails:
                # Prefill and unlinked products still use the original K pitch.
                gap, second = _tail_regions(constants[key])
                gap[:] = second
    return replace(p, steps=steps, plan=layout, constants=constants)
