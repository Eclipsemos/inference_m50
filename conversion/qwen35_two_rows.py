"""Fold weight corrections into two activation rows for single-token decoding."""

from collections import Counter
from dataclasses import replace

from .graph import plan
from .qwen35_gate import gate_pack, normalized_gate
from .qwen35_layout import product
from .qwen35_mlp import mlp_pack
from .qwen35_rms import scale_pack
from .qwen35_wide import tile


def fold(p):
    """Change the packing and every reduction of each private product together."""
    uses = Counter(k for s in p.steps for k in s.inputs)
    uses.update(p.outputs)
    products = {
        product(n, resident=True, strided=True, burst=True): n
        for n in (1024, 1536, 2048)
    }
    attention = {
        normalized_gate(): normalized_gate(two_rows=True),
        gate_pack("sigmoid_mul"): gate_pack("sigmoid_mul", two_rows=True),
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
        changes[i - 5] = scale_pack(two_rows=True)
        changes[i] = mlp_pack(two_rows=True)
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
    return replace(p, steps=steps, plan=layout)
