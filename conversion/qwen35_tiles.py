"""Upgrade a scheduled M9 Qwen text package with short buffers and fused FFNs."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import qwen35_te as te
from .block import Step
from .build_te import build_shape
from .compile_graph import load, save
from .graph import Program, plan, _layout
from .pointwise import build_pointwise
from .prepack_te import direct_weight
from .qwen35_prepack import product as original
from .qwen35_swiglu import SHAPES, swiglu


@lru_cache(None)
def product(n, chunk=1):
    return build_shape(
        te.ROWS * chunk,
        te.N,
        n,
        narrow=True,
        local_rows=True,
        prepacked=True,
        trim_rows=True,
        direct=True,
    )


def combine_steps(steps):
    """Replace only complete, single-consumer gate and up subgraphs."""
    writers = {name: s for s in steps for name in s.outputs}
    uses = Counter(n for s in steps for n in s.inputs)
    replacements = {}
    remove = set()
    for s in steps:
        dst = s.outputs[0]
        if not dst.endswith(".ff"):
            continue
        width = _layout(s.data)[1][0][1].shape[-1]
        if width not in SHAPES or s.data != build_pointwise(
            "swiglu", (1, width), threaded=True
        ):
            raise ValueError("Unknown feedforward activation")
        sizes, terms = SHAPES[width]
        sources = []

        def consume(name, expected):
            op = writers[name]
            if uses[name] != 1 or op.outputs != (name,) or op.data != expected:
                raise ValueError("Expected private gate/up projections")
            remove.add(name)
            return op.inputs

        for name in s.inputs:
            if terms == 1:
                sources.extend(consume(name, te.reduce_join(sizes)))
            else:
                parts = consume(name, te.concatenate(sizes))
                for part, n in zip(parts, sizes, strict=True):
                    sources.extend(consume(part, te.reduce_tile(n, terms)))
        if not all(".te" in name for name in sources):
            raise ValueError("Expected feedforward tensor products")
        replacements[dst] = Step(swiglu(width), tuple(sources), s.outputs)
    if len(replacements) != 24:
        raise ValueError("Expected 24 feedforward layers")
    return [
        replacements.get(s.outputs[0], s) for s in steps if s.outputs[0] not in remove
    ]


def upgrade(programs):
    if set(programs) != {0}:
        raise ValueError("Expected one M9 decode program")
    p = programs[0]
    weights = p.constants.copy()
    products = set()
    changed = {}
    steps = []
    for s in combine_steps(p.steps):
        dst = s.outputs[0]
        ins, outs = _layout(s.data)
        n = outs[0][1].shape[-1]
        data = s.data
        if ".te" in dst:
            a, b = s.inputs
            if data != original(n) or b not in weights:
                raise ValueError("Expected M9 prepacked products")
            if b not in changed:
                weights[b] = direct_weight(weights[b], n)
                changed[b] = n
            if changed[b] != n:
                raise ValueError("Conflicting weight widths")
            products.add(dst)
            data = product(n)
        elif outs[0][0] == "te_padded":
            k = ins[0][1].shape[-1]
            offset = int(dst.rsplit(".a", 1)[1])
            if data != te.pack(k, offset, sparse_write=True):
                raise ValueError("Expected scheduled activation pack")
            data = te.pack(k, offset, sparse_write=True, chunk=1)
        elif products.intersection(s.inputs):
            if dst.endswith(".ff"):
                if not products.issuperset(s.inputs):
                    raise ValueError("Mixed FFN inputs")
            else:
                residual = ins[-1][0] == "residual"
                names = s.inputs[:-1] if residual else s.inputs
                if not products.issuperset(names):
                    raise ValueError("Mixed reduction inputs")
                sizes = tuple(info.shape[-1] for _, info in ins[: len(names)])
                if len(names) > 1 and sum(sizes) == n:
                    builder, args, opts = te.reduce_join, (sizes,), {}
                else:
                    builder, args, opts = (
                        te.reduce_tile,
                        (n, len(names)),
                        dict(residual=residual),
                    )
                if data != builder(*args, **opts):
                    raise ValueError("Unexpected projection reduction")
                data = builder(*args, chunk=1, **opts)
        steps.append(Step(data, s.inputs, s.outputs))
    if len(products) not in (458, 916):
        raise ValueError("Unexpected product count")
    new = plan(steps, weights, p.outputs)
    for k in ("feeds", "cache", "cache_bytes"):
        if new[k] != p.plan[k]:
            raise ValueError("Changed decoder state interface")
    return {0: Program(steps, weights, p.outputs, new, p.blocks)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    if args.o.exists():
        p.error("Expected a fresh destination")
    programs = upgrade(load(args.baseline))
    save(programs, args.o)
    print(
        args.o.stat().st_size,
        {k: programs[0].plan[k] for k in ("steps", "constant_bytes", "arena_bytes")},
    )
