"""Convert narrow Qwen TE projections to the native G32E8 weight layout."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

from .block import Step
from .build_te import build_shape
from .compile_graph import load, save
from .graph import Program, plan, _layout
from .prepack_te import pack_weight
from .qwen35_te import N, ROWS, matmul


@lru_cache(None)
def product(n, chunk=1):
    return build_shape(ROWS * chunk, N, n, narrow=True, local_rows=True, prepacked=True)


def prepack(programs):
    if set(programs) != {0}:
        raise ValueError("Expected one decode graph")
    p = programs[0]
    weights = p.constants.copy()
    changed = set()
    steps = []
    for s in p.steps:
        if ".te" in s.outputs[0]:
            n = _layout(s.data)[1][0][1].shape[-1]
            if s.data != matmul(n, narrow=True):
                raise ValueError("Unknown narrow projection")
            a, b = s.inputs
            if b not in p.constants or p.constants[b].shape != (1, N, n):
                raise ValueError("Expected constant FP16 projection")
            if b not in changed:
                weights[b] = pack_weight(p.constants[b])
                changed.add(b)
            s = Step(product(n), (a, b), s.outputs)
        steps.append(s)
    if not changed:
        raise ValueError("No narrow projections")
    new = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    for key in ("feeds", "cache", "steps", "arena_bytes", "cache_bytes"):
        if new[key] != p.plan[key]:
            raise ValueError("Unexpected change in activation layout")
    return {0: Program(steps, weights, p.outputs, new, p.blocks)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.o.exists():
        parser.error("Output already exists")
    programs = prepack(load(args.baseline))
    save(programs, args.o)
    print(programs[0].plan["constant_bytes"], args.o.stat().st_size)
