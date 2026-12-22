"""Move the six XH2 weight-layout commands per block into offline packing."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np

from .build_te import build_shape
from .compile_graph import load, save
from .graph import _layout
from .qwen35_tiles import product as original


@lru_cache(None)
def product(n, chunk=1, *, resident=False, strided=False, burst=False):
    return build_shape(
        4 * chunk,
        2048,
        n,
        narrow=True,
        local_rows=True,
        prepacked=True,
        trim_rows=True,
        direct=True,
        formatted=True,
        resident=resident,
        strided=strided,
        burst=burst,
    )


def pin_operands(programs, *, strided=False, burst=False):
    """Specialize only known M11.4 weight layouts, keeping all tensor bindings."""
    p = programs[0]
    steps = []
    for s in p.steps:
        if ".te" in s.outputs[0]:
            n = _layout(s.data)[1][0][1].shape[-1]
            if s.data == product(n):
                s = replace(
                    s, data=product(n, resident=True, strided=strided, burst=burst)
                )
        steps.append(s)
    return {0: replace(p, steps=steps)}


def format_weight(x, n):
    """Within each K slice put the first 32 columns before the second 32."""
    if (
        type(n) is not int
        or not 1 <= n <= 2048
        or x.dtype != np.int8
        or x.shape != ((n + 1023) // 1024, 4, 2048, 4, 64)
    ):
        raise ValueError("Expected M10 direct weights")
    a = x.reshape(-1, 2, 1024, 4, 64).transpose(0, 1, 3, 2, 4)
    y = np.empty(x.shape, np.int8)
    dest = y.reshape(*a.shape[:3], 1024, 64)
    for i in range(0, 1024, 192):
        block = a[:, :, :, i : i + 192]
        dest[:, :, :, i : i + 192] = (
            block.reshape(*a.shape[:3], -1, 2, 32).swapaxes(3, 4).reshape(block.shape)
        )
    return y


def upgrade(programs):
    if set(programs) != {0}:
        raise ValueError("Expected one decoder")
    p = programs[0]
    weights = p.constants.copy()
    changed = {}
    steps = []
    for s in p.steps:
        if ".te" in s.outputs[0]:
            n = _layout(s.data)[1][0][1].shape[-1]
            _, b = s.inputs
            if s.data != original(n) or b not in weights:
                raise ValueError("Expected M10 direct product")
            if b not in changed:
                weights[b] = format_weight(weights[b], n)
                changed[b] = n
            if changed[b] != n:
                raise ValueError("Inconsistent columns")
            s = replace(s, data=product(n))
        steps.append(s)
    if not changed or any(
        set(s.inputs).intersection(changed) and ".te" not in s.outputs[0] for s in steps
    ):
        raise ValueError("Expected dedicated direct weights")
    return {0: replace(p, steps=steps, constants=weights)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    a = parser.parse_args()
    save(upgrade(load(a.model)), a.o)
