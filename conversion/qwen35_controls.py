"""Compute the 32 DeltaNet control projections from the packed QKV input."""

from dataclasses import replace
from functools import lru_cache
import numpy as np
from .block import Step
from .graph import plan
from .pointwise import activation_value, build_pointwise, exp_setup
from .prepack_te import direct_weight, pack_weight
from .qwen35_kernels import Kernel, tensor, parallel, partition, decay, decay_value
from .qwen35_layout import product, format_weight
from .qwen35_te import _rows, _offset, _partial, split_weights, N, pack
from .qwen35_wide import narrow_ab
from inference.xh2_vector import _branch


@lru_cache(None)
def controls(*, row=0, chunk=1, folded=False):
    """Harts 0..15 compute decay, 16..31 compute beta."""
    c = Kernel(
        [_rows("parts", 32, row, chunk), tensor("bias", (16,)), tensor("rate", (16,))],
        [tensor("decay", (16,)), tensor("beta", (1, 16))],
    )
    _offset(c, 10, row)
    partition(c, 10, 2)
    c.i("andi", 29, 28, 15)
    c.li(7, 4)
    c.r("mul", 29, 29, 7)
    for ptr in (11, 12, 13, 14):
        c.r("add", ptr, ptr, 29)
    c.const(0, 0)
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    if folded:
        from .qwen35_te import _float

        _float(c, 10, 4)
        c.r("add", 20, 10, 22)
        _float(c, 20, 2)
        c.fma(4, 2, 6)
        c.add(10, 2)
    else:
        _partial(c, 10)
    c.fp("add", 1, 0, 4)
    exp_setup(c)
    c.i("srli", 28, 28, 4)
    skip = len(c.words)
    c.words.append(0)
    c.const(12, 2)
    c.load(2, 11)
    decay_value(c, 12)
    c.store(8, 13)
    done = len(c.words)
    c.words.append(0)
    c.words[skip] = _branch(28, 0, 4 * (len(c.words) - skip))
    activation_value(c, "sigmoid", register=True)
    c.store(3, 14)
    c.words[done] = _branch(0, 0, 4 * (len(c.words) - done)) & ~(1 << 12)
    return parallel(c, "qwen35_controls")


def upgrade(programs):
    from .qwen35 import split_ab

    p = programs[0]
    weights = p.constants.copy()
    steps = []
    changed = set()
    source = {}
    i = 0
    while i < len(p.steps):
        s = p.steps[i]
        i += 1
        name = s.outputs[0]
        if name.endswith(".qkv.a0"):
            source[name] = s
        if not name.endswith(".ab"):
            steps.append(s)
            continue
        prefix = name[:-2]
        key = prefix + "w_ab"
        a = prefix + "qkv.a0"
        if (
            source.get(a)
            != Step(
                pack(1024, 0, sparse_write=True, chunk=1, wide=True),
                (prefix + "input",),
                (a,),
            )
            or s != Step(narrow_ab(1024), (prefix + "input", key), (name,))
            or key in changed
            or weights[key].shape != (32, 1024)
            or weights[key].dtype != np.int16
        ):
            raise ValueError("Expected a scheduled preformatted 0.8B QKV projection")
        bias, rate = prefix + "bias", prefix + "rate"
        alpha, beta = prefix + "a", prefix + "b"
        d, b = prefix + "decay", prefix + "beta"
        if list(p.steps[i : i + 3]) != [
            Step(split_ab(), (name,), (alpha, beta)),
            Step(build_pointwise("sigmoid", (1, 16)), (beta,), (b,)),
            Step(decay(), (alpha, bias, rate), (d,)),
        ]:
            raise ValueError("Unexpected DeltaNet control consumers")
        i += 3
        changed.add(key)
        weights[key] = format_weight(
            direct_weight(pack_weight(split_weights(weights[key])), 32), 32
        )
        part = name + ".te"
        steps.append(
            Step(
                product(32, resident=True, strided=True, burst=True), (a, key), (part,)
            )
        )
        steps.append(Step(controls(), (part, bias, rate), (d, b)))
    if len(changed) != 18:
        raise ValueError("Expected all 18 DeltaNet control projections")
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Control projections changed the cache or feeds")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}
