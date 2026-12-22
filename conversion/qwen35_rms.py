"""Split 0.8B hidden-state RMSNorm into 32 partial sums and a scale pass."""

from dataclasses import replace
from functools import lru_cache
from .block import Step
from .graph import plan
from .qwen35_kernels import Kernel, parallel, partition, tensor
from .qwen35_fused import rms
from .qwen35_pairs import squared_sum
from .qwen35_history import _pairs
from .qwen35_wide import out4

WIDTH = 1024


@lru_cache(None)
def partial():
    n = WIDTH
    c = Kernel([tensor("x", (1, n))], [tensor("sums", (32,))])
    partition(c, 10, n // 8)
    partition(c, 11, 4)
    c.add(21, 0, 10)
    c.const(1, 0)
    squared_sum(c, n // 32)
    c.store(1, 11)
    return parallel(c, "qwen35_sum")


@lru_cache(None)
def scale():
    n = WIDTH
    c = Kernel(
        [tensor("x", (1, n)), tensor("weight", (n,)), tensor("sums", (32,))],
        [tensor("y", (1, n))],
    )
    for ptr in (10, 11, 13):
        partition(c, ptr, n // 8)
    c.const(4, 1 / n)
    c.const(5, 1e-6)
    c.const(6, 1)
    c.const(1, 0)
    with c.loop(7, 4):
        for j in range(4):
            c.i("ld", 15 + j, 12, j * 8)
        for j in range(4):
            c.fp("bits", 8 + 2 * j, 15 + j)
            c.i("srli", 15 + j, 15 + j, 32)
            c.fp("bits", 9 + 2 * j, 15 + j)
        for j in range(8):
            c.fp("add", 1, 1, 8 + j)
        c.add(12, 32)
    c.fp("mul", 1, 1, 4)
    c.fp("add", 1, 1, 5)
    c.fp("sqrt", 1, 1)
    c.fp("div", 1, 6, 1)
    with c.loop(7, n // 128):
        _pairs(c, 10, 8, 15)
        _pairs(c, 11, 12, 17)
        for i in range(4):
            c.fp("mul", 8 + i, 8 + i, 1)
        for i in range(4):
            c.fp("mul", 8 + i, 8 + i, 12 + i)
        out4(c, 13, [8, 9, 10, 11])
        c.add(10, 16)
        c.add(11, 16)
    return parallel(c, "qwen35_scale")


def fuse_residuals(programs):
    """Keep the residual tensor for the skip path and write its RMS partials too."""
    from .qwen35_wide import tile

    p = programs[0]
    steps = []
    for s in p.steps:
        if steps and s.data == partial():
            prev = steps[-1]
            count = len(prev.inputs) - 1
            if (
                prev.outputs == s.inputs
                and count in (2, 4)
                and prev.data == tile(WIDTH, count, residual=True)
            ):
                steps[-1] = Step(
                    tile(WIDTH, count, residual=True, sums=True),
                    prev.inputs,
                    prev.outputs + s.outputs,
                )
                continue
        steps.append(s)
    if len(steps) == len(p.steps):
        return programs
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(
        layout[k] != p.plan[k]
        for k in ("cache", "feeds", "cache_bytes", "constant_bytes")
    ):
        raise ValueError("Fused RMS changed state or inputs")
    return {0: replace(p, steps=steps, plan=layout)}


def upgrade(programs):
    """Keep the final norm intact so prefix-only runs skip the entire head."""
    if set(programs) != {0}:
        raise ValueError("Expected one scheduled decoder")
    p = programs[0]
    target = rms((1, WIDTH))
    steps = []
    expected = {f"layers.{i}.{kind}" for i in range(24) for kind in ("input", "post")}
    for s in p.steps:
        dst = s.outputs[0]
        if dst in expected:
            if s.data != target or len(s.inputs) != 2 or len(s.outputs) != 1:
                raise ValueError("Unexpected hidden normalization")
            expected.remove(dst)
            key = dst + ".rms_sum"
            steps.append(Step(partial(), s.inputs[:1], (key,)))
            s = replace(s, data=scale(), inputs=(*s.inputs, key))
        steps.append(s)
    if expected:
        raise ValueError("Expected 48 hidden norms")
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Hidden norms changed the state interface")
    return {0: replace(p, steps=steps, plan=layout)}
