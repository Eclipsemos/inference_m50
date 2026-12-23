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
    _inverse(c)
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


def _inverse(c):
    n = WIDTH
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


@lru_cache(None, typed=True)
def scale_pack(
    *, row=0, chunk=1, local_stripe=False, two_rows=False, scaled_rows=False
):
    """Normalize one 32-value stripe per hart. Share peak with its sibling."""
    from inference.xh2_te_codegen import WORKSPACE_OFFSET, _issue
    from inference.xh2_te import _barrier
    from .qwen35_te import (
        N,
        PACK_SCRATCH,
        _rows,
        _offset,
        _split_scale,
        _stripes,
        _stripe_pointers,
    )

    c = Kernel(
        [tensor("x", (1, WIDTH)), tensor("weight", (WIDTH,)), tensor("sums", (32,))],
        [_rows("te_padded", N, row, chunk, two_rows=two_rows, scaled_rows=scaled_rows)],
    )
    # Keep the stripe private. Only the peaks cross the tile barrier.
    c.li(19, PACK_SCRATCH)
    if local_stripe:
        if row or chunk != 1:
            raise ValueError("Local RMS input requires single-step decoding")
        # Read four FP32 residuals before replacing them with normalized values.
        c.add(10, 0, 19)
        partition(c, 11, 128)
    else:
        for ptr in (10, 11):
            partition(c, ptr, 128)
    c.i("ld", 20, 5, WORKSPACE_OFFSET)
    partition(c, 20, 4)
    _inverse(c)
    c.const(0, 0)
    c.const(16, 2**-16)
    for j in range(1, 4):
        c.fp("max", 16 + j, 16, 16)
    with c.loop(7, 8):
        if local_stripe:
            _pairs(c, 11, 12, 17)
        _pairs(c, 10, 8, 15)
        if not local_stripe:
            _pairs(c, 11, 12, 17)
        for i in range(4):
            c.fp("mul", 8 + i, 8 + i, 1)
        for i in range(4):
            c.fp("mul", 8 + i, 8 + i, 12 + i)
        for i in range(4):
            c.fp("max", 16 + i, 16 + i, 8 + i)
            c.fp("sub", 12 + i, 0, 8 + i)
        for i in range(4):
            c.fp("max", 16 + i, 16 + i, 12 + i)
        out4(c, 19, [8, 9, 10, 11])
        c.add(10, 16)
        c.add(11, 16)
    c.fp("max", 16, 16, 17)
    c.fp("max", 18, 18, 19)
    c.fp("max", 16, 16, 18)
    c.store(16, 20)
    c.add(10, -128, 19)
    c.add(11, 0, 13)
    _offset(c, 11, row)
    partition(c, 11, 64)
    _stripe_pointers(c, two_rows=two_rows)
    c.i("andi", 28, 28, 1)
    c.li(6, 8)
    c.r("mul", 28, 28, 6)
    c.r("sub", 20, 20, 28)
    c.words.extend(_issue(_barrier(), {}))
    c.load(1, 20, 4)
    c.fp("max", 1, 1, 16)
    _split_scale(c, True)
    c.const(9, 1)
    _stripes(c, two_rows=two_rows, scaled_rows=scaled_rows)
    return parallel(c, "qwen35_te_pack", workspace=128)


def fuse_packing(programs):
    """Replace a private scale output and the immediately following wide pack."""
    from collections import Counter
    from .qwen35_te import pack

    p = programs[0]
    uses = Counter(name for step in p.steps for name in step.inputs)
    target = pack(WIDTH, 0, chunk=1, sparse_write=True, wide=True)
    steps = []
    for s in p.steps:
        if (
            steps
            and s.data == target
            and steps[-1].data == scale()
            and len(s.inputs) == 1
            and s.inputs == steps[-1].outputs
            and uses[s.inputs[0]] == 1
            and s.inputs[0] != "final"
            and s.inputs[0] not in p.outputs
        ):
            steps[-1] = Step(scale_pack(), steps[-1].inputs, s.outputs)
        else:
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
        raise ValueError("Scale packing changed state or inputs")
    return {0: replace(p, steps=steps, plan=layout)}


def fuse_residuals(programs, *, final=False):
    """Keep the residual tensor for the skip path and write its RMS partials too."""
    from .qwen35_wide import tile

    p = programs[0]
    steps = []
    target = rms((1, WIDTH), paired=True, wide=True) if final else None
    changed = False
    for s in p.steps:
        if (
            final
            and steps
            and s.outputs == ("final",)
            and s.data == target
            and steps[-1].outputs == s.inputs[:1]
            and steps[-1].data == tile(WIDTH, 4, residual=True)
        ):
            # Preserve the boundary used by prefix execution. Only the
            # residual writes extra partials, the final scale stays in the head.
            prev = steps[-1]
            steps[-1] = replace(
                prev,
                data=tile(WIDTH, 4, residual=True, sums=True),
                outputs=(*prev.outputs, "final.rms_sum"),
            )
            changed = True
            s = replace(s, data=scale(), inputs=(*s.inputs, "final.rms_sum"))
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
    if not changed and len(steps) == len(p.steps):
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
