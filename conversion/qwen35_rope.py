"""One XH2 pass for RMSNorm and partial rotary encoding of 8 Q and 2 K heads."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

from inference.xh2_vector import _branch
from inference.xh2_te_codegen import _jump
from .block import Step
from .graph import plan
from .qwen35_fused import rms
from .qwen35_history import _pairs
from .qwen35_kernels import parallel, partial_rope
from .qwen35_pairs import squared_sum
from .qwen35_wide import out4
from .xh2_scalar import Kernel, tensor


def _below(c, start, a, b):
    c.words[start] = (_branch(a, b, 4 * (len(c.words) - start)) & ~(7 << 12)) | (
        6 << 12
    )


def _scale(c, x, w, f):
    _pairs(c, x, f, 15)
    _pairs(c, w, 20, 17)
    for i in range(4):
        c.fp("mul", f + i, f + i, 1)
    for i in range(4):
        c.fp("mul", f + i, f + i, 20 + i)
    c.add(x, 16)
    c.add(w, 16)


def _rotate(c):
    for reg, src in ((3, 10), (5, 11), (9, 12)):
        c.add(reg, 128, src)
    with c.loop(7, 8):
        _scale(c, 10, 11, 8)
        _scale(c, 3, 5, 12)
        _pairs(c, 4, 16, 15)
        c.add(4, 16)
        _pairs(c, 4, 20, 15)
        c.add(4, 16)
        for i in range(4):
            c.fp("mul", 24 + i, 8 + i, 16 + 2 * i)
            c.fp("mul", 28 + i, 12 + i, 17 + 2 * i)
        for i in range(4):
            c.fp("sub", 24 + i, 24 + i, 28 + i)
            c.fp("mul", 12 + i, 12 + i, 16 + 2 * i)
            c.fp("mul", 8 + i, 8 + i, 17 + 2 * i)
        for i in range(4):
            c.fp("add", 12 + i, 12 + i, 8 + i)
        out4(c, 12, (24, 25, 26, 27))
        out4(c, 9, (12, 13, 14, 15))


@lru_cache(None)
def normalized_rope():
    q, k = (1, 8, 256), (1, 2, 256)
    c = Kernel(
        [
            tensor("q", q),
            tensor("qw", (256,)),
            tensor("k", k),
            tensor("kw", (256,)),
            tensor("phase", (1, 32, 2)),
        ],
        [tensor("qr", q), tensor("kr", k)],
    )
    # Three groups of ten harts each own the same ten heads. The first
    # handles 32 rotated pairs, the others 96 unrotated channels each.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.li(6, 30)
    idle = len(c.words)
    c.words.append(0)
    c.li(29, 0)
    c.li(6, 10)
    for _ in range(2):
        skip = len(c.words)
        c.words.append(0)
        c.add(28, -10)
        c.add(29, 1)
        _below(c, skip, 28, 6)
    c.li(6, 8)
    query = len(c.words)
    c.words.append(0)
    c.add(28, -8)
    for dst, src in ((10, 12), (11, 13), (15, 16)):
        c.add(dst, 0, src)
    _below(c, query, 28, 6)
    c.add(4, 0, 14)
    c.li(6, 1024)
    c.r("mul", 6, 6, 28)
    c.r("add", 10, 10, 6)
    c.r("add", 12, 15, 6)
    c.add(21, 0, 10)
    c.const(1, 0)
    squared_sum(c, 256)
    c.const(4, 1 / 256)
    c.const(5, 1e-6)
    c.const(6, 1)
    c.fp("mul", 1, 1, 4)
    c.fp("add", 1, 1, 5)
    c.fp("sqrt", 1, 1)
    c.fp("div", 1, 6, 1)
    plain = len(c.words)
    c.words.append(0)
    _rotate(c)
    end = len(c.words)
    c.words.append(0)
    c.words[plain] = _branch(29, 0, 4 * (len(c.words) - plain))
    c.li(6, 384)
    c.r("mul", 6, 6, 29)
    c.add(6, -128)
    for reg in (10, 11, 12):
        c.r("add", reg, reg, 6)
    with c.loop(7, 24):
        _scale(c, 10, 11, 8)
        out4(c, 12, (8, 9, 10, 11))
    c.words[end] = _jump(4 * (len(c.words) - end))
    _below(c, idle, 28, 6)
    c.words[idle] |= 1 << 12  # bgeu, all harts reach the final barrier
    return parallel(c, "parallel_rope")


def fuse(programs):
    p = programs[0]
    uses = Counter(x for s in p.steps for x in s.inputs)
    uses.update(p.outputs)
    target = tuple(
        code
        for h in (8, 2)
        for code in (
            rms((1, h, 256), paired=True, wide=True),
            partial_rope(h, threaded=True, wide=True),
        )
    )
    steps = []
    for s in p.steps:
        steps.append(s)
        if s.data != target[-1] or tuple(v.data for v in steps[-4:]) != target:
            continue
        q, qr, k, kr = steps[-4:]
        if (
            qr.inputs[1] == kr.inputs[1]
            and all(
                a.outputs == b.inputs[:1] and uses[a.outputs[0]] == 1
                for a, b in ((q, qr), (k, kr))
            )
            and qr.outputs[0] not in k.inputs
        ):
            steps[-4:] = [
                Step(
                    normalized_rope(),
                    (*q.inputs, *k.inputs, qr.inputs[1]),
                    (*qr.outputs, *kr.outputs),
                )
            ]
    if len(steps) == len(p.steps):
        return programs
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Fused RoPE changed the graph interface")
    return {0: replace(p, steps=steps, plan=layout)}
