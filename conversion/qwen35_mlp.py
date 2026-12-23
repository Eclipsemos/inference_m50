"""Pack the MLP result directly from residual or paired TE projections."""

from functools import lru_cache
from inference.xh2_vector import _branch
from .qwen35_kernels import Kernel, parallel
from .qwen35_te import (
    N,
    GROUP,
    _stripe_pointers,
    PACK_SCRATCH,
    _rows,
    _offset,
    _split_scale,
    _stripes,
)
from .qwen35_wide import out4, paired_four
from .qwen35_gate import _peak4, _prefetch_gate, second_band
from .qwen35_swiglu import _two_inputs, swiglu
from .pointwise import activation4, exp_setup


@lru_cache(None, typed=True)
def mlp_pack(
    *, row=0, chunk=1, paired=False, combine=False, two_rows=False, scaled_rows=False
):
    if two_rows and (paired or combine):
        raise ValueError("Two-row MLP requires original weights")
    widths = (2048, 1536) if paired else (2048, 1536) * 2
    ports = ("te_padded", "te_padded_1", "te_padded_2", "te_padded_3")
    if combine:
        ports = ports[:2]
    c = Kernel(
        [_rows(f"part{i}", n, row, chunk) for i, n in enumerate(widths)],
        [
            _rows(k, N, row, chunk, two_rows=two_rows, scaled_rows=scaled_rows)
            for k in ports
        ],
        pointers=(*range(10, 10 + len(widths)), *range(14, 14 + len(ports))),
    )
    c.li(19, PACK_SCRATCH)
    for i in range(4):
        if i < len(widths):
            _offset(c, 10 + i, row)
        if i < len(ports):
            _offset(c, 14 + i, row)
    if paired:
        # The second half of K contributes only to output rows 2 and 3.
        c.li(6, 4 * N)
        c.r("add", 12, 10, 6)
        c.r("add", 13, 11, 6)
    # Save the second pair's pointers across the first pass.
    saved = (
        [(3, 11), (4, 13), (5, 15)] if combine else [(3, 11), (4, 13), (5, 16), (8, 17)]
    )
    for dst, src in [*saved, (11, 12), (12, 14), (13, 15)]:
        c.add(dst, 0, src)
    # First pass covers 2048 elements, the second 1536 and 512 signed zeros.
    c.li(9, 2)
    with c.countdown(9):
        c.i("csrrs", 28, 0, 0xCF2)
        c.i("andi", 28, 28, 31)
        if combine:
            second_band(c)
        else:
            c.i("srli", 29, 28, 4)
            c.words.append(_branch(29, 0, 8) & ~(1 << 12))
            c.add(12, 0, 13)
        c.i("andi", 29, 28, 15)
        c.li(6, GROUP * 2)
        c.r("mul", 29, 29, 6)
        c.r("add", 12, 12, 29)
        # pack_down uses the first group of the last tile for inactive
        # lanes. Repeat that group with a zero multiplier to match signed zeros.
        c.li(6, 8)
        c.r("mul", 6, 6, 9)
        c.add(6, 16)
        c.word(6 << 20 | 28 << 15 | 3 << 12 | 18 << 7 | 0x33, "sltu")
        c.words.append(_branch(18, 0, 8))
        c.li(28, 16)
        c.li(6, 2 * GROUP)
        c.r("mul", 29, 28, 6)
        for ptr in (10, 11):
            c.r("add", ptr, ptr, 29)
        c.const(0, 0)
        c.const(6, 1 / 64)
        exp_setup(c)
        c.li(22, 2 * N)
        c.li(21, 0x37800000)  # peak floor 2**-16
        if chunk == 1 and paired == combine:
            _prefetch_gate(c, mlp=True, paired=paired or two_rows)
        else:
            with c.loop(7, 16):
                if paired or two_rows:
                    paired_four(c, 10, 12)
                    paired_four(c, 11, 26)
                else:
                    _two_inputs(c, 10, 11)
                activation4(c, "swiglu")
                _peak4(c)
                out4(c, 19, (12, 13, 14, 15))
        c.fp("float", 9, 18)
        c.add(19, -4 * GROUP)
        c.add(10, 0, 19)
        c.add(11, 0, 12)
        _stripe_pointers(c, single=combine, two_rows=two_rows)
        _split_scale(c, True)
        _stripes(c, GROUP, single=combine, two_rows=two_rows, scaled_rows=scaled_rows)
        for j, (src, _) in enumerate(saved):
            dst = 10 + j
            c.add(dst, 0, src)
    return parallel(c, "qwen35_te_pack")


def fuse(programs):
    """Fold only a private wide 3584-element result into the adjacent four packs."""
    from collections import Counter
    from dataclasses import replace
    from .block import Step
    from .graph import plan
    from .qwen35_te import pack_down

    p = programs[0]
    uses = Counter(x for s in p.steps for x in s.inputs)
    uses.update(p.outputs)
    source = swiglu(3584, wide=True, interleaved=True)
    target = pack_down()
    steps = []
    for s in p.steps:
        if (
            s.data == target
            and steps
            and steps[-1].data == source
            and s.inputs == steps[-1].outputs
            and uses[s.inputs[0]] == 1
            and all(".te" in name for name in steps[-1].inputs)
        ):
            steps[-1] = Step(mlp_pack(), steps[-1].inputs, s.outputs)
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
        for k in ("feeds", "cache", "cache_bytes", "constant_bytes")
    ):
        raise ValueError("MLP packing changed the graph interface")
    return {0: replace(p, steps=steps, plan=layout)}
