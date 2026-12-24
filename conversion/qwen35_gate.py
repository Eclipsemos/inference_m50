"""Fuse 2048-wide attention gates with both input tiles of the output projection."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

from inference.xh2_vector import _branch
from .block import Step
from .graph import plan
from .pointwise import activation4, exp_setup, gate4
from .qwen35_history import _pairs
from .qwen35_kernels import Kernel, parallel, partition, tensor
from .qwen35_te import (
    N,
    WIDTH,
    GROUP,
    _stripe_pointers,
    PACK_SCRATCH,
    _rows,
    _offset,
    _split_scale,
    _stripes,
    pack,
)
from .qwen35_wide import out4, reconstruct4, tile, paired_four


@lru_cache(None, typed=True)
def gate_pack(
    op,
    *,
    row=0,
    chunk=1,
    paired=False,
    combine=False,
    two_rows=False,
    scaled_rows=False,
):
    """Each hart owns one complete 64-channel group, including its scale."""
    if op not in ("swiglu", "sigmoid_mul"):
        raise ValueError("Unknown attention gate")
    projected = op == "swiglu"
    if paired and not projected:
        raise ValueError("Only projected gates can share a value product")
    x = _rows("y0", N, row, chunk) if projected else tensor("x", (1, N))
    c = Kernel(
        [x, tensor("b", (1, N))],
        [
            _rows(k, N, row, chunk, two_rows=two_rows, scaled_rows=scaled_rows)
            for k in (("te_padded",) if combine else ("te_padded", "te_padded_1"))
        ],
    )
    c.li(19, PACK_SCRATCH)
    if projected:
        _offset(c, 10, row)
        if paired:
            c.li(6, 4 * N)
            c.r("add", 10, 10, 6)
    for ptr, size in [(10, 2 if projected else 4), (11, 4)]:
        partition(c, ptr, GROUP * size)
    return _pack(
        c, op, row, paired, combine, two_rows=two_rows, scaled_rows=scaled_rows
    )


def _read_product(c, ptr, first, rows):
    """Hold two or four rows in consecutive registers while SiLU runs."""
    c.add(20, 0, ptr)
    for j in range(rows):
        c.i("ld", first + j, 20, 0)
        if j + 1 < rows:
            c.r("add", 20, 20, 22)
    c.add(ptr, 8)


def _reduce_product(c, dst, first, rows):
    from .qwen35_wide import _unpack4, _combine4, _combine_pair

    for j in range(rows):
        c.add(23 + j, 0, first + j)
    if rows == 2:
        _unpack4(c, tuple((1 + j, dst + j) for j in range(4)))
        _combine_pair(c, dst)
        return
    lanes = (
        (1, 2, 3, dst),
        (4, 5, 7, dst + 1),
        (8, 9, 10, dst + 2),
        (11, 30, 31, dst + 3),
    )
    _unpack4(c, lanes)
    _combine4(c, lanes)


def _prefetch_gate(c, *, mlp, paired):
    """x14..17 carry the next gate. Fetch the multiplier only at loop entry."""
    rows = 2 if paired else 4
    c.li(22, 2 * N)
    _read_product(c, 10, 14, rows)
    with c.loop(7, GROUP // 4):
        if mlp:
            _read_product(c, 11, 27, rows)
        else:
            for j in range(2):
                c.i("ld", 27 + j, 11, 8 * j)
            c.add(11, 16)
        _reduce_product(c, 12, 14, rows)
        if mlp:
            _reduce_product(c, 26, 27, rows)
        else:
            if not paired:
                for j in range(4):
                    c.fp("add", 12 + j, 0, 12 + j)
            for j in range(2):
                c.fp("bits", 26 + 2 * j, 27 + j)
                c.i("srli", 27 + j, 27 + j, 32)
                c.fp("bits", 27 + 2 * j, 27 + j)
        # The last iteration must not touch the adjacent stripe.
        c.li(6, 1)
        skip = len(c.words)
        c.words.append(0)
        _read_product(c, 10, 14, rows)
        c.words[skip] = _branch(7, 6, 4 * (len(c.words) - skip)) & ~(1 << 12)
        activation4(c, "swiglu")
        _peak4(c)
        out4(c, 19, (12, 13, 14, 15))


def _pack(
    c, op, row, paired, combine, *, prefetch=False, two_rows=False, scaled_rows=False
):
    projected = op == "swiglu"
    # Harts 0..15 fill tile 0. Harts 16..31 fill tile 1.
    if combine:
        second_band(c)
    else:
        c.i("srli", 29, 28, 4)
        c.words.append(_branch(29, 0, 8) & ~(1 << 12))
        c.add(12, 0, 13)
    _offset(c, 12, row)
    c.i("andi", 28, 28, 15)
    c.li(29, GROUP * 2)
    c.r("mul", 29, 28, 29)
    c.r("add", 12, 12, 29)
    c.const(0, 0)
    c.const(6, 1 / 64)
    exp_setup(c)
    c.li(21, 0x37800000)  # FP32 2**-16, the packer's peak floor.
    if prefetch:
        _prefetch_gate(c, mlp=False, paired=paired)
    else:
        with c.loop(7, GROUP // 4):
            if paired:
                c.li(22, 2 * N)
                paired_four(c, 10, 12)
            elif projected:
                reconstruct4(c, 10)
                for i, f in enumerate((4, 11, 15, 29)):
                    c.fp("add", 12 + i, 0, f)
            else:
                _pairs(c, 10, 12, 16)
                c.add(10, 16)
            _pairs(c, 11, 26, 14)
            c.add(11, 16)
            activation4(c, op)
            _peak4(c)
            out4(c, 19, (12, 13, 14, 15))
    c.add(10, -4 * GROUP, 19)
    c.add(11, 0, 12)
    _stripe_pointers(c, single=combine, two_rows=two_rows)
    _split_scale(c, True)
    c.const(9, 1)
    _stripes(c, GROUP, single=combine, two_rows=two_rows, scaled_rows=scaled_rows)
    return parallel(c, "qwen35_te_pack")


@lru_cache(None, typed=True)
def normalized_gate(
    *,
    row=0,
    chunk=1,
    paired=False,
    combine=False,
    local_gate=False,
    folded=False,
    two_rows=False,
    scaled_rows=False,
):
    """Normalize half a DeltaNet head and consume it in the same hart."""
    from .qwen35_fused import _normalize

    if folded and (paired or not scaled_rows):
        raise ValueError("Expected a separate folded gate projection")

    c = Kernel(
        [_rows("y0", N, row, chunk), tensor("x", (16, 128)), tensor("weight", (128,))],
        [
            _rows(k, N, row, chunk, two_rows=two_rows, scaled_rows=scaled_rows)
            for k in (("te_padded",) if combine else ("te_padded", "te_padded_1"))
        ],
    )
    # _normalize uses x10..12. Save the projection and output pointers.
    if not combine:
        c.add(5, 0, 14)
    for dst, src in ((3, 10), (4, 13), (10, 11), (11, 12)):
        c.add(dst, 0, src)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("srli", 29, 28, 1)
    c.li(6, 512)
    c.r("mul", 29, 29, 6)
    c.r("add", 10, 10, 29)
    # Cancel the output stripe offset applied inside _normalize. Both
    # siblings write the first 256 bytes of their own private scratch.
    c.i("andi", 29, 28, 1)
    c.li(6, 256)
    c.r("mul", 29, 29, 6)
    c.li(12, PACK_SCRATCH)
    c.r("sub", 12, 12, 29)
    _normalize(
        c,
        10,
        11,
        12,
        128,
        64,
        1e-6,
        paired=True,
        wide=True,
        local_gate=local_gate,
        private_half=local_gate and folded,
    )
    if not combine:
        c.add(13, 0, 5)
    for dst, src in ((10, 3), (12, 4)):
        c.add(dst, 0, src)
    # The gate reads four factors before overwriting them with four results.
    c.li(11, PACK_SCRATCH)
    c.li(19, PACK_SCRATCH)
    _offset(c, 10, row)
    if paired:
        c.li(6, 4 * N)
        c.r("add", 10, 10, 6)
    partition(c, 10, 128)
    return _pack(
        c,
        "swiglu",
        row,
        paired or folded,
        combine,
        prefetch=chunk == 1 and paired == combine,
        two_rows=two_rows,
        scaled_rows=scaled_rows,
    )


def fuse_norm(programs):
    """Replace adjacent private head normalization and projected SwiGLU packing."""
    from .qwen35_fused import rms

    p = programs[0]
    uses = Counter(name for s in p.steps for name in s.inputs)
    uses.update(p.outputs)
    norm = rms((16, 128), paired=True, wide=True)
    targets = {
        gate_pack("swiglu", paired=p, combine=b): normalized_gate(paired=p, combine=b)
        for p in (False, True)
        for b in (False, True)
    }
    steps = []
    for s in p.steps:
        if (
            s.data in targets
            and steps
            and steps[-1].data == norm
            and steps[-1].outputs == s.inputs[1:]
            and uses[s.inputs[1]] == 1
        ):
            steps[-1] = Step(
                targets[s.data], (s.inputs[0], *steps[-1].inputs), s.outputs
            )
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
        raise ValueError("Normalized gate changed the graph interface")
    return {0: replace(p, steps=steps, plan=layout)}


def second_band(c):
    """Harts 16..31 write the right half of rows 2/3 in the same tile."""
    c.i("srli", 29, 28, 4)
    c.li(6, 5 * WIDTH * 2)
    c.r("mul", 29, 29, 6)
    c.r("add", 12, 12, 29)


def fuse(programs):
    p = programs[0]
    uses = Counter(x for s in p.steps for x in s.inputs)
    uses.update(p.outputs)
    source = {}
    gates = {gate4(op): op for op in ("swiglu", "sigmoid_mul")}
    packs = tuple(pack(N, k, chunk=1, sparse_write=True, wide=True) for k in (0, WIDTH))
    target = tile(N, 1)
    changes = {}
    skip = set()
    for i, s in enumerate(p.steps):
        if s.data == target and ".te" in s.inputs[0]:
            source[s.outputs[0]] = i
        op = gates.get(s.data)
        if not op or uses[s.outputs[0]] != 2:
            continue
        group = p.steps[i + 1 : i + 3]
        if tuple(t.data for t in group) != packs or any(
            t.inputs != s.outputs for t in group
        ):
            continue
        x, b = s.inputs
        if op == "swiglu":
            if x not in source or uses[x] != 1:
                continue
            skip.add(source[x])
            (x,) = p.steps[source[x]].inputs
        changes[i] = Step(gate_pack(op), (x, b), tuple(t.outputs[0] for t in group))
        skip.update((i + 1, i + 2))
    if not skip:
        return programs
    steps = [changes.get(i, s) for i, s in enumerate(p.steps) if i not in skip]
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
        raise ValueError("Gate packing changed the graph interface")
    return {0: replace(p, steps=steps, plan=layout)}


def _peak4(c):
    c.fp("bits", 1, 21)
    for j in range(4):
        c.fp("sub", 8 + j, 0, 12 + j)
    for j in range(4):
        c.fp("max", 8 + j, 8 + j, 12 + j)
    c.fp("max", 8, 8, 9)
    c.fp("max", 10, 10, 11)
    c.fp("max", 1, 1, 8)
    c.fp("max", 1, 1, 10)
    c.word(112 << 25 | 1 << 15 | 21 << 7 | 83, "fp_raw")
