"""Wide XH2 reads for the four partial products of a Qwen projection."""

from dataclasses import replace
from functools import lru_cache
from .qwen35_te import pack, _rows, _offset, N, reduce_join, reduce_tile
from .qwen35_kernels import partition, parallel, projection, causal_conv
from .pointwise import activation_value, exp_setup, activation4
from .xh2_scalar import Kernel, tensor
from .graph import _layout


def reconstruct4(c, ptr, bases=(1, 8, 12, 26), *, stride=True):
    """Four FP32 results in bases + 3. Default layout preserves exp constants."""
    lanes = tuple((f, f + 1, f + 2, f + 3) for f in bases)
    _reconstruct(c, ptr, lanes, stride=stride)


def _reconstruct(c, ptr, lanes, *, stride=False):
    """Each lane lists four FP registers, residual first and destination last."""
    c.add(20, 0, ptr)
    if stride:
        c.li(22, 2 * N)
    for j in range(4):
        c.i("ld", 23 + j, 20, 0)
        if j < 3:
            c.r("add", 20, 20, 22)
    if stride:
        c.add(ptr, 8)
    _unpack4(c, lanes)
    _combine4(c, lanes)


def _unpack4(c, lanes, *, first=23):
    """Move packed words starting at the given integer register into four lanes of FP16 registers."""
    for j, regs in enumerate(lanes):
        for i, f in enumerate(reversed(regs)):
            c.word(122 << 25 | (first + i) << 15 | f << 7 | 83, "fp_raw")
            if j < 3:
                c.i("srli", first + i, first + i, 16)


def _combine4(c, lanes):
    """Widen and reduce the unpacked lanes. Requires f6 = 1/64."""
    for regs in lanes:
        for f in regs:
            c.word(32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw")
    # Scaling by 2**-6 is exact in FP32 throughout this FP16-derived range.
    # Keep the original addition order and interleave independent lanes.
    for a, b, _, _ in lanes:
        c.fma(b, a, 6)
    for _, b, d, _ in lanes:
        c.fp("add", b, b, d)
    for _, b, _, out in lanes:
        c.fma(out, b, 6)


def paired_four(c, ptr, dst):
    """Reduce two FP16 rows with stride x22 and scale f6. Preserve exp constants."""
    c.r("add", 20, ptr, 22)
    c.i("ld", 23, ptr, 0)
    c.i("ld", 24, 20, 0)
    _unpack4(c, tuple((1 + j, dst + j) for j in range(4)))
    _combine_pair(c, dst)
    c.add(ptr, 8)


def _combine_pair(c, dst):
    """Widen the main row and scaled residual with the same rounding as paired_four."""
    for j in range(4):
        for f in (dst + j, 1 + j):
            c.word(32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw")
    for j in range(4):
        c.fma(dst + j, 1 + j, 6)


def reduce4(c, ptr):
    """Read four columns of four FP16 rows, with x22 preloaded."""
    reconstruct4(c, ptr, (8, 12, 16, 20), stride=False)
    c.add(ptr, 8)


def out4(c, out, regs, *, mirror=None):
    """Store pairs in little-endian order. Clear sign extension from fmv.x.w."""
    for j in range(2):
        for k in range(2):
            c.word(112 << 25 | regs[2 * j + k] << 15 | (23 + k) << 7 | 83, "fp_raw")
            c.word(32 << 20 | (23 + k) << 15 | 1 << 12 | (23 + k) << 7 | 19, "slli")
        c.i("srli", 23, 23, 32)
        c.r("add", 23, 23, 24)
        c.word(23 << 20 | out << 15 | 3 << 12 | 8 * j << 7 | 0x23, "sd")
        if mirror is not None:
            from .qwen35_kernels import _sd

            _sd(c, 23, mirror, 8 * j)
    c.add(out, 16)
    if mirror is not None:
        c.add(mirror, 16)


@lru_cache(None, typed=True)
def join(sizes, *, row=0, chunk=1):
    if not 1 <= len(sizes) <= 8 or any(n <= 0 or n > N or n % 128 for n in sizes):
        raise ValueError("Invalid four-column join")
    c = Kernel(
        [_rows(f"y{i}", n, row, chunk) for i, n in enumerate(sizes)],
        [tensor("out", (1, sum(sizes)))],
    )
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    out = 10 + len(sizes)
    for i, n in enumerate(sizes):
        _offset(c, 10 + i, row)
        partition(c, 10 + i, n // 32 * 2)
        c.add(19, 0, out)
        partition(c, 19, n // 32 * 4)
        with c.loop(6, n // 128):
            reduce4(c, 10 + i)
            out4(c, 19, (11, 15, 19, 23))
        c.li(7, n * 4)
        c.r("add", out, out, 7)
    return parallel(c, "qwen35_te_reduce_join")


@lru_cache(None, typed=True)
def split_join(*, row=0, chunk=1):
    """Reduce the two Q/gate projections directly into separate outputs."""
    from inference.xh2_vector import _branch

    c = Kernel(
        [_rows(f"y{i}", N, row, chunk) for i in range(2)],
        [tensor("q", (1, 8, 256)), tensor("gate", (1, 2048))],
    )
    for ptr in (12, 13):
        partition(c, ptr, 256)
    # Each half of the harts handles one product. Within a product each
    # head has four 64-column stripes of Q followed by four of gate.
    c.i("andi", 6, 28, 16)
    c.words.append(_branch(6, 0, 8))
    c.add(11, 0, 10)
    _offset(c, 11, row)
    c.i("andi", 6, 28, 15)
    c.i("andi", 7, 28, 12)
    c.r("add", 6, 6, 7)
    c.li(7, 128)
    c.r("mul", 6, 6, 7)
    c.r("add", 11, 11, 6)
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    for ptr in (12, 13):
        if ptr == 13:
            c.add(11, 384)
        with c.loop(6, 16):
            reduce4(c, 11)
            out4(c, ptr, (11, 15, 19, 23))
    return parallel(c, "qwen35_te_reduce_join")


def fuse_split(programs):
    """Fold only adjacent private Q/gate joins with two separate products."""
    from collections import Counter
    from .graph import plan
    from .block import Step
    from .qwen35_kernels import split_gate

    p = programs[0]
    uses = Counter(x for s in p.steps for x in s.inputs)
    uses.update(p.outputs)
    target = join((N, N))
    split = split_gate(threaded=True, wide=True)
    steps = []
    for s in p.steps:
        if steps and s.data == split:
            prev = steps[-1]
            if (
                prev.data == target
                and prev.outputs == s.inputs
                and uses[s.inputs[0]] == 1
                and len(set(prev.inputs)) == 2
                and all(".te" in x for x in prev.inputs)
            ):
                steps[-1] = Step(split_join(), prev.inputs, s.outputs)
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
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Projected Q/gate split changed the graph interface")
    return {0: replace(p, steps=steps, plan=layout)}


@lru_cache(None, typed=True)
def tile(
    n,
    count,
    *,
    residual=False,
    row=0,
    chunk=1,
    sums=False,
    combine=False,
    split_columns=False,
    keep_stripe=False,
    two_rows=False,
):
    if two_rows and (not sums or combine):
        raise ValueError("Expected separate folded residual projections")
    if keep_stripe and (not sums or chunk != 1 or row != 0):
        raise ValueError("Expected a single-step residual with RMS partials")
    if split_columns and (not combine or count != 1 or chunk != 1 or row != 0):
        raise ValueError("Expected one split attention projection")
    if combine and (not residual or n != 1024 or count not in (1, 2)):
        raise ValueError("Expected combined residual projection")
    if sums and not combine and (not residual or n != 1024 or count not in (2, 4)):
        raise ValueError("Expected a 1024-column residual projection")
    if not 0 < n <= N or n % 128 or count not in (1, 2, 3, 4, 6):
        raise ValueError("Invalid four-column tile")
    inputs = [_rows(f"y{i}", n, row, chunk) for i in range(count)]
    if residual:
        inputs.append(tensor("residual", (1, n)))
    out = 10 + len(inputs)
    outputs = [tensor("out", (1, n))]
    if sums:
        outputs.append(tensor("sums", (32,)))
    c = Kernel(inputs, outputs)
    if sums:
        partition(c, out + 1, 4)
        c.const(24, 0)
    for i in range(count):
        _offset(c, 10 + i, row)
        partition(c, 10 + i, n // 32 * 2)
        if split_columns:
            # Core 1 writes the second 512 columns at physical column 1024.
            c.i("andi", 29, 28, 16)
            c.li(6, 64)
            c.r("mul", 29, 29, 6)
            c.r("add", 10 + i, 10 + i, 29)
    partition(c, 10 + count, n // 32 * 4)
    if residual:
        partition(c, out, n // 32 * 4)
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    if keep_stripe:
        from .qwen35_te import PACK_SCRATCH

        c.li(3, PACK_SCRATCH)
    with c.loop(6, n // 128):
        for j in range(4):
            c.const(j, 0)
        for i in range(count):
            if combine:
                from .qwen35_head import reduce2

                c.li(7, 4 * N)
                c.r("add", 18, 10 + i, 7)
                for ptr in (10 + i, 18):
                    reduce2(c, ptr, fused=True)
                    for j in range(4):
                        c.fp("add", j, j, 11 + 4 * j)
            else:
                if two_rows:
                    from .qwen35_head import reduce2

                    reduce2(c, 10 + i, fused=True)
                else:
                    reduce4(c, 10 + i)
                for j in range(4):
                    c.fp("add", j, j, 11 + 4 * j)
        if residual:
            from .qwen35_history import _pairs

            # Only the 1024-wide, uncombined RMS path improved in full decode.
            # Each stripe is 16-byte aligned and x23/x24 are free after reduce4.
            if sums and not combine:
                _pairs(c, 10 + count, 8, 23)
            else:
                for j in range(4):
                    c.load(8 + j, 10 + count, j * 4)
            for j in range(4):
                c.fp("add", j, 8 + j, j)
            c.add(10 + count, 16)
        if sums:
            # The RMS partial reads exactly the same 32-column stripe.
            # Keep f24 live across reduce4 and add each square in order.
            for j in range(4):
                c.fp("mul", 8 + j, j, j)
            for j in range(4):
                c.fp("add", 24, 24, 8 + j)
        out4(c, out, (0, 1, 2, 3), mirror=3 if keep_stripe else None)
    if sums:
        c.store(24, out + 1)
    return parallel(c, "qwen35_te_reduce")


@lru_cache(maxsize=128)
def _rewrite(data):
    ins, outs = _layout(data)
    if not ins or ins[0][0] != "y0" or outs[0][0] != "out":
        return data
    residual = ins[-1][0] == "residual"
    sizes = tuple(t.shape[-1] for _, t in (ins[:-1] if residual else ins))
    if any(n % 128 for n in sizes):
        return data
    n = outs[0][1].shape[-1]
    if (
        len(sizes) > 1
        and sum(sizes) == n
        and not residual
        and data == reduce_join(sizes, chunk=1)
    ):
        new = join(sizes)
    elif (
        len(set(sizes)) == 1
        and n == sizes[0]
        and len(sizes) in (1, 2, 3, 4, 6)
        and data == reduce_tile(n, len(sizes), chunk=1, residual=residual)
    ):
        new = tile(n, len(sizes), residual=residual)
    else:
        return data
    if _layout(new) != [ins, outs]:
        raise ValueError("Changed projection layout")
    return new


def narrow_ab(k):
    """Load four BF16 weights per word, keeping the original four partial sums."""
    if k not in (1024, 2048):
        raise ValueError("Expected a Qwen hidden width")
    c = Kernel(
        [tensor("x", (1, k)), tensor("w", (32, k), "int16")], [tensor("y", (1, 32))]
    )
    partition(c, 11, k * 2)
    partition(c, 12, 4)
    for j in range(4):
        c.const(j, 0)
    with c.loop(6, k // 16):
        for j in range(4):
            c.i("ld", 13 + j, 11, 8 * j)
        for j in range(8):
            c.i("ld", 17 + j, 10, 8 * j)
        for j in range(16):
            r = 13 + j // 4
            if j % 4:
                c.i("srli", r, r, 16)
            c.word(16 << 20 | r << 15 | 1 << 12 | 25 << 7 | 19, "slli")
            c.fp("bits", 4 + j % 4, 25)
            a = 17 + j // 2
            c.fp("bits", 8 + j % 4, a)
            if j % 2 == 0:
                c.i("srli", a, a, 32)
            if j % 4 == 3:
                for i in range(4):
                    c.fp("mul", 12 + i, 4 + i, 8 + i)
                for i in range(4):
                    c.fp("add", i, i, 12 + i)
        c.add(10, 64)
        c.add(11, 32)
    c.fp("add", 0, 0, 1)
    c.fp("add", 2, 2, 3)
    c.fp("add", 0, 0, 2)
    c.store(0, 12)
    return parallel(c, "qwen35_bf16_projection")


def _shift_history(c, *, start=14, current=17, offset=0):
    from .qwen35_kernels import _sd

    # Three state registers hold [a,b], [c,d], [e,f]. Current holds [g,h].
    # Shift the two length-three windows to [b,c,g] and [e,f,h].
    def left(dst, src):
        c.word(32 << 20 | src << 15 | 1 << 12 | dst << 7 | 19, "slli")

    for j, (lo, hi) in enumerate(
        ((start, start + 1), (current, start + 2), (start + 2, current))
    ):
        if j == 1:
            left(22, lo)
            lo = 22
        c.i("srli", 22, lo, 32)
        if j == 2:
            c.i("srli", 23, hi, 32)
            hi = 23
        left(23, hi)
        c.r("add", 22, 22, 23)
        _sd(c, 22, 13, offset + 8 * j)


def conv4():
    """Process four independent depthwise windows and retain the FP32 sum order."""
    c = Kernel(
        [tensor("x", (1, 6144)), tensor("w", (6144, 4))],
        [tensor("y", (1, 6144)), tensor("conv_state", (6144, 3))],
    )
    for ptr, width in enumerate((4, 16, 4, 12), 10):
        partition(c, ptr, width * 192)
    c.const(0, 0)
    exp_setup(c)
    with c.loop(7, 48):
        for j in range(6):
            c.i("ld", 14 + j, 13, 8 * j)
        for j in range(2):
            c.i("ld", 20 + j, 10, 8 * j)
        for j in range(2):
            _shift_history(c, start=14 + 3 * j, current=20 + j, offset=24 * j)
        for i in range(8):
            c.i("ld", 22 + i, 11, 8 * i)
        for t in range(4):
            for i in range(4):
                # The two halves of a packed word can be consumed in either order.
                for index, base, dst in (
                    (3 * i + t if t < 3 else 12 + i, 14, 1 + i),
                    (4 * i + t, 22, 8 + i),
                ):
                    r = base + index // 2
                    if index % 2:
                        c.i("srli", 30, r, 32)
                        r = 30
                    c.fp("bits", dst, r)
            for i in range(4):
                c.fp("mul", 1 + i if t else 12 + i, 1 + i, 8 + i)
            if t:
                for i in range(4):
                    c.fp("add", 12 + i, 12 + i, 1 + i)
        for i in range(4):
            c.fp("add", 12 + i, 12 + i, 0)
        activation4(c, "silu")
        out4(c, 12, (12, 13, 14, 15))
        for ptr, step in ((10, 16), (11, 64), (13, 48)):
            c.add(ptr, step)
    return parallel(c, "qwen35_conv_silu")


def wide_conv(*, paired=False):
    """Read both channels' three previous samples before updating their history."""
    c = Kernel(
        [tensor("x", (1, 6144)), tensor("w", (6144, 4))],
        [tensor("y", (1, 6144)), tensor("conv_state", (6144, 3))],
    )
    for ptr, width in enumerate((4, 16, 4, 12), 10):
        partition(c, ptr, width * 192)
    c.const(0, 0)
    exp_setup(c)
    with c.loop(7, 96):
        for j in range(3):
            c.i("ld", 14 + j, 13, 8 * j)
        c.i("ld", 17, 10, 0)
        for j in range(4):
            c.i("ld", 18 + j, 11, 8 * j)
        if paired:
            _shift_history(c)
        for i in range(2):
            for j in range(4):
                index = 3 * i + j if j < 3 else 6 + i
                r = 14 + index // 2
                c.fp("bits", 12 + j, r)
                if not index % 2:
                    c.i("srli", r, r, 32)
                if j > 0 and not paired:
                    c.store(12 + j, 13, (3 * i + j - 1) * 4)
                r = 18 + 2 * i + j // 2
                c.fp("bits", 26 + j, r)
                if not j % 2:
                    c.i("srli", r, r, 32)
            for j in range(4):
                c.fp("mul", 12 + j, 12 + j, 26 + j)
            for j in range(1, 4):
                c.fp("add", 12, 12, 12 + j)
            c.fp("add", 1, 12, 0)
            activation_value(c, "silu", register=True)
            if paired:
                c.word(112 << 25 | 3 << 15 | (22 + i) << 7 | 83, "fp_raw")
            else:
                c.store(3, 12, 4 * i)
        if paired:
            for reg in (22, 23):
                c.word(32 << 20 | reg << 15 | 1 << 12 | reg << 7 | 19, "slli")
            c.i("srli", 22, 22, 32)
            c.r("add", 22, 22, 23)
            c.word(22 << 20 | 12 << 15 | 3 << 12 | 35, "sd")
        for ptr, width in enumerate((4, 16, 4, 12), 10):
            c.add(ptr, width * 2)
    return parallel(c, "qwen35_conv_silu")


def upgrade_linear(programs, *, paired_conv=False, wide_io=True, interleaved=False):
    p = programs[0]
    replacements = {projection(k, 32): narrow_ab(k) for k in (1024, 2048)}
    replacements[causal_conv(silu=True)] = wide_conv(paired=paired_conv)
    if interleaved:
        from .pointwise import gate4, build_pointwise

        if not paired_conv:
            replacements[causal_conv(silu=True)] = conv4()
        for op in ("swiglu", "sigmoid_mul"):
            replacements[build_pointwise(op, (1, 2048), threaded=True)] = gate4(op)
    if wide_io:
        from .qwen35 import VOCAB
        from .qwen35_kernels import lookup, partial_rope, split_gate

        replacements[lookup(VOCAB, 1024)] = lookup(VOCAB, 1024, wide=True)
        replacements[split_gate(threaded=True)] = split_gate(threaded=True, wide=True)
        for h in (2, 8):
            replacements[partial_rope(h, threaded=True)] = partial_rope(
                h, threaded=True, wide=True
            )
    for src, dst in replacements.items():
        if _layout(src) != _layout(dst):
            raise ValueError("Changed linear attention layout")
    return {
        0: replace(
            p,
            steps=[
                replace(s, data=replacements[s.data]) if s.data in replacements else s
                for s in p.steps
            ],
        )
    }


def group_down_packs(programs):
    """Recognize the four complete, adjacent MLP input stripes in order."""
    from .qwen35_te import pack_down
    from .graph import plan
    from .block import Step

    p = programs[0]
    original = tuple(
        pack(3584, j, chunk=1, sparse_write=True, wide=True)
        for j in range(0, 3584, 1024)
    )
    steps = []
    i = 0
    while i < len(p.steps):
        s = p.steps[i]
        if s.data == original[0]:
            group = p.steps[i : i + 4]
            if tuple(t.data for t in group) == original and all(
                t.inputs == s.inputs and len(t.outputs) == 1 for t in group
            ):
                steps.append(
                    Step(pack_down(), s.inputs, tuple(t.outputs[0] for t in group))
                )
                i += 4
                continue
        steps.append(s)
        i += 1
    if len(steps) == len(p.steps):
        return programs
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(
        layout[key] != p.plan[key]
        for key in ("cache", "feeds", "cache_bytes", "constant_bytes")
    ):
        raise ValueError("Grouped packing changed state or inputs")
    return {0: replace(p, steps=steps, plan=layout)}


def upgrade(programs, *, wide_pack=True, wide_swiglu=False, interleaved=False):
    from .qwen35_swiglu import swiglu

    p = programs[0]
    steps = []
    for s in p.steps:
        if wide_swiglu and s.outputs[0].endswith(".ff") and s.data == swiglu(3584):
            s = replace(s, data=swiglu(3584, wide=True, interleaved=interleaved))
        elif any(".te" in name for name in s.inputs):
            s = replace(s, data=_rewrite(s.data))
        elif wide_pack and s.outputs and ".a" in s.outputs[0]:
            ins, outs = _layout(s.data)
            if outs[0][0] == "te_padded" and outs[0][1].size == 4 * N * 2:
                k = ins[0][1].shape[-1]
                start = int(s.outputs[0].rsplit(".a", 1)[1])
                if s.data == pack(k, start, sparse_write=True, chunk=1):
                    s = replace(
                        s, data=pack(k, start, sparse_write=True, chunk=1, wide=True)
                    )
        steps.append(s)
    return {0: replace(p, steps=steps)}
