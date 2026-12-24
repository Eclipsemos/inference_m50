"""Consume three QKV projection results directly in the causal convolution."""

from functools import lru_cache
import numpy as np

from .qwen35_kernels import Kernel, partition, parallel, tensor, _sd
from .qwen35_te import N, _rows, _offset
from .qwen35_wide import _shift_history, out4
from .pointwise import activation4, exp_setup

SIZES = (N,) * 3


def packed_weights(w):
    """Keep the checkpoint's original BF16 bits, grouped by four channels."""
    if w.dtype != np.float32 or w.shape != (6144, 4) or np.any(w.view("u4") & 65535):
        raise ValueError("Expected exactly representable BF16 convolution weights")
    bits = (w.view("u4") >> 16).astype("i2")
    return bits.reshape(-1, 4, 4).swapaxes(1, 2).copy()


def _state_pair(c, ptr, paired):
    # f16..25 hold activation constants. Reconstruct the four channels
    # using the same order as reduce4 and pack two pairs for the state shift.
    from .qwen35_wide import reconstruct4, paired_four

    if paired:
        c.li(22, 2 * N)
        paired_four(c, ptr, 12)
        regs = (12, 13, 14, 15)
    else:
        reconstruct4(c, ptr)
        regs = (4, 11, 15, 29)
    for i, f in enumerate(regs):
        c.word(112 << 25 | f << 15 | (23 + i) << 7 | 83, "fp_raw")
        c.word(32 << 20 | (23 + i) << 15 | 1 << 12 | (23 + i) << 7 | 19, "slli")
    for j in range(2):
        c.i("srli", 23 + 2 * j, 23 + 2 * j, 32)
        c.r("add", 20 + j, 23 + 2 * j, 24 + 2 * j)


@lru_cache(None, typed=True)
def projected_conv(*, row=0, chunk=1, paired=False):
    products = 2 if paired else 3
    c = Kernel(
        [
            *[_rows(f"y{i}", N, row, chunk) for i in range(products)],
            tensor("w", (1536, 4, 4), "int16"),
        ],
        [tensor("y", (1, 6144)), tensor("conv_state", (6144, 3))],
    )
    for j in range(products):
        _offset(c, 10 + j, row)
        partition(c, 10 + j, 128)
        c.add(3 + j, 0, 10 + j)
    if paired:
        # Q and K occupy successive two-row bands. V starts the other product.
        c.li(6, 4 * N)
        c.add(5, 0, 4)
        c.r("add", 4, 3, 6)
    for j, width in enumerate((8, 4, 12)):
        c.add(11 + j, 0, 10 + products + j)
        partition(c, 11 + j, width * 64)
    c.const(0, 0)
    c.const(6, 1 / 64)
    exp_setup(c)
    with c.loop(8, 3):
        _stripe(c, paired)
        # Rotate the input pointers to reuse the same loop for Q, K and V.
        c.add(3, 0, 4)
        c.add(4, 0, 5)
        for ptr, width in ((11, 8), (12, 4), (13, 12)):
            c.li(6, width * (N - 64))
            c.r("add", ptr, ptr, 6)
    return parallel(c, "qwen35_conv_silu")


def fuse(programs):
    """Run the convolution where its private QKV input was reconstructed."""
    from collections import Counter
    from dataclasses import replace
    from .graph import plan
    from .block import Step
    from .qwen35_wide import conv4, join

    p = programs[0]
    uses = Counter(x for s in p.steps for x in s.inputs)
    uses.update(p.outputs)
    source = {}
    changes = {}
    weights = p.constants.copy()
    skip = set()
    original = conv4()
    target = join(SIZES)
    for i, s in enumerate(p.steps):
        if s.data == target:
            source[s.outputs[0]] = i
        if s.data != original:
            continue
        x, key = s.inputs
        if x not in source or key not in weights or uses[x] != 1 or uses[key] != 1:
            continue
        j = source[x]
        parts = p.steps[j].inputs
        if not all(".te" in part for part in parts):
            continue
        try:
            weights[key] = packed_weights(weights[key])
        except ValueError:
            continue
        changes[j] = Step(projected_conv(), (*parts, key), s.outputs)
        skip.add(i)
    if not skip:
        return programs
    steps = [changes.get(i, s) for i, s in enumerate(p.steps) if i not in skip]
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Projected convolution changed the graph interface")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}


def _ring_pointers(c):
    """x28 is the oldest slot. Rotate the three 16-byte addresses once per stripe."""
    from inference.xh2_vector import _branch

    c.add(10, 16, 13)
    c.add(27, 32, 13)
    c.add(29, 0, 13)
    for i in (1, 2):
        c.li(6, i)
        c.words.append(_branch(28, 6, 16))
        c.add(13, i * 16, 29)
        c.add(10, (i + 1) % 3 * 16, 29)
        c.add(27, (i + 2) % 3 * 16, 29)


def _taps(c, ring, *, keep_current=False, taps=range(4)):
    """Convolve the saved history and current input with BF16 weights in x22..25."""
    # The folded decoder keeps the current input in f12..15. Accumulate
    # history in f26..29 until the last multiply has consumed that input.
    acc = 26 if keep_current else 12
    upper, expanded = (20, 21) if keep_current else (30, 31)
    for t in taps:
        current = keep_current and t == 3
        for i in range(4):
            if not current:
                index = 4 * t + i if ring or t == 3 else 3 * i + t
                reg = 14 + index // 2
                if index % 2:
                    c.i("srli", upper, reg, 32)
                    reg = upper
                c.fp("bits", 1 + i, reg)
            # Move the low BF16 halfword into the top half of an FP32 value.
            c.word(16 << 20 | (22 + t) << 15 | 1 << 12 | expanded << 7 | 19, "slli")
            c.fp("bits", 8 + i, expanded)
            if i != 3:
                c.i("srli", 22 + t, 22 + t, 16)
        for i in range(4):
            c.fp("mul", (1 if t else acc) + i, (12 if current else 1) + i, 8 + i)
        if t:
            for i in range(4):
                c.fp("add", (12 if current else acc) + i, acc + i, 1 + i)
    if 3 in taps:
        for i in range(4):
            c.fp("add", 12 + i, 12 + i, 0)


def _read_group(c, rows):
    """Read three history slots and two or four projection rows per group."""
    for j in range(6):
        c.i("ld", 14 + j, (13, 10, 27)[j // 2], 8 * (j % 2))
    # x23..26 are busy during SiLU. Keep the next rows in free registers.
    c.li(22, 4096)
    c.add(30, 0, 3)
    for j, dst in enumerate(rows):
        c.i("ld", dst, 30, 0)
        if j + 1 < len(rows):
            c.r("add", 30, 30, 22)


# Each worker keeps three 64-channel stripes, then stages one for lane 0.
# Stay below VALUE_SCRATCH, private K/Q, and the projection input.
_HISTORY = 0x1007700
_HISTORY_SHARED = 1024


def _shared_history(c, dst):
    from inference.xh2_te_codegen import WORKSPACE_OFFSET

    c.i("csrrs", dst, 0, 0xCF3)
    c.i("srli", dst, dst, 24)
    c.i("ld", dst, dst, WORKSPACE_OFFSET)
    c.li(6, _HISTORY_SHARED)
    c.r("add", dst, dst, 6)


def _history_pointers(c):
    """x13 writes the oldest ring slot. x10 reads precomputed FP32 sums."""
    from .qwen35_vp import _shl
    from inference.xh2_vector import _branch

    c.add(29, 0, 13)
    _shl(c, 6, 28, 4)
    c.r("add", 13, 13, 6)
    c.i("csrrs", 30, 0, 0xCF2)
    c.i("andi", 30, 30, 31)
    c.i("andi", 31, 30, 3)
    c.li(6, 3)
    c.r("sub", 6, 6, 8)
    _shl(c, 6, 6, 8)
    c.li(10, _HISTORY)
    c.r("add", 10, 10, 6)
    pos = len(c.words)
    c.words.append(0)
    c.i("srli", 30, 30, 2)
    c.li(31, 768)
    c.r("mul", 30, 30, 31)
    c.r("add", 30, 30, 6)
    _shared_history(c, 10)
    c.r("add", 10, 10, 30)
    c.words[pos] = _branch(31, 0, 4 * (len(c.words) - pos))


def _load_history(c):
    for j in range(2):
        c.i("ld", 14 + j, 10, 8 * j)
    c.i("ld", 16, 11, 24)
    c.i("ld", 20, 3, 0)
    c.li(22, 4096)
    c.r("add", 30, 3, 22)
    c.i("ld", 21, 30, 0)


def _finish_history(c):
    for j in range(2):
        c.fp("bits", 26 + 2 * j, 14 + j)
        c.i("srli", 14 + j, 14 + j, 32)
        c.fp("bits", 27 + 2 * j, 14 + j)
    c.add(25, 0, 16)
    _taps(c, True, keep_current=True, taps=(3,))


def _ring_stripe(c, paired, *, keep_current=False, precomputed=False):
    """Overlap the next group of reads with the current SiLU and writeback."""
    from inference.xh2_vector import _branch
    from .qwen35_wide import _unpack4, _combine4, _combine_pair

    if paired:
        rows = (20, 21)
        lanes = tuple((1 + i, 12 + i) for i in range(4))
    else:
        rows = (20, 21, 6, 31)
        lanes = tuple((f, f + 1, f + 2, f + 3) for f in (1, 8, 12, 26))

    def read():
        if precomputed:
            _load_history(c)
        else:
            _read_group(c, rows)

    read()
    with c.loop(7, 16):
        if keep_current:
            # Unpack x20..21 in place so that x22..25 can hold all four
            # weights throughout conversion and state writeback.
            if not precomputed:
                for t in range(4):
                    c.i("ld", 22 + t, 11, 8 * t)
            _unpack4(c, lanes, first=20)
            c.add(3, 8)
        else:
            for j, src in enumerate(rows):
                c.add(23 + j, 0, src)
            c.add(3, 8)
            _unpack4(c, lanes)
        if paired:
            _combine_pair(c, 12)
        else:
            for t in range(4):
                c.i("ld", 22 + t, 11, 8 * t)
            _combine4(c, lanes)
        # Preserve the four weights. Reuse only x26 for the upper half.
        for i, regs in enumerate(lanes):
            low = 20 + i // 2
            x = 26 if i % 2 else low
            c.word(112 << 25 | regs[-1] << 15 | x << 7 | 83, "fp_raw")
            c.word(32 << 20 | x << 15 | 1 << 12 | x << 7 | 19, "slli")
            if i % 2:
                c.i("srli", low, low, 32)
                c.r("add", low, low, x)
        for j in range(2):
            _sd(c, 20 + j, 13, 8 * j)
        if paired and not keep_current:
            for t in range(4):
                c.i("ld", 22 + t, 11, 8 * t)
        if precomputed:
            _finish_history(c)
        else:
            _taps(c, True, keep_current=keep_current)
        c.add(11, 32)
        if precomputed:
            c.add(13, 48)
            c.add(10, 16)
        else:
            for reg in (13, 10, 27):
                c.add(reg, 48)
        # The next stripe may switch heads or tensors. Never read past this one.
        c.li(6, 1)
        skip = len(c.words)
        c.words.append(0)
        read()
        c.words[skip] = _branch(7, 6, 4 * (len(c.words) - skip)) & ~(1 << 12)
        activation4(c, "silu")
        out4(c, 12, (12, 13, 14, 15))


def _stripe(c, paired, *, ring=False):
    """Process 64 channels. x3 reads projections, x11 weights, x12 output, x13 state."""
    with c.loop(7, 16):
        for j in range(6):
            if ring:
                c.i("ld", 14 + j, (13, 10, 27)[j // 2], 8 * (j % 2))
            else:
                c.i("ld", 14 + j, 13, 8 * j)
        _state_pair(c, 3, paired)
        for j in range(2):
            if ring:
                _sd(c, 20 + j, 13, 8 * j)
            else:
                _shift_history(c, start=14 + 3 * j, current=20 + j, offset=24 * j)
        for t in range(4):
            c.i("ld", 22 + t, 11, 8 * t)
        _taps(c, ring)
        activation4(c, "silu")
        out4(c, 12, (12, 13, 14, 15))
        c.add(11, 32)
        c.add(13, 48)
        if ring:
            c.add(10, 48)
            c.add(27, 48)


@lru_cache(None, typed=True)
def normalized_conv(
    *,
    row=0,
    chunk=1,
    paired=False,
    ring=False,
    packed_qk=False,
    local_v=False,
    local_k=False,
    folded=False,
    precomputed=False,
):
    """Convolve one complete Q or K head per hart and a 64-channel V stripe."""
    from inference.xh2_vector import _branch
    from .qwen35_fused import _normalize
    from .qwen35_te import STACK_TOP, VALUE_SCRATCH
    from .qwen35_vp import workspace

    if precomputed and not local_k:
        raise ValueError("Precomputed history requires private keys")
    if folded and (paired or not ring):
        raise ValueError("Folded QKV requires separate ring projections")
    if local_k and not (local_v and folded):
        raise ValueError("Private keys require folded convolution with private values")
    if local_v and not packed_qk:
        raise ValueError("Local V requires packed Q/K")
    if packed_qk and (not ring or chunk != 1):
        raise ValueError("Packed queries require single-step ring convolution")

    products = 2 if paired else 3
    c = Kernel(
        [
            *[_rows(f"y{i}", N, row, chunk) for i in range(products)],
            tensor("w", (1536, 4, 4), "int16"),
            *([tensor("position", (1,), "int32")] if ring else []),
        ],
        [
            *(tensor(k, (16, 128)) for k in ("q", "k", "v")),
            tensor("conv_state", (6144, 3)),
        ],
    )
    for j in range(products):
        _offset(c, 10 + j, row)
    if ring:
        # Load position before moving Q, K, V and state descriptors down.
        c.i("lw", 27, 11 + products, 0)
        for reg in range(11 + products, 15 + products):
            c.add(reg, 0, reg + 1)
    if paired:
        # Restore the unpaired pointer layout. K occupies rows 2/3 of Q.
        for reg in range(17, 11, -1):
            c.add(reg, 0, reg - 1)
        c.li(6, 4 * N)
        c.r("add", 11, 10, 6)
    # Normally harts 0..15 own Q and 16..31 own K. With private K,
    # pair each Q with its odd neighbour, the hart computing Q.K.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    if local_k:
        c.i("andi", 29, 28, 1)
    else:
        c.i("srli", 29, 28, 4)
    c.words.append(_branch(29, 0, 12) & ~(1 << 12))
    c.add(10, 0, 11)
    c.add(14, 0, 15)
    if local_k:
        c.i("srli", 29, 28, 1)
    else:
        c.i("andi", 29, 28, 15)
    for reg, stride in ((10, 256), (14, 512)):
        c.li(6, stride)
        c.r("mul", 6, 6, 29)
        c.r("add", reg, reg, 6)
    c.add(3, 0, 10)
    c.add(9, 0, 14)
    # Keep V and the original weight/state addresses across both Q/K passes.
    partition(c, 12, 128)
    partition(c, 16, 256)
    c.add(4, 0, 12)
    if local_v:
        c.li(5, VALUE_SCRATCH)
    else:
        c.add(5, 0, 16)
    c.add(1, 0, 13)
    c.add(2, 0, 17)
    c.add(11, 0, 13)
    c.add(13, 0, 17)
    for reg, stride in ((11, 1024), (13, 1536)):
        if not local_k:
            partition(c, reg, stride)
            continue
        # Weights and convolution state still store all Q before all K.
        c.i("andi", 29, 28, 1)
        c.li(6, 16)
        c.r("mul", 29, 29, 6)
        c.i("srli", 6, 28, 1)
        c.r("add", 29, 29, 6)
        c.li(6, stride)
        c.r("mul", 6, 6, 29)
        c.r("add", reg, reg, 6)
    scratch = STACK_TOP - 128 * 4
    c.li(12, scratch)
    c.const(0, 0)
    c.const(6, 1 / 64)
    exp_setup(c)
    if ring:
        # floor(position / 3) for nonnegative int32 positions.
        c.li(28, 0x55555556)
        c.r("mul", 28, 28, 27)
        c.i("srli", 28, 28, 32)
        c.li(6, 3)
        c.r("mul", 28, 28, 6)
        c.r("sub", 28, 27, 28)
    with c.loop(8, 3):
        if precomputed:
            _history_pointers(c)
        elif ring:
            _ring_pointers(c)
        if ring and chunk == 1:
            _ring_stripe(
                c, paired or folded, keep_current=local_k, precomputed=precomputed
            )
        else:
            _stripe(c, paired or folded, ring=ring)
        if ring:
            c.add(13, 16 * 48, 29)
        # Only after the second stripe, switch from private Q/K to V.
        c.li(6, 2)
        skip = len(c.words)
        c.words.append(0)
        c.add(3, 0, 4)
        c.add(12, 0, 5)
        if ring:
            c.add(10, 0, 28)
        for ptr, base, width in ((11, 1, 8), (13, 2, 12)):
            c.li(6, width * 2 * N)
            c.r("add", ptr, base, 6)
            partition(c, ptr, width * 64)
        if ring:
            c.add(28, 0, 10)
        c.words[skip] = _branch(8, 6, 4 * (len(c.words) - skip))
    c.li(10, scratch)
    c.add(12, 0, 9)
    if local_k:
        # Reuse the unnormalized key in place. Q is shared with the odd hart.
        c.i("csrrs", 28, 0, 0xCF2)
        c.i("andi", 29, 28, 1)
        skip = len(c.words)
        c.words.append(0)
        c.li(12, scratch)
        c.words[skip] = _branch(29, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)
    _normalize(
        c,
        10,
        11,
        12,
        128,
        128,
        1e-6 / 128,
        paired=True,
        wide=True,
        unit=True,
        packed_qk=packed_qk,
        local_k=local_k,
    )
    return parallel(c, "qwen35_conv_silu", workspace=workspace(256) if packed_qk else 0)


def fuse_norm(programs, *, ring=False):
    """Fold a private unit-scale QKV norm into its producing convolution."""
    from collections import Counter
    from dataclasses import replace
    from .block import Step
    from .graph import plan
    from .qwen35_fused import qkv_norm

    p = programs[0]
    uses = Counter(name for s in p.steps for name in s.inputs)
    uses.update(p.outputs)
    source = {}
    target = qkv_norm(wide=True, unit=True)
    changes = {}
    skip = set()
    weights = p.constants.copy()
    for i, s in enumerate(p.steps):
        if s.data in (projected_conv(), projected_conv(paired=True)):
            source[s.outputs[0]] = i
        if s.data != target:
            continue
        x, key = s.inputs
        if x not in source or uses[x] != 1 or key not in weights:
            continue
        j = source[x]
        producer = p.steps[j]
        changes[j] = Step(
            normalized_conv(
                paired=producer.data == projected_conv(paired=True), ring=ring
            ),
            producer.inputs + (("position",) if ring else ()),
            (*s.outputs, producer.outputs[1]),
        )
        skip.add(i)
        uses[key] -= 1
        if not uses[key]:
            del weights[key]
    if not skip:
        return programs
    steps = [changes.get(i, s) for i, s in enumerate(p.steps) if i not in skip]
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Normalized convolution changed the graph interface")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}
