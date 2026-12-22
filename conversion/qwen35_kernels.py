"""Device primitives for Qwen3.5-0.8B text decoding."""

import struct

from .build_generated import package_io
from .xh2_scalar import Kernel, tensor
from inference.xh2_te_codegen import _issue, _jump
from inference.xh2_te import _sync, _barrier
from inference.xh2_vector import _branch


def parallel(c, name, *, rendezvous=True, workspace=0):
    """Each of the 32 XH2 harts owns a disjoint output partition."""
    finish(c, rendezvous=rendezvous)
    return package_io(
        name,
        struct.pack(f"<{len(c.words)}I", *c.words),
        c.inputs,
        c.outputs,
        cores=2,
        workspace=workspace,
    )


def finish(c, *, rendezvous=True):
    """Synchronize the 32 harts, clobbering x5, x6 and x20."""
    # Wait for every writer before publishing the output to another launch.
    c.i("csrrs", 5, 0, 0xCF2)
    c.i("andi", 5, 5, 31)
    words = c.words
    # Rendezvous before any lane can signal completion. The legacy layout
    # is only regenerated for identifying pre-M6.8 projection kernels.
    if rendezvous:
        words.extend(_issue(_barrier(), {}))
    start = len(words)
    for h in range(32):
        c.li(6, h)
        words.extend([_branch(5, 6, 8), 0])
    for h in range(32):
        pos = start + 3 * h + 2
        words[pos] = _jump(4 * (len(words) - pos))
        core, tile, lane = h // 16, h // 4 % 4, h % 4
        words.extend(_issue([(0xF00,), (0xFF0,)], {}))
        if lane:
            c.li(20, 0x8000000 + (core << 25) + (tile << 23) + 0xCE + lane)
            c.word(64 << 25 | 20 << 15 | 2 << 12 | 0x7B, "custom")
        words.extend(_issue([(57, 0, 0, 0), (0xF20,)], {}))
        if not lane:
            words.extend(_issue([(60, e) for e in (0xCF, 0xD0, 0xD1)], {}))
            for key, value in _sync(core, tile):
                c.li(20, value)
                c.word(key << 25 | 20 << 15 | 2 << 12 | 0x7B, "custom")
            words.extend(_issue([(52, 2)], {}))
        words.extend(_issue(_barrier(), {}))
        words.extend(
            _issue([(0xFF0,), (57, 0, 0, 0), (0xF20,), (0xFD0,), (0xFC0,)], {})
        )


def partition(c, ptr, stride):
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.li(29, stride)
    c.r("mul", 29, 29, 28)
    c.r("add", ptr, ptr, 29)


def projection(k, n):
    """FP32 activation and output with original BF16 weight bits in int16 storage."""
    if k <= 0 or n <= 0 or k % 16 or n % 32:
        raise ValueError("Projection dimensions must be multiples of 16 and 32")
    c = Kernel(
        [tensor("x", (1, k)), tensor("w", (n, k), "int16")], [tensor("y", (1, n))]
    )
    partition(c, 11, 2 * k * (n // 32))
    partition(c, 12, 4 * (n // 32))
    with c.loop(7, n // 32):
        c.add(13, 0, 10)
        for j in range(4):
            c.const(j, 0)
        with c.loop(8, k // 16):
            for j in range(16):
                c.word((2 * j) << 20 | 11 << 15 | 5 << 12 | 14 << 7 | 3, "lhu")
                c.word(16 << 20 | 14 << 15 | 1 << 12 | 14 << 7 | 19, "slli")
                c.fp("bits", 4, 14)
                c.load(5, 13, 4 * j)
                c.fp("mul", 6, 4, 5)
                c.fp("add", j % 4, j % 4, 6)
            c.add(13, 64)
            c.add(11, 32)
        c.fp("add", 0, 0, 1)
        c.fp("add", 2, 2, 3)
        c.fp("add", 0, 0, 2)
        c.store(0, 12)
        c.add(12, 4)
    return parallel(c, "qwen35_bf16_projection")


def _sd(c, src, ptr, offset):
    if not 0 <= offset < 2048:
        raise ValueError("Invalid store offset")
    c.word(
        (offset >> 5) << 25 | src << 20 | ptr << 15 | 3 << 12 | (offset & 31) << 7 | 35,
        "sd",
    )


def _copy_stripe(c, count, targets):
    # Keep several independent loads in flight before issuing any stores.
    if count % 4:
        raise ValueError("Expected a multiple of four FP32 values")
    with c.loop(7, count // 4):
        for i, (offset, _) in enumerate(targets):
            for j in range(2):
                c.i("ld", 14 + i * 2 + j, 10, offset + 8 * j)
        for i, (_, dst) in enumerate(targets):
            for j in range(2):
                _sd(c, 14 + i * 2 + j, dst, 8 * j)
            c.add(dst, 16)
        c.add(10, 16)


def lookup(rows, dim, *, wide=False):
    c = Kernel(
        [tensor("id", (1,), "int32"), tensor("table", (rows, dim), "int16")],
        [tensor("y", (1, dim))],
    )
    c.i("lw", 7, 10, 0)
    c.li(8, rows)
    c.word(8 << 20 | 7 << 15 | 3 << 12 | 9 << 7 | 0x33, "sltu")
    c.r("mul", 7, 7, 9)
    c.li(8, 2 * dim)
    c.r("mul", 7, 7, 8)
    c.r("add", 11, 11, 7)
    if wide:
        if dim <= 0 or dim % 128:
            raise ValueError("Expected four BF16 values per hart per iteration")
        partition(c, 11, 2 * dim // 32)
        partition(c, 12, 4 * dim // 32)
        with c.loop(6, dim // 128):
            c.i("ld", 14, 11, 0)
            for j in range(2):
                # Expand [a,b] to [0,a,0,b] in halfwords, without FP conversion.
                c.word(48 << 20 | 14 << 15 | 1 << 12 | 15 << 7 | 19, "slli")
                c.i("srli", 16, 14, 16)
                c.i("srli", 15, 15, 32)
                c.word(48 << 20 | 16 << 15 | 1 << 12 | 16 << 7 | 19, "slli")
                c.r("add", 15, 15, 16)
                _sd(c, 15, 12, 8 * j)
                if j == 0:
                    c.i("srli", 14, 14, 32)
            c.add(11, 8)
            c.add(12, 16)
        return parallel(c, "qwen35_parallel_embedding")
    with c.loop(6, dim):
        c.word(11 << 15 | 5 << 12 | 14 << 7 | 3, "lhu")
        c.word(16 << 20 | 14 << 15 | 1 << 12 | 14 << 7 | 19, "slli")
        c.store_word(14, 12)
        c.add(11, 2)
        c.add(12, 4)
    return c.build("qwen35_embedding")


def split_gate(*, threaded=False, wide=False):
    """Q and output gate are interleaved by head in the checkpoint."""
    c = Kernel(
        [tensor("x", (1, 4096))], [tensor("q", (1, 8, 256)), tensor("gate", (1, 2048))]
    )
    if threaded:
        for ptr in (11, 12):
            partition(c, ptr, 256)
        c.i("srli", 29, 28, 2)
        c.li(6, 4)
        c.r("mul", 29, 29, 6)
        c.r("add", 28, 28, 29)
        c.li(6, 256)
        c.r("mul", 29, 28, 6)
        c.r("add", 10, 10, 29)
    if wide:
        if not threaded:
            raise ValueError("Wide gate split requires threaded execution")
        _copy_stripe(c, 64, [(0, 11), (1024, 12)])
        return parallel(c, "parallel_gate_split")
    with c.loop(6, 1 if threaded else 8):
        with c.loop(7, 64 if threaded else 256):
            c.load(1, 10)
            c.load(2, 10, 1024)
            c.store(1, 11)
            c.store(2, 12)
            for ptr in (10, 11, 12):
                c.add(ptr, 4)
        c.add(10, 1024)
    return (
        parallel(c, "parallel_gate_split") if threaded else c.build("qwen35_gate_split")
    )


def partial_rope(heads, *, threaded=False, wide=False):
    shape = (1, heads, 256)
    c = Kernel([tensor("x", shape), tensor("phase", (1, 32, 2))], [tensor("y", shape)])
    if threaded:
        if heads not in (2, 8):
            raise ValueError("Invalid RoPE heads")
        lanes = 32 // heads
        c.i("csrrs", 28, 0, 0xCF2)
        c.i("andi", 28, 28, 31)
        c.i("srli", 29, 28, lanes.bit_length() - 1)
        c.i("andi", 28, 28, lanes - 1)
        c.li(6, 1024)
        c.r("mul", 29, 29, 6)
        for ptr in (10, 12):
            c.r("add", ptr, ptr, 29)
        c.li(6, 128 // lanes)
        c.r("mul", 29, 28, 6)
        for ptr in (10, 12):
            c.r("add", ptr, ptr, 29)
        # Phase has two FP32 values per rotated pair.
        c.r("add", 29, 29, 29)
        c.r("add", 11, 11, 29)
    else:
        lanes = 1
    with c.loop(6, 1 if threaded else heads):
        c.add(13, 0, 11)
        with c.loop(7, 32 // lanes):
            c.load(1, 10)
            c.load(2, 10, 128)
            c.load(3, 13)
            c.load(4, 13, 4)
            c.fp("mul", 5, 1, 3)
            c.fp("mul", 6, 2, 4)
            c.fp("sub", 5, 5, 6)
            c.store(5, 12)
            c.fp("mul", 5, 2, 3)
            c.fp("mul", 6, 1, 4)
            c.fp("add", 5, 5, 6)
            c.store(5, 12, 128)
            c.add(13, 8)
            c.add(10, 4)
            c.add(12, 4)
        if threaded:
            # Move from the rotated stripe to this lane's unrotated stripe.
            # x6 is live until the end of the outer loop.
            c.li(8, 640 // lanes)
            c.r("mul", 29, 28, 8)
            for ptr in (10, 12):
                c.r("add", ptr, ptr, 29)
        c.add(10, 256 - 128 // lanes)
        c.add(12, 256 - 128 // lanes)
        if wide:
            _copy_stripe(c, 192 // lanes, [(0, 12)])
        else:
            with c.loop(7, 192 // lanes):
                c.load(1, 10)
                c.store(1, 12)
                c.add(10, 4)
                c.add(12, 4)
    return parallel(c, "parallel_rope") if threaded else c.build("qwen35_partial_rope")


def causal_conv(*, silu=False):
    from .pointwise import activation_value, exp_setup

    c = Kernel(
        [tensor("x", (1, 6144)), tensor("w", (6144, 4))],
        [tensor("y", (1, 6144)), tensor("conv_state", (6144, 3))],
    )
    for ptr, width in enumerate((4, 16, 4, 12), 10):
        partition(c, ptr, 192 * width)
    if silu:
        exp_setup(c)
    with c.loop(7, 192):
        for j in range(3):
            c.load(j, 13, 4 * j)
        c.load(3, 10)
        for j in range(3):
            c.store(j + 1, 13, 4 * j)
        for j in range(4):
            c.load(4, 11, 4 * j)
            c.fp("mul", 5 if j else 6, j, 4)
            if j:
                c.fp("add", 6, 6, 5)
        if silu:
            c.const(0, 0)
            c.fp("add", 1, 6, 0)
            activation_value(c, "silu", register=True)
        c.store(3 if silu else 6, 12)
        for ptr, width in enumerate((4, 16, 4, 12), 10):
            c.add(ptr, width)
    return parallel(c, "qwen35_conv_silu" if silu else "qwen35_depthwise_conv")


def split_qkv():
    shape = (16, 128)
    c = Kernel([tensor("x", (1, 6144))], [tensor(k, shape) for k in ("q", "k", "v")])
    for ptr in (11, 12, 13):
        with c.loop(7, 2048):
            c.load(1, 10)
            c.store(1, ptr)
            c.add(10, 4)
            c.add(ptr, 4)
    return c.build("qwen35_split_qkv")


def decay_value(c, rate):
    """Use f1 and f2 for activation and bias, returning the decay in f8."""
    from .pointwise import exp_negative

    c.fp("add", 1, 1, 2)
    c.fp("sub", 8, 0, 1)
    c.fp("min", 8, 8, 1)
    exp_negative(c)
    # softplus(x) = max(0,x) + 2*atanh(u/(2+u)), u=exp(-abs(x))
    c.fp("add", 2, 12, 8)
    c.fp("div", 3, 8, 2)
    c.fp("mul", 4, 3, 3)
    c.const(5, 1 / 15)
    for i in (13, 11, 9, 7, 5, 3, 1):
        c.fp("mul", 5, 5, 4)
        c.const(6, 1 / i)
        c.fp("add", 5, 5, 6)
    c.fp("mul", 5, 5, 3)
    c.fp("mul", 5, 5, 12)
    c.fp("max", 1, 1, 0)
    c.fp("add", 1, 1, 5)
    c.load(2, rate)
    c.fp("mul", 8, 1, 2)
    exp_negative(c)


def decay():
    from .pointwise import exp_setup

    c = Kernel(
        [tensor("a", (1, 16)), tensor("bias", (16,)), tensor("neg_rate", (16,))],
        [tensor("y", (16,))],
    )
    exp_setup(c)
    c.const(0, 0)
    c.const(12, 2)
    with c.loop(7, 16):
        c.load(1, 10)
        c.load(2, 11)
        decay_value(c, 12)
        c.store(8, 13)
        for ptr in (10, 11, 12, 13):
            c.add(ptr, 4)
    return c.build("qwen35_decay")


def recurrent(*, unroll=1, block=1, paired=False):
    """Each pair of harts owns a head. State is stored as [H,V,K]."""
    if unroll not in (1, 8) or block not in (1, 4) or (block == 4 and unroll != 8):
        raise ValueError("Invalid recurrence unroll")
    shape = (16, 128)
    c = Kernel(
        [
            tensor("q", shape),
            tensor("k", shape),
            tensor("v", shape),
            tensor("decay", (16,)),
            tensor("beta", (1, 16)),
        ],
        [tensor("y", shape), tensor("delta_state", (16, 128, 128))],
    )
    for ptr, width in ((12, 256), (15, 256), (16, 64 * 512)):
        partition(c, ptr, width)
    c.i("srli", 28, 28, 1)
    for ptr, width in ((10, 512), (11, 512), (13, 4), (14, 4)):
        c.li(29, width)
        c.r("mul", 29, 29, 28)
        c.r("add", ptr, ptr, 29)
    c.load(1, 13)
    c.load(2, 14)
    c.const(3, 128**-0.5)
    if paired:
        from .qwen35_pairs import delta

        if block != 4:
            raise ValueError("Paired states require four rows")
        return delta(c)
    if block == 4:
        return _four_values(c)
    with c.loop(6, 64):
        c.add(17, 0, 16)
        c.add(18, 0, 11)
        c.const(4, 0)
        with c.loop(7, 128 // unroll):
            for j in range(unroll):
                c.load(5, 17, 4 * j)
                c.load(6, 18, 4 * j)
                c.fp("mul", 5, 5, 1)
                if unroll == 1:
                    c.store(5, 17)
                c.fp("mul", 5, 5, 6)
                c.fp("add", 4, 4, 5)
            c.add(17, 4 * unroll)
            c.add(18, 4 * unroll)
        c.load(5, 12)
        c.fp("sub", 4, 5, 4)
        c.fp("mul", 4, 4, 2)
        c.add(18, 0, 11)
        c.add(19, 0, 10)
        c.const(7, 0)
        with c.loop(7, 128 // unroll):
            for j in range(unroll):
                c.load(5, 16, 4 * j)
                c.load(6, 18, 4 * j)
                if unroll != 1:
                    # Recompute the decayed value instead of spilling it to DDR.
                    c.fp("mul", 5, 5, 1)
                c.fp("mul", 6, 6, 4)
                c.fp("add", 5, 5, 6)
                c.store(5, 16, 4 * j)
                c.load(6, 19, 4 * j)
                c.fp("mul", 5, 5, 6)
                c.fp("add", 7, 7, 5)
            for ptr in (16, 18, 19):
                c.add(ptr, 4 * unroll)
        c.fp("mul", 7, 7, 3)
        c.store(7, 15)
        c.add(15, 4)
        c.add(12, 4)
    return parallel(c, "qwen35_recurrent_delta")


def _four_values(c):
    """Keep four ordered sums in registers, sharing each query and key load."""
    with c.loop(6, 16):
        c.add(17, 0, 16)
        c.add(18, 0, 11)
        for v in range(4):
            c.const(4 + v, 0)
        with c.loop(7, 16):
            for j in range(8):
                c.load(8, 18, 4 * j)
                for v in range(4):
                    c.load(12 + v, 17, 512 * v + 4 * j)
                for v in range(4):
                    c.fp("mul", 12 + v, 12 + v, 1)
                    c.fp("mul", 12 + v, 12 + v, 8)
                    c.fp("add", 4 + v, 4 + v, 12 + v)
            c.add(17, 32)
            c.add(18, 32)
        for v in range(4):
            c.load(8, 12, 4 * v)
            c.fp("sub", 4 + v, 8, 4 + v)
            c.fp("mul", 4 + v, 4 + v, 2)
            c.const(16 + v, 0)
        c.add(18, 0, 11)
        c.add(19, 0, 10)
        with c.loop(7, 16):
            for j in range(8):
                c.load(8, 18, 4 * j)
                c.load(9, 19, 4 * j)
                for v in range(4):
                    c.load(12 + v, 16, 512 * v + 4 * j)
                for v in range(4):
                    c.fp("mul", 12 + v, 12 + v, 1)
                    c.fp("mul", 10, 8, 4 + v)
                    c.fp("add", 12 + v, 12 + v, 10)
                    c.store(12 + v, 16, 512 * v + 4 * j)
                    c.fp("mul", 12 + v, 12 + v, 9)
                    c.fp("add", 16 + v, 16 + v, 12 + v)
            for ptr in (16, 18, 19):
                c.add(ptr, 32)
        for v in range(4):
            c.fp("mul", 16 + v, 16 + v, 3)
            c.store(16 + v, 15, 4 * v)
        c.add(16, 1536)
        c.add(15, 16)
        c.add(12, 16)
    return parallel(c, "qwen35_delta_four")
