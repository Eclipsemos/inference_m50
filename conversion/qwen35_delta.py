"""Weighted DeltaNet histories as two banks of 128-channel VP inner products.

Per head, byte offsets 0, 65536, 131072 and 132096 hold FP16 keys,
FP16 delta[bank,channel,time], FP32 decays and a short row-major mirror.
The second VP pass reuses the first pass's score buffer after a tile
barrier. Its two queries are the decayed K and Q scores for one bank.
Each result is a pair of FP32 predictions for one output channel.
"""

from inference.xh2_te import _barrier
from inference.xh2_te_codegen import _issue, _jump
from inference.xh2_vector import _branch
from .qwen35_vp import _commands, _skip, _shl, workspace, HEAD_ROW_BYTES
from .qwen35_te import _half, PACK_SCRATCH
from .qwen35_history import _pairs, _wide_update
from .qwen35_wide import out4

CAP = 256
# After 256 FP32 decays the 32-byte-per-position tail can also hold
# 28 complete rows. Replicate only those deltas for short FP32 reductions.
PREFIX = (HEAD_ROW_BYTES - 512 - 4) * CAP // 256
EARLY_PREFIX = 14
STRIDE = workspace(CAP) // 16


def decay(c):
    # x17 points to the current key. The decay plane starts after all
    # keys and both transposed 128x128 delta banks for this head.
    c.li(9, CAP * 512)
    c.r("add", 9, 9, 17)
    c.li(6, 252)
    c.r("mul", 6, 15, 6)
    c.r("sub", 9, 9, 6)


def _coefficients(c):
    # x18 is the tail of the original score array. Each lane owns one
    # FP16 coefficient row per bank. Preserve the full FP32 current dot.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    _shl(c, 27, 28, 6)
    c.r("add", 3, 3, 27)
    _shl(c, 27, 27, 2)
    c.r("add", 9, 18, 27)
    # Clear the two rows before populating the active prefix.
    with c.loop(7, 32):
        for off in (0, 512):
            c.word((off >> 5) << 25 | 9 << 15 | 3 << 12 | 35, "sd")
        c.add(9, 8)
    c.add(9, -256)
    c.load(26, 13)
    c.add(20, 0, 19)
    c.add(5, 0, 15)
    # Bank 1 starts at position 128. Consume newest positions first.
    c.li(6, 128)
    skip = len(c.words)
    c.words.append(0)
    c.add(5, -128)
    c.add(9, 512)
    _scale(c)
    c.add(9, -512)
    c.li(5, 128)
    c.words[skip] = (_branch(15, 6, 4 * (len(c.words) - skip)) & ~(7 << 12)) | (6 << 12)
    _scale(c)
    c.words.extend(_issue(_barrier(), {}))


def _scale(c):
    skip = len(c.words)
    c.words.append(0)
    _shl(c, 7, 5, 1)
    c.r("add", 9, 9, 7)
    # Consume the newest 0..3 entries first. The rest can be written
    # four at a time at naturally aligned addresses in descending order.
    c.i("andi", 6, 5, 3)
    aligned = len(c.words)
    c.words.append(0)
    with c.countdown(6):
        c.add(20, -4)
        c.add(3, -128)
        c.add(9, -2)
        c.load(23, 20)
        c.load(24, 3)
        c.fp("mul", 24, 24, 26)
        c.fp("mul", 26, 26, 23)
        _half(c, 24, 9)
    _skip(c, aligned, 6)
    c.i("srli", 5, 5, 2)
    short = len(c.words)
    c.words.append(0)
    from .qwen35_history import _compress

    with c.countdown(5):
        c.add(20, -16)
        c.add(3, -512)
        c.add(9, -8)
        _pairs(c, 20, 12, 23)
        for i in range(4):
            c.load(16 + i, 3, 128 * i)
        for i in reversed(range(4)):
            c.fp("mul", 16 + i, 16 + i, 26)
            c.fp("mul", 26, 26, 12 + i)
        _compress(c, 9, 16)
        c.add(9, -8)
    _skip(c, short, 5)
    _skip(c, skip, 5)


def _dispatch(c):
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 3)
    skip = len(c.words)
    c.words.append(0)
    c.i("srli", 3, 17, 6)
    c.i("srli", 4, 18, 6)
    # Move back 32 KiB from the coefficients to the old raw scores.
    c.add(5, -512, 4)
    with c.loop(6, 2):
        c.add(1, 0, 3)
        c.add(28, 0, 4)
        # One bank up to position 128, both banks thereafter.
        c.add(7, 127, 15)
        c.i("srli", 7, 7, 7)
        c.add(27, 0, 7)
        with c.countdown(27):
            _commands(c, channels=128)
            c.add(3, 512)
            c.add(5, 256)
            c.add(4, 8)
        c.li(7, HEAD_ROW_BYTES * CAP // 64)
        c.r("add", 3, 1, 7)
        c.add(4, STRIDE // 64, 28)
        c.add(5, -512, 4)
    c.words[skip] = _branch(28, 0, 4 * (len(c.words) - skip))
    c.words.extend(_issue(_barrier(), {}))


def mirror_pointers(c):
    # x19 -> row-major mirror, x4 -> channel-major bank 0, same lane.
    c.li(7, CAP * 516)
    c.r("add", 19, 17, 7)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    _shl(c, 28, 28, 7)
    c.r("add", 19, 19, 28)
    _shl(c, 28, 28, 7)
    c.li(7, 65536)
    c.r("add", 4, 17, 7)
    c.r("add", 4, 4, 28)
    # Replace the 256-byte key stride with a two-byte time stride.
    c.li(7, 254)
    c.r("mul", 7, 7, 15)
    c.r("sub", 4, 4, 7)


def mirror_store(c):
    # _compress left the four rounded halves in x23.
    for i in range(4):
        c.word((i * 8) << 25 | 23 << 20 | 4 << 15 | 1 << 12 | 35, "sh")
        if i != 3:
            c.i("srli", 23, 23, 16)
    c.add(4, 1024)


def update(c, *, early=False, local_gate=False):
    c.li(7, EARLY_PREFIX if early else PREFIX)
    short = len(c.words)
    c.words.append(0)
    _wide_update(c, True, vp=True, mirrored=True, local_gate=local_gate)
    end = len(c.words)
    c.words.append(0)
    c.words[short] = (_branch(15, 7, 4 * (len(c.words) - short)) & ~(7 << 12)) | (
        7 << 12
    )  # bgeu
    _weighted(c, local_gate=local_gate)
    c.words[end] = _jump(4 * (len(c.words) - end))


def _weighted(c, *, local_gate=False):
    # x17 -> start of delta bank 0, x19 -> decay[pos] for both lanes.
    _shl(c, 7, 15, 8)
    c.r("sub", 17, 17, 7)
    c.li(7, CAP * 256)
    c.r("add", 17, 17, 7)
    _coefficients(c)
    _dispatch(c)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    # Each hart reads 64 pairs of 128 bytes and writes 64 FP16 deltas.
    _shl(c, 27, 28, 13)
    c.li(7, CAP * 128)
    c.r("sub", 20, 18, 7)
    c.r("add", 20, 20, 27)
    _shl(c, 27, 27, 1)
    c.r("add", 19, 17, 27)
    c.i("andi", 7, 15, 127)
    _shl(c, 7, 7, 1)
    c.r("add", 19, 19, 7)
    c.i("srli", 7, 15, 7)
    _shl(c, 7, 7, 15)
    c.r("add", 19, 19, 7)
    c.li(7, 16384)
    c.r("add", 22, 20, 7)
    c.load(31, 14)
    c.const(29, 128**-0.5)
    if local_gate:
        c.li(11, PACK_SCRATCH)
    c.li(6, 129)
    with c.loop(7, 16):
        for j in range(4):
            c.load(j, 20, 128 * j)
            c.load(4 + j, 20, 128 * j + 64)
        two = len(c.words)
        c.words.append(0)
        for j in range(4):
            c.load(8 + j, 22, 128 * j)
            c.load(12 + j, 22, 128 * j + 64)
        for j in range(8):
            c.fp("add", j, j, 8 + j)
        c.words[two] = (_branch(15, 6, 4 * (len(c.words) - two)) & ~(7 << 12)) | (
            6 << 12
        )
        _pairs(c, 12, 24, 26)
        for j in range(4):
            c.fp("sub", 24 + j, 24 + j, j)
        for j in range(4):
            c.fp("mul", 24 + j, 24 + j, 31)
        for j in range(4):
            _half(c, 24 + j, 19)
            c.add(19, 256)
        for j in range(4):
            c.fp("mul", 24 + j, 24 + j, 30)
        for j in range(4):
            c.fp("add", 24 + j, 4 + j, 24 + j)
        for j in range(4):
            c.fp("mul", 24 + j, 24 + j, 29)
        out4(c, 16, (24, 25, 26, 27), mirror=11 if local_gate else None)
        c.add(12, 16)
        c.add(20, 512)
        c.add(22, 512)
