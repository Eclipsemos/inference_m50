"""Select the best FP16 token on each of the 32 XH2 harts."""

from .qwen35_greedy import _branch_if
from .qwen35_kernels import Kernel, parallel, partition, tensor

VOCAB = 248320
STRIPE = VOCAB // 32


def build():
    logits = tensor("logits", (1, 1, VOCAB), "int16")
    logits[1] = 4098  # FP16 storage, read as signed bit patterns
    c = Kernel([logits], [tensor("best", (32, 2), "int32")])
    partition(c, 11, 8)
    partition(c, 10, STRIPE * 2)
    c.i("srli", 19, 29, 1)
    c.li(30, -32768)
    c.li(8, -31744)
    c.li(9, 31744)
    c.li(7, 32767)
    c.add(21, 0, 30)
    with c.loop(6, STRIPE // 8):
        regs = (*range(12, 19), 20)
        for j, r in enumerate(regs):
            c.word((2 * j) << 20 | 10 << 15 | 1 << 12 | r << 7 | 3, "lh")
        c.add(10, 16)
        for j, r in enumerate(regs):
            # Both zeroes become zero. Either NaN sign beats +inf.
            _branch_if(c, r, 0, 8)
            c.r("sub", r, 30, r)
            _branch_if(c, r, 8, 8)
            c.add(r, 0, 7)
            _branch_if(c, 9, r, 8)
            c.add(r, 0, 7)
            _branch_if(c, 21, r, 12)
            c.add(21, 0, r)
            c.add(27, j, 19)
        c.add(19, 8)
    c.store_word(21, 11)
    c.add(11, 4)
    c.store_word(27, 11)
    return parallel(c, "qwen35_fp16_top")
