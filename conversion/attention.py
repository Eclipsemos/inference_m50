"""Causal MHA/GQA/MQA with a persistent, device-resident KV cache."""

from math import sqrt
import numpy as np

from inference import xh2_runtime as rt
from inference.xh2_te_codegen import WORKSPACE_OFFSET
from inference.xh2_vector import _branch
from .norms import softmax_row
from .pointwise import exp_setup
from .xh2_scalar import Kernel, tensor, shape_size


def build_attention(tokens, heads, kv_heads, dim, capacity):
    """Cache outputs are stateful. Bind previous outputs before appending."""
    q = (tokens, heads, dim)
    kv = (tokens, kv_heads, dim)
    cache = (capacity, kv_heads, dim)
    for shape in (q, kv, cache):
        shape_size(shape)
    if heads % kv_heads or tokens > capacity:
        raise ValueError("Incompatible GQA heads or context length")
    c = Kernel(
        [
            tensor("q", q),
            tensor("k", kv),
            tensor("v", kv),
            tensor("position", (1,), "int32"),
        ],
        [tensor("y", q), tensor("keys", cache), tensor("values", cache)],
    )
    c.i("ld", 17, 5, WORKSPACE_OFFSET)
    c.i("lw", 19, 13, 0)
    c.li(20, capacity - tokens + 1)
    # Unsigned bounds check, including negative positions. Invalid launches
    # cannot write any tensor even when the HMM is used outside the wrapper.
    guard = len(c.words)
    c.words.append(0)
    stride = 4 * kv_heads * dim
    c.li(18, stride)
    c.r("mul", 20, 18, 19)
    c.r("add", 21, 15, 20)
    c.r("add", 22, 16, 20)
    with c.loop(6, shape_size(kv)):
        for src, dst in ((11, 21), (12, 22)):
            c.load(1, src)
            c.store(1, dst)
            c.add(src, 4)
            c.add(dst, 4)

    c.const(0, 0)
    c.const(12, 1 / sqrt(dim))
    exp_setup(c)
    c.li(25, 4 * dim)
    with c.loop(5, tokens):
        c.add(19, 1)
        c.add(20, 0, 15)
        c.add(21, 0, 16)
        with c.loop(6, kv_heads):
            with c.loop(7, heads // kv_heads):
                # A single scratch row for scores and probabilities.
                c.add(22, 0, 20)
                c.add(23, 0, 17)
                c.add(9, 0, 19)
                with c.countdown(9):
                    c.add(24, 0, 10)
                    c.add(26, 0, 22)
                    c.fp("add", 1, 0, 0)
                    with c.loop(8, dim):
                        c.load(2, 24)
                        c.load(3, 26)
                        c.fp("mul", 2, 2, 3)
                        c.fp("add", 1, 1, 2)
                        c.add(24, 4)
                        c.add(26, 4)
                    c.fp("mul", 1, 1, 12)
                    c.store(1, 23)
                    c.add(23, 4)
                    c.r("add", 22, 22, 18)
                c.r("add", 10, 10, 25)
                softmax_row(c, 17, 17, 19)
                c.add(22, 0, 21)
                with c.loop(8, dim):
                    c.add(23, 0, 17)
                    c.add(24, 0, 22)
                    c.fp("add", 1, 0, 0)
                    c.add(9, 0, 19)
                    with c.countdown(9):
                        c.load(2, 23)
                        c.load(3, 24)
                        c.fp("mul", 2, 2, 3)
                        c.fp("add", 1, 1, 2)
                        c.add(23, 4)
                        c.r("add", 24, 24, 18)
                    c.store(1, 14)
                    c.add(14, 4)
                    c.add(22, 4)
            c.r("add", 20, 20, 25)
            c.r("add", 21, 21, 25)
    c.words[guard] = (_branch(19, 20, 4 * (len(c.words) - guard)) & ~(7 << 12)) | (
        7 << 12
    )  # bgeu
    return c.build("causal_attention", workspace=4 * capacity)


class Attention:
    """One sequence. Reuse the same K/V allocations across chunk sizes."""

    def __init__(self, heads, kv_heads, dim, capacity, device=0):
        self.config = heads, kv_heads, dim, capacity
        self.option = rt.Option(device)
        self.modules = {}
        self.cache = None
        self.position = 0

    def reset(self):
        self.position = 0

    def __call__(self, q, k, v):
        t = len(q)
        start = self.position
        if t < 1 or start + t > self.config[-1]:
            raise ValueError("Attention context exceeded")
        if t not in self.modules:
            mod = rt.load_bytes(build_attention(t, *self.config), self.option)
            if self.cache is None:
                self.cache = {n: mod.get_dev_output(n) for n in ("keys", "values")}
                for buf in self.cache.values():
                    buf.set_zero()
            else:
                for name, buf in self.cache.items():
                    mod.set_dev_output(name, buf)
            self.modules[t] = mod
        mod = self.modules[t]
        for name, value in zip(("q", "k", "v"), (q, k, v)):
            mod.set_input(name, value)
        mod.set_input("position", np.array([start], np.int32))
        mod.run(sync=True)
        result = mod.get_output("y").numpy()
        self.position += t
        return result
