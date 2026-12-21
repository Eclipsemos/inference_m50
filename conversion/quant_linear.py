"""Generate W4/W8 signed groupwise projections on the XH2 control core."""

from dataclasses import dataclass

import numpy as np

from .xh2_scalar import Kernel, tensor


def _layout(k, bits, group):
    if (
        type(bits) is not int
        or bits not in (4, 8)
        or type(group) is not int
        or not 1 <= group <= 1024
    ):
        raise ValueError("Use signed 4 or 8 bits and group size 1..1024")
    return (k + group - 1) // group, (group * bits + 7) // 8


def pack(values, bits, group):
    """Pack logical [K,N] to [N,groups,bytes]. The low nibble is first."""
    if values.ndim != 2 or min(values.shape) < 1 or values.dtype.kind != "i":
        raise ValueError("Expected a signed integer matrix")
    k, n = values.shape
    count, width = _layout(k, bits, group)
    bound = 1 << (bits - 1)
    if values.min() < -bound or values.max() >= bound:
        raise ValueError("Quantized value outside signed range")
    data = np.zeros((n, count, width * (8 // bits)), np.int8)
    data[:, :, :group] = np.pad(values.T, ((0, 0), (0, count * group - k))).reshape(
        n, count, group
    )
    if bits == 4:
        return ((data[:, :, ::2] & 15) | (data[:, :, 1::2] << 4)).astype(np.int8)
    return data


@dataclass(frozen=True)
class Weights:
    packed: np.ndarray
    scales: np.ndarray
    k: int
    bits: int
    group: int

    @classmethod
    def quantize(cls, w, bits=4, group=32):
        if (
            w.dtype != np.float32
            or w.ndim != 2
            or min(w.shape) < 1
            or not np.isfinite(w).all()
        ):
            raise ValueError("Expected a finite float32 weight matrix")
        k, n = w.shape
        count, _ = _layout(k, bits, group)
        blocks = np.pad(w.T, ((0, 0), (0, count * group - k))).reshape(n, count, group)
        limit = (1 << (bits - 1)) - 1
        scales = np.max(np.abs(blocks), axis=2) / limit
        scales[scales == 0] = 1
        q = np.rint(blocks / scales[:, :, None]).clip(-limit, limit).astype(np.int8)
        return cls(pack(q.reshape(n, -1)[:, :k].T, bits, group), scales, k, bits, group)

    def dequantize(self):
        q = self.packed
        if self.bits == 4:
            q = np.stack((((q & 15) ^ 8) - 8, q >> 4), axis=-1).reshape(
                *q.shape[:2], -1
            )
        w = q[:, :, : self.group] * self.scales[:, :, None]
        return w.reshape(len(q), -1)[:, : self.k].T


def build_linear(m, k, n, bits=4, group=32, *, integer=False, threaded=False):
    """Generate [M,K] times packed [K,N]. Integer mode yields exact int32 sums."""
    x = tensor("x", (m, k), "int8" if integer else "float32")
    count, width = _layout(k, bits, group)
    if integer and k > 131071:
        raise ValueError("INT32 accumulation can overflow")
    inputs = [x, tensor("weight", (n, count, width), "int8")]
    if not integer:
        inputs.append(tensor("scale", (n, count)))
    out = tensor("y", (m, n), "int32" if integer else "float32")
    c = Kernel(inputs, [out])
    columns = n
    if threaded:
        from .qwen35_kernels import partition, parallel

        if n % 32:
            raise ValueError("Parallel linear requires a multiple of 32 columns")
        columns = n // 32
        partition(c, 11, columns * count * width)
        if not integer:
            partition(c, 12, columns * count * 4)
        partition(c, 12 if integer else 13, columns * 4)
    # x10/x11 hold x and packed weights. x16/x17 walk a row and a column.
    c.li(25, 8)

    def mac(high):
        if bits == 8:
            c.byte(19, 17)
        elif high:
            c.shift_right(19, 20, 4)
        else:
            c.byte(20, 17)
            c.i("andi", 19, 20, 15)
            c.r("xor", 19, 19, 25)
            c.add(19, -8)
        if integer:
            c.byte(18, 16)
            c.r("mul", 18, 18, 19)
            c.r("add", 21, 21, 18)
        else:
            c.load(1, 16)
            c.fp("float", 2, 19)
            c.fp("mul", 1, 1, 2)
            c.fp("add", 3, 3, 1)
        c.add(16, 1 if integer else 4)

    def reduce_group(length):
        if not integer:
            c.const(3, 0)
        step = 8 // bits
        if length >= step:
            with c.loop(9, length // step):
                mac(False)
                if bits == 4:
                    mac(True)
                c.add(17, 1)
        if length % step:
            mac(False)
        if width > length // step:
            c.add(17, width - length // step)
        if not integer:
            c.load(4, 22)
            c.fp("mul", 3, 3, 4)
            c.fp("add", 5, 5, 3)
            c.add(22, 4)

    with c.loop(6, m):
        c.add(17, 0, 11)
        if not integer:
            c.add(22, 0, 12)
        with c.loop(7, columns):
            c.add(16, 0, 10)
            if integer:
                c.li(21, 0)
            else:
                c.const(5, 0)
            if k >= group:
                with c.loop(8, k // group):
                    reduce_group(group)
            if k % group:
                reduce_group(k % group)
            if integer:
                c.store_word(21, 12)
                c.add(12, 4)
            else:
                c.store(5, 13)
                c.add(13, 4)
        c.add(10, 0, 16)
        if threaded:
            c.li(23, (n - columns) * 4)
            dst = 12 if integer else 13
            c.r("add", dst, dst, 23)
    name = f"linear_w{bits}_g{group}" + ("_i32" if integer else "_f32")
    return parallel(c, "parallel_" + name) if threaded else c.build(name)
