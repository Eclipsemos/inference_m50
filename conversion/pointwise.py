"""FP32 pointwise and gated activation kernels for XH2."""

from .xh2_scalar import Kernel, shape_size, tensor

BINARY = ("add", "sub", "mul", "div", "swiglu")
UNARY = ("relu", "sigmoid", "silu")


def exp_setup(c):
    # f16..f25 are invariant for the whole loop.
    for reg, value in enumerate(
        (
            -87.0,
            1.4426950408889634,
            0.693145751953125,
            1.4286068203094172e-6,
            1 / 720,
            1 / 120,
            1 / 24,
            1 / 6,
            0.5,
            1.0,
        ),
        16,
    ):
        c.const(reg, value)


def exp_negative(c):
    """exp(f8) for nonpositive input, with a -87 floor. Uses f8..f11 and x30."""
    c.fp("max", 8, 8, 16)
    c.fp("mul", 9, 8, 17)
    c.fp("int", 30, 9)
    c.fp("float", 9, 30)
    for constant in (18, 19):
        c.fp("mul", 10, 9, constant)
        c.fp("sub", 8, 8, 10)
    # Scale 2**n by synthesizing the normal exponent field.
    c.add(30, 127)
    c.word(23 << 20 | 30 << 15 | 1 << 12 | 30 << 7 | 19, "slli")
    c.fp("bits", 11, 30)
    c.fp("mul", 10, 8, 20)
    for reg in (21, 22, 23, 24, 25):
        c.fp("add", 10, 10, reg)
        c.fp("mul", 10, 10, 8)
    c.fp("add", 10, 10, 25)
    c.fp("mul", 8, 10, 11)


def activation_value(c, op, *, register=False):
    """Input f1, optional multiplier f2, result f3. Requires zero f0 and exp_setup."""
    # sigmoid(x) = exp(min(x,0)) / (1+exp(-abs(x)))
    c.fp("sub", 8, 0, 1)
    c.fp("min", 8, 8, 1)
    exp_negative(c)
    c.fp("add", 9, 25, 8)
    c.fp("div", 3, 25, 9)
    c.fp("mul", 4, 3, 8)
    # FP32 sign determines which stable expression to keep.
    if register:
        c.word(112 << 25 | 1 << 15 | 29 << 7 | 83, "fp_raw")
    else:
        c.i("lw", 29, 10, 0)
    c.shift_right(29, 29, 63)
    c.word(0x000E8463, "beq")  # beq x29, x0, +8
    c.fp("add", 3, 4, 0)
    if op not in ("sigmoid", "sigmoid_mul"):
        c.fp("mul", 3, 1, 3)
    if op in ("swiglu", "sigmoid_mul"):
        c.fp("mul", 3, 3, 2)


def build_pointwise(op, shape, *, threaded=False):
    size = shape_size(shape)
    inputs = [tensor("x", shape)]
    binary = op in BINARY or op == "sigmoid_mul"
    if binary:
        inputs.append(tensor("b", shape))
    elif op not in UNARY:
        raise ValueError("Unknown pointwise operation")
    out = 10 + len(inputs)
    c = Kernel(inputs, [tensor("y", shape)])
    if threaded:
        from .qwen35_kernels import partition, parallel

        if size % 32:
            raise ValueError("Expected a multiple of 32 elements")
        size //= 32
        for ptr in range(10, out + 1):
            partition(c, ptr, size * 4)
    c.const(0, 0)
    activation = op in ("sigmoid", "silu", "swiglu", "sigmoid_mul")
    if activation:
        exp_setup(c)
    with c.loop(6, size):
        c.load(1, 10)
        if binary:
            c.load(2, 11)
        if activation:
            activation_value(c, op)
        elif op == "relu":
            c.fp("max", 3, 1, 0)
        else:
            c.fp(op, 3, 1, 2)
        c.store(3, out)
        for reg in range(10, out + 1):
            c.add(reg, 4)
    if threaded:
        return parallel(c, "parallel_" + op)
    return c.build("pointwise_" + op)
