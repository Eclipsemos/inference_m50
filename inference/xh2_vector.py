"""Generate int32 vector and small matrix kernels for the XH2 control core."""

import struct

import numpy as np

from .xh2_isa import decode, Instruction
from .xh2_packet import parameters, schedule

OPS = {"add": (0, 0), "sub": (32, 0), "mul": (1, 0), "xor": (0, 4)}
MAX_ELEMENTS = 65536
GUARD = 64
SENTINEL = 0x5A
IO_OFFSET = 352


def _i(op, d, a, imm):
    opcode, t = {
        "addi": (19, 0),
        "andi": (19, 7),
        "srli": (19, 5),
        "ld": (3, 3),
        "lw": (3, 2),
        "csrrs": (115, 2),
    }[op]
    if not (0 <= imm < 4096 if op == "csrrs" else -2048 <= imm < 2048):
        raise ValueError("Immediate out of range")
    return ((imm & 4095) << 20) | (a << 15) | (t << 12) | (d << 7) | opcode


def _branch(a, b, off):
    if not -4096 <= off < 4096 or off % 4:
        raise ValueError("Invalid branch displacement")
    return (
        (((off >> 12) & 1) << 31)
        | (((off >> 5) & 63) << 25)
        | (b << 20)
        | (a << 15)
        | (1 << 12)
        | (((off >> 1) & 15) << 8)
        | (((off >> 11) & 1) << 7)
        | 0x63
    )


def _emit(ins):
    op, d, a, b, v = ins
    if op in OPS:
        f, t = OPS[op]
        x = f << 25 | b << 20 | a << 15 | t << 12 | d << 7 | 0x33
    elif op == "sw" and v == 0:
        x = b << 20 | a << 15 | 2 << 12 | 0x23
    elif op == "bne":
        x = _branch(a, b, v)
    elif op == "system_ext" and v in (0xFD0, 0xFC0):
        x = v << 20 | 0x73
    elif op == "lui":
        x = v | d << 7 | 0x37
    else:
        x = _i(op, d, a, v)
    if decode(x) != ins:
        raise ValueError(f"Instruction round trip failed for {ins}")
    return x


def _compile(compute):
    # x5 = parameter base, x6 = I/O table, x10..12 = a, b, y.
    body = [
        Instruction("csrrs", 5, 0, None, 0xCF3),
        Instruction("srli", 5, 5, None, 24),
        Instruction("ld", 6, 5, None, IO_OFFSET),
        Instruction("ld", 10, 6, None, 0),
        Instruction("ld", 11, 6, None, 8),
        Instruction("ld", 12, 6, None, 16),
        *compute,
    ]
    # Single core, single writer. All other harts go directly to completion.
    instructions = [
        Instruction("csrrs", 5, 0, None, 0xCF2),
        Instruction("andi", 5, 5, None, 15),
        Instruction("bne", None, 5, 0, 4 * (len(body) + 1)),
        *body,
        Instruction("system_ext", imm=0xFD0),
        Instruction("system_ext", imm=0xFC0),
    ]
    return b"".join(struct.pack("<I", _emit(ins)) for ins in instructions)


def _loop(count, body):
    return [*body, Instruction("bne", None, count, 0, -4 * len(body))]


def _addi(d, a, v):
    return Instruction("addi", d, a, None, v)


def compile_vector(op, n, *, strides=(1, 1, 1)):
    """Generate y[i] = a[i] op b[i]. Strides are in int32 elements."""
    if type(n) is not int or not 1 <= n <= MAX_ELEMENTS:
        raise ValueError(f"Expected 1..{MAX_ELEMENTS} elements")
    if not isinstance(op, str) or op not in OPS:
        raise ValueError("Unsupported int32 operation")
    if (
        not isinstance(strides, tuple)
        or len(strides) != 3
        or any(type(s) is not int or not 1 <= s <= 16 for s in strides)
    ):
        raise ValueError("Expected three strides between 1 and 16")
    body = []
    high = (n + 2048) & ~4095
    if high:
        body.append(Instruction("lui", 7, None, None, high))
    body.append(Instruction("addi", 7, 7 if high else 0, None, n - high))
    loop = [
        Instruction("lw", 13, 10, None, 0),
        Instruction("lw", 14, 11, None, 0),
        Instruction(op, 15, 13, 14),
        Instruction("sw", None, 12, 15, 0),
        *(_addi(r, r, 4 * s) for r, s in zip((10, 11, 12), strides)),
        Instruction("addi", 7, 7, None, -1),
    ]
    return _compile(body + _loop(7, loop))


def compile_matmul(m, k, n):
    """Generate a row-major [m,k] @ [k,n] loop nest with low 32-bit stores."""
    if any(type(dim) is not int or not 1 <= dim <= 64 for dim in (m, k, n)):
        raise ValueError("Expected matrix dimensions in 1..64")
    # x10 and x11 retain row and matrix bases, x12 advances over the output.
    # x13 walks one A row, x14 walks one B column, x15 is the accumulator.
    reduction = _loop(
        7,
        [
            Instruction("lw", 28, 13, None, 0),
            Instruction("lw", 29, 14, None, 0),
            Instruction("mul", 28, 28, 29),
            Instruction("add", 15, 15, 28),
            _addi(13, 13, 4),
            _addi(14, 14, n * 4),
            _addi(7, 7, -1),
        ],
    )
    columns = _loop(
        6,
        [
            _addi(13, 10, 0),
            _addi(14, 16, 0),
            _addi(15, 0, 0),
            _addi(7, 0, k),
            *reduction,
            Instruction("sw", None, 12, 15, 0),
            _addi(12, 12, 4),
            _addi(16, 16, 4),
            _addi(6, 6, -1),
        ],
    )
    rows = _loop(
        5,
        [
            _addi(16, 11, 0),
            _addi(6, 0, n),
            *columns,
            _addi(10, 10, k * 4),
            _addi(5, 5, -1),
        ],
    )
    return _compile([_addi(5, 0, m), *rows])


def _upload(device, data):
    region = device.allocate(len(data))
    region.copy_from_host(np.frombuffer(data, dtype=np.uint8))
    return region


def _download(region):
    buf = np.empty(region.size, dtype=np.uint8)
    region.copy_to_host(buf)
    return buf.tobytes()


def execute(device, op, a, b, *, strides=(1, 1, 1)):
    """Run one generated kernel. Strides select the on-device vector layout."""
    if any(not isinstance(x, np.ndarray) or x.dtype != np.dtype("<i4") for x in (a, b)):
        raise ValueError("Expected int32 inputs")
    if op == "matmul":
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[1] != b.shape[0]
            or strides != (1, 1, 1)
        ):
            raise ValueError("Expected compatible 2D matrices with default strides")
        strides = (1, 1, 1)
        shape = (a.shape[0], b.shape[1])
        image = compile_matmul(a.shape[0], a.shape[1], b.shape[1])
    else:
        if a.ndim != 1 or a.shape != b.shape:
            raise ValueError("Expected matching vectors")
        shape = a.shape
        image = compile_vector(op, a.size, strides=strides)
    pad = bytes([SENTINEL]) * GUARD

    def pack(x, stride):
        data = np.empty((x.size, stride), dtype="<i4")
        data.view(np.uint8).fill(SENTINEL)
        data[:, 0] = x.ravel()
        return pad + data.tobytes() + pad

    src = [pack(a, strides[0]), pack(b, strides[1])]
    first, second = (_upload(device, x) for x in src)
    result = _upload(
        device, bytes([SENTINEL]) * (2 * GUARD + 4 * int(np.prod(shape)) * strides[2])
    )
    table = struct.pack(
        "<3Q",
        *(x.slice(GUARD, x.size - 2 * GUARD).ipu for x in (first, second, result)),
    )
    io = _upload(device, table)
    sched = _upload(device, schedule())
    code = _upload(device, image)
    packet = parameters(sched.ipu, 0, io.ipu, 3)
    if len(packet) != 368 or struct.unpack_from("<QQ", packet, IO_OFFSET) != (
        io.ipu,
        3,
    ):
        raise ValueError("Unexpected XH2 parameter layout")
    if _download(io) != table or _download(code) != image:
        raise RuntimeError("Device upload mismatch")
    device.submit(code, packet, cores=1)
    data = _download(result)
    if data[:GUARD] != pad or data[-GUARD:] != pad:
        raise RuntimeError("Output guard changed")
    for region, expected in (
        (first, src[0]),
        (second, src[1]),
        (io, table),
        (code, image),
        (sched, schedule()),
    ):
        if _download(region) != expected:
            raise RuntimeError("Unexpected input, table, schedule or code modification")
    output = np.frombuffer(data[GUARD:-GUARD], dtype="<i4").reshape(-1, strides[2])
    if not np.all(output[:, 1:] == SENTINEL * 0x01010101):
        raise RuntimeError("Output padding changed")
    return output[:, 0].reshape(shape).copy()
