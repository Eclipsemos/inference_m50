"""Replay the vendor and generated single-row schedules with identical logical buffers."""

import struct
from .trace_matmul import BASE, PARAM, IO, SCHED, DEFAULT, RELOCATED, walk
from .xh2_row import assemble, offsets
from inference.xh2_packet import parameters, schedule
from inference.hmm_executable import inspect_file


def streams(columns, buffers, *, bits=8):
    x, w, y, _ = buffers
    wp = SCHED + 8192
    common = [
        (IO, struct.pack("<2Q", x, y)),
        (wp, struct.pack("<5Q", *(w + i for i in offsets(columns, bits=bits)[:-1]))),
    ]
    vendor = [(PARAM, parameters(SCHED, 0, IO, 2, wp, 5)), (SCHED, schedule()), *common]
    generated = [
        (PARAM, parameters(SCHED, 0, IO, 3)),
        (IO, struct.pack("<3Q", x, w, y)),
    ]
    return vendor, generated


def commands(image, segments, hart):
    return [(k, x, y) for _, k, x, y in walk(image, hart, [(BASE, image), *segments])]


def verify(path, columns, *, bits=8):
    elf = inspect_file(path, full=True)[path.name]["elf"]
    start = elf["upload_file_offset"]
    reference = path.read_bytes()[start : start + elf["upload_bytes"]]
    generated, _ = assemble(columns, bits=bits)
    total = 0
    for buffers in (DEFAULT, RELOCATED):
        orig, new = streams(columns, buffers, bits=bits)
        for h in range(32):
            expected = commands(reference, orig, h)
            if commands(generated, new, h) != expected:
                raise ValueError(f"Different device commands on hart {h}")
            total += len(expected)
    return dict(harts=32, bindings=2, instructions=total, bytes=len(generated))
