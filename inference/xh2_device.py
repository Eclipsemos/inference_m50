"""Linux XH2A v1.5 device operations using the installed kernel driver's UAPI."""

import ctypes
import os
from pathlib import Path
import struct
import sys
from contextlib import ExitStack
from threading import Lock
from weakref import finalize

import numpy as np


def _request(direction, kind, index, size):
    return (direction << 30) | (size << 16) | (ord(kind) << 8) | index


_ALLOC = _request(3, "A", 0, 16)
_FREE = _request(1, "A", 1, 16)
_INFO = _request(2, "A", 2, 32)
_COPY = _request(3, "B", 0, 32)
_ZERO = _request(3, "B", 2, 24)
_CREATE = _request(2, "C", 0, 4)
_DESTROY = _request(1, "C", 1, 4)
_LAUNCH = _request(1, "C", 2, 64)
_EXECUTE = _request(3, "C", 3, 64)
_TIMEOUT_US = 100_000_000
_DDR_DELTA = 0x1000000000


def _io(fd, op, data):
    import fcntl

    buf = bytearray(data)
    if fcntl.ioctl(fd, op, buf, True):
        raise RuntimeError(f"Unexpected XH2 driver status for request {op:#x}")
    return buf


def count():
    n = 0
    while Path(f"/dev/xh2a_ipu{n}").is_char_device():
        n += 1
    return n


class Device:
    def __init__(self, device):
        if (
            not 0 <= device < count()
            or sys.byteorder != "little"
            or os.uname().machine != "aarch64"
        ):
            raise ValueError("Expected an available Linux AArch64 XH2A device")
        self.device = device
        self.lock = Lock()
        with ExitStack() as stack:

            def acquire(name):
                fd = os.open("/dev/xh2a_" + name, os.O_RDWR | os.O_CLOEXEC)
                stack.callback(os.close, fd)
                return fd

            self.alloc = acquire(f"memory_allocator_device{device}_ddr")
            self.dma = acquire(f"memory_transfer_device{device}")
            self.ipu = acquire(f"ipu{device}")
            self.base, self.capacity, *_ = struct.unpack(
                "<4Q", _io(self.alloc, _INFO, bytes(32))
            )
            if (
                not 2 * _DDR_DELTA
                <= self.base
                < self.base + self.capacity
                <= 3 * _DDR_DELTA
            ):
                raise ValueError("Unknown XH2 DDR range")
            finalize(self, stack.pop_all().close)

    def allocate(self, size):
        return Region(self, size)

    def free_bytes(self):
        return struct.unpack("<4Q", _io(self.alloc, _INFO, bytes(32)))[2]

    def submit(self, code, packet, rounds=1, cores=2):
        if not 1 <= rounds <= 255:
            raise ValueError("Invalid XH2 launch")
        Device.submit_many(self, [(code, packet, cores)] * rounds, _TIMEOUT_US)

    def submit_many(self, launches, timeout_us=None):
        """Keep all distinct parameter buffers alive through one ordered group."""
        if not 1 <= len(launches) <= 255:
            raise ValueError("Expected 1..255 launches")
        # XH2A sums timeout_us across the kernels. Bound a short graph group
        # independently of its size. Keep the old budget for repeated rounds.
        if timeout_us is None:
            timeout_us = 8_000_000 // len(launches)
        Device.submit_prepared(
            self,
            [
                Launch(code, packet, cores, timeout_us)
                for code, packet, cores in launches
            ],
        )

    def submit_prepared(self, launches):
        if not 1 <= len(launches) <= 255 or any(
            launch.code.device is not self or launch.cores != launches[0].cores
            for launch in launches
        ):
            raise ValueError("Invalid XH2 launch")
        with self.lock:
            group = _io(self.ipu, _CREATE, bytes(4))
            try:
                for launch in launches:
                    _io(self.ipu, _LAUNCH, group + launch.command)
                _io(self.ipu, _EXECUTE, group + launches[-1].command)
            finally:
                _io(self.ipu, _DESTROY, group)


class Launch:
    """Own the user pointer in a driver command across synchronous submissions."""

    def __init__(self, code, packet, cores, timeout_us):
        if len(packet) not in (368, 416) or cores not in (1, 2):
            raise ValueError("Invalid XH2 launch")
        self.code = code
        self.cores = cores
        self.params = ctypes.create_string_buffer(packet)
        self.command = struct.pack(
            "<IQI4xQ6I8x",
            timeout_us,
            code.ipu,
            code.size,
            ctypes.addressof(self.params),
            len(packet),
            2,
            cores,
            4,
            1,
            timeout_us,
        )


class Region:
    """One owned DDR allocation or a bounded view retaining its parent."""

    def __init__(self, device, size, parent=None, offset=0):
        if not 0 < size <= device.capacity:
            raise ValueError("Invalid allocation size")
        self.device = device
        self.size = size
        self.parent = parent
        if parent is None:
            request = _io(
                device.alloc, _ALLOC, struct.pack("<QQ", 0, (size + 4095) & ~4095)
            )
            finalize(self, _io, device.alloc, _FREE, request)
            self.start, extent = struct.unpack("<QQ", request)
            if (
                extent < size
                or self.start < device.base
                or self.start + extent > device.base + device.capacity
            ):
                raise RuntimeError("Unexpected DDR allocation")
        else:
            if parent.device is not device or offset < 0 or offset + size > parent.size:
                raise ValueError("Invalid device tensor extent")
            self.start = parent.start + offset
        self.ipu = self.start - _DDR_DELTA

    def slice(self, offset, size):
        return Region(self.device, size, self, offset)

    def _copy(self, src, dst, size, kind):
        if size <= 0:
            raise ValueError("Empty transfer")
        for offset in range(0, size, 8 << 20):
            n = min(size - offset, 8 << 20)
            _io(
                self.device.dma,
                _COPY,
                struct.pack("<QQQi4x", src + offset, dst + offset, n, kind),
            )

    def _transfer(self, a, offset, download):
        if (
            not isinstance(a, np.ndarray)
            or not a.flags.c_contiguous
            or a.dtype.kind not in "iuf"
        ):
            raise ValueError("Expected a contiguous numeric array")
        if offset < 0 or offset + a.nbytes > self.size:
            raise ValueError("Copy exceeds device buffer")
        if download:
            if not a.flags.writeable:
                raise ValueError("Destination is read-only")
            self._copy(self.start + offset, a.ctypes.data, a.nbytes, 1)
        else:
            self._copy(a.ctypes.data, self.start + offset, a.nbytes, 0)

    def copy_to_host(self, a, offset=0):
        self._transfer(a, offset, True)

    def copy_from_host(self, a, offset=0):
        self._transfer(a, offset, False)

    def copy_to(self, dst):
        if dst.device is not self.device or dst.size != self.size:
            raise ValueError("Device buffer mismatch")
        self._copy(self.start, dst.start, self.size, 2)

    def zero(self):
        _io(self.device.dma, _ZERO, struct.pack("<QQi4x", self.start, self.size, 0))
