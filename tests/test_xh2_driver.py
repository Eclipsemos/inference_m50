"""CPU checks for the direct XH2 driver path."""

import ctypes
import gc
import struct
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from inference import xh2_device as dev, xh2_runtime as rt
from inference.xh2_packet import parameters, schedule


class PacketTests(unittest.TestCase):
    def test_optional_weights(self):
        self.assertEqual(schedule()[4:8], b"HSCD")
        self.assertEqual(len(schedule()), 36)
        for weights, count, size in [(0, 0, 368), (3000, 2, 416)]:
            data = parameters(1000, 2000, 4000, 3, weights, count)
            self.assertEqual(len(data), size)
            self.assertEqual(data[84:88], b"HMPM")
            self.assertEqual(struct.unpack_from("<QQ", data, -16), (4000, 3))
            self.assertEqual(
                struct.unpack_from("<4H", data, 16),
                (0xCDAB, 64, (size - 80) // 8, sum(data[80:]) & 4095),
            )
            self.assertIn(struct.pack("<Q", 2000), data)
            if weights:
                self.assertIn(struct.pack("<QQ", weights, count), data)

    def test_invalid_table(self):
        for tail in [(0, 0, 0), (1, 0, 2), (1, 3000, 0)]:
            with self.assertRaises(ValueError):
                parameters(1000, 0, 4000, *tail)


class DeviceTests(unittest.TestCase):
    def test_group_launch_order_and_lifetime(self):
        device = SimpleNamespace(ipu=7, lock=Lock())
        launches = [
            (
                SimpleNamespace(device=device, ipu=4096 * i, size=128),
                bytes([i]) * 368,
                2,
            )
            for i in range(1, 4)
        ]
        queued = []

        def submit(fd, request, buf):
            if request == dev._CREATE:
                return bytes(4)
            if request == dev._LAUNCH:
                queued.append(buf)
            if request == dev._EXECUTE:
                self.assertEqual(buf, queued[-1])
                for cmd, (code, packet, _) in zip(queued, launches, strict=True):
                    self.assertEqual(struct.unpack_from("<Q", cmd, 8)[0], code.ipu)
                    addr, length = struct.unpack_from("<QI", cmd, 24)
                    self.assertEqual(ctypes.string_at(addr, length), packet)

        with patch.object(dev, "_io", side_effect=submit) as io:
            dev.Device.submit_many(device, launches)
        self.assertEqual(
            [call.args[1] for call in io.call_args_list],
            [dev._CREATE] + [dev._LAUNCH] * 3 + [dev._EXECUTE, dev._DESTROY],
        )
        with patch.object(dev, "_io") as io:
            for invalid in ([], launches * 86, [launches[0], (*launches[1][:2], 1)]):
                with self.assertRaises(ValueError):
                    dev.Device.submit_many(device, invalid)
            io.assert_not_called()

    def test_group_early_failure(self):
        device = SimpleNamespace(ipu=7, lock=Lock())
        code = SimpleNamespace(device=device, ipu=4096, size=128)
        with patch.object(
            dev, "_io", side_effect=[bytes(4), None, OSError("launch failed"), None]
        ) as io:
            with self.assertRaisesRegex(OSError, "launch failed"):
                dev.Device.submit_many(device, [(code, bytes(368), 2)] * 3)
        self.assertEqual(
            [call.args[1] for call in io.call_args_list],
            [dev._CREATE, dev._LAUNCH, dev._LAUNCH, dev._DESTROY],
        )

    def test_release_on_launch_failure(self):
        device = SimpleNamespace(ipu=7, lock=Lock())
        code = SimpleNamespace(device=device, ipu=1000, size=4096)
        calls = []

        def submit(fd, request, buf):
            calls.append(request)
            if request == dev._CREATE:
                return bytes(4)
            if request == dev._EXECUTE:
                self.assertEqual(len(buf), 64)
                raise OSError("execution failed")

        with patch.object(dev, "_io", submit):
            with self.assertRaisesRegex(OSError, "execution failed"):
                dev.Device.submit(device, code, bytes(368), rounds=2)
        self.assertEqual(
            calls, [dev._CREATE, dev._LAUNCH, dev._LAUNCH, dev._EXECUTE, dev._DESTROY]
        )

    def test_buffer_lifetime_and_bounds(self):
        base = 2 * dev._DDR_DELTA
        device = SimpleNamespace(alloc=7, dma=9, base=base, capacity=8192)
        with patch.object(
            dev, "_io", return_value=struct.pack("<QQ", base, 4096)
        ) as io:
            region = dev.Region(device, 100)
            view = region.slice(4, 96)
            del region
            gc.collect()
            self.assertEqual(io.call_count, 1)
            self.assertEqual(view.ipu, dev._DDR_DELTA + 4)
            for offset in (-1, 1):
                with self.assertRaises(ValueError):
                    view.slice(offset, 96)
                with self.assertRaises(ValueError):
                    view.copy_from_host(np.zeros(96, np.uint8), offset)
            with self.assertRaises(ValueError):
                view.copy_to_host(np.frombuffer(bytes(96), np.uint8))
            view.copy_from_host(np.zeros(96, np.uint8))
            self.assertEqual(io.call_args.args[1], dev._COPY)
            del view
            gc.collect()
            self.assertEqual(io.call_args.args[1], dev._FREE)
            self.assertEqual(io.call_count, 3)

    def test_padded_tensor(self):
        tensor = dict(name="x", shape=[2, 3], stride=[16, 2], dtype="FLOAT16")
        info = rt.Info.parse(tensor, 32)
        self.assertFalse(info.is_contiguous())
        self.assertEqual(info.mem_size, 22)
        values = info.host()
        values[:] = 1
        self.assertEqual(values.strides, (16, 2))
        self.assertFalse(values.base[6:16].any())
        with self.assertRaises(ValueError):
            rt.Info.parse(tensor, 21)
        for stride in [[16], [-16, 2]]:
            with self.assertRaises(ValueError):
                rt.Info.parse(dict(tensor, stride=stride), 32)

    def test_sync_drains_on_error(self):
        stream = rt.Stream()
        finished = []
        stream.submit(int, "invalid")
        stream.submit(finished.append, 1)
        with self.assertRaises(ValueError):
            stream.sync()
        self.assertEqual(finished, [1])
        stream.sync()
        stream.executor.shutdown()
