"""CPU checks for the direct XH2 driver path."""

import ctypes
import gc
import struct
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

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
    def test_decode_frame(self):
        m = Mock()
        embedding = np.broadcast_to(np.arange(1024, dtype="f2"), (248320, 1024))
        m.inputs = {"input_1": rt.Info((1, 1, 1024), (2048, 2048, 2), np.float16, 2048)}
        m.outputs = {
            "logits": rt.Info((1, 1, 248320), (496640, 496640, 2), np.float16, 496640)
        }
        self.assertIsNone(rt.DecodeFrame.create(m, embedding))
        for axis in ("time", "hight", "width"):
            m.inputs[axis + "_position_ids"] = rt.Info((1, 1), (256, 4), np.int32, 256)
        for name in ("valid_length", "current_length"):
            m.inputs[name] = rt.Info((1,), (4,), np.int32, 256)
        m.inputs["linear_attn_mask"] = rt.Info((1, 1), (256, 2), np.float16, 256)
        self.assertIsNone(rt.DecodeFrame.create(m, embedding[:10]))
        buf = m.device.allocate.return_value
        buf.slice.side_effect = lambda off, size: SimpleNamespace(size=size, offset=off)
        frame = rt.DecodeFrame.create(m, embedding)
        self.assertEqual(frame.step(12, 23).shape, (1, 248320))
        buf.copy_from_host.assert_called_once_with(frame.host)
        np.testing.assert_array_equal(frame.inputs[0], embedding[12])
        self.assertEqual([a.item() for a in frame.inputs[1:]], [23, 23, 23, 23, 1, 1])
        self.assertEqual(frame.host.nbytes, 3584)
        self.assertEqual(m.set_dev_input.call_count, 7)
        frame.step(4, 24)
        self.assertEqual(frame.inputs[1][0], 24)
        m.io = None
        with self.assertRaises(ValueError):
            frame.step(4, 25)
        self.assertEqual(buf.copy_from_host.call_count, 2)

        for axis in ("time", "hight", "width"):
            m.inputs[axis + "_position_ids"] = rt.Info((1,), (4,), np.int32, 256)
            if axis != "width":
                self.assertIsNone(rt.DecodeFrame.create(m, embedding))
        flat = rt.DecodeFrame.create(m, embedding)
        flat.step(4, 24)
        np.testing.assert_array_equal(flat.host, frame.host)
        for axis in ("time", "hight", "width"):
            m.inputs[axis + "_position_ids"] = rt.Info((2,), (4,), np.int32, 256)
        self.assertIsNone(rt.DecodeFrame.create(m, embedding))

    def test_launch_reuses_only_stable_bindings(self):
        device = SimpleNamespace(ipu=7, lock=Lock())
        m = rt.Module.__new__(rt.Module)
        m.device = device
        m.manager = SimpleNamespace(workspace=SimpleNamespace(ipu=128, size=128))
        m.workspace_size = 128
        m.code = SimpleNamespace(device=device, ipu=4096, size=128)
        m.sched = SimpleNamespace(ipu=2048)
        m.generated_te = True
        m.cores = 2
        m.weight_count = 0
        m.weights = m.io = m._launch = None
        m.inputs = {"a": rt.Info((1,), (1,), np.float32, 4)}
        m.outputs = {}
        m.tensors = {}
        m.stream = rt.Stream()

        def bind(addr):
            m.set_dev_input(
                "a",
                rt.Tensor(
                    m.inputs["a"], SimpleNamespace(device=device, ipu=addr, size=4)
                ),
            )

        with patch.object(rt, "_table", side_effect=lambda dev, refs: refs[0]):
            bind(64)
            first = m._bound_launch(100)
            self.assertIs(first, m._bound_launch(100))
            self.assertIsNone(m.new_binding()._launch)
            second = m._bound_launch(200)
            self.assertIsNot(first, second)
            self.assertEqual(struct.unpack_from("<I", second.command)[0], 200)
            m.manager.workspace = SimpleNamespace(ipu=256, size=512)
            third = m._bound_launch(200)
            self.assertNotEqual(second.params.raw, third.params.raw)
            bind(192)
            self.assertIsNone(m._launch)
            fourth = m._bound_launch(200)
            self.assertNotEqual(third.params.raw, fourth.params.raw)
            bind(193)
            with self.assertRaisesRegex(ValueError, "alignment"):
                m._bound_launch(200)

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
