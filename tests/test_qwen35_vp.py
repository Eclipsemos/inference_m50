"""Check every DMA target and inner-product descriptor without an accelerator."""

import struct
import unittest
from types import SimpleNamespace

from conversion.qwen35_history import history
from conversion.qwen35_vp import _dispatch, workspace
from conversion.trace_matmul import trace, RELOCATED
from conversion.xh2_link import link
from conversion.xh2_scalar import Kernel, tensor
from inference.xh2_runtime import Module
from inference.xh2_te_codegen import WORKSPACE_OFFSET


def commands(cap, pos, hart):
    # Set up exactly the inputs to the VP dispatch. FP instructions in the
    # scalar update are outside the scope of the command interpreter.
    c = Kernel([tensor("state", (1,)), tensor("x", (1,))], [tensor("y", (1,))])
    c.i("ld", 18, 5, WORKSPACE_OFFSET)
    c.i("csrrs", 28, 0, 0xCF2)
    c.li(15, pos)
    c.li(17, (hart // 2 * cap + pos) * 544)
    c.r("add", 17, 17, 10)
    c.li(29, (hart // 2) * (512 + 136 * cap))
    c.r("add", 18, 18, 29)
    _dispatch(c, cap)
    c.words.append(0xFC000073)
    image = struct.pack(f"<{len(c.words)}I", *c.words)
    return [(k, a, b) for _, k, a, b in trace(image, hart, RELOCATED)]


def expected(cap, pos, hart):
    if not hart % 4 and pos:
        tile, core = hart // 4 % 4, hart // 16
        mask = (tile << 52) + 0x3F0000100 + (1 << (16 + 2 * tile + core))
        for head in (hart // 2, hart // 2 + 1):
            work = (RELOCATED[3] + head * (512 + 136 * cap)) // 64
            state = (RELOCATED[0] + head * 544 * cap) // 64
            yield (6, 511 << 36, 0x40000000)
            yield (5, 0x400000000300001F, work)
            yield (4, mask, 0x400000000004D2)
            yield (60, 0xD2, 0)
            for row in range(0, pos, 16):
                yield (6, 8703 << 36, 0x30000000)
                yield (5, 0x400000000300021F, state + row * 544 // 64)
                yield (4, mask, 0x300000000004D3)
                yield (60, 0xD3, 0)
                for i in range(32):
                    lane = i % 4
                    key = 72 + lane * 16
                    offset = 34 * (i // 2)
                    yield (key + 3, 0, 0)
                    yield (
                        key + 2,
                        0x40000000 + (i % 2 << 18),
                        0x5800000030000000 + (i << 48) + (offset << 14),
                    )
                    yield (key + 1, 0x400000000300000F, 0x400000000300000F)
                    yield (
                        key,
                        0x2FE800000015 + (i % 2 << 23),
                        0x555800114C000240 + (offset << 12) + (i << 40) + lane,
                    )
                    if lane == 3:
                        for e in range(0x40, 0x44):
                            yield (60, e, 0)
                yield (2, 2047 << 36, 0x58000000)
                yield (1, 0x400000000300007F, work + 8 + row * 2)
                yield (0, 0x1F80, 0x5560008E5)
                yield (60, 0xE5, 0)
    yield (0xFC0, 0, 0)


class VectorHistoryTests(unittest.TestCase):
    def test_packets(self):
        for cap, pos in [(16, 0), (16, 1), (64, 16), (64, 17), (256, 255)]:
            for h in range(32):
                with self.subTest(cap=cap, pos=pos, hart=h):
                    self.assertEqual(commands(cap, pos, h), list(expected(cap, pos, h)))

    def test_contract(self):
        opts = dict(
            shared=True, columns=True, fused=True, batched=True, wide=True, vp=True
        )
        with self.assertRaises(ValueError):
            history(64, **opts)
        for n in [0, 1, 17, 255, 272, 16.0]:
            with self.assertRaises(ValueError):
                workspace(n)
        for n in [16, 64, 256]:
            self.assertEqual(workspace(n), 16 * (512 + n * 136))
            b = history(n, half=True, **opts)
            self.assertTrue(link([b, b]))

    def test_workspace_scores(self):
        import numpy as np
        from conversion.verify_history import check_vp_scores

        rng = np.random.default_rng(157)
        keys = rng.normal(size=(16, 64, 128)).astype("f2") / 16
        q, k = rng.normal(size=(2, 16, 128)).astype("f") / 16
        current = np.stack((k, q), axis=1).astype("f2")
        raw = np.full((16, workspace(64) // 16), 0xA5, np.uint8)
        raw[:, :512] = current.view("u1").reshape(16, -1)
        dots = raw[:, 512 : 512 + 128 * 64].view("f").reshape(16, 64, 2, 16)
        dots[:, :17, :, 0] = keys.astype("d")[:, :17] @ current.astype("d").transpose(
            0, 2, 1
        )
        self.assertLess(check_vp_scores(raw, keys, q, k, 17), 1e-6)
        dots[15, 16, 1, 0] += 0.01
        with self.assertRaises(AssertionError):
            check_vp_scores(raw, keys, q, k, 17)

    def test_alignment(self):
        m = Module.__new__(Module)
        m.vp_history = True
        m.workspace_size = workspace(64)
        w = SimpleNamespace(ipu=64, size=m.workspace_size)
        m.manager = SimpleNamespace(workspace=w)
        state = SimpleNamespace(ipu=64)
        m.get_dev_output = lambda key: SimpleNamespace(buffer=lambda: state)
        for target, attr, value in [
            (state, "ipu", 65),
            (w, "ipu", 96),
            (w, "size", 64),
        ]:
            old = getattr(target, attr)
            setattr(target, attr, value)
            with self.assertRaisesRegex(ValueError, "VP history"):
                m._prepare()
            setattr(target, attr, old)
