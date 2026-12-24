"""Single-token folding must not leave a four-row consumer or alias padding."""

from collections import Counter
from dataclasses import replace
import struct
import unittest

import numpy as np

from conversion.block import Step, FOLDED_PORTS
from conversion.graph import Program, plan, _layout
from conversion.qwen35_gate import gate_pack, normalized_gate
from conversion.qwen35_layout import product
from conversion.qwen35_mlp import mlp_pack
from conversion.qwen35_rms import scale_pack
from conversion.qwen35_two_rows import fold, rescale
from conversion.qwen35_wide import tile
from conversion.trace_matmul import BASE, IO, PARAM, SCHED, walk
from conversion.xh2_link import _section
from inference.xh2_packet import parameters


def block_graph():
    steps = []
    weights = {}
    arrays = {}

    def emit(data, inputs, outputs):
        steps.append(Step(data, tuple(inputs), tuple(outputs)))

    def products(inputs, widths):
        outputs = []
        for name, n in zip(inputs, widths, strict=True):
            code = product(n, resident=True, strided=True, burst=True)
            key = f"w{len(weights)}"
            info = _layout(code)[0][1][1]
            if n not in arrays:
                arrays[n] = np.zeros(info.shape, dtype=info.dtype)
            weights[key] = arrays[n]
            outputs.append(f"t{len(weights)}")
            emit(code, (name, key), outputs[-1:])
        return outputs

    for i in range(24):
        x = f"layer{i}."
        a = [x + "a", x + "b"]
        if i % 4 == 3:
            emit(gate_pack("sigmoid_mul"), (x + "x", x + "gate"), a)
        else:
            emit(normalized_gate(), (x + "x", x + "gate", x + "norm"), a)
        att = products(a, [1024, 1024])
        emit(
            tile(1024, 2, residual=True, sums=True),
            att + [x + "res"],
            (x + "r", x + "s"),
        )
        emit(scale_pack(), (x + "r", x + "w", x + "s"), (x + "ff",))
        ff = products([x + "ff"] * 4, [2048, 1536, 2048, 1536])
        down = [x + str(j) for j in range(4)]
        emit(mlp_pack(), ff, down)
        d = products(down, [1024] * 4)
        emit(tile(1024, 4, residual=True, sums=True), d + [x + "r"], (x + "y", x + "z"))
    emit(scale_pack(), (x + "y", x + "w", x + "z"), ("normal",))
    return Program(steps, weights, ("normal",), plan(steps, weights, ("normal",)), {})


class TwoRowsTests(unittest.TestCase):
    def test_only_private_groups(self):
        p = block_graph()
        q = fold(p)
        self.assertIs(q.constants, p.constants)
        self.assertEqual(
            sum(a != b for a, b in zip(p.steps, q.steps, strict=True)), 120
        )
        slots = q.plan["allocation"]
        self.assertEqual(q.steps[-1].data, scale_pack())
        self.assertEqual(q.steps[4].data, scale_pack(two_rows=True))
        self.assertEqual(q.steps[9].data, mlp_pack(two_rows=True))
        self.assertEqual({k for k, _ in _layout(q.steps[9].data)[1]}, FOLDED_PORTS)
        self.assertEqual(p.steps[9].data, mlp_pack())
        folded = {
            slots[k]["slot"] for k in ("layer0.0", "layer0.1", "layer0.2", "layer0.3")
        }
        self.assertEqual(len(folded), 4)
        self.assertNotIn(slots["normal"]["slot"], folded)
        self.assertEqual(q.plan["feeds"], p.plan["feeds"])
        with self.assertRaises(ValueError):
            fold(replace(p, outputs=("normal", "layer0.ff")))
        with self.assertRaises(ValueError):
            fold(replace(p, steps=p.steps[15:]))
        steps = p.steps.copy()
        steps[5], steps[6] = steps[6], steps[5]
        with self.assertRaises(ValueError):
            fold(replace(p, steps=steps))

    def test_exact_exponent_adjustment(self):
        from conversion.g32e8 import encode, decode
        from conversion.qwen35_row import unpack
        from conversion.qwen35_paired_mlp import pack

        x = (
            np.random.default_rng(31)
            .uniform(-0.05, 0.05, (2, 2048, 16, 64))
            .astype("f2")
        )
        x[:, 5] = 0
        before = pack(*encode(x))
        saved = before.copy()
        for n in (1, 2):

            def values(w):
                return decode(unpack(w if n == 2 else np.concatenate([w, w])))

            data = before[:n]
            scaled = rescale(data)
            self.assertEqual(scaled.shape, data.shape)
            a, b = values(data)
            c, d = values(scaled)
            np.testing.assert_array_equal(c, a * 4)
            np.testing.assert_array_equal(d, b / 16)
            np.testing.assert_array_equal(before, saved)
        x[1, 0] = 2**-15
        with self.assertRaisesRegex(ValueError, "nonzero"):
            rescale(pack(*encode(x)))
        with self.assertRaisesRegex(ValueError, "exponent"):
            rescale(np.zeros_like(before))

    def test_rescale_physical_groups(self):
        from conversion.g32e8 import LANES
        from conversion.qwen35_paired_mlp import pack

        rng = np.random.default_rng(390)
        # Use independently varying tags throughout each physical slice,
        # including both the last full slice and its 64-row tail.
        data = rng.integers(-128, 128, (2, 2048, 16, 64), dtype=np.int8)
        tags = rng.integers(107, 137, data.shape[:-1], dtype=np.int16)
        shift = np.array([2, -4], dtype=np.int16)[:, None, None]
        invalid = (tags + shift < 107) | (tags + shift > 136)
        data[invalid] = 0
        data[..., LANES] &= -2

        def tagged(e):
            a = data.copy()
            a[..., LANES] |= ((e[..., None] >> (np.arange(16) % 8)) & 1).astype("i1")
            return pack(*a)

        src = tagged(tags)
        expected = tagged((tags + shift).clip(107, 136))
        for n in (1, 2):
            actual = rescale(src[:n])
            np.testing.assert_array_equal(actual, expected[:n])
            self.assertFalse(np.shares_memory(src, actual))
        with self.assertRaises(ValueError):
            rescale(src.view("u1"))
        src.flat[-64] ^= 1
        with self.assertRaisesRegex(ValueError, "exponent"):
            rescale(src)

    def test_compact_tails_preserve_original_pitch_and_require_all_copies(self):
        from conversion.qwen35_two_rows import _tail_regions, compact_tails_ready

        p = block_graph()
        self.assertFalse(compact_tails_ready(p))
        p.steps[9] = replace(p.steps[9], data=mlp_pack(two_rows=True, scaled_rows=True))
        weight = p.constants["w3"]
        tiles = weight[1].reshape(4, 4, -1)
        tiles[:, 2] = np.arange(1, 5, dtype="i1")[:, None]
        self.assertFalse(compact_tails_ready(p))
        original = weight.copy()
        gap, second = _tail_regions(weight)
        gap[:] = second
        self.assertTrue(compact_tails_ready(p))
        np.testing.assert_array_equal(weight[0], original[0])
        np.testing.assert_array_equal(tiles[:, 1], tiles[:, 2])
        np.testing.assert_array_equal(
            tiles[:, (0, 2, 3)], original[1].reshape(4, 4, -1)[:, (0, 2, 3)]
        )
        p.constants["w5"] = weight.copy()
        p.constants["w5"][1, -1].flat[131072] ^= 1
        self.assertFalse(compact_tails_ready(p))

    def test_rescale_requires_private_weights(self):
        p = block_graph()
        with self.assertRaisesRegex(ValueError, "private weights"):
            fold(replace(p, outputs=(*p.outputs, "w0")), scaled_rows=True)

    def test_reject_mixed_linear_operators(self):
        from conversion.qwen35_conv import normalized_conv

        with self.assertRaises(ValueError):
            normalized_conv(ring=True, folded=True, paired=True)
        with self.assertRaises(ValueError):
            normalized_gate(folded=True)
        with self.assertRaisesRegex(ValueError, "18 ring"):
            fold(block_graph(), scaled_rows=True, linear=True)

    def test_invalid_layouts(self):
        for fn in (mlp_pack, scale_pack, normalized_gate):
            with self.assertRaises(ValueError):
                fn(two_rows=True, chunk=4)
            with self.assertRaises(ValueError):
                fn(scaled_rows=True)
        with self.assertRaises(ValueError):
            mlp_pack(two_rows=True, paired=True)
        with self.assertRaises(ValueError):
            tile(1024, 2, two_rows=True, sums=True, residual=True, combine=True)

    def test_half_row_accesses(self):
        for scaled, chunk in ((False, 1), (True, 1), (True, 4), (True, 8), (True, 16)):
            with self.subTest(scaled=scaled, chunk=chunk):
                self.check_row(scaled, chunk)

    def check_row(self, scaled, chunk):
        row = chunk - 1
        opts = dict(two_rows=True, chunk=chunk, row=row)
        pack = dict(**opts, scaled_rows=scaled)
        for data in (
            scale_pack(**pack),
            normalized_gate(**pack),
            gate_pack("sigmoid_mul", **pack),
            mlp_pack(**pack),
            tile(1024, 2, residual=True, sums=True, **opts),
            tile(1024, 4, residual=True, sums=True, **opts),
        ):
            inputs, outputs = _layout(data)
            ports = inputs + outputs
            code = _section(data)[1].tobytes()
            ptrs = [0x1100000000 + (j << 24) for j in range(len(ports))]
            work = 0x1500000000
            segments = [
                (PARAM, parameters(SCHED, work, IO, len(ptrs))),
                (IO, struct.pack(f"<{len(ptrs)}Q", *ptrs)),
                (BASE, code),
            ]
            seen = Counter()

            def log(addr, n, write):
                if addr >= work:
                    self.assertLessEqual(addr + n, work + 128)
                    return 0
                i = (addr - ptrs[0]) >> 24
                self.assertIn(i, range(len(ptrs)))
                offset = addr - ptrs[i]
                name, info = ports[i]
                self.assertLessEqual(offset + n, info.size)
                self.assertEqual(write, i >= len(inputs))
                if name.startswith(("te_folded", "part")) or (
                    name.startswith("y") and outputs[0][0] == "out"
                ):
                    self.assertGreaterEqual(offset, row * 16384)
                    self.assertLessEqual(offset + n, row * 16384 + 8192)
                    seen[i] += n
                return 0

            for h in range(32):
                list(walk(code, h, segments, access=log))
            for j, (name, info) in enumerate(ports):
                if name.startswith("te_folded"):
                    self.assertEqual(seen[j], 8192)
                elif name.startswith("part"):
                    self.assertEqual(seen[j], 8192)
                elif name.startswith("y") and outputs[0][0] == "out":
                    self.assertEqual(seen[j], 4096)
