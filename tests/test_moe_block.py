"""Host tests for first-block slicing and sign conversion."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from conversion.fetch_autoround import block_ranges
from conversion.moe_block import VOCAB, positive_scale, read_block, selection


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.file = Path("part.safetensors.header")
        self.key = "model.layers.0.qweight"
        self.ckpt = SimpleNamespace(
            locations={
                self.key: (self.file, 6, 8),
                "model.layers.1.qweight": (self.file, 14, 8),
                "model.norm.weight": (self.file, 22, 2),
            },
            shapes={self.key: ("I32", [2]), "model.norm.weight": ("BF16", [1])},
        )

    def test_selection(self):
        for name in ("lm_head.weight", "model.embed_tokens.weight"):
            self.ckpt.locations[name] = (self.file, 40000, 65536)
            self.ckpt.shapes[name] = ("BF16", [8192, 4])
        sizes = {name: n for name, _, _, n in selection(self.ckpt)}
        self.assertNotIn("model.layers.1.qweight", sizes)
        self.assertEqual(sizes["lm_head.weight"], VOCAB * 8)
        self.assertEqual(sizes["model.embed_tokens.weight"], VOCAB * 8)
        self.assertEqual(len(list(block_ranges(self.ckpt))), 2)

    def test_spanning_and_missing_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = list(block_ranges(self.ckpt, max_size=5))
            self.assertEqual([n for _, _, n in tasks], [5, 5, 5, 3])
            for shard, pos, n in tasks:
                (root / f"{shard}.{pos}.{n}.slice").write_bytes(
                    bytes(range(pos, pos + n))
                )
            data = read_block(self.ckpt, root)
            self.assertEqual(data[self.key].tobytes(), bytes(range(6, 14)))
            self.assertEqual(data["model.norm.weight"].item(), 0x1716)
            piece = root / "part.safetensors.11.5.slice"
            piece.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Wrong slice"):
                read_block(self.ckpt, root)
            piece.unlink()
            with self.assertRaisesRegex(ValueError, "Missing bytes"):
                read_block(self.ckpt, root)

    def test_sign_and_saturation(self):
        for bits in (4, 8):
            n = 1 << (bits - 1)
            codes = np.array([[[-n, -n], [n - 1, n - 1], [-1, 0]]], dtype=np.int8)
            scales = np.array([[[-0.5, 0.25]]], dtype=np.float16)
            q, s = positive_scale(codes, scales, bits)
            self.assertEqual(q.dtype, np.int8)
            self.assertEqual(s.dtype, np.float16)
            self.assertTrue(np.all(s >= 0))
            self.assertEqual(q[0, 0, 0], n - 1)
            self.assertEqual(np.count_nonzero(q * s != codes * scales), 1)
