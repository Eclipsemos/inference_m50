"""Projection reconstruction with four columns per iteration."""

import unittest
from conversion.qwen35_wide import _rewrite, join, tile
from conversion.qwen35_te import reduce_join, reduce_tile
from conversion.graph import _layout
from conversion.xh2_link import link, _section
from inference.xh2_isa import decode


class WideTests(unittest.TestCase):
    def test_projection_variants(self):
        for n, count, residual in [(128, 1, False), (1024, 2, True), (2048, 6, True)]:
            old = reduce_tile(n, count, chunk=1, residual=residual)
            new = tile(n, count, residual=residual)
            self.assertEqual(_rewrite(old), new)
            self.assertEqual(_layout(old), _layout(new))
            self.assertEqual(_rewrite(new), new)
            ops = list(map(decode, map(int, _section(new)[1])))
            self.assertEqual(sum(i.op == "ld" and i.rs1 == 20 for i in ops), 4 * count)
            self.assertEqual(sum(i.op == "sd" for i in ops), 2)
            self.assertTrue(link([new, new]))

    def test_prefill(self):
        for sizes in [(2048,) * 8, (2048, 1536)]:
            self.assertEqual(_rewrite(reduce_join(sizes, chunk=1)), join(sizes))
            for chunk in (1, 4, 8, 16):
                params = dict(row=chunk - 1, chunk=chunk)
                self.assertEqual(
                    _layout(join(sizes, **params)),
                    _layout(reduce_join(sizes, **params)),
                )
                self.assertEqual(
                    _layout(tile(1024, 4, **params)),
                    _layout(reduce_tile(1024, 4, **params)),
                )

    def test_preserve_unknown(self):
        for old in [
            reduce_join((32, 128), chunk=1),
            reduce_tile(32, 1, chunk=1),
            reduce_tile(1024, 1),
        ]:
            self.assertEqual(_rewrite(old), old)
        for build in [
            lambda: tile(32, 1),
            lambda: tile(128, 5),
            lambda: join((256, 32)),
            lambda: join((128,), row=4, chunk=4),
        ]:
            with self.assertRaises(ValueError):
                build()
