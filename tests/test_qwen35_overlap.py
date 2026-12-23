"""Check worker register ownership, stripe coverage and lane signals offline."""

import unittest
from types import SimpleNamespace
from conversion.qwen35_overlap import workers, top, SIZES, schedule
from conversion.xh2_link import _split_code, link
from conversion.qwen35_layout import product
from inference.xh2_te_codegen import decode, _issue, program
from inference.xh2_te import _barrier


class OverlapTests(unittest.TestCase):
    def test_projection_workers(self):
        d = product(2048, resident=True, strided=True, burst=True)
        for paired in (True, False):
            wk = workers(16384, paired)
            self.assertTrue(all((w & 127) not in (0x73, 0x7B, 0x6F, 0x67) for w in wk))
            self.assertTrue(
                all(
                    (w & 127) in (0x23, 0x63, 0x07, 0x27)
                    or w >> 7 & 31 not in range(1, 6)
                    for w in wk
                )
            )
            for n in (4, 8):
                c = _split_code(
                    d, split=False, staged=True, projections=n, worker=wk
                ).tolist()
                sync = list(_issue(_barrier(), {}))
                stripes = []
                for h in range(32):
                    if h % 4 not in (1, 2):
                        continue
                    p = c.index((h << 20) | 0x313)
                    pc = p + 2 + decode(c[p + 2]).imm // 4
                    self.assertTrue(c[pc : pc + len(sync)] == sync)
                    pc += len(sync)
                    for j in range(2):
                        op = decode(c[pc])
                        self.assertTrue(op.op == "addi" and op.rd == 4 and op.rs1 == 0)
                        stripes.append(op.imm)
                        pc += 1
                        dest = pc + decode(c[pc]).imm // 4
                        self.assertTrue(c[dest : dest + len(wk) + 1] == [*wk, 0x8067])
                        pc += 1
                    self.assertTrue(c[pc : pc + len(sync)] == sync)
                    pc += len(sync) + 2
                    val = decode(c[pc]).imm + decode(c[pc + 1]).imm
                    plan = list(
                        program(
                            h,
                            rows=4,
                            local_rows=True,
                            trim_rows=True,
                            prepacked=True,
                            direct_cols=2048,
                            formatted=True,
                            burst=True,
                            staged=True,
                        )
                    )
                    self.assertTrue(val == plan[8][1])
                    end = list(_issue(plan[8:], {}, {val: 20}))
                    self.assertTrue(c[pc + 2 : pc + 2 + len(end)] == end)
                self.assertTrue(sorted(stripes) == list(range(32)))
                data = link(
                    [top(SIZES, 16384, paired=paired), *[d] * n],
                    staged=True,
                    streams={1: n},
                    indexed=True,
                    workers={1: wk},
                )
                self.assertTrue(data)

    def test_alias(self):
        def mod(a, b):
            def tensor(addr):
                return SimpleNamespace(
                    buffer=lambda: SimpleNamespace(ipu=addr),
                    info=SimpleNamespace(size=64),
                )

            return SimpleNamespace(
                inputs=["x"],
                outputs=["y"],
                get_dev_input=lambda _: tensor(a),
                get_dev_output=lambda _: tensor(b),
            )

        previous = mod(512, 768)
        previous._previous_top = (0, True)
        blobs = [top(SIZES, 0, paired=True), *([b"te"] * 4)]
        mods = [previous, *[mod(0, 64 * i) for i in range(1, 5)]]
        self.assertEqual(schedule(blobs, mods, {1: 4}), {1: workers(0, True)})
        for bad in (mod(0, 481), mod(790, 64)):
            self.assertFalse(schedule(blobs, [*mods[:-1], bad], {1: 4}))
        with self.assertRaises(ValueError):
            schedule([b"wrong", *blobs[1:]], mods, {1: 4})
