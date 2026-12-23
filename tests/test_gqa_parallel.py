import json
from pathlib import Path
import unittest

from conversion.graph import _layout
from conversion.qwen35_attention import decode_attention


class GQA(unittest.TestCase):
    def test_layout(self):
        for capacity in (1, 256, 32768):
            _, outs = _layout(decode_attention(capacity))
            self.assertEqual(
                [i.shape for _, i in outs],
                [(1, 8, 256), (capacity, 2, 256), (capacity, 2, 256)],
            )
        for n in (-1, 0, True, 32769):
            with self.assertRaises(ValueError):
                decode_attention(n)

    def test_shared_scores(self):
        from conversion.qwen35_scores import scores, values, upgrade
        from conversion.xh2_link import link
        from conversion.block import Step
        from conversion.graph import Program, plan

        for n in (1, 17, 256, 32768):
            a, b = scores(n), values(n)
            ins, outs = _layout(decode_attention(n))
            self.assertEqual(_layout(a)[0], [ins[0], ins[1], ins[3]])
            self.assertEqual(_layout(a)[1][0][1].shape, (8, n))
            self.assertEqual(_layout(a)[1][0], _layout(b)[0][0])
            self.assertEqual(_layout(a)[1][1], outs[1])
            self.assertEqual(_layout(b)[1], [outs[0], outs[2]])
            self.assertTrue(link([a, b]))
            grouped = [scores(n, grouped=True), values(n, grouped=True)]
            self.assertTrue(link(grouped))
            tiled = scores(n, grouped=True, tiled=True)
            self.assertEqual(tiled == grouped[0], n <= 24)
            self.assertEqual(_layout(tiled), _layout(grouped[0]))
            for old, new in zip((a, b), grouped):
                self.assertEqual(_layout(old), _layout(new))
                self.assertNotEqual(old, new)
        for invalid in (-1, 0, True, 32769):
            for fn in (scores, values):
                with self.assertRaises(ValueError):
                    fn(invalid)
        steps = [
            Step(
                decode_attention(17),
                ("q", "k", "v", "position"),
                (f"y{i}", f"k{i}", f"v{i}"),
            )
            for i in range(6)
        ]
        out = ("y5",)
        p = Program(steps, {}, out, plan(steps, {}, out), {})
        new = upgrade({0: p}, 17)[0]
        self.assertEqual(len(new.steps), 12)
        grouped = upgrade({0: p}, 17, grouped=True)[0]
        self.assertEqual(grouped.plan, new.plan)
        for i, s in enumerate(grouped.steps):
            self.assertEqual(s.data, (scores, values)[i % 2](17, grouped=True))
        for key in ("cache", "cache_bytes", "feeds"):
            self.assertEqual(new.plan[key], p.plan[key])
        with self.assertRaises(ValueError):
            upgrade({0: new}, 17)

    def test_tiled_key_addresses(self):
        """Trace score ownership on either side of the schedule change."""
        import struct
        from conversion.qwen35_scores import scores
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED, RELOCATED
        from conversion.xh2_link import link
        from inference.xh2_packet import parameters

        pointers = tuple(0x1100000000 + i * 0x100000 for i in range(5))
        query, live, position, out, cache = pointers
        table = IO + 4096
        for cap, positions in (
            (24, (23,)),
            (25, (23, 24)),
            (256, (-1, 0, 31, 32, 64, 255, 256)),
        ):
            image = link([scores(cap, grouped=True, tiled=True)])
            segments = [
                (PARAM, parameters(SCHED, RELOCATED[3], IO, 1)),
                (IO, struct.pack("<Q", table)),
                (table, struct.pack("<5Q", *pointers)),
                (BASE, image),
            ]
            for pos in positions:
                for hart in range(32):
                    kv = hart // 16
                    stride = 16 if cap > 24 else 4
                    heads = range(4 * kv, 4 * kv + 4) if stride == 16 else (hart // 4,)
                    stores = set()
                    if 0 <= pos < cap:
                        stores.update(
                            cache + pos * 2048 + hart * 64 + k for k in range(0, 64, 8)
                        )
                        stores.update(
                            out + 4 * (h * cap + t)
                            for h in heads
                            for t in range(hart % stride, pos + 1, stride)
                        )
                    keys = set()

                    def access(addr, n, write):
                        if addr == position:
                            return pos & 0xFFFFFFFF
                        self.assertTrue(0 <= pos < cap)
                        self.assertEqual(addr % n, 0)
                        if write:
                            self.assertEqual(n, 8 if addr >= cache else 4)
                            stores.remove(addr)
                        elif query <= addr < live:
                            self.assertIn((addr - query) // 1024, heads)
                        elif live <= addr < position:
                            self.assertEqual((addr - live) // 1024, kv)
                            if hart % stride != pos % stride:
                                self.assertEqual((addr - live) // 64, hart)
                        else:
                            row, offset = divmod(addr - cache, 2048)
                            self.assertTrue(0 <= row < pos)
                            self.assertEqual(row % stride, hart % stride)
                            self.assertEqual(offset // 1024, kv)
                            self.assertEqual(n, 8)
                            self.assertNotIn(addr, keys)
                            keys.add(addr)
                        return 0

                    list(walk(image, hart, segments, access=access))
                    self.assertFalse(stores)
                    count = (
                        len(range(hart % stride, pos, stride)) if 0 <= pos < cap else 0
                    )
                    self.assertEqual(len(keys), count * 128)

    def test_paired_value_addresses(self):
        """Check all V reads, tile scratch and write ownership on the linked kernel."""
        import struct
        from conversion.qwen35_scores import values
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED, RELOCATED
        from conversion.xh2_link import link
        from inference.xh2_packet import parameters

        pointers = tuple(0x1100000000 + i * 0x100000 for i in range(5))
        score, live, position, out, cache = pointers
        work = RELOCATED[3]
        table = IO + 4096
        for cap in (17, 256):
            image = link([values(cap, grouped=True)])
            segments = [
                (PARAM, parameters(SCHED, work, IO, 1)),
                (IO, struct.pack("<Q", table)),
                (table, struct.pack("<5Q", *pointers)),
                (BASE, image),
            ]
            pitch = 4 * cap
            for pos in (-1, 0, cap - 1, cap):
                for hart in range(32):
                    first = 4 * (hart // 16)
                    lane = hart % 4
                    offset = 64 * (hart % 16)
                    channel = 1024 * (hart // 16) + offset
                    stores = set()
                    if 0 <= pos < cap:
                        stores.update(
                            cache + 2048 * pos + 64 * hart + k for k in range(0, 64, 8)
                        )
                        for head in range(first, first + 4):
                            stores.update(
                                out + 1024 * head + offset + k for k in range(0, 64, 8)
                            )

                    def access(addr, n, write):
                        self.assertEqual(addr % n, 0)
                        if addr == position:
                            return pos & 0xFFFFFFFF
                        self.assertTrue(0 <= pos < cap)
                        if work <= addr < work + 32 * pitch:
                            row, col = divmod(addr - work, pitch)
                            self.assertEqual(row // 4, hart // 4)
                            self.assertLessEqual(col, 4 * pos)
                            if write:
                                self.assertEqual(row, hart)
                        elif write:
                            self.assertEqual(n, 8)
                            stores.remove(addr)
                        elif score <= addr < live:
                            row, col = divmod(addr - score, pitch)
                            self.assertEqual(row, first + lane)
                            self.assertLessEqual(col, 4 * pos)
                        else:
                            row, col = divmod(
                                addr - cache if addr >= cache else addr - live, 2048
                            )
                            self.assertTrue(
                                0 <= row < pos if addr >= cache else row == 0
                            )
                            self.assertTrue(channel <= col <= channel + 64 - n)
                        return 0

                    list(walk(image, hart, segments, access=access))
                    self.assertFalse(stores)

    def test_grouped_results(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        old = json.loads((root / "m147/kernels.jsonl").read_text().splitlines()[0])
        for name in ("m164/kernels", "m164/paired", "m165/kernels", "m165/split"):
            new = json.loads((root / f"{name}.jsonl").read_text())
            self.assertEqual(new["free_before"], new["free_after"])
            self.assertTrue(new["grouped"])
            self.assertEqual(new["lengths_checked"], 256)
            for a, b in zip(old["results"], new["results"], strict=True):
                self.assertEqual(a["length"], b["length"])
                self.assertEqual(a["output"], b["output"])

    def test_paired_decode(self):
        base = Path(__file__).resolve().parents[1] / "conversion/baselines"
        for root in (base / "m164", base / "m165"):
            for name, n, rounds in (("greedy", 32, 5), ("context", 192, 2)):
                data = json.loads((root / f"{name}.jsonl").read_text())
                self.assertEqual(len(data["pairs"]), rounds * 2)
                states = {}
                for pair in data["pairs"]:
                    a, b = pair["original"], pair["scheduled"]
                    self.assertEqual(len(b["tokens"]), n)
                    for key in ("ids", "tokens", "state"):
                        self.assertEqual(a[key], b[key])
                    saved = states.setdefault(tuple(b["ids"]), b["state"])
                    self.assertEqual(saved, b["state"])
                self.assertEqual(len(states), 2)

    def test_board(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"

        def read(file):
            return [json.loads(x) for x in (root / file).read_text().splitlines()]

        rows = read("m76/sathex.jsonl")
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(
                [x["length"] for x in r["results"]], [1, 2, 16, 64, 128, 256]
            )
            for x, ref in zip(r["results"], rows[0]["results"], strict=True):
                self.assertEqual(x["output"], ref["output"])
                self.assertLess(x["peak"], 4e-6)
        for row, ref in zip(
            read("m76/model.jsonl"), read("m75/sathex.jsonl"), strict=True
        ):
            self.assertTrue(row["parallel_attention"])
            self.assertEqual(row["free_before"], row["free_after"])
            for a, b in zip(row["samples"], ref["samples"], strict=True):
                self.assertEqual(a["ids"], b["ids"])
                for s, t in zip(a["results"], b["results"], strict=True):
                    for key in ("token", "expected", "rmse", "cosine", "peak"):
                        self.assertEqual(s[key], t[key])
