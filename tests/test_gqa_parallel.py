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

    def test_paired_value_results(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        old = json.loads((root / "m147/kernels.jsonl").read_text().splitlines()[0])
        for name in ("kernels", "paired"):
            new = json.loads((root / f"m164/{name}.jsonl").read_text())
            self.assertEqual(new["free_before"], new["free_after"])
            self.assertTrue(new["grouped"])
            self.assertEqual(new["lengths_checked"], 256)
            for a, b in zip(old["results"], new["results"], strict=True):
                self.assertEqual(a["length"], b["length"])
                self.assertEqual(a["output"], b["output"])

    def test_paired_decode(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines/m164"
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
