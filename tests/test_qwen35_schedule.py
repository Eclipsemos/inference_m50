import unittest
from pathlib import Path
import json
from conversion.block import Step
from conversion.qwen35_schedule import clusters, early_joins
from conversion.qwen35_kernels import recurrent, split_gate, partial_rope
from conversion.qwen35_te import pack
from conversion.graph import _layout

ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines"


def rows(path):
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines()]


class Schedule(unittest.TestCase):
    def test_clusters(self):
        def make(dst, *args):
            return Step(b"", args, (dst,))

        steps = [make("a")]
        for i in range(10):
            steps += [make(f"x.te{i}", "a", "b"), make(f"y{i}", f"x.te{i}")]
        steps.extend([make("a2", "y9"), make("x.ct10", "a2", "b")])
        order = list(clusters(steps, {"b"}))
        self.assertCountEqual(order, steps)
        self.assertEqual(order[1:9], steps[1:17:2])
        self.assertEqual(order[9], steps[2])
        self.assertEqual(order[-2:], steps[-2:])
        self.assertEqual(list(clusters(steps, set())), steps)

    def test_early_joins(self):
        def shard(name, *args):
            return Step(b"", args, ("logits." + name,))

        a, b, c, d = (shard("y" + str(i)) for i in range(4))
        first = shard("join0", "logits.y0", "logits.y1")
        second = shard("join1", "logits.y2", "logits.y3")
        last = shard("join2", "logits.join0", "logits.join1")
        self.assertEqual(
            list(early_joins(iter([a, b, c, d, first, second, last]))),
            [a, b, first, c, d, second, last],
        )
        with self.assertRaises(ValueError):
            list(early_joins([a, b, d, first, second, last]))

    def test_ports(self):
        for builder in (
            lambda p: recurrent(unroll=8, block=4 if p else 1),
            lambda p: split_gate(threaded=p),
            lambda p: partial_rope(2, threaded=p),
            lambda p: partial_rope(8, threaded=p),
            lambda p: pack(3584, 3072, sparse_write=p),
        ):
            self.assertEqual(_layout(builder(False)), _layout(builder(True)))
        with self.assertRaises(ValueError):
            recurrent(block=4)
        with self.assertRaises(ValueError):
            partial_rope(3, threaded=True)

    def test_measurements(self):
        kernels = rows("m83/kernels.jsonl")
        self.assertEqual([k["device"] for k in kernels], [0, 1])
        for k in kernels:
            self.assertEqual(k["free_before"], k["free_after"])
            self.assertEqual(len(k["results"]), 6)
        for x, y in zip(*[k["results"] for k in kernels], strict=True):
            self.assertEqual(x["hashes"], y["hashes"])
        original = rows("m76/model.jsonl")
        new = rows("m83/sathex.jsonl")
        self.assertEqual([r["device"] for r in new], [0, 1])
        for a, b in zip(original, new, strict=True):
            self.assertEqual(b["free_before"], b["free_after"])
            self.assertLess(b["groups"], a["groups"])
            self.assertEqual(b["steps"], a["steps"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                self.assertEqual(x["ids"], y["ids"])
                for s, t in zip(x["results"], y["results"], strict=True):
                    for key in ("token", "expected", "peak", "rmse", "cosine"):
                        self.assertEqual(s[key], t[key])
