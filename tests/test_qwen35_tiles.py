import json
from pathlib import Path
import unittest
from conversion.block import Step
from conversion.graph import _layout
from conversion.pointwise import build_pointwise
from conversion.qwen35_prefill import expand
from conversion.qwen35_swiglu import swiglu
from conversion.qwen35_te import CHUNKS, pack, reduce_join, reduce_tile
from conversion.qwen35_tiles import combine_steps, product, upgrade

ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines"


def record(stage, name):
    return json.loads((ROOT / stage / f"{name}.jsonl").read_text())


def metrics(samples):
    return {
        tuple(x["ids"]): [
            (r["token"], r["expected"], r["rmse"], r["cosine"], r["peak"])
            for r in x["results"]
        ]
        for x in samples
    }


class TileTests(unittest.TestCase):
    def test_combine(self):
        steps = []
        join = reduce_join((2048, 1536))
        gate = build_pointwise("swiglu", (1, 3584), threaded=True)
        for i in range(24):
            p = f"layers.{i}."
            for name in ("a", "b"):
                steps.append(
                    Step(join, (p + name + ".te0", p + name + ".te1"), (p + name,))
                )
            steps.append(Step(gate, (p + "a", p + "b"), (p + "ff",)))
        fused = combine_steps(steps)
        self.assertEqual(len(fused), 24)
        self.assertEqual(fused[0].data, swiglu(3584))
        self.assertEqual(fused[0].inputs, steps[0].inputs + steps[1].inputs)
        with self.assertRaises(ValueError):
            combine_steps(steps + [Step(gate, steps[-1].inputs, ("extra",))])
        with self.assertRaises(ValueError):
            upgrade({})

    def test_wide_swiglu(self):
        with self.assertRaises(ValueError):
            swiglu(6144, wide=True)
        self.assertEqual(_layout(swiglu(3584)), _layout(swiglu(3584, wide=True)))
        prods = [
            Step(product(n), ("p.a0", f"b{i}"), (f"p.te{i}",))
            for i, n in enumerate((2048, 1536) * 2)
        ]
        with self.assertRaises(ValueError):
            swiglu(3584, interleaved=True)
        for interleaved in (False, True):
            options = dict(wide=True, interleaved=interleaved)
            gate = Step(
                swiglu(3584, **options), tuple(s.outputs[0] for s in prods), ("p.ff",)
            )
            for chunk in CHUNKS:
                stream = expand([*prods, gate], chunk)
                for _ in prods:
                    next(stream)
                for i in range(chunk):
                    self.assertEqual(
                        next(stream)[2], swiglu(3584, chunk=chunk, row=i, **options)
                    )

    def test_prefill_extents(self):
        p = Step(pack(1024, 0, sparse_write=True, chunk=1), ("x",), ("p.a0",))
        prods = [
            Step(product(n), ("p.a0", f"b{i}"), (f"p.te{i}",))
            for i, n in enumerate((2048, 1536) * 2)
        ]
        gate = Step(swiglu(3584), tuple(s.outputs[0] for s in prods), ("p.ff",))
        for chunk in CHUNKS:
            stream = expand([p, *prods, gate], chunk)
            for i in range(chunk):
                _, row, data = next(stream)
                self.assertEqual(row, i)
                out = _layout(data)[1][0][1]
                self.assertEqual(out.size, chunk * 16384)
            parts = []
            for s in prods:
                _, row, data = next(stream)
                self.assertIsNone(row)
                ins, outs = _layout(data)
                self.assertEqual(out, ins[0][1])
                parts.append(outs[0][1])
            for i in range(chunk):
                _, row, data = next(stream)
                self.assertEqual(row, i)
                self.assertEqual([info for _, info in _layout(data)[0]], parts)
                self.assertEqual(data, swiglu(3584, row=i, chunk=chunk))
        with self.assertRaises(ValueError):
            reduce_tile(1024, 2, chunk=4, row=4)

    def test_records(self):
        for name in ("small", "large", "pinned"):
            x = record("m104", name)
            old = record("m94", "large" if name == "large" else "small")
            self.assertEqual(x["free_before"], x["free_after"])
            self.assertEqual([p["first"] for p in x["pairs"]], [0, 1, 1, 0])
            self.assertEqual((x["device"], x["chunk"], x["rounds"]), (0, 4, 2))
            a, b = x["specs"]
            for k in ("steps", "groups", "constant_bytes", "arena_bytes", "width"):
                self.assertEqual(a[k], old["specs"][1][k])
            self.assertEqual(a["steps"] - b["steps"], 192 if name == "large" else 48)
            for k in ("constant_bytes", "arena_bytes", "resident"):
                self.assertLess(b[k], a[k])
            for pair, prev in zip(x["pairs"], old["pairs"], strict=True):
                for k in ("ids", "tokens", "state", "logits"):
                    self.assertEqual(pair["original"][k], pair["scheduled"][k])
                    self.assertEqual(pair["original"][k], prev["scheduled"][k])
            self.assertEqual(metrics(x["reference"]), metrics(old["reference"]))

    def test_chunk16(self):
        record16 = record("m104", "prefill")
        self.assertEqual((record16["device"], record16["chunk_size"]), (1, 16))
        self.assertEqual(record16["free_before"], record16["free_after"])
        self.assertEqual(
            metrics(record16["samples"]), metrics(record("m104", "small")["reference"])
        )
