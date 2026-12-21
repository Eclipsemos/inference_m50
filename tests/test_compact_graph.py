import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from conversion import compact_te
from conversion.block import Step
from conversion.compile_graph import save, load
from conversion.graph import Program, plan


class PackedGraph(unittest.TestCase):
    def test_round_trip(self):
        for bits in (4, 8):
            weights = {}
            packed = {}
            steps = []

            def emit(data, args, out):
                steps.append(Step(data, tuple(args), (out,)))
                return out

            w = np.zeros((64, 3584), np.int16)
            w[0, :] = 0x3F80
            compact_te.project(emit, weights.__setitem__, "a", w, "y", {}, packed, bits)
            p = Program(steps, weights, ("y",), plan(steps, weights, ("y",)), {})
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "tiny.xh2"
                save({0: p}, path, packed=packed)
                with ZipFile(path) as z:
                    manifest = json.loads(z.read("manifest.json"))
                self.assertEqual(manifest["format"], "xh2-graph-wq-v1")
                self.assertEqual(len(manifest["constants"]), 2)
                recovered = {}
                q = load(path, packed=recovered)[0]
                self.assertEqual(recovered.keys(), packed.keys())
                other = Path(tmp) / "copy.xh2"
                save({0: q}, other, packed=recovered)
                self.assertEqual(path.read_bytes(), other.read_bytes())
                self.assertEqual(q.plan, p.plan)
                for name, val in weights.items():
                    np.testing.assert_array_equal(q.constants[name], val)
                weights["y.b0_0"][0, 0, 0] = 99
                with self.assertRaises(ValueError):
                    save({0: p}, Path(tmp) / "stale", packed=packed)

    def test_accuracy_report(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m82/sathex.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(
            [r["model"] for r in rows], ["m8-w4.xh2", "m8-w8.xh2", "m8-head8.xh2"]
        )
        for row in rows:
            self.assertTrue(row["teacher_forcing"])
            self.assertEqual(row["free_before"], row["free_after"])
            scores = [s for a in row["samples"] for s in a["results"]]
            self.assertEqual(len(scores), 8)
            self.assertEqual(
                row["matches"], sum(s["token"] == s["expected"] for s in scores)
            )
            self.assertFalse(row["within_tolerance"])
            self.assertGreater(max(s["rmse"] for s in scores), 0.03)
        self.assertLess(rows[0]["package_bytes"], rows[1]["package_bytes"])
        self.assertEqual([r["matches"] for r in rows], [6, 7, 7])
