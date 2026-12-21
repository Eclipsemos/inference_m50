"""Validate lowered DAGs, memory plans, portable programs and card results."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from conversion.compile_graph import compile_variants, save, load
from conversion.graph import compile_graph
from conversion.verify_graph import branch, decoder, te, generate


class Compiler(unittest.TestCase):
    def test_branch(self):
        spec, w, *_ = branch()
        p = compile_graph(spec, w)
        self.assertEqual(
            [s.outputs[0] for s in p.steps], ["gate", "skip", "out", "prob"]
        )
        self.assertEqual(p.outputs, ("prob", "skip"))
        self.assertEqual(p.plan["feeds"], ["b", "x"])
        self.assertEqual(p.plan["allocation"]["skip"]["last"], 4)
        self.assertEqual(p.plan["allocation"]["out"]["size"], 5 * 7 * 4)
        self.assertEqual(p.plan["allocation"]["prob"]["size"], 5 * 7 * 4)
        self.assertNotIn("unused", p.plan["allocation"])

    def test_graph_errors(self):
        spec, w, *_ = branch()
        for arg in ("missing", "skip"):
            invalid = deepcopy(spec)
            invalid["nodes"][-1]["args"][0] = arg
            with self.assertRaises(ValueError):
                compile_graph(invalid, w)
        for changes in (
            dict(out="x"),
            dict(out="out"),
            dict(op="none"),
            dict(attrs={"bad": 1}),
        ):
            invalid = deepcopy(spec)
            invalid["nodes"][-1].update(changes)
            with self.assertRaises(ValueError):
                compile_graph(invalid, w)
        spec["inputs"]["x"] = [5, 12]
        with self.assertRaises(ValueError):
            compile_graph(spec, w)

    def test_te_and_dtypes(self):
        spec, w = te()
        self.assertEqual(compile_graph(spec, w).plan["arena_bytes"], 8388608)
        spec["nodes"].append(dict(op="relu", args=["y"], out="bad"))
        spec["outputs"] = ["bad"]
        with self.assertRaises(ValueError):
            compile_graph(spec, w)

    def test_slots_and_kv(self):
        spec, w, _ = decoder()
        variants = compile_variants(spec, w, [1, 3, 4])
        self.assertEqual(set(variants), {1, 3, 4, 9})
        for p in variants.values():
            self.assertEqual(p.plan["steps"], 32)
            self.assertEqual(len(p.plan["cache"]), 4)
            self.assertLess(p.plan["arena_bytes"], p.plan["naive_bytes"])
            allocations = p.plan["allocation"]
            for i in range(p.plan["steps"]):
                live = [
                    a["slot"]
                    for a in allocations.values()
                    if a["first"] <= i <= a["last"]
                ]
                self.assertEqual(len(live), len(set(live)))
            self.assertFalse(set(p.plan["cache"]) & allocations.keys())
        for bad in [0, 10, True]:
            with self.assertRaises(ValueError):
                compile_variants(spec, w, [bad])

    def test_stale_and_corrupt(self):
        spec, w, *_ = branch()
        variants = compile_variants(spec, w)
        with TemporaryDirectory() as tmp:
            original = Path(tmp) / "original.xh2"
            save(variants, original)
            with self.assertRaises(FileExistsError):
                save(variants, original)
            invalid = Path(tmp) / "broken.xh2"
            with ZipFile(original) as z, ZipFile(invalid, "w") as dst:
                for name in z.namelist():
                    data = z.read(name)
                    dst.writestr(name, data[:-1] if name.endswith(".hmm") else data)
            with self.assertRaisesRegex(ValueError, "digest"):
                load(invalid)
            variants[0].plan["arena_bytes"] = 1
            with self.assertRaisesRegex(ValueError, "Stale"):
                save(variants, Path(tmp) / "stale.xh2")

    def test_static_components(self):
        spec = dict(
            inputs={"x": [3, 4, 8]},
            nodes=[
                dict(op="rms", args=["x"], out="norm"),
                dict(op="rope", args=["norm"], out="rot", attrs=dict(start=4)),
            ],
            outputs=["rot"],
        )
        p = compile_graph(spec, {"norm.weight": np.ones(8, np.float32)})
        self.assertEqual(p.constants["rot.phase"].shape, (3, 4, 2))
        with self.assertRaises(ValueError):
            compile_graph(spec, {"norm.weight": np.ones(7, np.float32)})

    def test_card_evidence(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m60/sathex.jsonl"
        )
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        with TemporaryDirectory() as tmp:
            generate(Path(tmp))
            for row in rows:
                self.assertEqual(row["free_before"], row["free_after"])
                self.assertEqual(
                    [r["name"] for r in row["results"]], ["branch", "decoder", "te"]
                )
                for r in row["results"]:
                    file = Path(tmp) / (r["name"] + ".xh2")
                    self.assertEqual(
                        hashlib.sha256(file.read_bytes()).hexdigest(), r["sha256"]
                    )
                    family = load(file)
                    plan = family[max(family)].plan
                    for key in (
                        "steps",
                        "arena_bytes",
                        "naive_bytes",
                        "constant_bytes",
                        "cache_bytes",
                        "peak_live_bytes",
                    ):
                        self.assertEqual(r[key], plan[key])
                    self.assertLessEqual(max(r["max_error"].values()), 2e-6)
