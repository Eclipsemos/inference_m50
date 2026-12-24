"""Offline compilation, checkpoint import and M50 text generation checks."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from conversion.qwen35 import (
    TABLE,
    VOCAB,
    TextModel,
    compile_text,
    fp32,
    read_weights,
    specialize,
    validate,
)
from conversion.verify_qwen35 import compare
from conversion import qwen35_te as te
from conversion.block import launch_groups
from conversion.profile_qwen35 import group

BASE = Path(__file__).resolve().parents[1] / "conversion/baselines/m61"
TE_BASE = BASE.parent / "m62"
FUSED_BASE = BASE.parent / "m63"


def synthetic():
    # A single broadcast element per tensor avoids allocating a 1.5 GB model.
    data = json.loads((BASE / "fixture.json").read_text())
    weights = {}
    for name, (kind, shape) in data["tensors"].items():
        value = np.broadcast_to(np.zeros((), {"BF16": "i2", "F32": "f4"}[kind]), shape)
        if not name.startswith("layers."):
            weights[name] = value
            continue
        for i, layer in enumerate(data["text_config"]["layer_types"]):
            prototype = "3" if layer == "full_attention" else "0"
            if name.split(".")[1] == prototype:
                weights[f"layers.{i}." + name.split(".", 2)[2]] = value
    return data["text_config"], weights


class TensorEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, weights = synthetic()

        def fake_split(w):
            return np.broadcast_to(np.float16(0), (1, 2048, len(w)))

        with (
            TemporaryDirectory() as tmp,
            patch("conversion.qwen35.read_weights", return_value=weights),
            patch.object(te, "split_weights", side_effect=fake_split),
        ):
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(dict(text_config=cfg)))
            (root / "model.safetensors").touch()
            cls.programs = compile_text(root, te=True)
            cls.fused = compile_text(root, te=True, fused=True)

    def test_cache_region(self):
        from conversion.compile_graph import Session

        with patch("conversion.compile_graph.rt.Option"):
            session = Session(self.fused)
        device = session.option.manager.device
        region = device.allocate.return_value
        region.slice.side_effect = lambda offset, size: Mock(start=offset, size=size)
        table = Mock()
        session.state[TABLE] = table
        session.bind_cache()
        session.bind_cache()
        names = self.fused[0].plan["cache"]
        self.assertEqual(set(session.state), {*names, TABLE})
        buffers = [session.state[k].buffer() for k in names]
        offset = 0
        for b in sorted(buffers, key=lambda x: x.start):
            self.assertEqual(b.start, offset)
            offset += (b.size + 4095) & ~4095
        device.allocate.assert_called_once_with(offset)
        self.assertEqual(
            sum(b.size for b in buffers), self.fused[0].plan["cache_bytes"]
        )
        region.zero.assert_called_once_with()
        session.position = 10
        session.reset()
        self.assertEqual(session.position, 0)
        self.assertEqual(region.zero.call_count, 2)
        table.set_zero.assert_not_called()
        for b in buffers:
            b.zero.assert_not_called()

    def test_fused_graph(self):
        p = self.fused[0]
        self.assertEqual(len(p.steps), 1152)
        self.assertEqual(p.plan["cache"], self.programs[0].plan["cache"])
        self.assertEqual(
            p.plan["constant_bytes"], self.programs[0].plan["constant_bytes"]
        )
        self.assertEqual(p.plan["arena_bytes"], 102846464)
        products = [s for s in p.steps if ".te" in s.outputs[0]]
        self.assertEqual(len(products), 458)
        self.assertEqual(len({s.inputs[0] for s in products}), 193)
        self.assertIn("layers.0.conv_silu", p.plan["allocation"])
        self.assertNotIn("layers.0.activated", p.plan["allocation"])
        with patch("conversion.compile_graph.rt.Option"):
            model = TextModel(self.fused)
            with self.assertRaises(ValueError):
                TextModel(self.fused, group_size=65)
        self.assertEqual(model.tail, 143)
        pipe = Mock()
        model.session.pipelines[0] = pipe
        model.forward(760, logits=False)
        self.assertEqual(pipe.run.call_args.kwargs, dict(skip_tail=143, group_size=8))

    def test_specialization(self):
        p = specialize(self.fused)[0]
        self.assertEqual(p.plan, self.fused[0].plan)
        self.assertIs(p.constants, self.fused[0].constants)
        changes = [
            b for a, b in zip(self.fused[0].steps, p.steps, strict=True) if a != b
        ]
        self.assertEqual(len(changes), 458)
        self.assertTrue(all(".te" in s.outputs[0] for s in changes))
        for invalid in (self.programs, {0: p}):
            with self.assertRaises(ValueError):
                specialize(invalid)

    def test_chunk_plan(self):
        from conversion.qwen35_prefill import expand

        steps = specialize(self.fused)[0].steps[:-143]
        calls = list(expand(steps))
        self.assertEqual(len(calls), 336 + 4 * (1009 - 336))
        self.assertEqual(sum(i is None for _, i, _ in calls), 336)
        for step, i, data in calls:
            if i == 0:
                self.assertEqual(data, step.data)
        old = list(steps)
        index = next(i for i, s in enumerate(old) if s.outputs[0].endswith(".a0"))
        step = old[index]
        from conversion.block import Step

        old[index] = Step(te.pack(1024, 0, rendezvous=False), step.inputs, step.outputs)
        self.assertNotEqual(old[index].data, step.data)
        self.assertEqual([d for _, _, d in expand(old)], [d for _, _, d in calls])
        with self.assertRaises(ValueError):
            list(expand(self.fused[0].steps))
        for i in (True, -1, 16):
            with self.assertRaises(ValueError):
                te.pack(1024, 0, row=i)
            with self.assertRaises(ValueError):
                te.reduce_join((1024,), row=i)

    def test_chunk_positions(self):
        with patch("conversion.compile_graph.rt.Option"):
            model = TextModel(self.fused, chunk_size=4)
            with self.assertRaises(ValueError):
                TextModel(self.fused, chunk_size=2)
        pipe = Mock()
        model.session.pipelines[0] = pipe
        model.chunk = Mock()
        model.prefill(list(range(9)))
        self.assertEqual(model.position, 9)
        self.assertEqual(
            [
                int(r["position"][0])
                for call in model.chunk.run.call_args_list
                for r in call.args[0]
            ],
            list(range(8)),
        )
        self.assertEqual(pipe.run.call_count, 1)
        for invalid in ([2, 3, 4, 5, -1], [1] * 248):
            with self.assertRaises(ValueError):
                model.prefill(invalid)
        self.assertEqual(model.position, 9)

    def test_wide_chunks(self):
        from conversion.qwen35_prefill import expand

        steps = specialize(self.fused)[0].steps[:-143]
        for n in (8, 16):
            self.assertEqual(sum(1 for _ in expand(steps, n)), 336 + n * 673)
            with patch("conversion.compile_graph.rt.Option"):
                model = TextModel(self.fused, chunk_size=n)
            model.session.pipelines[0] = Mock()
            model.chunk = Mock()
            model.prefill(list(range(n + 5)))
            self.assertEqual(
                [len(c.args[0]) for c in model.chunk.run.call_args_list], [n, 5]
            )
            self.assertEqual(model.position, n + 5)
            self.assertEqual(
                int(model.chunk.run.call_args.args[0][-1]["position"][0]), n + 4
            )
        with self.assertRaises(ValueError):
            list(expand(steps, 32))

    def test_vp_linked_model(self):
        """Run the real binding and linking paths with shape-only weight tiles."""
        from types import SimpleNamespace
        from conversion import qwen35_prepack, qwen35_tiles, qwen35_layout, qwen35_head
        from conversion.qwen35 import optimize, parallel_attention
        from conversion.qwen35_schedule import schedule
        from inference import xh2_runtime as rt

        class Memory:
            def __init__(self, device, size, ipu):
                self.size = size
                self.device = device
                self.ipu = ipu

            def slice(self, offset, size):
                if not 0 <= offset or not 0 < size <= self.size - offset:
                    raise ValueError("Out of bounds device slice")
                return Memory(self.device, size, self.ipu + offset)

            def zero(self):
                pass

            def copy_from_host(self, a, offset=0):
                if offset < 0 or offset + a.nbytes > self.size:
                    raise ValueError("Out of bounds upload")

        class Device:
            base = 0x1100000000

            def allocate(self, size):
                region = Memory(self, size, self.base)
                self.base += (size + 4095) & ~4095
                return region

        def weights(n):
            return np.broadcast_to(np.int8(0), ((n + 1023) // 1024, 4, 2048, 4, 64))

        with (
            patch.object(
                qwen35_prepack,
                "pack_weight",
                lambda x: np.broadcast_to(np.int8(0), (2, 4, 8, 1024, 64)),
            ),
            patch.object(qwen35_tiles, "direct_weight", lambda x, n: weights(n)),
            patch.object(qwen35_layout, "format_weight", lambda x, n: x),
            patch.object(qwen35_head, "paired_weight", lambda x: weights(2048)),
        ):
            p = schedule(optimize(specialize(self.fused)))
            p = qwen35_prepack.prepack(p)
            p = qwen35_layout.upgrade(qwen35_tiles.upgrade(p))
            programs = parallel_attention(qwen35_head.upgrade(p, compact=True))
        with self.assertRaisesRegex(ValueError, "VP history requires FP16"):
            TextModel(programs, vp_history=True)
        plans = []
        for vp, attention in ((False, False), (True, False), (True, True)):
            m = TextModel(
                programs,
                rt.WeightManager(SimpleNamespace(device=Device())),
                chunk_size=4,
                linked=True,
                history=True,
                batched_history=True,
                half_history=True,
                vp_history=vp,
                vp_update=attention,
                vp_attention=attention,
                packed_inputs=vp,
                split_rms=True,
                te_controls=True,
            )
            m.bind()
            m.bind_greedy()
            pipe = m.session.pipelines[0]
            self.assertEqual(m.decode_inputs is not None, vp)
            if vp:
                frame = m.decode_inputs
                for name, offset in (("token", 0), ("position", 64), ("phase", 128)):
                    self.assertEqual(
                        pipe.values[name].buffer().ipu, frame.region.ipu + offset
                    )
                with (
                    patch.object(frame.region, "copy_from_host") as upload,
                    patch.object(m.greedy, "run", return_value=42),
                ):
                    for pos in (0, 23, 24, 255):
                        m.position = pos
                        token = VOCAB - 1 - pos
                        self.assertEqual(m.next_token(token), 42)
                        upload.assert_called_once_with(frame.host)
                        upload.reset_mock()
                        expected = m._feeds(token, pos)
                        self.assertEqual(frame.words[0], token)
                        self.assertEqual(frame.words[16], pos)
                        np.testing.assert_array_equal(frame.phase, expected["phase"][0])
                    with self.assertRaises(ValueError):
                        m.next_token(1)
                    upload.assert_not_called()
                with (
                    patch.dict(pipe.feeds, extra=(None, None)),
                    self.assertRaises(ValueError),
                ):
                    frame.bind(pipe)
            plans.append(m.session.variants[0].plan)
            self.assertEqual(len(pipe.modules), 689)
            for head in ("qn", "kn"):
                self.assertNotIn(f"layers.3.{head}", plans[-1]["allocation"])
            self.assertNotIn("layers.3.q_pair", plans[-1]["allocation"])
            self.assertNotIn("layers.0.out_norm", plans[-1]["allocation"])
            self.assertNotIn("layers.0.conv_silu", plans[-1]["allocation"])
            self.assertEqual(len(m.greedy.linked.launches), 6)
            self.assertEqual(len(pipe.linked.trimmed), 24)
            self.assertEqual(len(pipe.prefixes[m.tail].trimmed), 24)
            self.assertFalse(m.chunk.linked.trimmed)
            self.assertEqual(
                sum(len(part.trimmed) for part in m.greedy.linked.parts), 24
            )
            if attention:
                from conversion.projection_bytes import projections

                record = json.loads((BASE.parent / "m169/weights.jsonl").read_text())
                # Fusing 18 norms eliminates one shared 128-value FP32 scale.
                expected = record["compiled"].copy()
                expected["constants"] -= 128 * 4
                # Single-group control projection keeps both K halves.
                control = next(g for g in expected["groups"] if g["width"] == 32)
                control["requested"] = 18 * 512 * 1024
                control["distinct"] = 18 * 256 * 1024
                self.assertEqual(projections(m), expected)

            def count(graph):
                graph.check()
                return sum(a.vp_history for a, _ in graph.bindings)

            self.assertEqual(count(pipe.linked), 18 * vp)
            self.assertEqual(count(pipe.prefixes[m.tail]), 18 * vp)
            self.assertEqual(count(m.chunk.linked), 72 * vp)
            self.assertEqual(sum(count(g) for g in m.greedy.linked.parts), 18 * vp)
            self.assertIs(m.greedy.plan(23), m.greedy.linked)
            self.assertEqual(
                sum(m.vp_cache is not None for m in pipe.modules), 12 * attention
            )
            self.assertEqual(
                sum(m.vp_cache is not None for m, _ in m.chunk.linked.bindings),
                48 * attention,
            )
            self.assertEqual(m.greedy.tiled is not None, vp and not attention)
            if vp and not attention:
                self.assertIs(m.greedy.plan(24), m.greedy.tiled)
                for short, long in zip(
                    m.greedy.linked.parts, m.greedy.tiled.parts, strict=True
                ):
                    self.assertEqual(short.bindings, long.bindings)
                    self.assertEqual(short.streams, long.streams)
                    self.assertEqual(short.pairs, long.pairs)
                    long.check()
            else:
                self.assertIs(m.greedy.plan(255), m.greedy.linked)
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(plans[1], plans[2])

    def test_trimmed_records(self):
        def read(name, stage=169):
            return json.loads(
                (BASE.parent / f"m{stage}" / f"{name}.jsonl").read_text(encoding="utf8")
            )

        k = read("kernels")
        self.assertEqual(k["free_before"], k["free_after"])
        self.assertTrue(k["guards"])
        self.assertEqual([t["products"] for t in k["tests"]], [4, 24])
        for test in k["tests"]:
            self.assertTrue(test["bitwise"] and test["trim_mlp"])
        for stage, mib in ((168, 1348), (169, 1300)):
            groups = read("weights", stage)["compiled"]["groups"]
            self.assertEqual(sum(g["products"] for g in groups), 432)
            self.assertEqual(sum(g["requested"] for g in groups), mib * 1024**2)
        for name, n, count in (("greedy", 32, 16), ("context", 192, 4)):
            r = read(name)
            self.assertEqual(r["n"], n)
            self.assertEqual(len(r["pairs"]), count)
            self.assertEqual([s["trim_mlp"] for s in r["specs"]], [False, True])
            for i, pair in enumerate(r["pairs"]):
                self.assertEqual(pair["first"], (i // 2 + i % 2) % 2)
                for key in ("ids", "tokens", "state"):
                    self.assertEqual(pair["original"][key], pair["scheduled"][key])
                    self.assertEqual(
                        pair["original"][key], r["pairs"][i % 2]["original"][key]
                    )
                self.assertEqual(len(pair["scheduled"]["tokens"]), n)
            checks = [t for ref in r["reference"] for t in ref["results"]]
            self.assertEqual(len(checks), 8)
            for t in checks:
                self.assertEqual(t["token"], t["expected"])
                self.assertLessEqual(t["rmse"], 0.03)
                self.assertGreaterEqual(t["cosine"], 0.9999)
        for p in read("greedy")["full"]:
            self.assertEqual(p["original"]["logits"], p["scheduled"]["logits"])

    def test_layer_split(self):
        from conversion.qwen35_split import split, SplitModel

        for boundary in (1, 12, 23):
            edge, left, right = split(self.fused, boundary)
            self.assertEqual(left.outputs, (edge,))
            self.assertEqual(set(right.plan["feeds"]), {edge, "position", "phase"})
            self.assertEqual(left.steps + right.steps, self.fused[0].steps)
            self.assertEqual(
                set(left.constants) | set(right.constants), set(self.fused[0].constants)
            )
            self.assertEqual(len(left.plan["cache"]), boundary * 2)
        for bad in (0, 24, True):
            with self.assertRaises(ValueError):
                split(self.fused, bad)
        with self.assertRaises(ValueError):
            SplitModel(self.fused, (0, 0))

    def test_split_card(self):
        row = json.loads((BASE.parent / "m77/sathex.jsonl").read_text())
        self.assertEqual(row["devices"], [0, 1])
        self.assertEqual(row["free_before"], row["free_after"])
        self.assertTrue(
            all(
                a > b
                for a, b in zip(row["free_before"], row["free_loaded"], strict=True)
            )
        )
        self.assertEqual(sum(x["steps"] for x in row["parts"]), 1098)
        ref = json.loads((BASE.parent / "m76/model.jsonl").read_text().splitlines()[0])
        for a, b in zip(row["samples"], ref["samples"], strict=True):
            self.assertEqual(a["ids"], b["ids"])
            for x, y in zip(a["results"], b["results"], strict=True):
                for k in ("token", "rmse", "peak", "cosine"):
                    self.assertEqual(x[k], y[k])
        self.assertEqual(
            len(row["transfers"]),
            sum(len(s["ids"]) + len(s["results"]) - 1 for s in row["samples"]),
        )
        self.assertTrue(all(x["bytes"] == 4096 for x in row["transfers"]))

    def test_optimized(self):
        from conversion.qwen35 import optimize
        from conversion.qwen35_prefill import expand

        old = specialize(self.fused)
        new = optimize(old)
        p = new[0]
        self.assertEqual(len(p.steps), 1098)
        self.assertIs(p.constants, old[0].constants)
        self.assertEqual(p.plan["cache"], old[0].plan["cache"])
        self.assertEqual(
            old[0].plan["naive_bytes"] - p.plan["naive_bytes"],
            (48 * 1024 + 6 * 2048) * 4,
        )
        self.assertEqual(len(list(expand(p.steps[:-143]))), 2812)
        with self.assertRaises(ValueError):
            optimize(new)

    def test_specialized_cards(self):
        def records(stage):
            return [
                json.loads(x)
                for x in (BASE.parent / stage / "sathex.jsonl").read_text().splitlines()
            ]

        rows = records("m65") + records("m66") + records("m73") + records("m75")
        self.assertEqual([r["chunk_size"] for r in rows[2:]], [4, 4, 16, 16, 16, 16])
        self.assertEqual([r["device"] for r in rows[2:]], [0, 1] * 3)
        self.assertEqual([r["device"] for r in rows[:2]], [0, 1])
        for row, ref in zip(rows, records("m63") * 4, strict=True):
            self.assertEqual(row["free_before"], row["free_after"])
            for a, b in zip(row["samples"], ref["samples"], strict=True):
                self.assertEqual(a["ids"], b["ids"])
                for x, y in zip(a["results"], b["results"], strict=True):
                    for key in ("token", "expected", "peak", "rmse", "cosine"):
                        self.assertEqual(x[key], y[key])

    def test_launch_groups(self):
        mods = [Mock(cores=n, generated_te=False) for n in [1, 2, 2, 2, 1, 1]]
        groups = list(launch_groups(mods, 2))
        self.assertEqual([len(g) for g in groups], [1, 2, 1, 2])
        self.assertEqual(sum(groups, []), mods)
        mods[2].generated_te = True
        self.assertEqual([len(g) for g in launch_groups(mods, 8)], [1, 1, 1, 1, 2])
        for bad in (-1, True, 0, 9, 32):
            with self.assertRaises(ValueError):
                list(launch_groups(mods, bad))

    def test_fused_card_evidence(self):
        def read(base, name):
            return [
                json.loads(x)
                for x in (base / (name + ".jsonl")).read_text().splitlines()
            ]

        before = read(TE_BASE, "sathex")
        now = read(FUSED_BASE, "sathex")
        self.assertEqual([r["device"] for r in now], [0, 1])
        known = {tuple(s["ids"]): s for s in before[0]["samples"]}
        (extra,) = read(FUSED_BASE, "repeat")
        self.assertEqual(len(extra["samples"]), 6)
        for row in now + [extra]:
            self.assertEqual(row["free_before"], row["free_after"])
            self.assertEqual(
                (row["group_size"], row["groups"], row["prefix_groups"]), (8, 400, 368)
            )
            for k in ("steps", "arena_bytes", "cache_bytes", "constant_bytes"):
                self.assertEqual(row[k], self.fused[0].plan[k])
            for sample in row["samples"]:
                ref = known[tuple(sample["ids"])]
                for a, b in zip(sample["results"], ref["results"], strict=True):
                    for k in ("token", "expected", "rmse", "peak", "cosine"):
                        self.assertEqual(a[k], b[k])
        for a, b in zip(before, now, strict=True):
            self.assertEqual(
                [s["ids"] for s in a["samples"]], [s["ids"] for s in b["samples"]]
            )
        comparison = read(FUSED_BASE, "comparison")
        self.assertEqual(
            [(x["steps"], x["groups"]) for x in comparison],
            [(1541, 1541), (1541, 1004), (1152, 1152), (1152, 400)],
        )
        for row in comparison:
            self.assertEqual(row["logits"], comparison[0]["logits"])
            self.assertEqual(set(row["state"]), {"history", "state", "keys", "values"})
            self.assertEqual(row["state"], comparison[0]["state"])
            self.assertEqual(row["te"], 458)
            self.assertEqual(len(row["seconds"]), 5)

    def test_packed_weights(self):
        v = np.random.default_rng(62).normal(size=(32, 512)).astype(np.float32)
        v[0] = 0
        w = (v.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
        packed = te.split_weights(w)
        self.assertEqual(packed.shape, (1, 2048, 32))
        self.assertEqual(packed.dtype, np.float16)
        rows = packed[0].T.astype(np.float32)
        self.assertFalse(rows[:, 512:1024].any() or rows[:, 1536:].any())
        np.testing.assert_allclose(
            rows[:, :512] + rows[:, 1024:1536] / 64, fp32(w), atol=1e-5
        )
        self.assertFalse(rows[0].any())
        for bad in (w[:, :30], w.astype(np.float32), w[:0]):
            with self.assertRaises(ValueError):
                te.split_weights(bad)

    def test_tile_guards(self):
        for fn, args in (
            (te.pack, (3584, 4096)),
            (te.pack, (1024, 512)),
            (te.reduce_tile, (1024, 5)),
            (te.concatenate, ((31, 32),)),
        ):
            with self.assertRaises(ValueError):
                fn(*args)

    def test_projection_graph(self):
        p = self.programs[0]
        self.assertEqual(len(p.steps), 1541)
        self.assertEqual(len(p.plan["cache"]), 48)
        self.assertEqual(p.plan["constant_bytes"], 3567283968)
        self.assertEqual(p.plan["arena_bytes"], 70705152)
        products = [s for s in p.steps if ".te" in s.outputs[0]]
        self.assertEqual(len(products), 458)
        self.assertEqual(sum(group(s) == "head" for s in products), 122)
        self.assertEqual(sum(group(s) == "projection" for s in products), 336)
        self.assertEqual(p.steps[-1].outputs, ("logits",))
        a = {s.inputs[0] for s in products}
        alloc = p.plan["allocation"]
        slots = {alloc[key]["slot"] for key in a}
        self.assertEqual(len(slots), 4)
        self.assertTrue(
            slots.isdisjoint({v["slot"] for name, v in alloc.items() if name not in a})
        )
        with patch("conversion.compile_graph.rt.Option"):
            model = TextModel(self.programs)
        self.assertEqual(model.tail, 262)
        pipe = Mock()
        model.session.pipelines[0] = pipe
        model.forward(760, logits=False)
        self.assertEqual(pipe.run.call_args.kwargs["skip_tail"], 262)
        self.assertEqual(p.steps[-262].outputs, ("final",))
        self.assertEqual(p.steps[-263].outputs, ("layers.23.y",))

    def test_te_card_evidence(self):
        old, new = [
            json.loads(x) for x in (TE_BASE / "profile.jsonl").read_text().splitlines()
        ]
        self.assertEqual(old["te"], {})
        self.assertEqual(new["te"], {"projection": 336, "head": 122})
        self.assertEqual(
            [s["top"] for s in old["seconds"]], [s["top"] for s in new["seconds"]]
        )
        for key in ("projection", "head", "total"):
            self.assertLess(
                sum(s[key] for s in new["seconds"]), sum(s[key] for s in old["seconds"])
            )
        rows = [
            json.loads(x) for x in (TE_BASE / "sathex.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        expected = {
            (760, 6511, 314, 9338, 369): [11751, 13, 198],
            (96328, 102357, 96878): [101857, 97035, 10992],
            (
                248045,
                846,
                198,
                96328,
                102357,
                96878,
                99549,
                10992,
                96227,
                97913,
                97035,
                96009,
                1710,
                248046,
                198,
                248045,
                74455,
                198,
                248068,
                271,
                248069,
                271,
            ): [98116, 248046],
        }
        for row in rows:
            self.assertEqual(row["free_before"], row["free_after"])
            for key in ("constant_bytes", "steps", "arena_bytes", "cache_bytes"):
                self.assertEqual(row[key], self.programs[0].plan[key])
            self.assertEqual({tuple(s["ids"]) for s in row["samples"]}, set(expected))
            for s in row["samples"]:
                self.assertEqual(s["logits_per_step"], VOCAB)
                self.assertEqual(
                    [v["token"] for v in s["results"]], expected[tuple(s["ids"])]
                )
                for result in s["results"]:
                    self.assertEqual(result["token"], result["expected"])
                    self.assertLessEqual(result["rmse"], 0.03)
                    self.assertGreaterEqual(result["cosine"], 0.9999)
                    self.assertGreater(result["seconds"], 0)


class Text(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, weights = synthetic()
        with (
            TemporaryDirectory() as tmp,
            patch("conversion.qwen35.read_weights", return_value=weights),
        ):
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(dict(text_config=cfg)))
            (root / "model.safetensors").touch()
            cls.programs = compile_text(root)

    def test_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            meta = dict(dtype="BF16", shape=[2], data_offsets=[0, 4])

            def write():
                header = json.dumps(
                    {"model.language_model.x": meta, "model.visual.y": {}}
                ).encode()
                path.write_bytes(
                    struct.pack("<Q", len(header))
                    + header
                    + struct.pack("<HH", 0x3F80, 0xC020)
                )

            write()
            values = read_weights(path)
            self.assertEqual(list(values), ["x"])
            np.testing.assert_array_equal(fp32(values.pop("x")), [1, -2.5])
            for changes in (
                dict(data_offsets=[1, 5]),
                dict(shape=[3], data_offsets=[0, 4]),
                dict(dtype="I8"),
            ):
                meta.update(changes)
                write()
                with self.assertRaises(ValueError):
                    read_weights(path)

    def test_architecture(self):
        cfg, _ = synthetic()
        validate(cfg)
        with self.assertRaises(ValueError):
            validate(dict(cfg, tie_word_embeddings=False))
        cfg["rope_parameters"]["partial_rotary_factor"] = 1
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_full_program(self):
        p = self.programs[0]
        self.assertEqual(p.steps[0].inputs, ("token", TABLE))
        self.assertEqual(p.steps[-1].inputs, ("final", TABLE))
        self.assertEqual(p.outputs, ("logits",))
        self.assertEqual(p.plan["feeds"], ["phase", "position", "token"])
        self.assertEqual(p.plan["steps"], 537)
        self.assertEqual(p.plan["constant_bytes"], 1505783552)
        self.assertEqual(p.plan["cache_bytes"], 26492928)
        expected = {
            f"layers.{i}.{key}"
            for i in range(24)
            for key in (("state", "history") if i % 4 != 3 else ("keys", "values"))
        }
        self.assertEqual(set(p.plan["cache"]), expected)
        self.assertTrue(expected.isdisjoint(p.plan["allocation"]))

    def test_reset_and_generation(self):
        with patch("conversion.compile_graph.rt.Option"):
            model = TextModel(self.programs)
        self.assertEqual(model.capacity, 256)
        pipe = Mock()
        model.session.pipelines[0] = pipe
        scores = np.zeros((1, VOCAB), np.float32)
        scores[0, 248046] = 1
        pipe.read.return_value = scores
        self.assertEqual(list(model.generate([1, 2, 3], 5)), [248046])
        self.assertEqual(
            [c.kwargs["skip_tail"] for c in pipe.run.call_args_list], [2, 2, 0]
        )
        self.assertEqual(model.position, 3)
        for token in (-1, VOCAB, True):
            with self.assertRaises(ValueError):
                model.forward(token)
        with self.assertRaises(ValueError):
            list(model.generate([1], 254))
        model.session.state = {
            k: Mock() for k in self.programs[0].plan["cache"] + [TABLE]
        }
        model.reset()
        self.assertEqual(model.position, 0)
        for k, v in model.session.state.items():
            self.assertEqual(v.set_zero.call_count, int(k != TABLE))

    def test_bad_scores(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.npz"
            ref = np.zeros((1, VOCAB), np.float32)
            ref[0, 1] = 1
            np.savez(path, ids=[22], generated=[1], logits=ref)
            model = Mock()
            model.forward.return_value = np.full(VOCAB, np.nan)
            with self.assertRaises(ValueError):
                compare(model, path)

    def test_cards(self):
        rows = [json.loads(x) for x in (BASE / "sathex.jsonl").read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        expected = {
            (760, 6511, 314, 9338, 369): [11751, 13, 198],
            (96328, 102357, 96878): [101857, 97035, 10992],
        }
        for row in rows:
            self.assertEqual(row["free_before"], row["free_after"])
            for k in ("steps", "cache_bytes", "constant_bytes", "arena_bytes"):
                self.assertEqual(row[k], self.programs[0].plan[k])
            self.assertEqual({tuple(s["ids"]) for s in row["samples"]}, set(expected))
            for sample in row["samples"]:
                self.assertEqual(sample["logits_per_step"], VOCAB)
                results = sample["results"]
                self.assertEqual(
                    [r["token"] for r in results], expected[tuple(sample["ids"])]
                )
                for r in results:
                    self.assertEqual(r["token"], r["expected"])
                    self.assertLess(r["peak"], 3e-5)
                    self.assertLess(r["rmse"], 6e-6)
                    self.assertGreater(r["cosine"], 0.999999)
