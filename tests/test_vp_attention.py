"""Interpret VP attention addresses, and verify the paired M50 measurements."""

import json
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest

import numpy as np
from conversion import qwen35_vp_gqa as vp
from conversion.qwen35_scores import upgrade
from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED, RELOCATED
from conversion.xh2_link import link
from inference.xh2_packet import parameters
from inference.xh2_runtime import Module

PTR = tuple(0x1100000000 + i * 0x1000000 for i in range(4)) + (RELOCATED[0],)
WORK = RELOCATED[3]


class VectorAttention(unittest.TestCase):
    def test_contract(self):
        for cap, grouped in [(64, True), (256, False)]:
            with self.assertRaisesRegex(ValueError, "capacity 256"):
                upgrade({}, cap, grouped=grouped, vp_attention=True)
        for key, stride in (("keys", vp.KEY_STRIDE), ("values", vp.VALUE_STRIDE)):
            m = Module.__new__(Module)
            m.vp_cache = key
            m.workspace_size = 8 * stride
            w = SimpleNamespace(ipu=64, size=m.workspace_size)
            m.manager = SimpleNamespace(workspace=w)
            cache = SimpleNamespace(ipu=64)
            m.get_dev_output = lambda name: SimpleNamespace(buffer=lambda: cache)
            for obj, attr in [(cache, "ipu"), (w, "ipu"), (w, "size")]:
                old = getattr(obj, attr)
                setattr(obj, attr, old - 1)
                with self.assertRaisesRegex(ValueError, "VP attention"):
                    m._prepare()
                setattr(obj, attr, old)

    def test_packets(self):
        table = IO + 4096
        for keys in (True, False):
            image = link([vp.scores() if keys else vp.values()])
            segments = [
                (PARAM, parameters(SCHED, WORK, IO, 1)),
                (IO, struct.pack("<Q", table)),
                (table, struct.pack("<5Q", *PTR)),
                (BASE, image),
            ]
            for pos in (
                -1,
                0,
                1,
                23,
                24,
                25,
                31,
                32,
                33,
                63,
                64,
                127,
                128,
                129,
                191,
                192,
                255,
                256,
            ):
                for hart in (0, 1, 2, 3, 4, 9, 14, 16, 28, 31):
                    with self.subTest(keys=keys, pos=pos, hart=hart):
                        self.check_hart(image, segments, keys, pos, hart)

    def test_early_packets(self):
        table = IO + 4096
        for keys in (True, False):
            image = link([(vp.scores if keys else vp.values)(early=True)])
            segments = [
                (PARAM, parameters(SCHED, WORK, IO, 1)),
                (IO, struct.pack("<Q", table)),
                (table, struct.pack("<5Q", *PTR)),
                (BASE, image),
            ]
            for pos in (7, 8, 9, 10, 11, 126, 127, 128, 129, 130, 131, 254, 255):
                for hart in range(32):
                    self.check_hart(image, segments, keys, pos, hart, vp.EARLY_START)

    def check_hart(self, image, segments, keys, pos, hart, start=vp.START):
        head = hart // 16
        lane = hart % 4
        tile = hart // 4
        state = PTR[4]
        stride = vp.KEY_STRIDE if keys else vp.VALUE_STRIDE
        ws = WORK + tile * stride
        bank = state + 262144 + tile * 32768
        writes = set()
        softmax = []
        scores = []

        def reserve(base, n):
            writes.update(range(base, base + n))

        valid = 0 <= pos < 256
        long = valid and pos >= start
        if valid:
            if not long:
                reserve(state + 2048 * pos + 64 * hart, 64)
            if keys:
                query, offset = (head * 4 + lane, tile % 4) if long else (tile, lane)
                for t in range(offset, pos + 1, 4):
                    reserve(PTR[3] + query * 1024 + 4 * t, 4)
                if tile % 4 == pos % 4:
                    reserve(
                        bank + pos // 4 * 256 + lane // 2 * 16384 + lane % 2 * 128, 128
                    )
            else:
                for j in range(4):
                    reserve(PTR[3] + head * 4096 + j * 1024 + 64 * (hart % 16), 64)
                for j in range(16):
                    reserve(
                        bank
                        + pos // 128 * 16384
                        + (16 * lane + j) * 256
                        + 2 * (pos % 128),
                        2,
                    )

        def access(addr, n, write):
            self.assertEqual(addr % n, 0)
            if addr == PTR[2]:
                self.assertFalse(write)
                return pos & 0xFFFFFFFF
            self.assertTrue(valid)
            if WORK <= addr < WORK + 8 * stride:
                if long:
                    self.assertTrue(ws <= addr <= ws + stride - n)
                    if not keys and addr < ws + 4096:
                        softmax.append((addr - ws - lane * 1024, n, write))
                else:
                    self.assertFalse(keys)
                    self.assertLessEqual(addr + n, WORK + 32768)
            elif long and not keys and PTR[0] <= addr < PTR[0] + 8192:
                self.assertFalse(write)
                scores.append((addr - PTR[0] - (head * 4 + lane) * 1024, n))
            elif write:
                for x in range(n):
                    writes.remove(addr + x)
            elif state <= addr < state + 524288:
                self.assertFalse(long)
                self.assertLessEqual(addr + n, state + 2048 * pos)
            else:
                self.assertTrue(
                    any(p <= addr <= p + s - n for p, s in zip(PTR, [8192, 2048]))
                )
            return 0

        events = [
            (k, a, b) for _, k, a, b in walk(image, hart, segments, access=access)
        ]
        self.assertFalse(writes)
        if long and not keys:
            # Each lane owns the active prefix of one softmax row. The
            # maximum and exponential passes never read a padded score.
            full = (pos + 1) // 4 * 16
            spans = [(i, 8) for i in range(0, full, 8)]
            spans += [(i, 4) for i in range(full, 4 * (pos + 1), 4)]
            self.assertEqual(scores, [(0, 4), *spans, *spans])
            self.assertEqual(
                softmax, [(i, n, w) for w in (True, False) for i, n in spans]
            )
        loads = []
        stores = []
        if long and lane == 0:
            rows = ((pos - tile % 4) // 4 + 8) // 8 * 8 if keys else 64
            passes = 4 if keys else 2 * (1 + pos // 128)
            offset = 0 if keys else 4096
            for j in range(passes):
                loads.append((512, (ws + offset + 512 * j) // 64))
                if j % 2 == 0:
                    loads.append((rows * 256, (bank + j // 2 * 16384) // 64))
                stores.append((rows * 128, (ws + offset + 2048 + j * 8192) // 64))
        for key, expected in ((5, loads), (1, stores)):
            packets = []
            for i, (k, shape, address) in enumerate(events):
                if k == key:
                    tag, size, _ = events[i - 1]
                    self.assertEqual(tag, key + 1)
                    length = (size >> 36) + 1
                    self.assertEqual((shape & 0xFFFF) + 1, length // 16)
                    packets.append((length, address))
            self.assertEqual(packets, expected)

    def test_cache_layout(self):
        from conversion.verify_vp_attention import unpack

        rows = np.random.default_rng(167).normal(size=(256, 2, 256)).astype("f2")
        cache = np.zeros(rows.shape, "f")
        for keys in (True, False):
            for t in range(256):
                if keys:
                    cache[128:].view("f2").reshape(2, 4, 2, 64, 128)[
                        :, t % 4, :, t // 4, :
                    ] = rows[t].reshape(2, 2, 128)
                else:
                    cache[128:].view("f2").reshape(2, 4, 2, 64, 128)[
                        :, :, t // 128, :, t % 128
                    ] = rows[t].reshape(2, 4, 64)
            np.testing.assert_array_equal(unpack(cache, keys), rows)

    def test_compare_options(self):
        from conversion.compare_schedule import run

        for n, device, tiled in [
            (32, False, False),
            (32, True, True),
            (8, True, False),
        ]:
            with self.assertRaisesRegex(ValueError, "VP attention"):
                run(
                    [],
                    0,
                    4,
                    1,
                    n,
                    vp_attention=True,
                    device_greedy=device,
                    tiled_scores=tiled,
                )

    def test_measured(self):
        root = Path(__file__).resolve().parents[1] / "conversion" / "baselines"

        def read(name, stage=167):
            return json.loads(
                (root / f"m{stage}" / f"{name}.jsonl").read_text(encoding="utf8")
            )

        packet = read("pair", 253)
        self.assertTrue(packet["bitwise"] and packet["guards"])
        self.assertEqual([v["pos"] for v in packet["times"]], list(range(256)))
        packed = read("greedy", 253)
        self.assertEqual(packed["free_before"], packed["free_after"])
        self.assertEqual((packed["n"], len(packed["pairs"])), (224, 4))
        for pair in packed["pairs"]:
            for key in ("tokens", "state"):
                self.assertEqual(pair["original"][key], pair["scheduled"][key])
        for case in packed["cases"]:
            for item in case["results"]:
                self.assertEqual(item["peak"], 0)
        kernels = read("kernels")
        self.assertEqual(kernels["start"], vp.START)
        self.assertEqual(kernels["free_before"], kernels["free_after"])
        for name in ("keys", "values"):
            row = kernels[name]
            self.assertTrue(row["guards"])
            self.assertEqual(row["positions"], 256)
            self.assertLess(row["peak"], 0.005)
            self.assertLess(row["vp_peak"], 1e-5)

        for name, n, rounds in (("greedy", 32, 4), ("context", 192, 2)):
            data = read(name)
            self.assertTrue(data["device_greedy"])
            self.assertEqual([s["vp_attention"] for s in data["specs"]], [False, True])
            self.assertTrue(all(s["vp_update"] for s in data["specs"]))
            self.assertEqual(len(data["pairs"]), 2 * rounds)
            repeats = {}
            for i, pair in enumerate(data["pairs"]):
                self.assertEqual(pair["first"], (i // 2 + i % 2) % 2)
                for variant in ("original", "scheduled"):
                    sample = pair[variant]
                    self.assertEqual(len(sample["tokens"]), n)
                    self.assertEqual(len(sample["seconds"]), n)
                    self.assertEqual(sample["tokens"], pair["original"]["tokens"])
                    signature = (sample["ids"], sample["tokens"], sample["state"])
                    self.assertEqual(
                        repeats.setdefault((i % 2, variant), signature), signature
                    )
            results = [r for ref in data["reference"] for r in ref["results"]]
            self.assertEqual(len(results), 8)
            for result in results:
                self.assertEqual(result["token"], result["expected"])
                self.assertLess(result["rmse"], 0.03)
        for pair in read("greedy")["full"]:
            self.assertEqual(pair["original"]["logits"], pair["scheduled"]["logits"])

        forced = read("forced")
        self.assertTrue(forced["vp_attention"])
        for a, b in zip(read("forced", 166)["pairs"], forced["pairs"], strict=True):
            self.assertEqual(a["prompt"], b["prompt"])
            self.assertEqual(a["scheduled"]["tokens"], b["scheduled"]["tokens"])
            self.assertEqual(
                b["scheduled"]["misses"], [135, 168] if b["prompt"] else []
            )
        vendor, driver, compiled = read("stream")["trials"]

        def outputs(trial):
            return [s["tokens"] for s in trial["samples"]]

        self.assertEqual(outputs(vendor), outputs(driver))
        self.assertEqual(outputs(compiled), outputs(read("stream", 166)["trials"][2]))

        trace, gguf = read("trace"), read("gguf")
        for record in (trace, gguf):
            self.assertEqual(record["free_before"], record["free_after"])
            samples = [s for run in record["runs"] for s in run["samples"]]
            self.assertEqual(len(samples), 126)
            for step in samples:
                self.assertEqual(step["node"], "/dev/xh2a_ipu0")
                self.assertEqual(step["counts"]["execute"], 1)
        for a, b in zip(trace["runs"], gguf["runs"], strict=True):
            token = a["first"]
            for x, y in zip(a["samples"], b["samples"], strict=True):
                self.assertEqual(x["position"], y["position"])
                self.assertEqual(token, y["input"])
                token = x["token"]
