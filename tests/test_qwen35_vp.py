"""Check every DMA target and inner-product descriptor without an accelerator."""

import struct
import unittest
from types import SimpleNamespace

from conversion.qwen35_history import history
from conversion.qwen35_vp import workspace
from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED, RELOCATED
from conversion.xh2_link import link
from conversion.graph import _layout
from inference.xh2_runtime import Module
from inference.xh2_packet import parameters


def check_linked(
    test, cap, pos, hart, image, ports, repeat, *, update=False, prefix=28, packed=False
):
    # Trace the linked table indirection and the entire kernel, including
    # scalar FP memory addresses, the literal pool, and the jump to the next step.
    work = RELOCATED[3]
    table = IO + 4096
    pointers = tuple(0x1100000000 + i * 0x1000000 for i in range(7)) + (RELOCATED[0],)
    segments = [
        (PARAM, parameters(SCHED, work, IO, repeat)),
        (IO, struct.pack("<Q", table) * repeat),
        (table, struct.pack("<8Q", *pointers)),
        (BASE, image),
    ]
    valid = 0 <= pos < cap
    head = hart // 2
    half = hart % 2
    plane = pointers[7] + 544 * head * cap
    row = plane + 256 * pos
    delta = plane + 256 * cap + 288 * pos
    scratch = work + head * (512 + 136 * cap)
    # Exact scalar writes by this hart in a single invocation.
    writes = {}
    decay_reads = []
    key_reads = []

    def reserve(start, length):
        for byte in range(start, start + length):
            writes[byte] = repeat

    if valid:
        reserve(pointers[6] + 256 * hart, 256)
        reserve(row + 128 * half, 128)
        if update:
            if pos < prefix:
                reserve(plane + 132096 + pos * 256 + 128 * half, 128)
            for j in range(64):
                reserve(
                    plane
                    + 65536
                    + pos // 128 * 32768
                    + (64 * half + j) * 256
                    + pos % 128 * 2,
                    2,
                )
        else:
            reserve(delta + 128 * half, 128)
        if not packed:
            reserve(scratch + 128 * half, 128)
            reserve(scratch + 256 + 128 * half, 128)
        if half:
            reserve(scratch + 512 + 136 * cap - 8, 4)
        else:
            reserve(plane + 131072 + 4 * pos if update else delta + 256, 4)
        tail = scratch + 512 + 128 * cap
        if update and pos >= prefix:
            for bank in range(2):
                start = tail + 512 * bank + 256 * half
                reserve(start, 256)
                for byte in range(2 * max(0, min(pos - 128 * bank, 128))):
                    writes[start + byte] += repeat
        else:
            for j in range(pos):
                reserve(tail + 8 * j + 4 * half, 4)
    sizes = dict(zip(pointers, ports, strict=True))
    sizes[work] = workspace(cap)

    def access(addr, n, write):
        if addr % n:
            raise AssertionError("Unaligned access")
        if write:
            for i in range(addr, addr + n):
                if writes.get(i, 0) <= 0:
                    raise AssertionError(f"Unexpected write at {i:#x}")
                writes[i] -= 1
        elif (
            update
            and valid
            and pos >= prefix
            and plane + 131072 <= addr < plane + 132096
        ):
            decay_reads.append((addr - plane - 131072, n))
        elif packed and scratch <= addr < scratch + 512:
            key_reads.append((addr - scratch, n))
        elif valid and row <= addr < row + 256:
            test.fail("VP query must reuse packed K without rereading the current key")
        elif addr == pointers[5]:
            test.assertEqual(n, 4)
            return pos & 0xFFFFFFFF
        elif not any(
            start <= addr <= start + size - n for start, size in sizes.items()
        ):
            raise AssertionError(f"Unmapped read at {addr:#x}")
        return 0

    events = [(k, a, b) for _, k, a, b in walk(image, hart, segments, access=access)]
    test.assertFalse(any(writes.values()))
    if packed:
        test.assertEqual(
            key_reads,
            [(128 * half + 8 * i, 8) for i in range(16)] * (repeat if valid else 0),
        )
    if update and valid and pos >= prefix:
        end = pos - pos % 4
        reads = [(i * 4, 4) for i in reversed(range(end, pos))]
        for i in range(end - 4, -1, -4):
            reads.extend(((4 * i, 8), (4 * i + 8, 8)))
        test.assertEqual(decay_reads, reads * repeat)
    test.assertEqual(events[-1], (0xFC0, 0, 0))
    # Exclude the scalar epilogue's cross-tile barriers. All VP and DMA waits
    # are issued before the first completion event of each invocation.
    actual = []
    in_body = True
    for k, a, b in events:
        if k == 0xF00:
            in_body = False
        elif k == 0xFD0:
            in_body = True
        elif in_body and k not in (57, 58, 0xF20, 0xFC0, 0xFF0):
            actual.append((k, a, b))
    test.assertEqual(
        actual, list(expected(cap, pos if valid else 0, hart, update, prefix)) * repeat
    )


def expected(cap, pos, hart, update=False, prefix=28):
    if not hart % 4 and pos:
        tile, core = hart // 4 % 4, hart // 16
        mask = (tile << 52) + 0x3F0000100 + (1 << (16 + 2 * tile + core))
        heads = [
            (
                RELOCATED[3] // 64 + h * (512 + 136 * cap) // 64,
                RELOCATED[0] // 64 + h * 544 * cap // 64,
            )
            for h in (hart // 2, hart // 2 + 1)
        ]
        for work, state in heads:
            yield from expected_pass(mask, work, state, work + 8, pos)
        if update and pos >= prefix:
            for work, state in heads:
                for bank in range((pos + 127) // 128):
                    yield from expected_pass(
                        mask,
                        work + 520 + bank * 8,
                        state + 1024 + bank * 512,
                        work + 8 + bank * 256,
                        128,
                        block=128,
                    )


def expected_pass(mask, work, state, out, pos, block=None):
    block = block or (pos + 7) // 8 * 8
    yield (6, 511 << 36, 0x40000000)
    yield (5, 0x400000000300001F, work)
    yield (4, mask, 0x400000000004D2)
    yield (60, 0xD2, 0)
    for row in range(0, pos, block):
        yield (6, (block * 256 - 1) << 36, 0x30000000)
        yield (5, 0x4000000003000000 + block * 16 - 1, state + row * 256 // 64)
        yield (4, mask, 0x300000000004D3)
        yield (60, 0xD3, 0)
        for i in range(block * 2):
            lane = i % 4
            key = 72 + lane * 16
            offset = 16 * (i // 2)
            yield (key + 3, 0, 0)
            yield (
                key + 2,
                0x40000000 + (i % 2 << 18),
                0x5800000030000000 + (i << 48) + (offset << 14),
            )
            yield (key + 1, 0x400000000300000F, 0x400000000300000F)
            yield (
                key,
                0x2FE800000015 + (i % 2 << 23),
                0x555800114C000240 + (offset << 12) + (i << 40) + i % 16,
            )
            if i % 16 == 15:
                for e in range(0x40, 0x50):
                    yield (60, e, 0)
        yield (2, (block * 128 - 1) << 36, 0x58000000)
        yield (1, 0x4000000003000000 + block * 8 - 1, out + row * 2)
        yield (0, 0x1F80, 0x5560008E5)
        yield (60, 0xE5, 0)


class VectorHistoryTests(unittest.TestCase):
    def test_prepacked_keys(self):
        from conversion.qwen35_greedy import _vp_history

        data = _vp_history(True)
        ports = [info.size for group in _layout(data) for _, info in group]
        image = link([data], indexed=True)
        for pos in (0, 13, 14, 127, 128, 255, 256):
            for hart in (0, 1, 2, 3, 30, 31):
                check_linked(
                    self,
                    256,
                    pos,
                    hart,
                    image,
                    ports,
                    1,
                    update=True,
                    prefix=14,
                    packed=True,
                )

    def test_packets(self):
        for cap, positions in [(16, [-1, 0, 1, 15, 16]), (64, [16, 17]), (256, [255])]:
            blob = history(
                cap,
                shared=True,
                columns=True,
                fused=True,
                batched=True,
                wide=True,
                half=True,
                vp=True,
            )
            ins, outs = _layout(blob)
            sizes = [info.size for _, info in ins + outs]
            repeat = 2 if cap == 16 else 1
            image = link([blob] * repeat)
            for pos in positions:
                for h in range(32):
                    with self.subTest(cap=cap, pos=pos, hart=h):
                        check_linked(self, cap, pos, h, image, sizes, repeat)

    def test_weighted_packets(self):
        opts = dict(
            shared=True,
            columns=True,
            fused=True,
            batched=True,
            wide=True,
            half=True,
            vp_update=True,
        )
        with self.assertRaises(ValueError):
            history(256, **opts)
        with self.assertRaises(ValueError):
            history(64, vp=True, **opts)
        blob = history(256, vp=True, **opts)
        ins, outs = _layout(blob)
        sizes = [info.size for _, info in ins + outs]
        image = link([blob])
        for pos in (-1, 0, 1, 8, 9, 27, 28, 64, 65, 127, 128, 129, 255, 256):
            for hart in (0, 1, 2, 3, 16, 28, 30, 31):
                with self.subTest(pos=pos, hart=hart):
                    check_linked(self, 256, pos, hart, image, sizes, 1, update=True)

        # Both banks, with all possible unaligned tails before the
        # descending four-coefficient loop. Replay one lane of each kind.
        from conversion.qwen35_delta import EARLY_PREFIX

        early = history(256, vp=True, early_vp=True, **opts)
        image = link([early])
        for pos in (13, 14, 15, 16, 17, 128, 129, 130, 131, 132, 133, 134, 135, 255):
            for hart in (0, 1, 30, 31):
                with self.subTest(pos=pos, hart=hart):
                    check_linked(
                        self,
                        256,
                        pos,
                        hart,
                        image,
                        sizes,
                        1,
                        update=True,
                        prefix=EARLY_PREFIX,
                    )

    def test_contract(self):
        opts = dict(
            shared=True, columns=True, fused=True, batched=True, wide=True, vp=True
        )
        with self.assertRaises(ValueError):
            history(64, **opts)
        for n in [0, 1, 17, 255, 272, 16.0]:
            with self.assertRaises(ValueError):
                workspace(n)
        for n in [16, 64, 256]:
            self.assertEqual(workspace(n), 16 * (512 + n * 136))
            b = history(n, half=True, **opts)
            self.assertTrue(link([b, b]))

    def test_split_planes(self):
        import numpy as np
        from conversion.verify_history import unpack_history

        rng = np.random.default_rng(159)
        for cap in (16, 64, 256):
            rows = np.zeros((16, cap, 272), "i2")
            rows[..., :256] = rng.normal(size=(16, cap, 256)).astype("f2").view("i2")
            rows[..., 256:258] = rng.random((16, cap, 1)).astype("f").view("i2")
            keys = rows[..., :128].reshape(16, -1)
            rest = rows[..., 128:].reshape(16, -1)
            planes = np.concatenate((keys, rest), axis=1).reshape(rows.shape)
            np.testing.assert_array_equal(
                unpack_history(planes, vp=True), unpack_history(rows)
            )

    def test_workspace_scores(self):
        import numpy as np
        from conversion.verify_history import check_vp_scores

        rng = np.random.default_rng(157)
        keys = rng.normal(size=(16, 64, 128)).astype("f2") / 16
        q, k = rng.normal(size=(2, 16, 128)).astype("f") / 16
        current = np.stack((k, q), axis=1).astype("f2")
        raw = np.full((16, workspace(64) // 16), 0xA5, np.uint8)
        raw[:, :512] = current.view("u1").reshape(16, -1)
        dots = raw.view("f")[:, 128 : 128 + 32 * 64].reshape(16, 64, 2, 16)
        dots[:, :17, :, 0] = keys.astype("d")[:, :17] @ current.astype("d").transpose(
            0, 2, 1
        )
        self.assertLess(check_vp_scores(raw, keys, q, k, 17), 1e-6)
        dots[15, 16, 1, 0] += 0.01
        with self.assertRaises(AssertionError):
            check_vp_scores(raw, keys, q, k, 17)

    def test_precision_experiment(self):
        import json
        from pathlib import Path
        from conversion.verify_vp_reference import stress_tokens

        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        run = json.loads((root / "m158/cpu.jsonl").read_text())
        self.assertEqual(run["device"], "cpu")
        self.assertTrue(run["teacher_forcing"])
        self.assertEqual(sum(s["golden"]["vp"]["steps"] for s in run["samples"]), 8)
        stress = run["stress"]
        self.assertEqual(len(stress_tokens(root / "m156" / stress["source"])), 256)
        self.assertEqual(stress["positions"][-1], 255)
        self.assertEqual(len(stress["positions"]), stress["vs_original"]["vp"]["steps"])
        rows = [s["golden"] for s in run["samples"]] + [stress["vs_original"]]
        for variants in rows:
            for variant in ("half", "vp", "residual"):
                row = variants[variant]
                self.assertEqual(row["matches"], row["steps"])
                self.assertLess(row["rmse_max"], 0.001)
                self.assertGreater(row["cosine_min"], 0.9999)

    def test_overlap_results(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "conversion/baselines"

        def read(name, stage=160):
            return json.loads((root / f"m{stage}/{name}.jsonl").read_text())

        # The descriptor schedule must not change the stored state, even
        # where the final block is only partially populated.
        prior = read("greedy")
        newer = read("greedy", 161)
        for a, b in zip(prior["pairs"], newer["pairs"], strict=True):
            for key in ("ids", "tokens", "state"):
                self.assertEqual(a["scheduled"][key], b["scheduled"][key])
        self.assertEqual(read("kernels", 161)["peaks"], read("kernels")["peaks"])

        kernels = read("kernels")
        self.assertTrue(kernels["guards"])
        self.assertEqual(kernels["times"][-1]["pos"], 255)
        self.assertLessEqual(kernels["peaks"]["dots"], 1e-6)
        self.assertEqual(kernels["peaks"], read("kernels", 159)["peaks"])
        runs = read("greedy")
        for before, after in zip(
            read("greedy", 159)["pairs"], runs["pairs"], strict=True
        ):
            for key in ("ids", "tokens", "state"):
                self.assertEqual(before["scheduled"][key], after["scheduled"][key])
        refs = [s for r in runs["reference"] for s in r["results"]]
        self.assertEqual(len(refs), 8)
        for step in refs:
            self.assertEqual(step["token"], step["expected"])
            self.assertLessEqual(step["rmse"], 0.03)
            self.assertGreaterEqual(step["cosine"], 0.9999)

        server = read("service")
        samples = read("long")["trials"][2]["samples"]
        self.assertEqual([r["cached_tokens"] for r in server["rows"]], [0, 0, 4, 2])
        for i, row in enumerate(server["rows"]):
            self.assertEqual(row["token_ids"], samples[i]["tokens"])

    def test_parallel_scaling(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "conversion/baselines"

        def read(name, stage=163):
            return json.loads((root / f"m{stage}/{name}.jsonl").read_text())

        kernel = read("kernels")
        self.assertEqual(kernel["peaks"], read("kernels", 161)["peaks"])
        self.assertTrue(kernel["guards"])
        self.assertEqual(kernel["times"][-1]["pos"], 255)
        short = read("greedy")
        self.assertEqual(len(short["pairs"]), 12)
        for pair in short["pairs"]:
            for key in ("ids", "tokens", "state"):
                self.assertEqual(pair["original"][key], pair["scheduled"][key])

        # The old graph produced different cache digests on one long run.
        # Require stable candidate state across orders and fixed-input replays.
        long = read("context")
        self.assertEqual(long["n"], 192)
        self.assertEqual(len(long["pairs"]), 4)
        refs = [p["scheduled"] for p in long["pairs"][:2]]
        for j, pair in enumerate(long["pairs"]):
            ref = refs[j % 2]
            self.assertEqual(len(ref["tokens"]), 192)
            self.assertEqual(pair["original"]["tokens"], ref["tokens"])
            for key in ("ids", "tokens", "state"):
                self.assertEqual(pair["scheduled"][key], ref[key])
        replay = read("stress")
        self.assertEqual(replay["free_before"], replay["free_after"])
        self.assertEqual(len(replay["results"]), 6)
        for j, row in enumerate(replay["results"]):
            self.assertEqual((row["round"], row["prompt"]), divmod(j, 2))
            self.assertEqual(row["state"], refs[j % 2]["state"])
            for key in ("tokens", "cache", "changes"):
                self.assertEqual(row[key], [])

    def test_weighted_layout(self):
        import numpy as np
        from conversion.verify_history import unpack_history, check_weighted

        rng = np.random.default_rng(166)
        rows = np.zeros((16, 256, 272), "i2")
        rows[..., :256] = rng.normal(size=(16, 256, 256)).astype("f2").view("i2")
        rows[..., 256:258] = rng.random((16, 256, 1)).astype("f").view("i2")
        delta = rows[..., 128:256]
        planes = [
            rows[..., :128],
            delta.reshape(16, 2, 128, 128).transpose(0, 1, 3, 2),
            rows[..., 256:258],
            delta[:, :28],
        ]
        state = np.concatenate([x.reshape(16, -1) for x in planes], axis=1).reshape(
            rows.shape
        )
        unpacked = unpack_history(state, vp=True, vp_update=True)
        np.testing.assert_array_equal(unpacked, unpack_history(rows))
        state[0, -1, -1] ^= 1
        np.testing.assert_array_equal(
            unpack_history(state, vp=True, vp_update=True, early_vp=True), unpacked
        )
        with self.assertRaises(AssertionError):
            unpack_history(state, vp=True, vp_update=True)
        raw = np.zeros((16, 35328), "u1")
        # Select one time slice from each bank.
        raw.view("f2")[:, 16640] = 1
        raw.view("f2")[:, 17024] = 1
        for i in (0, 1):
            raw.view("f")[:, 128 + i * 4096 + i * 16 : 128 + (i + 1) * 4096 : 32] = (
                unpacked[:, 128 * i, 128:256]
            )
        self.assertEqual(check_weighted(raw, unpacked[..., 128:256], 129), 0)
        with self.assertRaises(AssertionError):
            check_weighted(raw, unpacked[..., 128:256], 128)

    def test_reused_key(self):
        import json
        from pathlib import Path

        base = Path(__file__).resolve().parents[1] / "conversion/baselines/m256"

        def read(name):
            return json.loads((base / f"{name}.jsonl").read_text(encoding="utf8"))

        pair = read("pair")
        self.assertTrue(pair["bitwise"] and pair["guards"])
        self.assertEqual([v["pos"] for v in pair["times"]], list(range(256)))
        delta = read("delta")
        self.assertTrue(delta["early_vp"] and delta["guards"])
        self.assertLess(delta["peaks"]["weighted"], 1e-6)
        self.assertLess(delta["peaks"]["dots"], 1e-6)
        g = read("greedy")
        for row in (pair, delta, g):
            self.assertEqual(row["free_before"], row["free_after"])
        self.assertEqual(len(g["pairs"]), 12)
        for p in g["pairs"]:
            for k in ("ids", "tokens", "state"):
                self.assertEqual(p["original"][k], p["scheduled"][k])
        self.assertEqual(g["n"], 32)
        for case in g["cases"]:
            for token in case["results"]:
                self.assertEqual(token["peak"], 0)

    def test_weighted_runs(self):
        import json
        from pathlib import Path

        base = Path(__file__).resolve().parents[1] / "conversion/baselines/m166"

        def read(name):
            return json.loads((base / f"{name}.jsonl").read_text())

        k = read("kernels")
        self.assertTrue(k["vp_update"] and k["guards"])
        self.assertEqual(k["free_before"], k["free_after"])
        for key, limit in (
            ("weighted", 1e-6),
            ("dots", 1e-6),
            ("y", 1e-4),
            ("delta_state", 3e-3),
        ):
            self.assertLessEqual(k["peaks"][key], limit)
        for name in ("greedy", "context"):
            log = read(name)
            self.assertEqual([s["vp_update"] for s in log["specs"]], [False, True])
            for j, pair in enumerate(log["pairs"]):
                for variant in ("original", "scheduled"):
                    for key in ("state", "tokens", "ids"):
                        self.assertEqual(
                            log["pairs"][j % 2][variant][key], pair[variant][key]
                        )
                if name == "greedy":
                    self.assertEqual(
                        pair["scheduled"]["tokens"], pair["original"]["tokens"]
                    )
            for pair in log["full"]:
                self.assertEqual(
                    pair["original"]["logits"], pair["scheduled"]["logits"]
                )
            checks = [step for sample in log["reference"] for step in sample["results"]]
            self.assertEqual(len(checks), 8)
            for step in checks:
                self.assertEqual(step["token"], step["expected"])
                self.assertLessEqual(step["rmse"], 0.03)
                self.assertGreaterEqual(step["cosine"], 0.9999)
        context = read("context")
        cpu = read("reference")
        forced = read("forced")
        self.assertEqual(len(forced["pairs"]), 4)
        for j, row in enumerate(cpu["rows"]):
            self.assertEqual(row["tokens"], context["pairs"][j]["original"]["tokens"])
            self.assertEqual(len(row["top"]), 192)
            for variant, key in enumerate(("original", "scheduled")):
                full = forced["full"][j][variant]
                misses = [
                    i
                    for i, (top, t) in enumerate(
                        zip(row["top"], full["tokens"], strict=True)
                    )
                    if top[0] != t
                ]
                self.assertEqual(misses, full["misses"])
                self.assertEqual(misses, ([], [168] if not variant else [135, 168])[j])
                for pair in forced["pairs"][j::2]:
                    self.assertEqual(full["tokens"], pair[key]["tokens"])
        for name in ("trace", "gguf"):
            trace = read(name)
            self.assertEqual(trace["free_before"], trace["free_after"])
            for trial in trace["runs"]:
                for step in trial["samples"]:
                    self.assertEqual(step["node"], "/dev/xh2a_ipu0")
                    self.assertEqual(step["counts"]["execute"], 1)

    def test_comparison_requires_reference(self):
        from conversion.compare_schedule import run
        from conversion.compare_m50 import run as compare

        with self.assertRaisesRegex(ValueError, "CPU references"):
            run([], 0, 4, 2, 32, vp_history=True)
        with self.assertRaisesRegex(ValueError, "compiled package"):
            compare(None, None, None, 0, 3, 32, vp_history=True, gguf_only=True)
        with self.assertRaisesRegex(ValueError, "compiled package"):
            compare(None, None, None, 0, 3, 32, vp_update=True, gguf_only=True)

    def test_alignment(self):
        m = Module.__new__(Module)
        m.vp_history = True
        m.workspace_size = workspace(64)
        w = SimpleNamespace(ipu=64, size=m.workspace_size)
        m.manager = SimpleNamespace(workspace=w)
        state = SimpleNamespace(ipu=64)
        m.get_dev_output = lambda key: SimpleNamespace(buffer=lambda: state)
        for target, attr, value in [
            (state, "ipu", 65),
            (w, "ipu", 96),
            (w, "size", 64),
        ]:
            old = getattr(target, attr)
            setattr(target, attr, value)
            with self.assertRaisesRegex(ValueError, "VP history"):
                m._prepare()
            setattr(target, attr, old)
