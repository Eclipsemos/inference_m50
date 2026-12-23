"""Regression against the measured single-row hardware command streams."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import unittest

from conversion.trace_linear_row import commands, streams
from conversion.trace_matmul import PARAM, SCHED, IO, RELOCATED
from conversion.xh2_link import link, _section
from conversion.xh2_row import product, offsets
from inference.xh2_packet import parameters
from inference.xh2_row import program


class RowTest(unittest.TestCase):
    def test_commands(self):
        indexed = [
            (PARAM, parameters(SCHED, 0, IO, 1)),
            (IO, struct.pack("<Q", IO + 4096)),
            (IO + 4096, struct.pack("<3Q", *RELOCATED[:3])),
        ]
        for bits, width, digest in (
            (
                16,
                2048,
                "30b940498e6871338e6be333b0f1d4f30bea4763a0663f60d1448c6d21f758d2",
            ),
            (
                8,
                2048,
                "fc325299aa38c5e962b62773a2aee68625058c35bc668fb3db49a69bd6309dac",
            ),
            (
                8,
                16384,
                "c0bc02c542288ba2e480906f6246baf33c301ac528e316e0e66ae11b4459b893",
            ),
            (
                4,
                2048,
                "8253a34281518e1736e183b298d53d1de95e238c59f244c77a88a55199b237fb",
            ),
            (
                4,
                16384,
                "211cc9294a0c7e42fc77059e7cba4fddb954a9ebc7dfcc4c5183b8abe7949a87",
            ),
        ):
            data = product(width, bits=bits)
            self.assertEqual(
                offsets(width, bits=bits)[-1],
                (128 * bits + (33 if bits == 16 else 17)) * width,
            )
            for image, segments in (
                (_section(data)[1].tobytes(), streams(width, RELOCATED, bits=bits)[1]),
                (link([data], indexed=True), indexed),
            ):
                result = sha256()
                for hart in range(32):
                    for row in commands(image, segments, hart):
                        result.update(struct.pack("<IQQ", *row))
                self.assertEqual(result.hexdigest(), digest)

    def test_w4(self):
        folder = Path(__file__).resolve().parents[1] / "conversion/baselines/m179"
        for name, cols in (("small", 2048), ("large", 16384)):
            for prefix in ("", "repeat_"):
                row = json.loads((folder / f"{prefix}{name}.jsonl").read_text())
                self.assertEqual(row["columns"], cols)
                self.assertEqual(row["free_before"], row["free_after"])
                self.assertTrue(row["guards"] and row["bitwise_native"])
                self.assertEqual(sum(row["metadata"][0]["segments"]), 529 * cols)
                for trial in row["results"]:
                    self.assertEqual(trial["native_w4"], trial["w4"])
                    self.assertEqual(trial["native_w8"], trial["w4"])

    def test_w16_board_evidence(self):
        folder = Path(__file__).resolve().parents[1] / "conversion/baselines/m201"
        row = json.loads((folder / "row.jsonl").read_text())
        self.assertTrue(row["guards"] and row["bitwise_native"])
        self.assertEqual(row["free_before"], row["free_after"])
        self.assertEqual(row["columns"], 2048)
        self.assertEqual(row["trace"]["harts"], 32)
        self.assertEqual(row["trace"]["bindings"], 2)
        self.assertEqual(len(row["results"]), 7)
        for trial in row["results"]:
            self.assertEqual(trial["native_w16"], trial["w16"])
            self.assertLess(trial["native_w16"]["relative_l2"], 0.002)
        from conversion.verify_linear_row import measure

        for option in ("large", "w4"):
            with self.assertRaisesRegex(ValueError, "W16"):
                measure(folder, 0, w16=True, **{option: True})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            product(16384, bits=16)
        for bits in (3, 5, 4.0, 16.0):
            with self.assertRaises(ValueError):
                product(2048, bits=bits)
        for n in (0, True, 2048.0, 1024, 32768):
            with self.assertRaises(ValueError):
                product(n)
        for h in (True, -1, 32, 0.0):
            with self.assertRaises(ValueError):
                list(program(h, 2048))

    def test_board_evidence(self):
        folder = Path(__file__).resolve().parents[1] / "conversion/baselines/m175"
        for name, cols in (("small", 2048), ("large", 16384)):
            for prefix in ("", "repeat_"):
                row = json.loads((folder / f"{prefix}{name}.jsonl").read_text())
                self.assertTrue(row["guards"] and row["bitwise_native"])
                self.assertEqual(row["free_before"], row["free_after"])
                self.assertEqual(row["columns"], cols)
                self.assertEqual(len(row["results"]), 7)
                for trial in row["results"]:
                    self.assertEqual(trial["native_w8"], trial["w8"])
                t = row["timings"][-1]["execute_us"]
                self.assertLess(t["native_w8"], t["project_w8"])
