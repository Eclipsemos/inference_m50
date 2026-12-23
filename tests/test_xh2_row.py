"""Regression against the two measured W8A16 hardware command streams."""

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
        for width, digest in (
            (2048, "fc325299aa38c5e962b62773a2aee68625058c35bc668fb3db49a69bd6309dac"),
            (16384, "c0bc02c542288ba2e480906f6246baf33c301ac528e316e0e66ae11b4459b893"),
        ):
            data = product(width)
            self.assertEqual(offsets(width)[-1], 1041 * width)
            for image, segments in (
                (_section(data)[1].tobytes(), streams(width, RELOCATED)[1]),
                (link([data], indexed=True), indexed),
            ):
                result = sha256()
                for hart in range(32):
                    for row in commands(image, segments, hart):
                        result.update(struct.pack("<IQQ", *row))
                self.assertEqual(result.hexdigest(), digest)

    def test_invalid(self):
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
