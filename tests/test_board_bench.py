"""Regression checks for the SatHex comparison, no device or model required."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("cv2"), "OpenCV is optional")
class BoardMetrics(unittest.TestCase):
    def test_deadline_and_unsent(self):
        from tools.board_bench.online import summarize

        rows = [
            ("ok", 33, [1] * 7),
            ("ok", 34, [2] * 7),
            ("timeout", 1001, None),
            ("error", 1, None),
        ]
        m = summarize(rows, 3, 2)
        self.assertEqual((m["unsent"], m["submitted"], m["completed"]), (2, 4, 2))
        self.assertEqual(m["failed"], 0.5)
        self.assertEqual(m["within_33_ms"], 1)
        self.assertEqual(m["group_p50_ms"], [1.5, 1.5, 4.5, 3, 23, 33.5])
        self.assertEqual(m["effective_rps"], 0.5)
        self.assertAlmostEqual(m["p99_ms"], 33.99)
        self.assertNotIn("p99_ms", summarize(rows[2:], 3, 2))

    def test_clipped_and_full_detection(self):
        from tools.board_bench.coco import post

        scores = np.zeros((1, 80, 8400), np.float32)
        distances = np.zeros((1, 4, 8400), np.float32)
        full = np.zeros((1, 84, 8400), np.float32)
        for i, cls in [(810, 1), (811, 1), (812, 2)]:
            scores[0, cls, i] = 0.75
            dx = i - 810
            distances[0, :, i] = [2 + dx, 3, 4 - dx, 5]
            full[0, :, i][:4] = [92, 92, 48, 64]
            full[0, cls + 4, i] = 0.75
        meta = (2, 0, 40, 640, 560, 320, 280)
        det = post([scores, distances], meta, 0.001, 0.7)
        self.assertEqual(len(det), 2)
        self.assertEqual(det, post([full], meta, 0.001, 0.7))
        self.assertEqual(det[0]["bbox"], [34, 10, 24, 32])
        self.assertEqual(post([full], meta, 0.9, 0.7), [])

    def test_concurrent_check_matches_by_image_and_ignores_timing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from threading import current_thread, main_thread

        from tools.board_bench.verify_http import compare

        with TemporaryDirectory() as tmp:
            paths = [Path(tmp, f"{i}.jpg") for i in range(5)]
            for i, path in enumerate(paths):
                path.write_bytes(bytes([i]))

            def detect(data):
                return {"items": [{"cls": data[0]}], "ms": [current_thread().name]}

            self.assertEqual(compare(paths, detect)["mismatch"], [])

            def mix_up(data):
                if current_thread() != main_thread() and data[0] == 3:
                    return detect(bytes([2]))
                return detect(data)

            self.assertEqual(compare(paths, mix_up)["mismatch"], ["3.jpg"])

    def test_device_accounting(self):
        from unittest.mock import patch
        from tools.board_bench.online import test as load_test

        response = {"device": 1, "items": [], "ms": [0] * 7}
        devices = []
        with patch("tools.board_bench.online.client", return_value=response):
            stats = load_test(
                0, [b"jpeg"], 1, 1, lambda row: devices.append(row["device"])
            )
        self.assertEqual(devices, [1])
        self.assertEqual(stats["completed"], 1)


class FabricTests(unittest.TestCase):
    def test_overlap_uses_shared_interval(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from tools.board_bench.fabric import measure, host

        with patch("tools.board_bench.fabric.os.sched_setaffinity", create=True):
            with ThreadPoolExecutor(2) as pool:
                row = measure(
                    pool, "host", 1024, [host(0, 4, 1024), host(1, 6, 1024)], 0.01
                )
        self.assertEqual(len(row["workers"]), 2)
        self.assertEqual(row["seconds"], max(w["end"] for w in row["workers"]))
        amount = sum(w["count"] for w in row["workers"]) * 1024
        self.assertAlmostEqual(row["gbps"], amount / row["seconds"] / 1e9)
