"""ShipRS benchmark checks using synthetic annotations and output tensors."""

from importlib.util import find_spec
import unittest

import numpy as np


class ShipTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("cv2"), "OpenCV is optional")
    def test_ship_decoding(self):
        from tools.board_bench.ship import ship_boxes, clipped_boxes

        meta = (1, 0, 0, 640, 640, 640, 640)
        scores = np.zeros((1, 2, 8400), np.float32)
        distances = np.zeros((1, 4, 8400), np.float32)
        full = np.zeros((1, 6, 8400), np.float32)
        for i, cls in [(810, 0), (811, 1)]:
            scores[0, cls, i] = full[0, 4 + cls, i] = 0.75
            distances[0, :, i] = [2 + i - 810, 3, 4 - (i - 810), 5]
            full[0, :4, i] = [92, 92, 48, 64]
        out = ship_boxes(full, meta)
        self.assertEqual([b["cls"] for b in out], [0, 1])
        self.assertEqual(out, clipped_boxes([distances, scores], meta, 0.001, 0.7))
        with self.assertRaises(ValueError):
            clipped_boxes([scores], meta, 0.001, 0.7)

    @unittest.skipUnless(find_spec("pycocotools"), "COCO tools optional")
    def test_missing_dock_counts_against_macro(self):
        from pycocotools.coco import COCO
        from tools.board_bench.ship_eval import metrics, validate, summarize

        gt = COCO()
        bbox = [10, 20, 100, 100]
        gt.dataset = dict(
            info={},
            images=[dict(id=1, file_name="test.bmp")],
            categories=[dict(id=1, name="Ship"), dict(id=2, name="DOCK")],
            annotations=[
                dict(id=i, category_id=i, image_id=1, area=10000, iscrowd=0, bbox=bbox)
                for i in [1, 2]
            ],
        )
        gt.createIndex()
        rows = [
            dict(
                id=1,
                file="test.bmp",
                sha256="ab" * 32,
                elapsed_ms=40,
                stages=None,
                items=[dict(cls=0, score=0.5, bbox=bbox)],
            )
        ]
        result = metrics(gt, rows, 0.001)
        self.assertEqual(result["both"]["ap"], 50)
        self.assertEqual(result["ship"]["ap"], 100)
        self.assertEqual(result["ship_iou50"]["matched"], 1)
        self.assertEqual(result["ship_iou50"]["recall"], 100)
        self.assertEqual(metrics(gt, rows, 0.5)["ship"]["ap"], 0)
        self.assertEqual(summarize(rows)["images_per_s"], 25)
        validate(rows, gt.dataset["images"])
        for invalid in [[], [dict(rows[0], file="wrong.bmp")]]:
            with self.assertRaises(ValueError):
                validate(invalid, gt.dataset["images"])

    @unittest.skipUnless(find_spec("cv2"), "OpenCV optional")
    def test_tiles_and_edges(self):
        from tools.board_bench.ship_tiles import windows, small_ship, merge

        win = list(windows(100, 100))
        self.assertEqual(win[-1], (40, 40, 60, 60))
        box = dict(cls=0, bbox=[5, 6, 10, 12], score=0.8)
        restored = small_ship(box, win[-1], (100, 100))
        self.assertEqual(restored["bbox"], [45, 46, 10, 12])
        edge = dict(box, bbox=[0, 0, 5, 5])
        self.assertIsNone(small_ship(edge, win[-1], (100, 100)))
        self.assertEqual(small_ship(edge, win[0], (100, 100)), edge)
        self.assertEqual(merge([restored], [restored]), [restored])
        self.assertIsNone(small_ship(dict(box, cls=1), win[0], (100, 100)))

    @unittest.skipUnless(find_spec("cv2"), "OpenCV optional")
    def test_preserve_whole_ship(self):
        from tools.board_bench.ship_tiles import preserve

        large = dict(cls=0, bbox=[0, 0, 100, 100], score=0.7)
        fragment = dict(cls=0, bbox=[20, 20, 10, 10], score=0.9)
        separate = dict(cls=0, bbox=[125, 20, 10, 10], score=0.6)
        self.assertEqual(preserve([large], [fragment, separate]), [large, separate])

    @unittest.skipUnless(find_spec("pycocotools"), "COCO optional")
    def test_recall_area_boundaries(self):
        from types import SimpleNamespace
        from tools.board_bench.ship_recall import groups

        gt = SimpleNamespace(
            dataset={
                "annotations": [
                    dict(id=i, category_id=1, area=a)
                    for i, a in enumerate([100, 1024, 9216], 1)
                ]
            }
        )
        counts = groups(gt, {1, 3})
        self.assertEqual([v["matched"] for v in counts.values()], [1, 0, 1])
