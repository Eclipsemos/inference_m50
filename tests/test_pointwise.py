import hashlib
import json
from pathlib import Path
import unittest

from conversion.pointwise import build_pointwise, BINARY, UNARY
from inference.hmm import _Reader, _graph


def verify_records(test, stage, blobs, limit):
    path = (
        Path(__file__).resolve().parents[1]
        / f"conversion/baselines/m{stage}/sathex.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    test.assertEqual([row["device"] for row in rows], [0, 1])
    for row in rows:
        test.assertEqual(row["free_before"], row["free_after"])
        for result, blob in zip(row["results"], blobs, strict=True):
            test.assertEqual(result["hmm"], hashlib.sha256(blob).hexdigest())
            test.assertLessEqual(max(result["max_error"].values()), limit)


class Pointwise(unittest.TestCase):
    def test_board(self):
        verify_records(
            self, 56, [build_pointwise(op, (2053,)) for op in BINARY + UNARY], 4e-6
        )

    def test_shape(self):
        for op in BINARY + UNARY:
            data = build_pointwise(op, (3, 7, 9))
            graph = _graph(_Reader(data, 0, len(data)))
            self.assertEqual(len(graph["input"]), 2 if op in BINARY else 1)
            self.assertEqual(graph["output"][0]["shape"], [3, 7, 9])
            self.assertEqual(
                graph["mem_usage"]["inout"], [756] * (3 if op in BINARY else 2)
            )

    def test_invalid(self):
        for op, shape in [
            ("missing", (2,)),
            ("add", (0,)),
            ("sub", ()),
            ("mul", (-1,)),
        ]:
            with self.assertRaises(ValueError):
                build_pointwise(op, shape)
