from pathlib import Path
import unittest
import json


class Profile(unittest.TestCase):
    def test_dispatch(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m72/sathex.jsonl"
        )
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(sum(r["counts"].values()), 1152)
            self.assertEqual(
                [
                    r["counts"][k]
                    for k in ("tower_te", "head_te", "attention", "recurrent")
                ],
                [336, 122, 6, 18],
            )
            self.assertEqual([s["submissions"] for s in r["runs"]], [1152, 400])
            for run in r["runs"]:
                self.assertEqual(run["samples"][-1]["top"], 11751)
                for s, ref in zip(
                    run["samples"], rows[0]["runs"][0]["samples"], strict=True
                ):
                    self.assertEqual(s["sha256"], ref["sha256"])
                    self.assertGreaterEqual(
                        s["total"], s["read"] + s["feed"] + sum(s["groups"].values())
                    )
                    self.assertGreater(min(s["groups"].values()), 0)
