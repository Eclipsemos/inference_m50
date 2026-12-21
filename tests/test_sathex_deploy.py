"""Offline validation of deployment checks and matched Service workloads."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from deploy.sathex import verify


class SatHexDeployment(unittest.TestCase):
    def test_service_workloads(self):
        base = Path(__file__).resolve().parents[1] / "conversion" / "baselines" / "m49"
        for name in ("before", "after"):
            data = json.loads((base / (name + ".json")).read_text())
            self.assertEqual(len(data["runs"]), 16)
            self.assertGreater(data["output_tokens_per_s"], 0)
            for row in data["runs"]:
                self.assertEqual(
                    (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"]),
                    (21, 0, 64),
                )

    def inspect_pod(
        self, physical, fds, startup="Xh2Driver device=0 runtime=xh2_runtime"
    ):
        pod = {
            "metadata": {"uid": "test"},
            "spec": {"containers": [{"image": "new"}]},
            "status": {
                "podIP": "127.0.0.1",
                "containerStatuses": [
                    {"ready": True, "imageID": "sha256:example", "restartCount": 0}
                ],
            },
        }
        with (
            patch.object(verify, "get", return_value=pod),
            patch.object(
                verify,
                "kubectl",
                side_effect=[startup, json.dumps(dict(physical=physical, fds=fds))],
            ),
            patch.object(Path, "stat", autospec=True, side_effect=self.node),
        ):
            return verify.audit("m50-1", "new")

    @staticmethod
    def node(path):
        from types import SimpleNamespace

        numbers = {
            "/dev/xh2a_ipu1": 22,
            "/dev/xh2a_memory_allocator_device1_ddr": 17,
            "/dev/xh2a_memory_transfer_device1": 20,
        }
        return SimpleNamespace(st_rdev=numbers[path.as_posix()])

    def test_physical_device_numbers(self):
        fds = {
            "/dev/xh2a_ipu0": 22,
            "/dev/xh2a_memory_allocator_device0_ddr": 17,
            "/dev/xh2a_memory_transfer_device0": 20,
        }
        self.assertEqual(self.inspect_pod(1, fds)["physical"], 1)
        fds["/dev/xh2a_ipu0"] = 6
        with self.assertRaisesRegex(RuntimeError, "Physical card mismatch"):
            self.inspect_pod(1, fds)

    def test_vendor_startup(self):
        with self.assertRaisesRegex(RuntimeError, "Missing driver"):
            self.inspect_pod(1, {}, "Xh2HalBackend device=0")
