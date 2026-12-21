"""Offline cache layout and device binding checks without TCIM."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from inference.runtime_plan import bind_pair, layout


def graph():
    inputs = [
        dict(
            name=f"model_layers_0_{key}cache_input",
            dtype="INT8",
            shape=[1, 1, 16, 16],
            stride=[256, 256, 16, 1],
            block_layout=[1, 1, 1, 1],
        )
        for key in ("v", "k")
    ]
    return dict(
        input=inputs,
        mem_usage=dict(weights=4096, inout=[384, 256, 32], total=5000, workspace=[128]),
    )


class CachePlan(unittest.TestCase):
    def test_serial_workspace(self):
        for first, second in [(64, 128), (128, 64), (0, 128), (0, 0)]:
            pre, dec = graph(), graph()
            pre["mem_usage"]["workspace"] = [first]
            dec["mem_usage"]["workspace"] = [second]
            plan = layout(pre, dec, 4096)
            self.assertEqual(plan["shared_workspace_bytes"], max(first, second))
            self.assertEqual(
                plan["serial_pair_bytes"], plan["pair_bytes"] - min(first, second)
            )

    def test_padding_and_shared_accounting(self):
        pre = graph()
        dec = graph()
        lane = dict(dec["input"][0], name="model_layers_0_vcache_input_batch1")
        dec["input"].append(lane)
        dec["mem_usage"]["inout"].insert(2, 384)
        dec["mem_usage"]["total"] += 384
        plan = layout(pre, dec, 4096)
        self.assertEqual(plan["extra_decoder_caches"], 1)
        self.assertEqual(plan["kv_bytes"], 640)
        self.assertEqual(plan["arena_bytes"], 768)
        self.assertEqual([s["offset"] for s in plan["slots"].values()], [0, 512])
        self.assertEqual(plan["pair_bytes"], 10384 - 4096 - 2 * 640 + 768)

    def test_layout_rejected(self):
        for field in ("name", "dtype", "shape", "stride", "block_layout"):
            with self.subTest(field=field):
                dec = graph()
                dec["input"][0][field] = "model_layers_bad" if field == "name" else [1]
                with self.assertRaises(ValueError):
                    layout(graph(), dec, 4096)
        dec = graph()
        dec["mem_usage"]["inout"][0] += 1
        with self.assertRaisesRegex(ValueError, "layout"):
            layout(graph(), dec, 4096)
        with self.assertRaisesRegex(ValueError, "weight"):
            layout(graph(), graph(), 4097)

    def test_duplicate(self):
        pre = graph()
        pre["input"][0] = copy.deepcopy(pre["input"][1])
        with self.assertRaisesRegex(ValueError, "Invalid cache"):
            layout(pre, graph(), 0)

    def test_bind_lifetime_and_device(self):
        pre, dec, rt = Mock(), Mock(), Mock()
        plan = layout(graph(), graph(), 4096)
        for module in (pre, dec):
            module.get_input_info.return_value = SimpleNamespace(
                shape=[1, 1, 16, 16],
                stride=[256, 256, 16, 1],
                dtype=np.int8,
                mem_size=256,
            )
        dec.get_input_info.return_value.mem_size = 400
        with self.assertRaisesRegex(ValueError, "Runtime cache"):
            bind_pair(rt, 1, plan, pre, dec)
        rt.Buffer.allocate.assert_not_called()
        dec.get_input_info.return_value.mem_size = 256
        rt.Buffer.allocate.return_value.tensor.side_effect = [object(), object()]
        bind_pair(rt, 1, plan, pre, dec)
        rt.Buffer.allocate.assert_called_once_with(768, 1)
        rt.Stream.assert_called_once_with(True)
        for module in (pre, dec):
            module.set_stream.assert_called_once_with(rt.Stream.return_value)
            self.assertEqual(module.bind_cache.call_count, 2)
        self.assertEqual(pre.bind_cache.call_args_list, dec.bind_cache.call_args_list)
        self.assertIsNot(
            pre.bind_cache.call_args_list[0].args[1],
            pre.bind_cache.call_args_list[1].args[1],
        )
