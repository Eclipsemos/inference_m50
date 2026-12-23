"""Check every hart's private activation stripe, including the padded MLP tail."""

import struct
import unittest
from unittest.mock import patch

from conversion import qwen35_gate, qwen35_mlp, qwen35_te
from conversion.graph import _layout
from conversion.qwen35_rms import scale_pack
from conversion.trace_matmul import BASE, IO, PARAM, SCHED, walk
from conversion.xh2_link import _section
from inference.xh2_packet import parameters


class PackScratchTests(unittest.TestCase):
    def test_private_stripes(self):
        # Relocate the leaf scratch to a synthetic address so the trace reports
        # every access instead of handling it inside the simulated stack.
        scratch = 0x3000000
        workspace = 0x1400000000
        self.assertEqual(qwen35_te.PACK_SCRATCH, 0x1007E00 - 256)
        for module, fn, args, size, passes in (
            (qwen35_gate, qwen35_gate.gate_pack, ("swiglu",), 256, 1),
            (qwen35_gate, qwen35_gate.gate_pack, ("sigmoid_mul",), 256, 1),
            (qwen35_mlp, qwen35_mlp.mlp_pack, (), 256, 2),
            (qwen35_te, scale_pack, (), 128, 1),
        ):
            with patch.object(module, "PACK_SCRATCH", scratch):
                blob = fn.__wrapped__(*args)
            layout, words = _section(blob)
            shared = 128 if fn is scale_pack else 0
            self.assertEqual(layout["workspace"]["size"], shared)
            ports = sum(map(len, _layout(blob)))
            image = words.tobytes()
            segments = [
                (PARAM, parameters(SCHED, workspace, IO, ports)),
                (IO, struct.pack("<Q", 0x1100000000) * ports),
                (BASE, image),
            ]
            for hart in range(32):
                accesses = []

                def record(addr, n, write):
                    if scratch - 8192 <= addr < scratch + 8192:
                        accesses.append((addr - scratch, n, write))
                    if workspace <= addr < workspace + 8192:
                        self.assertLessEqual(addr + n, workspace + shared)
                    return 0

                list(walk(image, hart, segments, access=record))
                expected = [
                    (off, 8, write)
                    for write in (True, False)
                    for off in range(0, size, 8)
                ]
                self.assertEqual(accesses, expected * passes, (fn, args, hart))
