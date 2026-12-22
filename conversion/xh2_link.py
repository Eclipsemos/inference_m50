"""Link independently generated, position-relative Qwen kernels at bind time."""

import struct

import numpy as np

from inference import xh2_runtime as rt
from inference.hmm import _Reader
from inference.hmm_execution import describe
from inference.xh2_te_codegen import Instruction, _emit, _jump
from inference.xh2_vector import _branch, IO_OFFSET
from .qwen35_kernels import Kernel, parallel, tensor

_EXIT = 0xFC000073
_PROLOGUE = (
    _emit(Instruction("csrrs", 5, 0, None, 0xCF3)),
    _emit(Instruction("srli", 5, 5, None, 24)),
    _emit(Instruction("ld", 6, 5, None, IO_OFFSET)),
)
_SINGLE = {
    "qwen35_select",
    "qwen35_embedding",
    "split_ab",
    "pointwise_sigmoid",
    "qwen35_decay",
}
_PARALLEL = {
    "qwen35_parallel_rms",
    "qwen35_sum",
    "qwen35_scale",
    "qwen35_te_pack",
    "m64_te_rows_2048",
    "qwen35_te_reduce_join",
    "qwen35_te_reduce",
    "qwen35_bf16_projection",
    "qwen35_controls",
    "qwen35_conv_silu",
    "qwen35_qkv_norm",
    "qwen35_delta_four",
    "qwen35_delta_pairs",
    "qwen35_history",
    "qwen35_top",
    "qwen35_rms_pairs",
    "parallel_swiglu",
    "qwen35_te_swiglu",
    "parallel_gate_split",
    "parallel_rope",
    "qwen35_parallel_gqa",
    "qwen35_gqa_scores",
    "qwen35_gqa_values",
    "parallel_sigmoid_mul",
    "qwen35_te_join",
}


def _section(data):
    layout = describe(_Reader(data, 0, len(data)), True)
    k = layout["kernel"]
    start = k["file_offset"] + k["section_offset"]
    return layout, np.frombuffer(data, "<u4", k["section_bytes"] // 4, start)


def _promote(w):
    # A single-core entry masks four hart bits. On two cores only hart zero
    # may run its body, and all 32 harts must reach the parallel epilogue.
    if tuple(w[:3]) != (0xCF2022F3, 0xF2F293, _branch(5, 0, 4 * (len(w) - 4))) or tuple(
        w[-2:]
    ) != (0xFD000073, _EXIT):
        raise ValueError("Unsupported single-core entry")
    c = Kernel([tensor("x", (1,))], [tensor("y", (1,))])
    c.words = [
        *w[3:6],
        w[0],
        _emit(Instruction("andi", 5, 5, None, 31)),
        _branch(5, 0, 4 * (len(w) - 7)),
        *w[6:-2],
    ]
    return _section(parallel(c, "linked_single"))[1]


def _relocate(data, more):
    layout, w = _section(data)
    kind = layout["name"], layout["core_num"]
    if kind[0] in _SINGLE and kind[1] == 1:
        w = _promote(w)
    elif kind[0] not in _PARALLEL or kind[1] != 2:
        raise ValueError(f"Unsupported linked kernel {kind}")
    exits = np.flatnonzero(w == _EXIT)
    if (
        layout["weight_count"]
        or tuple(w[:3]) != _PROLOGUE
        or len(exits) != 32
        or np.any(w[exits - 1] != 0xFD000073)
    ):
        raise ValueError("Unexpected Qwen entry or termination")
    # Only the entry grows. AUIPC references into each kernel's own constant
    # pool stay valid, including when the previous body ends on a half word.
    if more:
        w = w.copy()
        target = (w.nbytes + 7) & ~7
        for i in exits.tolist():
            w[i] = _jump(target - 4 * i)
    return w.tobytes()


def link(blobs):
    """Insert one extra table lookup after each IO load. Preserve 8-byte alignment."""
    if not 1 <= len(blobs) <= 4096:
        raise ValueError("Invalid linked sequence length")
    parts = []
    cache = {}
    for i, data in enumerate(blobs):
        key = (data, i + 1 < len(blobs))
        if key not in cache:
            cache[key] = _relocate(*key)
        body = cache[key]
        offset = 8 * i
        hi = (offset + 2048) & ~4095
        parts.extend(
            [
                body[:12],
                struct.pack(
                    "<4I",
                    _emit(Instruction("lui", 31, imm=hi)),
                    _emit(Instruction("add", 6, 6, 31)),
                    _emit(Instruction("ld", 6, 6, None, offset - hi)),
                    0x13,
                ),
                body[12:],
                bytes(-len(body) % 8),
            ]
        )
    return b"".join(parts)


class Linked:
    """Synchronous launch for a fixed graph. Reject stale addresses before execution."""

    def __init__(self, blobs, modules):
        if not modules or len(blobs) != len(modules):
            raise ValueError("Mismatched linked modules")
        first = modules[0]
        self.device = first.device
        self.workspace = first.manager.workspace
        self.bindings = []
        for mod in modules:
            if mod.manager is not first.manager or mod.weight_count:
                raise ValueError("Expected shared device and workspace")
            mod.sync()
            mod._prepare()
            self.bindings.append((mod, mod.io))
        code = rt._upload(self.device, link(blobs))
        self.io = rt._table(self.device, [io for mod, io in self.bindings])
        packet = rt.parameters(
            first.sched.ipu,
            self.workspace.ipu if self.workspace else 0,
            self.io.ipu,
            len(modules),
            0,
            0,
        )
        self.launch = rt.driver.Launch(code, packet, 2, 8_000_000)

    def run(self):
        for mod, io in self.bindings:
            mod.sync()
            if mod.io is not io or mod.manager.workspace is not self.workspace:
                raise ValueError("Linked Qwen bindings changed")
        self.device.submit_prepared([self.launch])
