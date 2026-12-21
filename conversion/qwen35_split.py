"""Two-card layer pipeline for one Qwen text sequence."""

from time import perf_counter
import numpy as np

from .compile_graph import Session
from .graph import Program, plan
from .qwen35 import TextModel, VOCAB


def split(programs, boundary=12):
    if type(boundary) is not int or not 1 <= boundary < 24:
        raise ValueError("Expected a split after 1..23 layers")
    p = programs[0]
    edge = f"layers.{boundary - 1}.y"
    ends = [i + 1 for i, s in enumerate(p.steps) if s.outputs == (edge,)]
    if len(ends) != 1:
        raise ValueError("Missing layer boundary")
    stop = ends[0]
    parts = []
    for steps, outputs in ((p.steps[:stop], (edge,)), (p.steps[stop:], p.outputs)):
        keys = {k for s in steps for k in s.inputs}
        weights = {k: p.constants[k] for k in p.constants.keys() & keys}
        allocation = plan(
            steps, weights, outputs, separate_tiles=p.plan.get("separate_tiles", False)
        )
        parts.append(Program(steps, weights, outputs, allocation, {}))
    left, right = parts
    if (
        set(left.plan["feeds"]) - {"token", "phase", "position"}
        or set(right.plan["feeds"]) - {"phase", "position"} != {edge}
        or set(left.plan["cache"]) & set(right.plan["cache"])
        or sorted(left.plan["cache"] + right.plan["cache"]) != p.plan["cache"]
    ):
        raise ValueError("Invalid split feeds or persistent state")
    return edge, left, right


class SplitModel:
    """Serial layer partition with one FP32 host relay per forward."""

    generate = TextModel.generate

    def __init__(self, programs, devices=(0, 1), boundary=12):
        if len(devices) != 2 or len(set(devices)) != 2:
            raise ValueError("Expected two distinct devices")
        edge, left, right = split(programs, boundary)
        self.edge = edge
        self.parts = (left, right)
        self.sessions = [
            Session({0: p}, d) for p, d in zip(self.parts, devices, strict=True)
        ]
        self.pipes = [
            s._bind(p) for p, s in zip(self.parts, self.sessions, strict=True)
        ]
        self.capacity = TextModel(programs, devices[0]).capacity
        self.tail = len(right.steps) - next(
            i for i, s in enumerate(right.steps) if s.outputs == ("final",)
        )
        self.position = 0
        self.timings = []

    def reset(self):
        for s in self.sessions:
            s.reset()
        self.position = 0

    def prefill(self, ids):
        if self.position + len(ids) > self.capacity or any(
            type(t) is not int or not 0 <= t < VOCAB for t in ids
        ):
            raise ValueError("Invalid prefill")
        for t in ids:
            self.forward(t, logits=False)

    def forward(self, token, *, logits=True):
        if (
            type(token) is not int
            or not 0 <= token < VOCAB
            or self.position >= self.capacity
        ):
            raise ValueError("Invalid token or context exhausted")
        left, right = self.pipes
        feeds = TextModel._feeds(token, self.position)
        start = perf_counter()
        left.run({k: feeds[k] for k in left.feeds}, group_size=8)
        a = perf_counter()
        hidden = left.read(self.edge)
        if not np.isfinite(hidden).all():
            raise ValueError("Invalid layer output")
        feeds[self.edge] = hidden
        b = perf_counter()
        right.run(
            {k: feeds[k] for k in right.feeds},
            skip_tail=0 if logits else self.tail,
            group_size=8,
        )
        result = right.read("logits")[0] if logits else None
        self.timings.append(
            dict(
                position=self.position,
                bytes=hidden.nbytes,
                first=a - start,
                relay_read=b - a,
                second=perf_counter() - b,
            )
        )
        self.position += 1
        return result
