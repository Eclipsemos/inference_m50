"""Schedule independent Qwen projections in bounded bursts and tile the delta update."""

from .block import Step
from .graph import _layout, plan, Program
from . import qwen35_kernels as kernels
from . import qwen35_te as te
from .qwen35 import parallel_attention


def _product(step):
    return ".te" in step.outputs[0] or ".ct" in step.outputs[0]


def clusters(steps, constants):
    """Move only pure products to the first use of an already packed activation."""
    emitted = set()
    ready = set()
    for i, step in enumerate(steps):
        if i in emitted:
            continue
        yield step
        ready.update(step.outputs)
        if not _product(step):
            continue
        emitted.add(i)
        count = 1
        for j in range(i + 1, len(steps)):
            other = steps[j]
            if not _product(other):
                continue
            if other.inputs[0] not in ready or other.inputs[1] not in constants:
                break
            yield other
            emitted.add(j)
            count += 1
            if count == 8:
                break


def early_joins(steps):
    """Consume small vocabulary shards before they pin more physical TE slots."""
    steps = list(steps)
    joins = [s for s in steps if s.outputs[0].startswith("logits.join")]
    if len(joins) < 3:
        yield from steps
        return
    ready = set()
    pending = joins.copy()
    for s in steps:
        if s.outputs[0].startswith("logits.join"):
            continue
        yield s
        ready.update(s.outputs)
        if s.outputs[0].startswith("logits.y"):
            for j in pending.copy():
                if ready.issuperset(j.inputs):
                    yield j
                    ready.update(j.outputs)
                    pending.remove(j)
    if pending:
        raise ValueError("Unresolved vocabulary shards")


def schedule(programs):
    p = parallel_attention(programs)[0]
    replacements = {
        kernels.recurrent(unroll=8): kernels.recurrent(unroll=8, block=4),
        kernels.split_gate(): kernels.split_gate(threaded=True),
        **{
            kernels.partial_rope(h): kernels.partial_rope(h, threaded=True)
            for h in (2, 8)
        },
    }
    steps = []
    changed = 0
    # Compact packing writes a different set of stripes. A mixed graph must
    # continue to overwrite all stripes, even across successive token calls.
    sparse = not any(".ct" in s.outputs[0] for s in p.steps)
    for s in p.steps:
        data = replacements.get(s.data, s.data)
        if data != s.data:
            changed += 1
        if sparse and _layout(data)[1][0][0] == "te_padded":
            k = _layout(data)[0][0][1].shape[-1]
            start = int(s.outputs[0].rsplit(".a", 1)[1])
            if data != te.pack(k, start):
                raise ValueError("Unknown activation layout")
            data = te.pack(k, start, sparse_write=True)
        steps.append(Step(data, s.inputs, s.outputs))
    if changed != 36:
        raise ValueError("Expected 18 recurrences and six Q/K/gate groups")
    steps = list(early_joins(clusters(steps, p.constants)))
    new = plan(steps, p.constants, p.outputs)
    if new["arena_bytes"] > p.plan["arena_bytes"]:
        isolated = plan(steps, p.constants, p.outputs, separate_tiles=True)
        if isolated["arena_bytes"] < new["arena_bytes"]:
            new = isolated
    for key in ("feeds", "cache", "constant_bytes", "cache_bytes", "steps"):
        if p.plan[key] != new[key]:
            raise ValueError("Invalid reschedule")
    return {0: Program(steps, p.constants, p.outputs, new, p.blocks)}
