"""Check duplicated scaled-linear MLP rows and compare aligned FP16 words."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def _bits(outputs):
    if len(outputs) != 4:
        raise ValueError("Expected four MLP packing outputs")
    for t in outputs:
        if t.dtype != np.float16 or t.shape != (1, 4, 2048):
            raise ValueError("Expected a physical four-row FP16 tile")
        yield t.view(np.uint16).reshape(-1)


def copies(outputs):
    """Return the first eight differing FP16 bit patterns per affected tile."""
    for i, bits in enumerate(_bits(outputs)):
        rows = bits.reshape(4, 2, 1024)[:2]
        a, b = (rows[:, j].reshape(-1) for j in range(2))
        diff = np.flatnonzero(a != b)
        if len(diff):
            indices = diff[:8]
            yield [
                i,
                len(diff),
                indices.tolist(),
                a[indices].tolist(),
                b[indices].tolist(),
            ]


def differences(reference, candidate):
    """Output indices 0..3 are the projections, 4..7 the packed tiles."""
    for i, (a, b) in enumerate(zip(_bits(reference), _bits(candidate), strict=True)):
        diff = np.flatnonzero(a != b)
        if len(diff):
            indices = diff[:8]
            yield [
                4 + i,
                len(diff),
                indices.tolist(),
                a[indices].tolist(),
                b[indices].tolist(),
            ]


def _exchange(rows):
    # Equal positions are absent. Require all the differing lanes to be
    # present and the same lane offsets to be exchanged in both directions.
    words = defaultdict(dict)
    for i, count, indices, left, right in rows:
        if not 4 <= i < 8 or count != len(indices):
            return None
        for pos, a, b in zip(indices, left, right, strict=True):
            word, lane = divmod(pos, 4)
            key = (i - 4, word * 8)
            if not 0 <= pos < 8192 or lane in words[key] or a == b:
                raise ValueError("Invalid packed word difference")
            words[key][lane] = (a, b)
    if len(words) == 2:
        a, b = sorted(words)
        if len(words[a]) == 4 and words[a] == {
            j: (y, x) for j, (x, y) in words[b].items()
        }:
            return [a, b]
    return None


def audit(report):
    """Classify paired runs. A clean mirror alone does not prove accuracy."""
    left, right = report["times"]
    if not left or len(left) != len(right) or report["guards"] is not True:
        raise ValueError("Expected complete guarded runs")
    grouped = defaultdict(list)
    mirrors = defaultdict(set)
    for r, i, count, indices, a, b in report["differences"]:
        if not 0 <= r < len(left) or not count:
            raise ValueError("Invalid difference record")
        grouped[r].append((i, count, indices, a, b))
    for r, mode, i, count, *_ in report["copies"]:
        if not 0 <= r < len(left) or mode not in (0, 1) or not 0 <= i < 4 or not count:
            raise ValueError("Invalid mirror record")
        mirrors[r].add(mode)
    failures = [
        dict(
            round=r,
            inconsistent_copies=sorted(mirrors[r]),
            exchanged_words=_exchange(grouped[r]),
        )
        for r in sorted(grouped.keys() | mirrors.keys())
    ]
    return dict(rounds=len(left), failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = audit(json.loads(parser.parse_args().trace.read_text(encoding="utf8")))
    print(json.dumps(result, indent=2))
    if result["failures"]:
        raise SystemExit(1)
