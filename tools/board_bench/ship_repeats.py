"""Check that repeated board runs agree exactly, excluding timing."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def check(directory, output, repeats):
    result = {}
    if repeats < 1:
        raise ValueError("At least one run required")
    for name in ("coco-m50", "ship-m50"):
        times = []
        digests = []
        for n in range(1, repeats + 1):
            filename = name + (f"-{n}" if n > 1 else "") + ".jsonl"
            data = (directory / filename).read_bytes()
            rows = [json.loads(line) for line in data.splitlines()]
            if len(rows) != 687 or len({r["id"] for r in rows}) != 687:
                raise ValueError(f"Incomplete run {filename}")
            samples = []
            for r in rows:
                samples.append([r.pop("elapsed_ms"), *r.pop("stages")])
            sha = sha256(
                json.dumps(
                    rows, sort_keys=True, allow_nan=False, separators=(",", ":")
                ).encode()
            ).hexdigest()
            if n == 1:
                reference = sha
            elif sha != reference:
                raise ValueError(f"Image or prediction mismatch: {filename}")
            digests.append(sha256(data).hexdigest())
            times.append(samples)
        elapsed = np.asarray(times, dtype=float)[:, :, 0]
        if not np.all(np.isfinite(times)) or (elapsed <= 0).any():
            raise ValueError("Invalid timings")
        result[name] = dict(
            files_sha256=digests,
            predictions_and_inputs_sha256=reference,
            measurements=len(times) * len(rows),
            images_per_s=1000 / elapsed.mean(),
            mean_ms=elapsed.mean(),
            p50_ms=np.median(elapsed),
            p99_ms=np.percentile(elapsed, 99),
            p99_by_run_ms=np.percentile(elapsed, 99, axis=1).tolist(),
            fps_by_run=(1000 / elapsed.mean(axis=1)).tolist(),
            stages_mean_ms=dict(
                zip(
                    [
                        "decode",
                        "preprocess",
                        "input",
                        "run_sync",
                        "readback",
                        "postprocess",
                    ],
                    np.mean(times, axis=(0, 1))[1:],
                    strict=True,
                )
            ),
        )
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    check(args.directory, args.output, args.runs)
