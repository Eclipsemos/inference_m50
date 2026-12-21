"""Paired M50 benchmarks. Each backend gets a separate process and the same model."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter as clock


def memory():
    rows = Path("/proc/self/status").read_text().splitlines()
    return int(next(r.split()[1] for r in rows if r.startswith("VmRSS:")))


def probe(args):
    import numpy as np
    from chat import Chat, encode_prompt
    from check_runtime import audit_driver
    from engine import QwenEngine
    from houmo_gguf import HoumoGGUF
    from xh2_runtime import free_bytes

    name = os.environ["M50_RUNTIME"]
    before = free_bytes(args.device)
    start = clock()
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    engine = QwenEngine(model, args.device)
    load = clock() - start
    backend = engine.prefill.get_backend_name()
    if backend != {"driver": "Xh2Driver", "vendor": "Xh2HalBackend"}[name]:
        raise RuntimeError(backend)
    question = "请简要介绍太阳系的八颗行星。"
    prompts = [
        encode_prompt(chat.tokenizer, p)
        for p in (question, "太阳系包含行星、卫星和小行星。" * 32 + question)
    ]
    if not len(prompts[0]) < engine.chunk < len(prompts[1]):
        raise ValueError("Expected both single and multi-chunk prompts")

    def run(i, tokens, cache=False):
        ids = prompts[i]
        started = clock()
        out = engine.generate(ids, set(), tokens, cache=cache)
        first = next(out)
        tt = clock()
        result = [first, *out]
        end = clock()
        if len(result) != tokens:
            raise RuntimeError("Short generation")
        return dict(
            prompt=len(ids),
            tokens=tokens,
            cached=engine.stats.cached,
            ttft_ms=round((tt - started) * 1000, 3),
            tps=round((tokens - 1) / (end - tt), 3),
            total_ms=round((end - started) * 1000, 3),
            sha256=hashlib.sha256(
                np.asarray(result, dtype="<i4").tobytes()
            ).hexdigest(),
        )

    run(0, 8)
    run(1, 8)
    rows = [run(i % 2, args.tokens) for i in range(args.rounds * 2)]
    stress = []
    for j in range(args.stress):
        i = (j // 2) % 2
        row = run(i, 16, True)
        if row["cached"] != (len(prompts[i]) if j % 2 else 0):
            raise ValueError("Unexpected prefix cache behavior")
        stress.append(dict(row, rss_kib=memory(), free_bytes=free_bytes(args.device)))
    if name == "driver":
        devices = audit_driver()
        if f"xh2a_ipu{args.device}" not in devices:
            raise RuntimeError("Missing IPU")
    for seq in (rows, stress):
        for size in {r["prompt"] for r in seq}:
            if len({r["sha256"] for r in seq if r["prompt"] == size}) != 1:
                raise ValueError("Non-deterministic token sequence")
    return dict(
        backend=backend,
        model=args.model.name,
        device=args.device,
        cpu=sorted(os.sched_getaffinity(0)),
        python=platform.python_version(),
        numpy=np.__version__,
        load_s=round(load, 3),
        before=before,
        rows=rows,
        stress=stress,
    )


def summarize(runs):
    def signature(run):
        return [
            (row["prompt"], row["tokens"], row["cached"], row["sha256"])
            for row in run["rows"] + run["stress"]
        ]

    if any(signature(r) != signature(runs[0]) for r in runs[1:]):
        raise ValueError("Output or cache mismatch between runs")
    report = {}
    for name in ("Xh2HalBackend", "Xh2Driver"):
        group = [r for r in runs if r["backend"] == name]
        rows = [row for r in group for row in r["rows"]]
        if not rows:
            raise ValueError("Missing comparison")
        data = {}
        for prompt in sorted({r["prompt"] for r in rows}):
            workload = [r for r in rows if r["prompt"] == prompt]
            data[str(prompt)] = {
                key: round(statistics.median(r[key] for r in workload), 3)
                for key in ("ttft_ms", "tps", "total_ms")
            }
            data[str(prompt)]["max_ms"] = max(r["total_ms"] for r in workload)
        data["loads_s"] = [r["load_s"] for r in group]
        data["stress_requests"] = sum(len(r["stress"]) for r in group)
        data["stress_growth"] = [
            {
                key: r["stress"][-1][key] - r["stress"][3][key]
                for key in ("rss_kib", "free_bytes")
            }
            for r in group
        ]
        report[name] = data
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--stress", type=int, default=24)
    p.add_argument(
        "--abba", action="store_true", help="Reverse the order in a second pair"
    )
    p.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.tokens < 2 or args.rounds < 1 or args.stress < 8 or args.stress % 4:
        p.error(
            "Use at least two tokens, one round and a multiple of four stress requests >=8"
        )
    if args.probe:
        print(json.dumps(probe(args)))
        return
    from xh2_runtime import free_bytes

    runs = []
    order = ["vendor", "driver"]
    for backend in order + (order[::-1] if args.abba else []):
        print("Starting", args.model.name, backend, file=sys.stderr, flush=True)
        data = subprocess.check_output(
            [sys.executable, "-B", __file__, *sys.argv[1:], "--probe"],
            env=dict(os.environ, M50_RUNTIME=backend),
            text=True,
        )
        run = json.loads(data.strip().splitlines()[-1])
        run["after"] = free_bytes(args.device)
        runs.append(run)
        print(
            "Finished",
            backend,
            run["load_s"],
            run["after"] - run["before"],
            file=sys.stderr,
            flush=True,
        )
    print(json.dumps(dict(summary=summarize(runs), runs=runs), indent=2))


if __name__ == "__main__":
    main()
