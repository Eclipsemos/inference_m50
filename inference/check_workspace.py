"""Observe serial TCIM workspace reuse with an opt-in native diagnostic build."""

import argparse
import gc
import json
from pathlib import Path

from hmm import inspect_model
from m50_runtime import get_runtime


def check_pair(snapshot, sizes, device, shared):
    rows = [snapshot[key] for key in ("prefill", "decoder")]
    expected = [max(sizes)] * 2 if shared else sizes
    for row, size in zip(rows, expected, strict=True):
        if row != [dict(size=size, device=device, has_data=True)]:
            raise ValueError(
                f"Expected {size} workspace bytes on device {device}, got {row}"
            )
    if snapshot.get("same_base") is not shared:
        raise ValueError("Unexpected workspace sharing")


def workspace_size(graph):
    if "mem_usage" not in graph or len(graph["mem_usage"]["workspace"]) != 1:
        raise ValueError("Expected a single HMM0 workspace")
    size = graph["mem_usage"]["workspace"][0]
    if size <= 0:
        raise ValueError("The probe requires a nonempty workspace")
    return size


def verify_matmul(module, n):
    import numpy as np

    # Nonzero deterministic pattern so an untouched destination cannot pass.
    values = (
        np.random.default_rng(42)
        .integers(-1, 2, (1, n, n), dtype=np.int8)
        .astype(np.float16)
    )
    module.set_input("a", np.eye(n, dtype=np.float16)[None])
    module.set_input("b", values)
    module.run(sync=True)
    actual = module.get_output("y").numpy()
    if not np.array_equal(actual, values):
        raise ValueError(f"MatMul {n} identity check failed")


def matrix(rt, paths, device, shared):
    # Independent, complete MatMul files avoid any cross-graph weight references.
    graphs = [inspect_model(path) for path in paths]
    if any(
        "mem_usage" not in g
        or g["mem_usage"]["weights"]
        or g["info"]["name"] not in ("matmul_2048", "matmul_4096")
        for g in graphs
    ):
        raise ValueError("Expected two standalone weight-free MatMul graphs")
    sizes = [workspace_size(g) for g in graphs]
    dims = [int(g["info"]["name"].split("_")[-1]) for g in graphs]
    if dims[0] == dims[1]:
        raise ValueError("Supply one 2048 and one 4096 graph")
    manager = rt.WeightManager(rt.DevManager([device])) if shared else device

    def load(path):
        return rt.load(str(path), rt.Option(manager))

    a = load(paths[0])
    verify_matmul(a, dims[0])
    before = rt.workspace_snapshot(a, a)["prefill"]
    b = load(paths[1])
    both = rt.workspace_snapshot(a, b)
    check_pair(both, sizes, device, shared)
    verify_matmul(b, dims[1])
    verify_matmul(a, dims[0])
    del b
    gc.collect()
    verify_matmul(a, dims[0])
    after = rt.workspace_snapshot(a, a)["prefill"]
    if (
        before != [dict(size=sizes[0], device=device, has_data=True)]
        or after != both["prefill"]
    ):
        raise ValueError(
            "Unexpected first module workspace before load or after release"
        )
    return dict(
        declared=sizes,
        shared_manager=shared,
        before=before,
        both=both,
        after=after,
        verified_runs=4,
    )


def model_pair(rt, path, device, managed):
    from chat import Chat, encode_prompt
    from engine import QwenEngine
    from houmo_gguf import HoumoGGUF
    import hashlib
    import numpy as np

    model = HoumoGGUF(path)
    ids = encode_prompt(Chat(model).tokenizer, "请简要介绍太阳系的八颗行星。")
    graphs = [inspect_model(path, k + ".hmm") for k in ("prefill", "decoder")]
    sizes = [workspace_size(g) for g in graphs]
    engine = QwenEngine(model, device, managed_kv=managed, mtp=False)
    if engine.block != 1:
        raise ValueError("Expected single-token decode")
    for module, g in zip((engine.prefill, engine.decode), graphs, strict=True):
        if module.get_core_num() != g["info"]["core_num"]:
            raise ValueError("Runtime core count mismatch")
        for side in ("input", "output"):
            count = getattr(module, f"get_num_{side}s")()
            names = [getattr(module, f"get_{side}_name")(i) for i in range(count)]
            if names != [t["name"] for t in g[side]]:
                raise ValueError(f"Runtime {side} order differs")

    def snapshot():
        current = rt.workspace_snapshot(engine.prefill, engine.decode)
        check_pair(current, sizes, device, True)
        return current

    result = dict(
        model=path.name,
        device=device,
        managed_kv=managed,
        declared=sizes,
        bound=snapshot(),
    )
    logits, _ = engine._prompt(ids, False, None)
    if not np.isfinite(logits).all():
        raise ValueError("Invalid prefill output")
    result["prefill_sha256"] = hashlib.sha256(logits.tobytes()).hexdigest()
    result["after_prefill"] = snapshot()
    token = int(logits.argmax())
    engine._run(engine.decode, [token], len(ids))
    result["after_decode"] = snapshot()
    output = engine.decode.get_output("logits").numpy()
    if not np.isfinite(output).all():
        raise ValueError("Invalid decode output")
    result["tokens"] = [token, int(output.argmax())]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--matmul", type=Path, nargs=2)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--managed-kv", action="store_true")
    args = parser.parse_args()
    if args.matmul and args.managed_kv:
        parser.error("--managed-kv requires --model")
    rt = get_runtime()
    if not hasattr(rt, "workspace_snapshot"):
        parser.error("Build with M50_WORKSPACE_PROBE=1 and run with M50_RUNTIME=native")
    if args.matmul:
        result = [
            matrix(rt, paths, args.device, shared)
            for shared in (False, True)
            for paths in (args.matmul, args.matmul[::-1])
        ]
    else:
        result = model_pair(rt, args.model, args.device, args.managed_kv)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
