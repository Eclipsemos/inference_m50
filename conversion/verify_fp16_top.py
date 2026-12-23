"""Verify FP16 stripe selection against host greedy and the same decoder."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from inference import xh2_runtime as rt
from inference.engine import QwenEngine
from inference.houmo_gguf import HoumoGGUF
from inference.sampling import greedy, Sampling
from .compare_m50 import PROMPTS
from .fp16_top import build, STRIPE, VOCAB
from .trace_decode import _measure
from .verify_history import guarded, check_guards


def check_kernel(device):
    m = rt.load_bytes(build(), rt.Option(device))
    guards = guarded(m)
    rng = np.random.default_rng(183)
    results = {}
    for name in (
        "random",
        "negative",
        "equal",
        "zeros",
        "last",
        "tie",
        "nan",
        "inf",
        "negative_inf",
        "all_bits",
    ):
        x = rng.normal(size=(1, 1, VOCAB)).astype("f2")
        if name == "negative":
            x = -np.abs(x)
        if name == "equal":
            x.fill(-2)
        if name == "zeros":
            x.fill(-1)
            x.flat[15], x.flat[45] = -0.0, 0.0
        if name == "last":
            x.flat[-1] = 1e4
        if name == "tie":
            x.flat[STRIPE::STRIPE] = 500
        if name == "nan":
            x.flat[0], x.flat[1] = -np.nan, np.nan
        if name == "inf":
            x.flat[73], x.flat[-1] = -np.inf, np.inf
        if name == "negative_inf":
            x.fill(-np.inf)
        if name == "all_bits":
            x.view("u2").flat[:65536] = np.arange(65536, dtype="u2")
        m.set_input("logits", x)
        rt.run_group([m], prepared=True)
        best = m.get_output("best").numpy()
        expected = (
            x.reshape(32, STRIPE).astype("f").argmax(axis=1) + np.arange(32) * STRIPE
        )
        np.testing.assert_array_equal(best[:, 1], expected)
        token = int(best[best[:, 0].argmax(), 1])
        if token != greedy(x):
            raise ValueError(f"Unexpected greedy token for {name}")
        results[name] = token
    check_guards(guards)
    return results


def compare(path, device):
    e = QwenEngine(HoumoGGUF(path), device, mtp=False)
    e.enable_device_greedy(build())
    frame = e.decode_frame
    pairs = []
    for r in range(3):
        for i, ids in enumerate(PROMPTS):
            first = (i + r) % 2
            runs = [None, None]
            for flag in (first, 1 - first):
                e.device_greedy = bool(flag)
                gen = e.generate(ids, set(), 64)
                tokens = [next(gen)]
                start = perf_counter()
                tokens.extend(gen)
                runs[flag] = dict(tokens=tokens, seconds=perf_counter() - start)
            if runs[0]["tokens"] != runs[1]["tokens"]:
                raise ValueError("Different tokens with device selector")
            pairs.append(dict(first=first, ids=ids, host=runs[0], device=runs[1]))
    ids = PROMPTS[0]
    scores, _ = e._prompt(ids, False, None)
    t = greedy(scores)
    trace = []
    for pos in range(len(ids), len(ids) + 16):
        row = _measure(lambda: frame.greedy_step(t, pos), pos, 2, 256)
        if row["node"] != f"/dev/xh2a_ipu{device}":
            raise ValueError("Wrong device")
        t = row["token"]
        trace.append(row)
    fallback = []
    for settings in (
        Sampling(temperature=0.7, top_k=8, seed=183),
        Sampling(repeat_penalty=1.2),
    ):
        outputs = []
        for on in (False, True):
            e.device_greedy = on
            outputs.append(list(e.generate(ids, set(), 16, settings=settings)))
        if outputs[0] != outputs[1]:
            raise ValueError("Sampling fallback differs")
        fallback.append(outputs[0])
    return dict(model=path.name, pairs=pairs, trace=trace, fallback=fallback)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="+")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    cases = check_kernel(a.device)
    runs = [compare(path, a.device) for path in a.model]
    after = rt.free_bytes(a.device)
    if before != after:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    cases=cases,
                    runs=runs,
                    device=a.device,
                    free_before=before,
                    free_after=after,
                )
            ),
            file=f,
        )
