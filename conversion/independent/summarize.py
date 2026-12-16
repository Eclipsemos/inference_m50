"""Recompute token-weighted totals and paired prompt bootstrap intervals."""

import json
import math
import random
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "baselines/qwen30b-blind"


def totals(rows):
    n = sum(x["tokens"] for x in rows)
    return dict(
        tokens=n,
        hits=sum(x["hits"] for x in rows),
        agreement=sum(x["agreement"] for x in rows),
        kl=sum(x["kl"] * x["tokens"] for x in rows) / n,
        ppl=math.exp(sum(math.log(x["ppl"]) * x["tokens"] for x in rows) / n),
    )


def interval(rows, baseline, metric):
    def diff(x, y):
        if metric == "hits":
            return x[metric] - y[metric]
        if metric == "kl":
            return (x[metric] - y[metric]) * x["tokens"]
        return math.log(x["ppl"] / y["ppl"]) * x["tokens"]

    if [x["tokens"] for x in rows] != [x["tokens"] for x in baseline]:
        raise ValueError("Mismatched sample lengths")
    data = [(diff(x, y), x["tokens"]) for x, y in zip(rows, baseline)]
    gen = random.Random(2507)
    samples = []
    for _ in range(10000):
        v = gen.choices(data, k=len(data))
        samples.append(sum(x[0] for x in v) / sum(x[1] for x in v))
    samples.sort()
    return [samples[250], samples[9749]]


if __name__ == "__main__":
    a, b = [json.loads((base / f).read_text()) for f in ["score.json", "extended.json"]]
    per_model = {k: a[k]["cases"] + b[k]["cases"] for k in a}
    combined = {k: totals(r) for k, r in per_model.items()}
    if combined != json.loads((base / "summary.json").read_text()):
        raise ValueError("Archived totals do not match")
    print(json.dumps(combined, indent=2))
    for key in ["intel", "intel_m50"]:
        for m in ["kl", "hits", "log_ppl"]:
            print(
                "astra minus", key, m, interval(per_model["astra"], per_model[key], m)
            )
