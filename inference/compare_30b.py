"""Measure the archived 29/256 workload using HLIELLama server timings."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen


PROMPT = "请用中文分点介绍卫星通信的基本原理、典型应用和主要限制，约五百字。"
META = dict(text=PROMPT, max_tokens=256, temperature=0, image=False)


def timing(response):
    usage = response["usage"]
    t = response["timings"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    if cached or t["cache_n"] != 0:
        raise ValueError("Prompt cache hit, discard this run")
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (29, 256) or (
        t["prompt_n"],
        t["predicted_n"],
    ) != (29, 256):
        raise ValueError("Expected 29 input and 256 output tokens")
    p, d = t["prompt_ms"], t["predicted_ms"]
    if not all(math.isfinite(v) and v > 0 for v in (p, d)):
        raise ValueError("Invalid evaluation duration")
    return dict(
        prefill_ms=p,
        prefill_tokens_s=29000 / p,
        decode_tokens_s=256000 / d,
        tpot_ms=d / 256,
        total_s=(p + d) / 1000,
        e2e_tokens_s=256000 / (p + d),
    )


def capture(url, model, directory):
    body = dict(
        model=model,
        messages=[dict(role="user", content=PROMPT)],
        stream=False,
        temperature=0,
        max_tokens=256,
        cache_prompt=False,
    )
    directory.mkdir(parents=True)
    request = Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as stream:
        response = json.load(stream)
    for name, value in (("request-meta", META), ("response", response)):
        (directory / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    timing(response)


def summarize(directories):
    models = set()
    samples = []
    for directory in directories:

        def read(name):
            return json.loads((directory / name).read_text(encoding="utf-8-sig"))

        if read("request-meta.json") != META:
            raise ValueError(f"Workload mismatch at {directory}")
        response = read("response.json")
        models.add(response["model"])
        samples.append(timing(response))
    if len(models) != 1:
        raise ValueError("Expected one model per set")
    return dict(
        model=models.pop(),
        runs=samples,
        median={k: median(s[k] for s in samples) for k in samples[0]},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path)
    parser.add_argument("--url", help="HLIELLama /v1 endpoint for fresh candidate runs")
    parser.add_argument("--model")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    result = {"baseline": summarize(args.baseline)}
    if args.url:
        if args.candidate or not args.model or not args.save or args.runs < 1:
            parser.error(
                "Live runs need --model, --save and positive --runs, omit --candidate"
            )
        args.save.mkdir(parents=True)
        args.candidate = [args.save / str(i) for i in range(args.runs)]
        for directory in args.candidate:
            capture(args.url, args.model, directory)
    if args.candidate:
        result["candidate"] = summarize(args.candidate)
        b, c = result["baseline"]["median"], result["candidate"]["median"]
        result["change_percent"] = {k: 100 * (c[k] / b[k] - 1) for k in b}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
