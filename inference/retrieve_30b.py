"""Check exact six-digit retrieval at three lengths on an HLIELLama endpoint."""

import argparse
import json
from statistics import median
from urllib.request import Request, urlopen


def cases():
    for size, count in [(54, 995), (218, 3947), (850, 15323)]:
        for answer in ("785143", "136295", "592867"):
            lines = [
                f"记录{j:03d}：今日天气晴朗，公园里的鸟在树上唱歌。"
                for j in range(size)
            ]
            lines[size // 3] = f"特别记录：本次活动的报名编号为 {answer}。"
            prompt = (
                "请阅读以下材料。\n"
                + "\n".join(lines)
                + "\n本次活动的报名编号是多少？只输出六位数字。"
            )
            yield count, answer, prompt


def result(response, count, answer):
    usage = response["usage"]
    t = response["timings"]
    if t["cache_n"] or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise ValueError("Prompt cache hit")
    if t["prompt_n"] != count or usage["prompt_tokens"] != count:
        raise ValueError(f"Expected {count} input tokens")
    choice = response["choices"][0]
    actual = choice["message"]["content"]
    return dict(
        expected=answer,
        actual=actual,
        correct=actual == answer,
        finish=choice["finish_reason"],
        prompt_n=count,
        prompt_ms=t["prompt_ms"],
        predicted_n=t["predicted_n"],
        predicted_ms=t["predicted_ms"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HLIELLama /v1 endpoint")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    rows = []
    for count, answer, prompt in cases():
        body = dict(
            model=args.model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=32,
            stream=False,
            cache_prompt=False,
        )
        request = Request(
            args.url.rstrip("/") + "/chat/completions",
            json.dumps(body, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=240) as stream:
            response = json.load(stream)
        if response["model"] != args.model:
            raise ValueError("Unexpected server model")
        rows.append(result(response, count, answer))
    medians = {
        n: median(row["prompt_ms"] for row in rows if row["prompt_n"] == n)
        for n in sorted({row["prompt_n"] for row in rows})
    }
    print(
        json.dumps(
            dict(model=args.model, runs=rows, median_prompt_ms=medians), indent=2
        )
    )
    if not all(row["correct"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
