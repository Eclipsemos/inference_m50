"""Deterministic, balanced four-choice probes for the two compiled M50 models."""

import argparse
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path


LETTERS = "ABCD"


def questions():
    rng = random.Random(2507)
    for task in ("stock", "clock", "calendar", "slice", "mod", "order", "base", "text"):
        positions = list(range(4)) * 4
        rng.shuffle(positions)
        for pos in positions:
            a, b, c = rng.sample(range(21, 97), 3)
            if task == "stock":
                q = f"仓库有{a}箱，每箱{b}件，另有散件{c}件。发出{a}件后还剩多少件？"
                value = a * b + c - a
                options = [value, value + 10, value - 1, a * b + c]
            elif task == "clock":
                h, m = rng.randrange(24), rng.randrange(60)
                q = f"A trip starts at {h:02}:{m:02} and lasts {a} minutes. What time does it end on a 24-hour clock?"
                value = h * 60 + m + a
                options = [
                    f"{(v // 60) % 24:02}:{v % 60:02}"
                    for v in (value, value - 10, value + 60, value - 1)
                ]
            elif task == "calendar":
                start = date(rng.randrange(1998, 2033), rng.randrange(1, 13), 25)
                q = f"{start} 这一天再过 {a} 天是几月几日？"
                options = [
                    (start + timedelta(days=a + n)).strftime("%m-%d")
                    for n in (0, 1, -1, 2)
                ]
            elif task == "slice":
                s = "".join(rng.sample("abcdefghjkmnpqrstuvwxyz", 14))
                i, step = rng.randrange(3), rng.choice([2, 3])
                q = f"What does Python 3 print?\nprint('{s}'[{i}:12:{step}])"
                options = [
                    s[i:12:step],
                    s[i + 1 : 12 : step],
                    s[i:12:step][:-1],
                    s[i:12:step][::-1],
                ]
            elif task == "mod":
                q = f"Python 3 中表达式 ({a} * {b} + {c}) % 17 的值是多少？"
                value = (a * b + c) % 17
                options = [(value + n) % 17 for n in (0, 1, 9, 16)]
            elif task == "order":
                names = rng.sample(["明", "红", "亮", "安", "乐", "云"], 5)
                facts = [f"小{x}比小{y}早到" for x, y in zip(names, names[1:])]
                rng.shuffle(facts)
                index = rng.randrange(1, 4)
                q = "，".join(facts) + f"。这五人中第{index + 1}个到的是谁？"
                options = ["小" + names[(index + n) % 5] for n in (0, 1, 2, 4)]
            elif task == "base":
                value = a + b + c
                q = f"Convert hexadecimal {value:#x} to decimal."
                options = [value, value + 16, value - 6, value + 1]
            else:
                s = "".join(rng.choices("abcde", k=29))
                letter = rng.choice("abcde")
                q = f"How many times does the letter {letter} occur in the following string?\n{s}"
                value = s.count(letter)
                options = [value, value + 1, value + 2, value - 1 if value else 3]
            if len(set(options)) != 4:
                raise ValueError(q)
            correct = options.pop(0)
            rng.shuffle(options)
            options.insert(pos, correct)
            text = q + "\n" + "\n".join(f"{k}. {v}" for k, v in zip(LETTERS, options))
            text += "\n仅输出正确选项的一个大写英文字母。"
            yield dict(task=task, prompt=text, key=LETTERS[pos])


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def evaluate(model):
    import numpy as np
    from chat import Chat
    from engine import QwenEngine
    from houmo_gguf import HoumoGGUF

    gguf = HoumoGGUF(str(model))
    chat = Chat(gguf)
    engine = QwenEngine(gguf, 0, mtp=False)
    labels = [chat.tokenizer.encode(k, add_special_tokens=False).ids for k in LETTERS]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Each answer must be a single token")
    tokens = [ids[0] for ids in labels]
    items = list(questions())
    print(
        json.dumps(
            dict(model=model.name, tokens=tokens, questions_sha256=digest(items))
        )
    )
    for row in items:
        ids = chat.prepare([dict(role="user", content=row["prompt"])], 1).ids
        logits, _ = engine._prompt(ids, False, None)
        x = logits.reshape(-1)
        if x.size != 151936 or not np.isfinite(x).all():
            raise ValueError("Invalid logits")
        print(
            json.dumps(
                dict(
                    prompt_sha256=digest(ids),
                    scores=x[tokens].tolist(),
                    top=int(x.argmax()),
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?")
    args = parser.parse_args()
    if args.model:
        evaluate(args.model)
    else:
        for question in questions():
            print(json.dumps(question, ensure_ascii=False))
