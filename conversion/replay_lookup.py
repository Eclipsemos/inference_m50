"""Replay prompt lookup proposals on saved greedy outputs, without running a model."""

from argparse import ArgumentParser
import json
from pathlib import Path


def propose(history, n):
    """Repeat the suffix following the last earlier match, for at most three IDs."""
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive suffix length")
    suffix = history[-n:]
    for end in range(len(history) - 1, n - 1, -1):
        if history[end - n : end] == suffix:
            return (history[end:] * 3)[:3]
    return []


def replay(ids, tokens, n):
    """The first token is already generated. A verifier supplies one bonus or correction."""
    if not ids or not tokens:
        raise ValueError("Expected a prompt and at least one generated ID")
    history = [*ids, tokens[0]]
    accepted = [0] * 4
    singles = 0
    while len(history) < len(ids) + len(tokens):
        i = len(history) - len(ids)
        draft = propose(history, n) if i + 4 <= len(tokens) else []
        count = 0
        if draft:
            for j, token in enumerate(draft):
                if token != tokens[i + j]:
                    break
                count += 1
            accepted[count] += 1
        else:
            singles += 1
        history.extend(tokens[i : i + count + 1])
    return dict(suffix=n, singles=singles, accepted=accepted)


def summarize(record):
    samples = {}
    for pair in record["pairs"]:
        a, b = pair["original"], pair["scheduled"]
        if a["ids"] != b["ids"] or a["tokens"] != b["tokens"]:
            raise ValueError("Expected identical input and output IDs")
        ids = tuple(a["ids"])
        tokens = a["tokens"]
        if len(tokens) != record["n"] or samples.setdefault(ids, tokens) != tokens:
            raise ValueError("Expected deterministic full-length outputs")
    return [
        dict(
            ids=list(ids),
            generated=len(tokens),
            distinct=len(set(tokens)),
            trials=[replay(list(ids), tokens, n) for n in (1, 2, 3, 4, 5, 8, 12)],
        )
        for ids, tokens in samples.items()
    ]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.record.read_text(encoding="utf8")))))
