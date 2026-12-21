"""Compare deterministic MTP and target-only generation on the same M50."""

import argparse
import json
from pathlib import Path

from chat import Chat, encode_prompt
from check_runtime import audit_driver
from engine import QwenEngine
from houmo_gguf import HoumoGGUF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    engine = QwenEngine(model, args.device)
    if engine.draft is None:
        parser.error("Expected a model with MTP graphs")
    ids = encode_prompt(chat.tokenizer, "请用一句话介绍太阳能。")
    tokens = list(engine.generate(ids, chat.stop_ids, 18))
    result = dict(
        model=model.path.name,
        devices=audit_driver(),
        prompt=ids,
        tokens=tokens,
        text=chat.tokenizer.decode(tokens),
        drafted=engine.stats.drafted,
        accepted=engine.stats.accepted,
    )
    engine.draft = None
    result["without_mtp"] = list(engine.generate(ids, chat.stop_ids, 18))
    if not tokens or not result["drafted"] or result["without_mtp"] != tokens:
        raise SystemExit("MTP verification failed")
    if args.reference:
        expected = json.loads(args.reference.read_text(encoding="utf-8"))
        if expected | {"devices": result["devices"]} != result:
            raise SystemExit("MTP reference mismatch")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
