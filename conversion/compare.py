"""Compare HMONNX greedy generation against the saved BF16 token sequences."""

import argparse
import json
import os
from pathlib import Path

os.environ["ENABLE_HMINFERENCE_V2"] = "1"

import numpy as np
import torch
from xhmodel_merak.xh_llm import AutoLLMHONNXModel, LLMInferenceContextManager
from xhquant.api import xhquant_init


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--first-logits",
        type=Path,
        help="export prompt IDs and first-token logits only",
    )
    args = parser.parse_args()
    reference = json.loads((args.out / "reference.json").read_text())
    meta = args.out / "hmquant" / "golden_meta_info.json"
    xhquant_init(None, False)
    device = "cuda:0"
    model = AutoLLMHONNXModel.from_pretrained(str(meta))
    model.to(device)
    tokenizer = model.get_tokenizer()
    results = []
    scores = {}
    for index, row in enumerate(reference):
        prompt = row["prompt"]
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(
            device
        )
        n = inputs.input_ids.shape[1]
        if n != row["length"]:
            raise ValueError("Inconsistent prompt tokenization")
        with torch.no_grad(), LLMInferenceContextManager(model, devices=[device]):
            if args.first_logits:
                output = model.generate(
                    **inputs,
                    max_new_tokens=1,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_logits=True,
                )
                logits = output.logits[0][0].float().cpu().numpy()
                if not np.isfinite(logits).all():
                    raise ValueError("Non-finite HMONNX logits")
                scores[f"ids_{index}"] = inputs.input_ids[0].cpu().numpy()
                scores[f"logits_{index}"] = logits
                top = np.argsort(logits)[-3:][::-1]
                print(n, top, logits[top], "reference", row["tokens"][0])
                continue
            ids = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=[
                    tokenizer.convert_tokens_to_ids(token)
                    for token in ("<|im_end|>", "<|endoftext|>")
                ],
            )[0, n:].tolist()
        match = ids == row["tokens"]
        answer = tokenizer.decode(ids, skip_special_tokens=True)
        print(n, repr(answer), "exact match", match)
        results.append({"length": n, "tokens": ids, "answer": answer, "match": match})
        (args.out / "comparison.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
    if args.first_logits:
        with args.first_logits.open("xb") as file:
            np.savez_compressed(file, **scores)


if __name__ == "__main__":
    main()
