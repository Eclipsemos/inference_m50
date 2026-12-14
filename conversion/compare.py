"""Compare HMONNX greedy generation against the saved BF16 token sequences."""

import argparse
import json
import os
from pathlib import Path

os.environ["ENABLE_HMINFERENCE_V2"] = "1"

import torch
from xhmodel_merak.xh_llm import AutoLLMHONNXModel, LLMInferenceContextManager
from xhquant.api import xhquant_init


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    reference = json.loads((args.out / "reference.json").read_text())
    meta = args.out / "hmquant" / "golden_meta_info.json"
    xhquant_init(None, False)
    device = "cuda:0"
    model = AutoLLMHONNXModel.from_pretrained(str(meta))
    model.to(device)
    tokenizer = model.get_tokenizer()
    results = []
    for row in reference:
        prompt = row["prompt"]
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(
            device
        )
        n = inputs.input_ids.shape[1]
        if n != row["length"]:
            raise ValueError("Inconsistent prompt tokenization")
        with torch.no_grad(), LLMInferenceContextManager(model, devices=[device]):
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


if __name__ == "__main__":
    main()
