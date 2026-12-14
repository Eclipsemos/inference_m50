"""Single-device Qwen3.5 text generation using TCIM Runtime directly."""

import argparse
import json
import sys
from time import perf_counter

import numpy as np
from tcim_lite import runtime
from tokenizers import Tokenizer

from houmo_gguf import HoumoGGUF


def encode_prompt(tokenizer, prompt):
    # Single user turn, matching the embedded Qwen3.5 template with thinking off.
    text = (
        f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return tokenizer.encode(text, add_special_tokens=False).ids


class Qwen35:
    def __init__(self, model, device):
        self.embedding = model.embedding
        self.context = model.info["context_length"]
        backend = "Xh2HalBackend"
        if not 0 <= device < runtime.get_device_num(backend):
            raise ValueError(f"Unavailable XH2 device {device}")
        self.devices = runtime.DevManager([device], backend)
        self.weights = runtime.WeightManager(self.devices)

        def load(name, shared_inputs=()):
            option = runtime.Option(self.weights)
            option.set_model_offset(*model.files[name])
            if shared_inputs:
                option.set_dummy_tensors(shared_inputs)
            return runtime.load(str(model.path), option)

        self.prefill = load("prefill.hmm")
        names = [
            self.prefill.get_input_name(i) for i in range(self.prefill.get_num_inputs())
        ]
        kv = [name for name in names if name.startswith("model_layers_")]
        batch, self.chunk, width = self.prefill.get_input_info("input_1").shape
        if batch != 1 or width != self.embedding.shape[1] or not kv:
            raise ValueError("Incompatible Qwen3.5 embedding or KV cache layout")
        self.decode = load("decoder.hmm", kv)
        self.states = []
        for name in kv:
            self.decode.set_dev_input(name, self.prefill.get_dev_input(name))
        # Each linear-attention layer reads the previous state and writes it
        # back into the same device buffer, across both chunks and tokens.
        for name in names:
            if not name.startswith(("past_conv_cache_", "past_recurrent_state_")):
                continue
            prefix, index = name.removeprefix("past_").rsplit("_", 1)
            output = f"{prefix}_out_{index}"
            state = self.prefill.get_dev_input(name)
            self.prefill.set_dev_output(output, state)
            self.decode.set_dev_input(name, state)
            self.decode.set_dev_output(output, state)
            self.states.append(state)

    def _run(self, module, tokens, start, length):
        count = len(tokens)
        inputs = np.zeros((1, length, self.embedding.shape[1]), dtype=np.float16)
        inputs[0, :count] = self.embedding[tokens]
        mask = np.zeros((1, length), dtype=np.float16)
        mask[0, :count] = 1
        positions = np.arange(start, start + length, dtype=np.int32)[None, :]
        module.set_input("input_1", inputs)
        # The exported model spells its vertical position input "hight".
        for name in ("time_position_ids", "hight_position_ids", "width_position_ids"):
            module.set_input(name, positions)
        module.set_input("valid_length", np.array([start], dtype=np.int32))
        module.set_input("current_length", np.array([count], dtype=np.int32))
        module.set_input("linear_attn_mask", mask)
        module.run(sync=True)

    @staticmethod
    def _greedy(module):
        logits = module.get_output("logits").numpy().reshape(-1)
        return int(np.argmax(logits.astype(np.float32)))

    def generate(self, ids, stop_ids, limit):
        if not ids or limit < 1 or len(ids) + limit > self.context:
            raise ValueError(
                f"Invalid input or generation length for context {self.context}"
            )
        for state in self.states:
            state.set_zero()
        # valid_length starts at zero, making previous KV entries inaccessible.
        for start in range(0, len(ids), self.chunk):
            self._run(self.prefill, ids[start : start + self.chunk], start, self.chunk)
        token = self._greedy(self.prefill)
        for index in range(limit):
            if token in stop_ids:
                return
            yield token
            if index + 1 < limit:
                self._run(self.decode, [token], len(ids) + index, 1)
                token = self._greedy(self.decode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, help="Houmo Qwen3.5-0.8B GGUF")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-n", "--max-tokens", type=int, default=128)
    parser.add_argument("prompt")
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_tokens < 1:
        parser.error("Provide a nonempty prompt and a positive token limit")

    started = perf_counter()
    try:
        model = HoumoGGUF(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    tokenizer = Tokenizer.from_str(model.read_text("tokenizer.json"))
    eos = json.loads(model.read_text("config.json"))["text_config"]["eos_token_id"]
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    stop_ids.add(tokenizer.token_to_id("<|endoftext|>"))
    ids = encode_prompt(tokenizer, args.prompt)
    if len(ids) + args.max_tokens > model.info["context_length"]:
        parser.error("Prompt plus token limit exceeds the model context")
    try:
        engine = Qwen35(model, args.device)
    except ValueError as exc:
        parser.error(str(exc))
    ready = perf_counter()
    print(
        f"{engine.prefill.get_backend_name()} device={args.device} "
        f"load={ready - started:.2f}s prompt={len(ids)} chunk={engine.chunk}",
        file=sys.stderr,
    )
    generated = []
    first = None
    for token in engine.generate(ids, stop_ids, args.max_tokens):
        if first is None:
            first = perf_counter()
        generated.append(token)
    finished = perf_counter()
    print(tokenizer.decode(generated, skip_special_tokens=True))
    reason = "limit" if len(generated) == args.max_tokens else "eos"
    print(
        f"output={len(generated)} stop={reason} "
        f"prefill={(first or finished) - ready:.3f}s total_inference={finished - ready:.3f}s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
