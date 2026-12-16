"""Single-lane Qwen3 MoE decoder. The stock engine remains the reference."""

import numpy as np

from engine import QwenEngine, Stats
from sampling import Sampling, Sampler


def greedy(logits):
    if logits.dtype == np.float16:
        # Positive halves are ordered as signed integers, above all negatives.
        # Check both NaN signs and fall back on zeros (including -0 ties).
        bits = logits.reshape(-1).view(np.int16)
        index = int(bits.argmax())
        if 0 < int(bits[index]) <= 0x7C00 and int(bits.view(np.uint16).max()) <= 0xFC00:
            return index
    if logits.dtype == np.float32:
        return int(logits.argmax())
    return int(logits.astype(np.float32).argmax())


def selector(cfg):
    if (
        (cfg.temperature == 0 or cfg.top_k == 1)
        and cfg.repeat_penalty == 1
        and not cfg.presence_penalty
        and not cfg.frequency_penalty
    ):
        return greedy
    return Sampler(cfg).sample


class DirectIO:
    """Reuse dense, synchronous TCIM buffers for the single-token graph."""

    def __init__(self, module, embedding):
        if embedding.dtype != np.float16 or not embedding.flags.c_contiguous:
            raise ValueError("Direct mode requires contiguous FP16 embeddings")
        vocab, width = embedding.shape

        def bind(get, name, shape, dtype):
            tensor = get(name)
            info = tensor.info
            if (
                tuple(info.shape) != shape
                or info.dtype != dtype
                or not info.is_contiguous()
            ):
                raise ValueError(f"Unsupported direct buffer layout for {name}")
            return tensor.buffer()

        self.frame = bind(module.get_dev_input, "input_1", (1, 1, width), np.float16)
        self.position = bind(module.get_dev_input, "valid_length", (1,), np.int32)
        self.output = bind(module.get_dev_output, "logits", (1, 1, vocab), np.float16)
        self.logits = np.empty(vocab, dtype=np.float16)

    def step(self, module, row, position):
        self.frame.copy_from_host(row)
        self.position.copy_from_host(position)
        module.run(sync=True)
        self.output.copy_to_host(self.logits)
        return self.logits


class Astra(QwenEngine):
    def __init__(self, model, device, *, mode="fast", **kwargs):
        super().__init__(model, device, **kwargs)
        self.mode = mode
        if self.mode not in ("stock", "fast", "overlap", "direct"):
            raise ValueError("Astra mode must be stock, fast, overlap or direct")
        shape = tuple(self.decode.get_input_info("input_1").shape)
        self.supported = (
            model.info.get("name") == "qwen3_30b_a3b_decode"
            and model.info.get("core_num") == 2
            and self.context == 16384
            and shape[:2] == (1, 1)
            and not self.states
            and not (self.has_mask or self.has_positions or self.has_vision)
        )
        if self.supported:
            self.frame = np.empty(shape, dtype=np.float16)
            self.positions = np.arange(self.context, dtype=np.int32)
            self.one = np.ones(1, dtype=np.int32)
            self.direct = None
            if mode == "direct":
                self.direct = DirectIO(self.decode, self.embedding)

    def generate(
        self, ids, stop_ids, limit, *, settings=Sampling(), cache=False, visual=None
    ):
        if self.mode == "stock" or not self.supported or visual is not None:
            yield from super().generate(
                ids, stop_ids, limit, settings=settings, cache=cache, visual=visual
            )
            return
        if not ids or limit < 1 or len(ids) + limit > self.context:
            raise ValueError(
                f"Invalid input or generation length for context {self.context}"
            )
        self.stats = Stats()
        choose = selector(settings)
        logits, _ = self._prompt(ids, cache, None)
        token = choose(logits)
        module = self.decode
        set_input, run, output = module.set_input, module.run, module.get_output
        row = self.frame[0, 0]
        embedding = np.asarray(self.embedding)
        overlap = self.mode == "overlap"
        direct = self.mode == "direct"
        if direct and self.direct is None:
            self.direct = DirectIO(module, embedding)
        for step in range(limit):
            if token in stop_ids:
                return
            if step + 1 == limit:
                yield token
                return
            # Keep first-token timing unchanged. Never have two runs in flight.
            early = overlap and step > 0
            if not early:
                yield token
            pos = len(ids) + step
            if direct:
                if step == 0:
                    set_input("current_length", self.one)
                logits = self.direct.step(
                    module, embedding[token], self.positions[pos : pos + 1]
                )
                token = choose(logits)
                continue
            row[:] = embedding[token]
            set_input("input_1", self.frame)
            set_input("valid_length", self.positions[pos : pos + 1])
            if step == 0:
                set_input("current_length", self.one)
            if early:
                run(sync=False)
                try:
                    yield token
                finally:
                    module.sync()
            else:
                run(sync=True)
            token = choose(output("logits").numpy()[0])
