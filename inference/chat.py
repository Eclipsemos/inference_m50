"""ChatML formatting and incremental text decoding for Qwen text and image requests."""

import base64
from dataclasses import dataclass
import json
from time import perf_counter

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from sampling import Sampling
from vision import PATCHES


THINK_OFF = "<think>\n\n</think>\n\n"


def encode_prompt(tokenizer, prompt):
    """Single-turn Qwen3.5 compatibility entry point."""
    text = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n{THINK_OFF}"
    return tokenizer.encode(text, add_special_tokens=False).ids


def image_part(data):
    mime = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def parse_image(part):
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url.startswith(
        ("data:image/jpeg;base64,", "data:image/png;base64,")
    ):
        raise ValueError("Use a base64 JPEG or PNG data URL")
    return base64.b64decode(url.split(",", 1)[1], validate=True)


@dataclass
class Prompt:
    ids: list
    image: bytes | None = None
    offset: int = 0


class Chat:
    def __init__(self, model):
        self.tokenizer = Tokenizer.from_str(model.read_text("tokenizer.json"))
        config = json.loads(model.read_text("config.json"))
        self.kind = config["model_type"]
        if self.kind not in ("qwen3_5", "qwen3_moe", "qwen3_vl"):
            raise ValueError(f"Unsupported Qwen model: {self.kind}")
        eos = config.get("text_config", config)["eos_token_id"]
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        for marker in ("<|im_end|>", "<|endoftext|>"):
            self.stop_ids.add(self.tokenizer.token_to_id(marker))
        self.context = model.info["context_length"]

    def prepare(self, messages, limit):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        if type(limit) is not int or limit < 1:
            raise ValueError("max_tokens must be a positive integer")
        text = []
        image = None
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                "user",
                "system",
                "assistant",
            ):
                raise ValueError("Expected a user, system or assistant message")
            role = message["role"]
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if not isinstance(part, dict):
                        raise ValueError("Invalid content part")
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append(part["text"])
                    elif part.get("type") == "image_url" and role == "user":
                        if image is not None or self.kind != "qwen3_vl":
                            raise ValueError(
                                "Only one image per Qwen3-VL prompt is supported"
                            )
                        image = parse_image(part)
                        parts.append(
                            "<|vision_start|>"
                            + "<|image_pad|>" * PATCHES
                            + "<|vision_end|>"
                        )
                    else:
                        raise ValueError("Unsupported message content")
                content = "".join(parts)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Message content must be nonempty")
            # Keep previous turns token-compatible with the generation prefix.
            prefix = THINK_OFF if role == "assistant" and self.kind == "qwen3_5" else ""
            text.append(f"<|im_start|>{role}\n{prefix}{content.strip()}<|im_end|>\n")
        text.append("<|im_start|>assistant\n")
        if self.kind == "qwen3_5":
            text.append(THINK_OFF)
        ids = self.tokenizer.encode("".join(text), add_special_tokens=False).ids
        if len(ids) + limit > self.context:
            raise ValueError(f"Prompt and output exceed {self.context} tokens")
        if image is None:
            return Prompt(ids)
        pad = self.tokenizer.token_to_id("<|image_pad|>")
        if (
            ids.count(pad) != PATCHES
            or ids[ids.index(pad) : ids.index(pad) + PATCHES] != [pad] * PATCHES
        ):
            raise ValueError("Invalid image placeholder count")
        return Prompt(ids, image, ids.index(pad))


class Completion:
    def __init__(
        self, chat, prompt, limit, settings=Sampling(), *, cache=True, stop=None
    ):
        self.chat = chat
        self.prompt = prompt
        self.limit = limit
        self.settings = settings
        self.cache = cache
        if isinstance(stop, str):
            stop = [stop]
        if stop is not None and (
            not isinstance(stop, list)
            or len(stop) > 4
            or any(not isinstance(s, str) or not s for s in stop)
        ):
            raise ValueError("stop must contain up to four nonempty strings")
        self.stop = stop or []
        self.count = 0
        self.reason = "stop"
        self.first = None

    def stream(self, engine):
        self.started = perf_counter()
        visual = None
        if self.prompt.image is not None:
            if engine.vision is None:
                raise ValueError("Load a visual projector with --mmproj")
            visual = engine.vision.encode(self.prompt.image, self.prompt.offset)
        decoder = DecodeStream(skip_special_tokens=True)
        buffer = ""
        for token in engine.generate(
            self.prompt.ids,
            self.chat.stop_ids,
            self.limit,
            settings=self.settings,
            cache=self.cache,
            visual=visual,
        ):
            if self.first is None:
                self.first = perf_counter()
            self.count += 1
            buffer += decoder.step(self.chat.tokenizer, token) or ""
            matches = [buffer.index(s) for s in self.stop if s in buffer]
            if matches:
                buffer = buffer[: min(matches)]
                break
            # Hold back any suffix that might begin a stop sequence.
            hold = 0
            for marker in self.stop:
                for size in range(min(len(marker) - 1, len(buffer)), hold, -1):
                    if buffer.endswith(marker[:size]):
                        hold = size
                        break
            if len(buffer) > hold:
                yield buffer[: len(buffer) - hold]
                buffer = buffer[len(buffer) - hold :]
        else:
            if self.count == self.limit:
                self.reason = "length"
        if buffer:
            yield buffer
        self.finished = perf_counter()
        self.stats = engine.stats

    def usage(self):
        n = len(self.prompt.ids)
        return {
            "prompt_tokens": n,
            "completion_tokens": self.count,
            "total_tokens": n + self.count,
            "prompt_tokens_details": {"cached_tokens": self.stats.cached},
        }

    def timings(self):
        first = self.first or self.finished
        return {
            "prompt": len(self.prompt.ids),
            "output": self.count,
            "cached": self.stats.cached,
            "ttft_ms": round((first - self.started) * 1000, 2),
            "total_ms": round((self.finished - self.started) * 1000, 2),
            "drafted": self.stats.drafted,
            "accepted": self.stats.accepted,
        }
