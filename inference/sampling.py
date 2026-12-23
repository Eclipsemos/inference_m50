"""Per-request sampling state shared by the CLI and HTTP service."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0
    top_k: int = 0
    top_p: float = 1
    repeat_penalty: float = 1
    presence_penalty: float = 0
    frequency_penalty: float = 0
    seed: int | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "seed" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("seed must be a nonnegative integer")
        if not 0 <= self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("Expected 0 <= temperature <= 2 and 0 < top_p <= 1")
        if (
            self.repeat_penalty <= 0
            or max(abs(self.presence_penalty), abs(self.frequency_penalty)) > 2
        ):
            raise ValueError(
                "Expected repeat_penalty > 0 and presence/frequency penalties in [-2, 2]"
            )


def greedy(logits, *, exclude=()):
    if exclude:
        winner = greedy(logits)
        if winner not in exclude:
            return winner
        scores = logits.reshape(-1).copy()
        scores[list(exclude)] = -np.inf
        return greedy(scores)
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


class Sampler:
    def __init__(self, settings):
        self.settings = settings
        self.rng = np.random.default_rng(settings.seed)
        self.counts = {}

    @property
    def plain_greedy(self):
        cfg = self.settings
        return (
            (cfg.temperature == 0 or cfg.top_k == 1)
            and cfg.repeat_penalty == 1
            and not cfg.presence_penalty
            and not cfg.frequency_penalty
        )

    def sample(self, logits):
        cfg = self.settings
        if self.plain_greedy:
            token = greedy(logits)
            self.counts[token] = self.counts.get(token, 0) + 1
            return token
        scores = logits.astype(np.float32).reshape(-1)
        if self.counts and (
            cfg.repeat_penalty != 1 or cfg.presence_penalty or cfg.frequency_penalty
        ):
            seen = list(self.counts)
            previous = scores[seen]
            scores[seen] = np.where(
                previous < 0,
                previous * cfg.repeat_penalty,
                previous / cfg.repeat_penalty,
            )
            scores[seen] -= cfg.presence_penalty + cfg.frequency_penalty * np.asarray(
                list(self.counts.values())
            )
        if cfg.temperature == 0 or cfg.top_k == 1:
            token = int(scores.argmax())
        else:
            if 0 < cfg.top_k < scores.size:
                indices = np.argpartition(scores, -cfg.top_k)[-cfg.top_k :]
            else:
                indices = np.arange(scores.size)
            if cfg.top_p < 1:
                indices = indices[np.argsort(scores[indices])[::-1]]
            weights = scores[indices].astype(np.float64)
            weights = np.exp((weights - weights.max()) / cfg.temperature)
            if cfg.top_p < 1:
                cutoff = (
                    np.searchsorted(weights.cumsum(), cfg.top_p * weights.sum()) + 1
                )
                indices, weights = indices[:cutoff], weights[:cutoff]
            token = int(self.rng.choice(indices, p=weights / weights.sum()))
        self.counts[token] = self.counts.get(token, 0) + 1
        return token
