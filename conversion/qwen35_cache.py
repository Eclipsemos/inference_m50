"""Bounded, per-model host snapshots of exact token prefixes."""

from collections import OrderedDict
import numpy as np

from .qwen35 import VOCAB


class PrefixCache:
    """One synchronous user per TextModel. No snapshots on disk."""

    def __init__(self, model, entries=2):
        if type(entries) is not int or not 0 <= entries <= 16:
            raise ValueError("Expected 0 to 16 prefix entries")
        self.model = model
        self.entries = entries
        self._items = OrderedDict()

    def clear(self):
        self._items.clear()

    def _longest(self, key):
        return max((k for k in self._items if key[: len(k)] == k), key=len, default=())

    def match(self, ids):
        return len(self._longest(tuple(ids[:-1])))

    def _save(self, key):
        state = self.model.session.state
        snapshot = {}
        for name in self.model.session.variants[0].plan["cache"]:
            t = state[name]
            data = np.empty(t.info.size, np.uint8)
            t.buffer().copy_to_host(data)
            snapshot[name] = data
        self._items[key] = snapshot
        if len(self._items) > self.entries:
            self._items.popitem(last=False)

    def prepare(self, ids, count):
        """Leave the last input token for the caller's first logits step."""
        if (
            not ids
            or type(count) is not int
            or count < 1
            or len(ids) + count - 1 > self.model.capacity
            or any(type(t) is not int or not 0 <= t < VOCAB for t in ids)
        ):
            raise ValueError("Invalid prompt or generation length")
        key = tuple(ids[:-1])
        hit = self._longest(key)
        if hit:
            for name, data in self._items[hit].items():
                self.model.session.state[name].buffer().copy_from_host(data)
            self.model.position = len(hit)
            self._items.move_to_end(hit)
        else:
            self.model.reset()
        self.model.prefill(key[len(hit) :])
        if self.entries and key != hit:
            self._save(key)
        return len(hit)
