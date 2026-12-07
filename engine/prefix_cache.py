"""In-process cache of prompt-prefix KV tensors.

In a causal model the keys/values at position ``i`` depend only on tokens
``0..i``, so any two prompts that share their first ``m`` tokens share their
first ``m`` KV positions. When a new prompt shares a long prefix with a cached
one (a common system prompt, a chat history that grew by one turn), the engine
copies those positions into the request's slot and prefills only the rest.
"""
from __future__ import annotations

from collections import OrderedDict

import torch


class PrefixCache:
    def __init__(self, max_bytes: int = 256 << 20, min_tokens: int = 16, max_entries: int = 64):
        self.max_bytes = max_bytes
        self.min_tokens = min_tokens
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    @staticmethod
    def _lcp(a: tuple[int, ...], b: list[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def lookup(self, prompt: list[int]):
        """Return ``(k, v, m)`` for the longest reusable prefix, or ``None``.

        ``m`` is capped at ``len(prompt) - 1``: at least one token must still go
        through the model to produce next-token logits.
        """
        best_key, best = None, 0
        for key in self._entries:
            m = min(self._lcp(key, prompt), len(prompt) - 1)
            if m > best:
                best_key, best = key, m
        if best_key is None or best < self.min_tokens:
            self.misses += 1
            return None
        self._entries.move_to_end(best_key)
        self.hits += 1
        self.tokens_saved += best
        k, v = self._entries[best_key]
        return k, v, best

    def covers(self, prompt: list[int]) -> bool:
        return any(self._lcp(key, prompt) == len(prompt) for key in self._entries)

    def store(self, prompt: list[int], k: torch.Tensor, v: torch.Tensor) -> None:
        if len(prompt) < self.min_tokens or self.covers(prompt):
            return
        size = (k.numel() + v.numel()) * k.element_size()
        if size > self.max_bytes:
            return
        self._entries[tuple(prompt)] = (k, v)
        self._bytes += size
        while self._bytes > self.max_bytes or len(self._entries) > self.max_entries:
            _, (ok, ov) = self._entries.popitem(last=False)
            self._bytes -= (ok.numel() + ov.numel()) * ok.element_size()

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def nbytes(self) -> int:
        return self._bytes
