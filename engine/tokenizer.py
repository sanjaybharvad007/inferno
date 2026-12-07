"""Tokenizers and incremental detokenization for streaming."""
from __future__ import annotations


class ByteTokenizer:
    """UTF-8 bytes as tokens (ids 0..255) plus EOS = 256.

    Needs no vocabulary files, which makes it the default for tests and for
    randomly initialised models. Pairs with the ``tiny`` / ``small-byte`` presets.
    """

    eos_token_id = 256
    vocab_size = 257

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class HFTokenizer:
    """Thin wrapper around a Hugging Face tokenizer (GPT-2 BPE)."""

    def __init__(self, name: str = "gpt2"):
        from transformers import AutoTokenizer  # optional dependency

        self._tok = AutoTokenizer.from_pretrained(name)
        self.eos_token_id = self._tok.eos_token_id
        self.vocab_size = len(self._tok)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)


def load_tokenizer(spec: str):
    """``byte`` or ``hf:<name>``."""
    if spec == "byte":
        return ByteTokenizer()
    if spec.startswith("hf:"):
        return HFTokenizer(spec.split(":", 1)[1])
    raise ValueError(f"unknown tokenizer spec {spec!r}")


class IncrementalDecoder:
    """Turn a stream of token ids into a stream of text deltas.

    A single character can span several tokens (multi-byte UTF-8, BPE merges),
    so text is held back while the decoded tail is an incomplete character.
    """

    def __init__(self, tokenizer, max_hold: int = 3):
        self._tok = tokenizer
        self._ids: list[int] = []
        self._emitted = 0  # characters of decode(self._ids) already sent
        self._held = 0     # consecutive tokens withheld
        self._max_hold = max_hold

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self._tok.decode(self._ids)
        # An unfinished character decodes to U+FFFD at the tail: wait for the
        # rest of it. A UTF-8 character is at most 4 bytes, so after 3 withheld
        # tokens the bytes are simply invalid and are emitted as they are.
        if text.endswith("\ufffd") and self._held < self._max_hold:
            self._held += 1
            return ""
        self._held = 0
        delta = text[self._emitted:]
        self._emitted = len(text)
        return delta

    def flush(self) -> str:
        text = self._tok.decode(self._ids)
        delta = text[self._emitted:]
        self._emitted = len(text)
        return delta
