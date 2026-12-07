"""Batched token sampling with per-request parameters.

Every request carries its own temperature / top-k / top-p and its own random
generator, so the tokens a request receives do not depend on which other
requests happen to share its batch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class GenParams:
    max_new_tokens: int = 64
    temperature: float = 0.0  # 0 -> greedy
    top_k: int = 0            # 0 -> disabled
    top_p: float = 1.0        # 1 -> disabled
    seed: int | None = None
    stop_token_ids: tuple[int, ...] = field(default_factory=tuple)
    priority: int = 0

    def validate(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def make_generator(seed: int | None) -> torch.Generator:
    g = torch.Generator(device="cpu")
    if seed is None:
        g.seed()
    else:
        g.manual_seed(seed)
    return g


def sample(logits: torch.Tensor, params: list[GenParams], generators: list[torch.Generator]) -> torch.Tensor:
    """Pick one token per row. ``logits [n, vocab]`` -> ``[n]`` token ids."""
    n, vocab = logits.shape
    out = logits.argmax(dim=-1)
    rows = [i for i, p in enumerate(params) if p.temperature > 0]
    if not rows:
        return out

    dev = logits.device
    idx = torch.tensor(rows, device=dev)
    temp = torch.tensor([params[i].temperature for i in rows], device=dev, dtype=torch.float32)
    top_k = torch.tensor([params[i].top_k or vocab for i in rows], device=dev)
    top_p = torch.tensor([params[i].top_p for i in rows], device=dev, dtype=torch.float32)

    scaled = logits[idx].float() / temp[:, None]
    sorted_logits, sorted_ids = scaled.sort(dim=-1, descending=True)
    probs = sorted_logits.softmax(dim=-1)
    rank = torch.arange(vocab, device=dev)[None, :]
    # nucleus: drop a token once the mass *before* it already reaches top_p
    drop = (rank >= top_k[:, None]) | ((probs.cumsum(-1) - probs) >= top_p[:, None])
    drop[:, 0] = False  # always keep the most likely token
    probs = probs.masked_fill(drop, 0.0)
    cdf = probs.cumsum(-1)
    total = cdf[:, -1:]
    # one uniform draw per request from that request's own generator
    u = torch.stack([torch.rand((), generator=generators[i]) for i in rows]).to(dev)
    choice = torch.searchsorted(cdf, (u[:, None] * total).clamp(max=total - 1e-9 * total))
    choice = choice.clamp(max=vocab - 1)
    out[idx] = sorted_ids.gather(1, choice).squeeze(1)
    return out
