"""GPT-2 family decoder-only transformer with a slot-based KV cache.

Two execution paths share the same weights:

* ``GPT.forward``       - stateless full-sequence forward. Reference path, used
                          for correctness tests and the "no cache" baseline.
* ``GPT.forward_slots`` - stateful path used by the serving engine. Appends a
                          chunk of tokens to each selected cache slot and
                          returns next-token logits. Prefill (many tokens, empty
                          slot), decode (one token) and prefix-cache resume
                          (some tokens, warm slot) are all the same call.

Parameter names mirror the Hugging Face GPT-2 checkpoint layout so weights can
be loaded directly (see ``engine.weights``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    eos_token_id: int = 50256

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    # tiny configs for tests / laptops (byte-level vocab: 256 bytes + EOS)
    "tiny": ModelConfig(vocab_size=257, n_positions=256, n_embd=64, n_layer=2, n_head=4, eos_token_id=256),
    "small-byte": ModelConfig(vocab_size=257, n_positions=512, n_embd=256, n_layer=6, n_head=8, eos_token_id=256),
    # real GPT-2 shapes
    "gpt2": ModelConfig(),
    "gpt2-medium": ModelConfig(n_embd=1024, n_layer=24, n_head=16),
    "gpt2-large": ModelConfig(n_embd=1280, n_layer=36, n_head=20),
    "gpt2-xl": ModelConfig(n_embd=1600, n_layer=48, n_head=25),
}


class KVCache:
    """Pre-allocated key/value cache with one row ("slot") per in-flight request.

    Layout: ``k[layer, slot, head, position, head_dim]`` (same for ``v``).
    ``lengths[slot]`` is the number of valid positions in that slot.

    Trade-off: every slot reserves ``max_seq_len`` positions up front, so memory
    is ``2 * L * S * H * T * Dh`` floats regardless of load. A paged allocator
    (as in vLLM's PagedAttention) removes that waste; see docs/design.md.
    """

    def __init__(self, cfg: ModelConfig, max_slots: int, max_seq_len: int,
                 device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32):
        if max_seq_len > cfg.n_positions:
            raise ValueError(f"max_seq_len {max_seq_len} exceeds model context {cfg.n_positions}")
        shape = (cfg.n_layer, max_slots, cfg.n_head, max_seq_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.lengths = torch.zeros(max_slots, dtype=torch.long, device=device)
        self.max_slots = max_slots
        self.max_seq_len = max_seq_len

    def reset(self, slot: int) -> None:
        self.lengths[slot] = 0

    def snapshot(self, slot: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy the first ``length`` positions of a slot: ``[L, H, length, Dh]``."""
        return self.k[:, slot, :, :length].clone(), self.v[:, slot, :, :length].clone()

    def restore(self, slot: int, k: torch.Tensor, v: torch.Tensor, length: int) -> None:
        self.k[:, slot, :, :length] = k[:, :, :length]
        self.v[:, slot, :, :length] = v[:, :, :length]
        self.lengths[slot] = length

    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd

    def _split(self, x: torch.Tensor):
        n, t, _ = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        shape = (n, t, self.n_head, self.n_embd // self.n_head)
        return q.view(shape), k.view(shape), v.view(shape)  # [n, t, H, Dh]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, c = x.shape
        q, k, v = (a.transpose(1, 2) for a in self._split(x))  # [n, H, t, Dh]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).reshape(n, t, c))

    def forward_slots(self, x, cache: KVCache, layer: int, slot_idx, valid, rows, pos, mask, tk: int):
        n, t, c = x.shape
        q, k, v = self._split(x)
        # write only real (non-padding) new keys/values into their slots
        cache.k[layer][rows, :, pos] = k[valid]
        cache.v[layer][rows, :, pos] = v[valid]
        keys = cache.k[layer, slot_idx, :, :tk]  # [n, H, tk, Dh]
        vals = cache.v[layer, slot_idx, :, :tk]
        y = F.scaled_dot_product_attention(q.transpose(1, 2), keys, vals, attn_mask=mask)
        return self.c_proj(y.transpose(1, 2).reshape(n, t, c))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))

    def forward_slots(self, x, *args):
        x = x + self.attn.forward_slots(self.ln_1(x), *args)
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    @property
    def device(self) -> torch.device:
        return self.wte.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.ln_f.weight.dtype

    def new_cache(self, max_slots: int, max_seq_len: int | None = None) -> KVCache:
        return KVCache(self.cfg, max_slots, max_seq_len or self.cfg.n_positions, self.device, self.dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Stateless forward. ``input_ids [n, t]`` -> logits ``[n, t, vocab]``."""
        _, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device)
        x = self.wte(input_ids) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def forward_slots(self, cache: KVCache, slot_idx: torch.Tensor, tokens: torch.Tensor,
                      tok_lens: torch.Tensor | None = None, return_all: bool = False) -> torch.Tensor:
        """Append ``tokens`` to cache slots and return next-token logits.

        slot_idx  [n]    distinct cache slots to extend
        tokens    [n, t] new token ids, right-padded
        tok_lens  [n]    real token count per row (default: t for every row)

        Returns logits ``[n, vocab]`` at each row's last real token, or
        ``[n, t, vocab]`` if ``return_all``. Right-padding is exact: padded
        positions are never written to the cache and never attended to.
        """
        n, t = tokens.shape
        dev = tokens.device
        if tok_lens is None:
            tok_lens = torch.full((n,), t, dtype=torch.long, device=dev)
        start = cache.lengths[slot_idx]  # [n]
        end = start + tok_lens
        tk = int(end.max())
        if tk > cache.max_seq_len:
            raise ValueError(f"slot overflow: need {tk} positions, cache holds {cache.max_seq_len}")

        steps = torch.arange(t, device=dev)
        abs_pos = start[:, None] + steps[None, :]  # [n, t] absolute position of each new token
        valid = steps[None, :] < tok_lens[:, None]  # [n, t] real vs padding
        rows = slot_idx[:, None].expand(n, t)[valid]  # flat slot index per real token
        pos = abs_pos[valid]  # flat position per real token
        # query j of row i may attend to cache positions p <= start_i + j
        mask = (torch.arange(tk, device=dev)[None, None, :] <= abs_pos[:, :, None])[:, None]  # [n,1,t,tk]

        x = self.wte(tokens) + self.wpe(abs_pos.clamp(max=self.cfg.n_positions - 1))
        for layer, block in enumerate(self.h):
            x = block.forward_slots(x, cache, layer, slot_idx, valid, rows, pos, mask, tk)
        cache.lengths[slot_idx] = end

        if return_all:
            return self.lm_head(self.ln_f(x))
        last = x[torch.arange(n, device=dev), tok_lens - 1]  # [n, C]
        return self.lm_head(self.ln_f(last))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
