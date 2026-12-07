"""Weight-only quantization.

``QuantLinear`` stores a linear layer's weight as int8 with one scale per
output channel and dequantizes on the fly in ``forward``. That cuts weight
memory ~4x versus fp32 (activations stay floating point). It does not by itself
make inference faster: the matmul still runs in floating point. The point of
this module is to measure the accuracy/memory trade-off honestly; pair it with
fp16 on GPU for speed.

``bits=4`` clamps values to the 4-bit range [-7, 7] to measure the accuracy
cost of 4-bit weights. The values are still stored one per int8 (no bit
packing), so the reported memory for ``bits=4`` equals that of ``bits=8``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.model import GPT


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 8):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        qmax = 2 ** (bits - 1) - 1
        w = linear.weight.detach().float()
        scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)  # per output channel
        self.register_buffer("weight_q", torch.round(w / scale).clamp(-qmax, qmax).to(torch.int8))
        self.register_buffer("scale", scale.to(linear.weight.dtype))
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.bits = bits

    def dequantized(self) -> torch.Tensor:
        return self.weight_q.to(self.scale.dtype) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantized(), self.bias)


def quantize_model(model: GPT, bits: int = 8) -> GPT:
    """Replace every linear layer inside the transformer blocks, in place.

    Embeddings and the (tied) output head are left in floating point.
    """
    for block in model.h:
        for parent in (block.attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, QuantLinear(child, bits))
    return model


def to_fp16(model: GPT) -> GPT:
    """Half precision. Intended for CUDA; most CPU kernels are slow or missing in fp16."""
    return model.half()


def model_bytes(model: nn.Module) -> int:
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) not in seen:  # tied weights are counted once
            seen.add(id(t))
            total += t.numel() * t.element_size()
    return total
