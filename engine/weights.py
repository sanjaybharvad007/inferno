"""Loading and saving weights.

* ``load_hf_state_dict`` maps a Hugging Face GPT-2 state dict onto ``GPT``.
  HF stores attention/MLP weights in ``Conv1D`` layout ``[in, out]``; ``GPT``
  uses ``nn.Linear`` layout ``[out, in]``, so those are transposed.
* ``from_pretrained`` downloads a GPT-2 checkpoint with ``transformers``
  (only needed once, at conversion time).
* ``save_checkpoint`` / ``load_checkpoint`` use a plain native format so the
  serving image does not need ``transformers`` at all.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from engine.model import GPT, PRESETS, ModelConfig

_CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def load_hf_state_dict(model: GPT, hf_sd: dict[str, torch.Tensor]) -> None:
    sd = {}
    for name, tensor in hf_sd.items():
        key = name.removeprefix("transformer.")
        if key.endswith((".attn.bias", ".attn.masked_bias")):  # causal-mask buffers, not weights
            continue
        sd[key] = tensor.t() if key.endswith(_CONV1D) else tensor
    sd.setdefault("lm_head.weight", sd["wte.weight"])
    model.load_state_dict(sd, strict=True)


def from_pretrained(name: str = "gpt2") -> GPT:
    from transformers import GPT2LMHeadModel  # imported lazily: optional dependency

    hf = GPT2LMHeadModel.from_pretrained(name)
    c = hf.config
    cfg = ModelConfig(vocab_size=c.vocab_size, n_positions=c.n_positions, n_embd=c.n_embd,
                      n_layer=c.n_layer, n_head=c.n_head, eos_token_id=c.eos_token_id)
    model = GPT(cfg)
    load_hf_state_dict(model, hf.state_dict())
    return model.eval()


def save_checkpoint(model: GPT, path: str | Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(model.cfg.to_dict(), indent=2))
    torch.save(model.state_dict(), path / "model.pt")


def load_checkpoint(path: str | Path, device: str = "cpu") -> GPT:
    path = Path(path)
    cfg = ModelConfig(**json.loads((path / "config.json").read_text()))
    model = GPT(cfg)
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


def load_model(spec: str, device: str = "cpu", seed: int = 0) -> GPT:
    """Resolve a model spec.

    ``random:<preset>``  randomly initialised weights (tests, throughput benchmarks)
    ``hf:<name>``        download a GPT-2 checkpoint via transformers
    ``<path>``           native checkpoint directory written by ``save_checkpoint``
    """
    if spec.startswith("random:"):
        torch.manual_seed(seed)
        return GPT(PRESETS[spec.split(":", 1)[1]]).to(device).eval()
    if spec.startswith("hf:"):
        return from_pretrained(spec.split(":", 1)[1]).to(device)
    return load_checkpoint(spec, device)
