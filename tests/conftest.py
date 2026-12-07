import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.model import GPT, PRESETS  # noqa: E402


@pytest.fixture(autouse=True)
def _seed_everything():
    """Every test starts from the same RNG state, so random inputs are reproducible."""
    torch.manual_seed(1234)


@pytest.fixture(scope="session")
def tiny_model():
    torch.manual_seed(0)
    return GPT(PRESETS["tiny"]).eval()


def random_prompt(length: int, seed: int, vocab: int = 256) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (length,), generator=g).tolist()
