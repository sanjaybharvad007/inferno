import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "server/proto/inference_pb2.py").exists():  # same as `make proto`
    from grpc_tools import protoc
    protoc.main(["protoc", f"-I{ROOT}", f"--python_out={ROOT}", f"--grpc_python_out={ROOT}",
                 str(ROOT / "server/proto/inference.proto")])

from engine.model import GPT, PRESETS  # noqa: E402


@pytest.fixture(scope="session")
def tiny_model():
    torch.manual_seed(0)
    return GPT(PRESETS["tiny"]).eval()


def random_prompt(length: int, seed: int, vocab: int = 256) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (length,), generator=g).tolist()
