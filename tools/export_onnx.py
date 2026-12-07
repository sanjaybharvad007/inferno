"""Export the stateless forward pass to ONNX and check it against PyTorch.

    python -m tools.export_onnx --model random:gpt2 --out build/gpt2.onnx

This exports ``GPT.forward`` (full sequence in, logits out) with dynamic batch
and sequence axes. It is the starting point for an ONNX Runtime / TensorRT
backend. The cached decode path (``forward_slots``) mutates the KV cache in
place and is not exported; see docs/design.md, "What is not here yet".
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from engine.weights import load_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="random:tiny")
    ap.add_argument("--out", default="build/model.onnx")
    args = ap.parse_args()

    model = load_model(args.model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randint(0, model.cfg.vocab_size, (2, 16))
    torch.onnx.export(model, (example,), str(out), input_names=["input_ids"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                      opset_version=17, dynamo=False)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ids = torch.randint(0, model.cfg.vocab_size, (3, 37))  # different shape from the export example
    got = sess.run(None, {"input_ids": ids.numpy()})[0]
    with torch.no_grad():
        want = model(ids).numpy()
    err = float(np.abs(got - want).max())
    print(f"exported {out} ({out.stat().st_size / 2**20:.1f} MB); max |onnx - torch| = {err:.2e}")
    if err > 1e-3:
        raise SystemExit("ONNX output does not match PyTorch")


if __name__ == "__main__":
    main()
