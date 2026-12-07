"""Download a GPT-2 checkpoint once and save it in Inferno's native format.

    python -m tools.convert_hf gpt2 checkpoints/gpt2

The serving image then needs neither `transformers` nor network access:

    python -m server.grpc_server --model checkpoints/gpt2 --tokenizer hf:gpt2
"""
import sys

from engine.weights import from_pretrained, save_checkpoint

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model = from_pretrained(sys.argv[1])
    save_checkpoint(model, sys.argv[2])
    print(f"saved {sys.argv[1]} ({model.num_params() / 1e6:.0f}M params) to {sys.argv[2]}")
