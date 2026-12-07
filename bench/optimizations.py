"""One row per optimization: speed, memory and accuracy against the fp32 baseline.

    python -m bench.optimizations --model random:gpt2 --device cpu
    python -m bench.optimizations --model hf:gpt2 --device cuda

Rows: fp32, int8 weights, 4-bit weights, fp16 (CUDA only), and the prefix cache
on a workload where every prompt shares a system prompt. Accuracy columns
compare next-token logits with the fp32 model on the same inputs; with random
weights they measure numerical error only, so re-run with real weights
(``hf:gpt2``) before quoting them.

Writes bench/results/optimizations_<tag>.csv.
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from bench.run_local import make_prompts
from engine.engine import InferenceEngine
from engine.prefix_cache import PrefixCache
from engine.quantize import model_bytes, quantize_model, to_fp16
from engine.sampling import GenParams
from engine.weights import load_model

RESULTS = Path(__file__).parent / "results"


def throughput(model, prompts, new_tokens, slots, device, prefix_cache=None) -> tuple[float, int]:
    eng = InferenceEngine(model, max_slots=slots, max_seq_len=len(prompts[0]) + new_tokens + 1,
                          max_queue=len(prompts) + 1, prefix_cache=prefix_cache, ignore_eos=True)
    done = [0]

    def cb(_rid, tok, _reason):
        done[0] += tok is not None

    t0 = time.perf_counter()
    for p in prompts:
        eng.submit(p, GenParams(max_new_tokens=new_tokens), cb)
    while eng.step() or eng.queue_depth():
        pass
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return done[0] / (time.perf_counter() - t0), eng.stats.prefill_tokens


@torch.inference_mode()
def agreement(model, ref_logits, ids) -> tuple[float, float]:
    out = model(ids).double()
    ref_logits = ref_logits.double()
    top1 = (out.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    cos = torch.cosine_similarity(out.flatten(), ref_logits.flatten(), dim=0).item()
    return top1, cos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="random:gpt2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    base = load_model(args.model, args.device)
    vocab = base.cfg.vocab_size
    prompts = make_prompts(args.requests, args.prompt_len, vocab)
    probe = torch.tensor(make_prompts(4, args.prompt_len, vocab, seed=7), device=args.device)
    with torch.inference_mode():
        ref = base(probe).float()

    variants = [("fp32", base), ("int8 weights", quantize_model(copy.deepcopy(base), 8)),
                ("4-bit weights (unpacked)", quantize_model(copy.deepcopy(base), 4))]
    if args.device.startswith("cuda"):
        variants.append(("fp16", to_fp16(copy.deepcopy(base))))

    throughput(base, prompts[:2], 4, 2, args.device)  # warm-up
    rows = []
    for name, model in variants:
        tps, _ = throughput(model, prompts, args.new_tokens, args.slots, args.device)
        top1, cos = agreement(model, ref, probe)
        rows.append({"variant": name, "tokens_per_s": round(tps, 1), "weights_mb": round(model_bytes(model) / 2**20, 1),
                     "top1_agreement": round(top1, 4), "logit_cosine": round(cos, 5), "prefill_tokens": ""})

    # prefix cache: every prompt = shared system prompt + a short unique suffix
    system = make_prompts(1, args.prompt_len - 8, vocab, seed=3)[0]
    shared = [system + s for s in make_prompts(args.requests, 8, vocab, seed=4)]
    for name, pc in (("shared-prefix workload, no prefix cache", None),
                     ("shared-prefix workload, prefix cache", PrefixCache(min_tokens=8))):
        # one slot so each prompt is admitted after the previous one has populated the cache
        tps, prefill = throughput(base, shared, args.new_tokens, 1, args.device, pc)
        rows.append({"variant": name, "tokens_per_s": round(tps, 1), "weights_mb": "", "top1_agreement": "",
                     "logit_cosine": "", "prefill_tokens": prefill})

    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items() if v != ""))
    RESULTS.mkdir(exist_ok=True)
    tag = args.tag or f"{args.model.split(':')[-1]}_{args.device}"
    path = RESULTS / f"optimizations_{tag}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
