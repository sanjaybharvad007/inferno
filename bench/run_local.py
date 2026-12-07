"""In-process benchmark: what each engine feature buys, with no network in the way.

    python -m bench.run_local --model random:gpt2 --device cpu
    python -m bench.run_local --model hf:gpt2 --device cuda --dtype fp16 --concurrency 1,8,32,128

Three configurations are measured on the same workload:

  naive      stateless forward over the whole sequence for every token, one request at a time
  kv_cache   the engine with a single slot (KV cache, no batching)
  batched@N  the engine with N slots under closed-loop load from N clients

Throughput does not depend on the weight values, so ``random:<preset>`` gives
valid speed numbers without downloading a checkpoint.

Writes bench/results/local_<tag>.csv and a plot next to it.
"""
from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import torch

from engine.engine import InferenceEngine
from engine.quantize import quantize_model, to_fp16
from engine.sampling import GenParams
from engine.weights import load_model

RESULTS = Path(__file__).parent / "results"


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def make_prompts(n: int, length: int, vocab: int, seed: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab - 1, (length,), generator=g).tolist() for _ in range(n)]


@torch.inference_mode()
def bench_naive(model, prompts, new_tokens, device) -> dict:
    ttft, itl, total = [], [], 0
    t_start = time.perf_counter()
    for prompt in prompts:
        ids = torch.tensor([prompt], device=device)
        t0 = last = time.perf_counter()
        for i in range(new_tokens):
            tok = model(ids)[0, -1].argmax()
            sync(device)
            now = time.perf_counter()
            (ttft if i == 0 else itl).append(now - (t0 if i == 0 else last))
            last = now
            ids = torch.cat([ids, tok.view(1, 1)], dim=1)
            total += 1
    return summarize("naive", 1, total, time.perf_counter() - t_start, ttft, itl)


def bench_engine(name, model, prompts, new_tokens, concurrency, device) -> dict:
    """Closed loop: `concurrency` clients, each sends its next request when one finishes."""
    eng = InferenceEngine(model, max_slots=concurrency, max_seq_len=len(prompts[0]) + new_tokens + 1,
                          max_queue=len(prompts) + 1, max_prefill_tokens=1 << 30,
                          ignore_eos=True)  # every request generates exactly new_tokens
    params = GenParams(max_new_tokens=new_tokens)
    pending = list(prompts)
    t_sub, t_last, ttft, itl = {}, {}, [], []
    total = 0

    def launch():
        if pending:
            rid = eng.submit(pending.pop(), params, on_token)
            t_sub[rid] = time.perf_counter()

    def on_token(rid, tok, reason):
        nonlocal total
        if tok is not None:
            sync(device)
            now = time.perf_counter()
            if rid in t_last:
                itl.append(now - t_last[rid])
            else:
                ttft.append(now - t_sub[rid])
            t_last[rid] = now
            total += 1
        if reason is not None:
            launch()

    t_start = time.perf_counter()
    for _ in range(concurrency):
        launch()
    while eng.step() or eng.queue_depth():
        pass
    return summarize(name, concurrency, total, time.perf_counter() - t_start, ttft, itl)


def summarize(name, concurrency, tokens, seconds, ttft, itl) -> dict:
    return {
        "config": name, "concurrency": concurrency, "tokens": tokens, "seconds": round(seconds, 3),
        "tokens_per_s": round(tokens / seconds, 1),
        "ttft_p50_ms": round(1e3 * statistics.median(ttft), 2), "ttft_p99_ms": round(1e3 * pct(ttft, 0.99), 2),
        "itl_p50_ms": round(1e3 * statistics.median(itl), 2), "itl_p99_ms": round(1e3 * pct(itl, 0.99), 2),
    }


def plot(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batched = [r for r in rows if r["config"].startswith("batched")]
    base = {r["config"]: r for r in rows if not r["config"].startswith("batched")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    xs = [r["concurrency"] for r in batched]
    a.plot(xs, [r["tokens_per_s"] for r in batched], marker="o", label="continuous batching")
    for name, style in (("kv_cache", "--"), ("naive", ":")):
        if name in base:
            a.axhline(base[name]["tokens_per_s"], linestyle=style, color="gray", label=f"{name} (1 at a time)")
    a.set(xscale="log", xlabel="concurrent requests", ylabel="tokens / second", title="Throughput")
    a.set_xticks(xs, [str(x) for x in xs])
    a.legend()
    b.plot(xs, [r["itl_p50_ms"] for r in batched], marker="o", label="p50")
    b.plot(xs, [r["itl_p99_ms"] for r in batched], marker="s", label="p99")
    b.set(xscale="log", xlabel="concurrent requests", ylabel="ms between tokens", title="Inter-token latency")
    b.set_xticks(xs, [str(x) for x in xs])
    b.legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="random:gpt2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--quantize", type=int, default=0, choices=[0, 4, 8])
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--concurrency", default="1,2,4,8,16")
    ap.add_argument("--requests-per-client", type=int, default=3)
    ap.add_argument("--baseline-requests", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    model = load_model(args.model, args.device)
    if args.quantize:
        quantize_model(model, args.quantize)
    if args.dtype == "fp16":
        to_fp16(model)
    vocab = model.cfg.vocab_size
    levels = [int(c) for c in args.concurrency.split(",")]
    hw = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else \
        f"{platform.processor() or platform.machine()} x{torch.get_num_threads()} threads"
    title = (f"{args.model} ({model.num_params() / 1e6:.0f}M params, {args.dtype}"
             f"{f', int{args.quantize}' if args.quantize else ''}) on {hw}; "
             f"{args.prompt_len} prompt + {args.new_tokens} new tokens")
    print(title)

    warm = make_prompts(2, args.prompt_len, vocab, seed=99)
    bench_engine("warmup", model, warm, 8, 2, args.device)

    rows = [
        bench_naive(model, make_prompts(args.baseline_requests, args.prompt_len, vocab), args.new_tokens, args.device),
        bench_engine("kv_cache", model, make_prompts(args.baseline_requests, args.prompt_len, vocab),
                     args.new_tokens, 1, args.device),
    ]
    for c in levels:
        prompts = make_prompts(c * args.requests_per_client, args.prompt_len, vocab, seed=c)
        rows.append(bench_engine(f"batched@{c}", model, prompts, args.new_tokens, c, args.device))
    for r in rows:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))

    RESULTS.mkdir(exist_ok=True)
    tag = args.tag or f"{args.model.split(':')[-1].replace('/', '_')}_{args.device}"
    out = RESULTS / f"local_{tag}.csv"
    with out.open("w", newline="") as f:
        f.write(f"# {title}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, out.with_suffix(".png"), title)
    print(f"wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
