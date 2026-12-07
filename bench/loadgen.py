"""HTTP load generator for any OpenAI-compatible /v1/completions endpoint.

Works unchanged against the Inferno gateway and against vLLM, which is what
makes the comparison fair: same client, same prompts, same measurement.

    python -m bench.loadgen --url http://localhost:8000 --concurrency 1,8,32 --tag inferno
    python -m bench.loadgen --url http://localhost:8001 --model <served-model> --concurrency 1,8,32 --tag vllm

Closed loop: N clients, each sends its next request as soon as the previous
one finishes. Streaming is used so time-to-first-token and inter-token gaps
are measured at the client. Tokens are counted from the final usage block when
the server sends one, otherwise as one token per streamed event.

Appends one row per concurrency level to bench/results/http_<tag>.csv.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import time
from pathlib import Path

import httpx

RESULTS = Path(__file__).parent / "results"
WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have "
         "an had they you were their one all we can her has there been if more when will would who so no").split()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def make_prompt(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words))


async def one_request(client: httpx.AsyncClient, url: str, body: dict, out: dict) -> None:
    t0 = last = time.perf_counter()
    events, usage_tokens, first = 0, None, True
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=body) as r:
            if r.status_code != 200:
                await r.aread()
                out["errors"][r.status_code] = out["errors"].get(r.status_code, 0) + 1
                return
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if "error" in data:
                    out["errors"]["stream"] = out["errors"].get("stream", 0) + 1
                    return
                if data.get("usage"):
                    usage_tokens = data["usage"].get("completion_tokens")
                choice = (data.get("choices") or [None])[0]
                # a token event: has text, or is a mid-stream event with withheld text
                if choice is None or not (choice.get("text") or choice.get("finish_reason") is None):
                    continue
                now = time.perf_counter()
                if first:
                    out["ttft"].append(now - t0)
                    first = False
                else:
                    out["itl"].append(now - last)
                last = now
                events += 1
    except httpx.HTTPError as e:
        out["errors"][type(e).__name__] = out["errors"].get(type(e).__name__, 0) + 1
        return
    out["e2e"].append(time.perf_counter() - t0)
    out["tokens"] += usage_tokens if usage_tokens is not None else events
    out["ok"] += 1


async def run_level(args, concurrency: int) -> dict:
    rng = random.Random(concurrency)
    out = {"ttft": [], "itl": [], "e2e": [], "tokens": 0, "ok": 0, "errors": {}}
    remaining = concurrency * args.requests_per_client
    limits = httpx.Limits(max_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        async def worker():
            nonlocal remaining
            while remaining > 0:
                remaining -= 1
                body = {"model": args.model, "prompt": make_prompt(rng, args.prompt_words),
                        "max_tokens": args.max_tokens, "temperature": 0, "stream": True,
                        "stream_options": {"include_usage": True}}
                await one_request(client, args.url, body, out)

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    ms = lambda x: round(1e3 * x, 2)  # noqa: E731
    return {
        "concurrency": concurrency, "requests_ok": out["ok"], "errors": json.dumps(out["errors"]) if out["errors"] else "",
        "seconds": round(wall, 2), "tokens": out["tokens"], "tokens_per_s": round(out["tokens"] / wall, 1),
        "ttft_p50_ms": ms(pct(out["ttft"], 0.5)), "ttft_p99_ms": ms(pct(out["ttft"], 0.99)),
        "itl_p50_ms": ms(pct(out["itl"], 0.5)), "itl_p99_ms": ms(pct(out["itl"], 0.99)),
        "e2e_p50_ms": ms(pct(out["e2e"], 0.5)), "e2e_p99_ms": ms(pct(out["e2e"], 0.99)),
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="inferno")
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--requests-per-client", type=int, default=5)
    ap.add_argument("--prompt-words", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"http_{args.tag}.csv"
    rows = []
    for c in (int(x) for x in args.concurrency.split(",")):
        row = await run_level(args, c)
        rows.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items() if v != ""))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    asyncio.run(main())
