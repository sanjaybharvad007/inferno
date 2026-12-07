# Experiment log

One entry per benchmark run: date, hardware, exact command, result, and what
was learned. Raw CSVs live in `bench/results/`. Add new entries at the top.

---

## 2026-12-06: CPU baseline

**Hardware:** shared cloud VM, 2 vCPUs, no GPU. PyTorch 2.15, 2 threads.
**Model:** GPT-2 small shapes (124M parameters), random weights, fp32.
Speed does not depend on weight values, so random weights are fine here.

### Naive vs KV cache vs continuous batching

`python -m bench.run_local --model random:gpt2 --device cpu --concurrency 1,2,4,8,16 --requests-per-client 2`

| Config | Tokens/s | TTFT p50 (ms) | ITL p50 (ms) | ITL p99 (ms) |
|---|---:|---:|---:|---:|
| naive | 8.3 | 108.1 | 120.5 | 147.2 |
| kv_cache | 33.1 | 86.9 | 29.2 | 34.2 |
| batched@1 | 37.4 | 75.6 | 25.8 | 28.1 |
| batched@2 | 67.8 | 107.3 | 27.9 | 32.6 |
| batched@4 | 73.6 | 220.6 | 55.2 | 66.2 |
| batched@8 | 90.5 | 371.3 | 83.9 | 94.2 |
| batched@16 | 161.4 | 687.9 | 89.2 | 97.4 |

- The KV cache gives 4x: decode cost stops growing with sequence length.
- Batching 16 requests gives 4.9x the single-stream throughput.
- Scaling is uneven between 2 and 8 (67.8, 73.6, 90.5) and then jumps at 16.
  This is one run per level on a shared 2-vCPU machine, so some of that is
  noise. Re-run with more requests per level, on dedicated hardware, before
  drawing conclusions about the curve's shape.
- TTFT grows with concurrency because all clients start at once and their
  prefills share the first steps.

### Optimizations

`python -m bench.optimizations --model random:gpt2 --device cpu`

| Variant | Tokens/s | Weights (MB) | Top-1 agreement | Logit cosine |
|---|---:|---:|---:|---:|
| fp32 | 92.9 | 474.7 | 1.000 | 1.00000 |
| int8 weights | 93.9 | 232.0 | 0.941 | 0.99971 |
| 4-bit weights (unpacked) | 104.4 | 232.0 | 0.348 | 0.91722 |

| Shared-prefix workload | Tokens/s | Prefill tokens |
|---|---:|---:|
| no prefix cache | 42.5 | 1,024 |
| prefix cache | 39.1 | 184 |

- int8 halves weight memory (the embedding table stays fp32, which is why it
  is not 4x) and does not change speed: weights are dequantized every forward
  pass and the matmul is still fp32. Throughput differences between these rows
  are within run-to-run noise (an earlier run of the same command gave 96.1,
  81.3 and 83.9).
- Agreement numbers are from random weights, whose logits are nearly flat, so
  tiny errors flip the argmax. They overstate the damage. Re-measure with real
  weights (`--model hf:gpt2`) before quoting them.
- The prefix cache removed 82% of prefill work and throughput did not improve.
  With 56 shared prompt tokens against 32 generated tokens per request,
  generation dominates. Did not help here; expected to help with long system
  prompts and short answers. Not yet tested.

### Scheduler overhead

`python -m bench.scheduler_overhead`

| Slots | Backlog | Churn/step | Python (us/step) | C++ (us/step) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 1 | 3.2 | 1.0 | 3.3x |
| 32 | 256 | 2 | 20.9 | 1.4 | 14.5x |
| 128 | 1,024 | 4 | 103.7 | 2.4 | 43.7x |
| 128 | 4,096 | 8 | 684.5 | 4.7 | 146.6x |

- The Python reference re-sorts the waiting set on every plan, so its cost
  grows with the backlog; the C++ scheduler keeps an ordered map.
- Against a 25 ms CPU decode step both are negligible. The C++ version starts
  to matter when steps take a few milliseconds and the queue is deep.

### HTTP path (smoke test only)

Engine server + gateway + Redis on the same VM, `random:small-byte` model,
`python -m bench.loadgen --concurrency 1,8 --requests-per-client 3 --max-tokens 32`:
243 tokens/s at concurrency 1 and 693 tokens/s at concurrency 8. A streaming
client killed mid-response showed up as `inferno_requests_total{reason="cancelled"} 1`
with `active: 0` immediately afterwards.

---

## To do

- [ ] GPU run: `make bench MODEL=hf:gpt2 DEVICE=cuda` with `--dtype fp16`,
      concurrency 1, 8, 32, 128.
- [ ] vLLM comparison on the same GPU (see `bench/baselines/README.md`).
- [ ] Optimization table with real weights.
- [ ] Prefix cache on a long-system-prompt, short-answer workload.
