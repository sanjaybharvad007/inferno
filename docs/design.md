# Design notes

Each section states a decision, why it was made, and what it costs.

## 1. One function for prefill, decode and cache resume

`GPT.forward_slots(cache, slots, tokens, tok_lens)` appends a chunk of tokens
to each selected cache slot and returns next-token logits. Prefill is a long
chunk into an empty slot, decode is a one-token chunk, and resuming from the
prefix cache is a medium chunk into a partly filled slot.

*Why:* three code paths would be three places for the mask arithmetic to go
wrong. With one path, `test_chunked_extension_of_warm_slots` covers all three.

*Cost:* decode pays for generality it does not need (building a `[n, 1, 1, T]`
mask). A specialised decode path is an obvious optimisation once profiling on
a GPU says it matters.

## 2. Right padding, and why it is exact

A batch of prompts with different lengths is padded on the right. Query `j` of
row `i` may attend to cache positions `p <= start_i + j`, so real tokens never
see padding. Padded positions are not written to the cache at all (the write
uses a boolean mask), so nothing has to be cleaned up afterwards.

*Why:* left padding needs per-row position offsets and leaves garbage in the
cache. Right padding plus a causal mask is exact by construction, which
`test_padded_batch_prefill_is_exact` checks against unbatched runs.

## 3. Slot-based KV cache

`k[layer, slot, head, position, head_dim]`, pre-allocated for
`max_slots x max_seq_len`. A request owns one slot for its lifetime.

*Why:* admission is O(1), no allocation happens on the hot path, and reading a
batch is one advanced-index gather.

*Cost:* memory is reserved for the worst case. GPT-2 small with 32 slots and
1,024 positions needs about 2.4 GB in fp32 however short the requests are. vLLM's
PagedAttention allocates fixed-size blocks on demand instead; that is the
largest structural gap between this engine and vLLM. The gather also copies
`n x H x T x Dh` per layer per step; a paged or contiguous-view design avoids
that copy.

## 4. Continuous batching

The batch is re-formed every token. The loop is: plan, decode running
requests, prefill admitted ones, sample, emit.

*Why:* with static batching a 10-token request waits for the 500-token request
next to it. Here it leaves after 10 steps and its slot is reused immediately.

*Cost:* prefill and decode share a step, so a large prefill stalls every
running stream (visible as p99 inter-token latency). The scheduler's prefill
token budget bounds that stall; chunked prefill (splitting one long prompt
across several steps) would bound it further and is not implemented.

## 5. Scheduling policy

Waiting requests are ordered by `priority * aging_ms - enqueue_ms`.

Intended behaviour is "priority, plus one level for every `aging_ms` waited".
Effective priority at time `now` is `priority + (now - enqueue) / aging_ms`.
Multiplying by `aging_ms` gives `priority * aging_ms + now - enqueue`, and
since `now` is the same for every waiting request, ordering by the static
score `priority * aging_ms - enqueue` is identical. So the queue never needs
re-sorting as time passes, the score is an exact integer, and both scheduler
implementations agree bit for bit.

Admission is strictly in order and stops at the first request that does not
fit the step's prefill budget, except that the first admission of a step always
goes through. Skipping ahead to smaller prompts would raise throughput
slightly and starve large prompts.

## 6. Why the scheduler is C++ and the model is not

The model step is one batched PyTorch call; rewriting it in C++ would
re-implement what the framework already does on the GPU. The scheduler is
different: it is branchy, pointer-chasing bookkeeping that runs between every
model step and is called from many request threads.

- Request threads push `submit` / `cancel` ops into a bounded lock-free MPMC
  queue (Vyukov's design). They never take a lock or touch ordered state.
- The engine thread drains that inbox at the start of `plan()`. Submits and
  cancels share one queue, so a cancel can never overtake its own submit.
- Waiting requests live in an ordered map plus an id index, so cancellation of
  a queued request is O(log n) and is reported in the very next plan.

`engine/batcher.py` is the specification. `tests/test_scheduler.py` fuzzes
both implementations with the same random workloads and requires identical
plans. `make bench-sched` measures the difference; see the README table.

*Honest accounting:* at 8 slots and a short queue the C++ scheduler saves about
2 microseconds per step, which is nothing next to the model. It earns its keep
only under deep backlogs or very fast decode steps.

## 7. Sampling that does not depend on batch composition

Every request owns a `torch.Generator`. Each step draws one uniform number per
sampling request from its own generator and inverts that request's CDF.

*Why:* with a single shared generator, a seeded request would produce
different text depending on what else is in the batch. That makes bugs
unreproducible and makes response caching for seeded requests wrong.

## 8. Prefix cache

In a causal model the KV entries at position `i` depend only on tokens
`0..i`. Two prompts that share their first `m` tokens share their first `m`
KV positions, so the engine keeps an LRU of prompt KV snapshots, finds the
longest common prefix with a new prompt, copies those positions into the slot
and prefills only the remainder.

*Cost:* each entry is `2 x L x H x P x Dh` floats (about 73 KB per token for
GPT-2 small in fp32), lookups are a linear scan over at most 64 entries, and a
hit costs a memory copy. On the CPU benchmark the prefix cache cut prefill
tokens by 82% but did not improve throughput measurably, because generation
dominated that workload. It should matter more with long shared system
prompts and short outputs.

## 9. Backpressure, cancellation, deadlines

- The admission queue is bounded. When it is full `submit` fails immediately,
  gRPC returns `RESOURCE_EXHAUSTED` and the gateway returns 429. Shedding load
  early is better than queueing requests that will time out anyway.
- A cancelled or timed-out call runs the handler's `finally`, which calls
  `engine.cancel`. The slot is freed at the next plan, i.e. within one step.
- The gateway reads the first chunk of a stream before sending HTTP 200, so
  admission errors are real HTTP statuses rather than errors inside a stream.
- If Redis is down, rate limiting and caching fail open.

## 10. What is not here yet

Ordered by expected impact:

1. Paged KV cache (removes worst-case reservation and the per-step gather).
2. Chunked prefill, to cap the stall a long prompt imposes on running streams.
3. A compiled decode step (`torch.compile`, or ONNX Runtime / TensorRT with
   the cache as explicit inputs and outputs).
4. Modern architectures: rotary positions, RMSNorm, grouped-query attention.
5. Real quantized kernels (int8 matmul) instead of dequantize-then-fp32.
6. Multi-GPU: one engine per device behind the same scheduler.
