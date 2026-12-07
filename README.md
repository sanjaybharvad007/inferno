# Inferno

A continuous-batching LLM inference server built from scratch: a transformer
forward pass with a slot-based KV cache in PyTorch, a lock-free admission
scheduler in C++20, token streaming over gRPC, and an OpenAI-compatible HTTP
gateway, with metrics, load tests and deployment manifests.

It serves GPT-2 family checkpoints. The goal is to understand, measure and
explain what makes LLM serving fast, and to benchmark the result against
[vLLM](https://github.com/vllm-project/vllm) on the same model and hardware.

## Results

### CPU baseline (2 vCPUs, GPT-2 small shapes, 64-token prompt + 64 new tokens)

| Configuration | Tokens/s | Time between tokens (p50) |
|---|---:|---:|
| Naive: re-run the full sequence for every token | 8.3 | 120.5 ms |
| KV cache, one request at a time | 33.1 | 29.2 ms |
| Continuous batching, 16 concurrent requests | 161.4 | 89.2 ms |

![throughput and latency](bench/results/local_gpt2_cpu_sandbox.png)

The KV cache is worth 4x on its own; batching 16 requests is worth another
4.9x in total throughput at the cost of 3x slower individual streams. These
are single runs on a small shared VM, so treat them as the shape of the curve
rather than as precise figures. Raw data: [`bench/results/`](bench/results),
log of every run: [`docs/experiments.md`](docs/experiments.md).

### GPU and vLLM comparison

Not run yet. [`bench/baselines/README.md`](bench/baselines/README.md) has the
exact procedure: same model, same GPU, same load generator against both
servers. Put the numbers and the graph here when they exist.

### Scheduler: C++ vs the Python reference

| Slots | Waiting requests | Python (us/step) | C++ (us/step) | Speedup |
|---:|---:|---:|---:|---:|
| 8 | 16 | 3.2 | 1.0 | 3.3x |
| 32 | 256 | 20.9 | 1.4 | 14.5x |
| 128 | 1,024 | 103.7 | 2.4 | 43.7x |
| 128 | 4,096 | 684.5 | 4.7 | 146.6x |

At small backlogs either scheduler is noise next to a model step. Under a deep
backlog the Python one costs most of a millisecond per step, which matters when
a GPU decode step takes only a few. (`make bench-sched`)

## Architecture

```mermaid
flowchart LR
    C[Clients] -->|HTTP / SSE| G[Gateway<br/>FastAPI]
    G <-->|rate limit,<br/>response cache| R[(Redis)]
    G -->|gRPC stream| S[gRPC server]
    S -->|submit / cancel| Q[C++ scheduler<br/>lock-free inbox]
    subgraph Engine thread
        Q -->|plan: admit, evict| E[Engine loop]
        E --> M[GPT forward_slots<br/>PyTorch]
        M <--> K[(KV cache<br/>one slot per request)]
        E <--> P[(Prefix cache)]
    end
    E -->|tokens| S
    E --> PM[Prometheus] --> GF[Grafana]
```

Every engine step:

1. The scheduler drains its inbox and returns a plan: which cancelled requests
   to evict and which waiting requests get a free cache slot.
2. Every running request decodes one token, in one batched forward pass.
3. Newly admitted prompts are prefilled in one right-padded batch.
4. One token per row is sampled, streamed out, and finished requests leave.

Requests join and leave the batch at token granularity, so a short request is
never stuck behind a long one. [`docs/design.md`](docs/design.md) explains each
decision and its trade-off.

## Quick start

```bash
pip install -r requirements-dev.txt
make test                 # builds the C++ scheduler + gRPC stubs, runs all tests

# terminal 1: inference server (random weights; no download needed)
make serve MODEL=random:small-byte
# terminal 2: HTTP gateway
make gateway
# terminal 3
curl localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"prompt": "hello", "max_tokens": 16, "stream": true}'
```

A randomly initialised model produces meaningless text; it exists so the whole
stack and the speed benchmarks run without downloading anything. For real
output, convert GPT-2 once and serve it:

```bash
python -m tools.convert_hf gpt2 checkpoints/gpt2
python -m server.grpc_server --model checkpoints/gpt2 --tokenizer hf:gpt2 \
       --device cuda --dtype fp16 --max-slots 64 --prefix-cache-mb 512
```

Full stack with Redis, Prometheus and Grafana: `make up`, then open the
"Inferno" dashboard at http://localhost:3000.

## Benchmarks

| Command | Measures |
|---|---|
| `make bench MODEL=hf:gpt2 DEVICE=cuda` | naive vs KV cache vs batching, in-process |
| `make bench-opt MODEL=hf:gpt2 DEVICE=cuda` | fp16, int8, 4-bit, prefix cache: speed, memory, accuracy |
| `make bench-sched` | scheduler cost per step, C++ vs Python |
| `python -m bench.loadgen --url ... --concurrency 1,8,32,128` | TTFT, inter-token latency, tokens/s over HTTP (works against vLLM too) |
| `k6 run bench/k6/load.js` | end-to-end latency under sustained load |

## Tests

`make test` runs 73 Python tests and 2 C++ test binaries; `make tsan` runs the
C++ tests under ThreadSanitizer. The ones that carry the correctness argument:

| Test | Guarantees |
|---|---|
| `test_logits_match_huggingface_gpt2` | same weights give the same logits as `transformers` (1e-4) |
| `test_cached_decode_matches_full_forward` | the KV cache changes speed, not results |
| `test_padded_batch_prefill_is_exact` | padding in a batch never leaks into a request |
| `test_batched_equals_unbatched` | 32 requests through 8 slots produce exactly the tokens they produce alone |
| `test_seeded_sampling_is_independent_of_batch` | a seeded request samples the same tokens whatever shares its batch |
| `test_native_matches_python_reference` | the C++ scheduler returns identical plans to the Python spec on random workloads |
| `test_client_cancel_frees_the_slot` | a disconnect releases the batch slot |
| `test_concurrent_submit_cancel` (C++) | no request lost or double-counted, no slot double-booked, under 4 producer threads |

## Layout

```
engine/      model, KV cache, sampling, quantization, prefix cache, engine loop,
             Python reference scheduler
scheduler/   C++20 scheduler, lock-free MPMC queue, pybind11 bindings, C++ tests
server/      gRPC server, protobuf definition, HTTP gateway, Prometheus metrics
bench/       in-process benchmarks, HTTP load generator, k6 script, vLLM procedure
deploy/      Dockerfile, docker-compose, Kubernetes manifests, Grafana dashboard
tools/       checkpoint conversion, ONNX export
tests/       pytest suite
docs/        design notes and the experiment log
```

## Limitations

- GPT-2 family only (learned absolute positions, 1,024-token context).
- The KV cache reserves the full context for every slot; there is no paging.
- Quantization is weight-only with on-the-fly dequantization: it saves memory,
  not time.
- The ONNX export covers the stateless forward pass, not the cached decode step.
- One engine thread drives one device; scaling out means more replicas.
- The Docker image, compose stack and Kubernetes manifests were written but
  not yet run end to end; expect to adjust them on first use.

## License

MIT
