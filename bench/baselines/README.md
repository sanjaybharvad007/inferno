# Comparing against vLLM

The comparison is only meaningful if everything except the server is held
fixed: same model, same GPU, same precision, same client, same prompts.
`bench/loadgen.py` speaks the OpenAI completions API, so it drives both
servers unchanged.

## 1. Inferno

```bash
python -m tools.convert_hf gpt2 checkpoints/gpt2
python -m server.grpc_server --model checkpoints/gpt2 --tokenizer hf:gpt2 \
       --device cuda --dtype fp16 --max-slots 128 --max-queue 512 &
INFERNO_GRPC_TARGET=localhost:50051 uvicorn server.gateway:app --port 8000 &

python -m bench.loadgen --url http://localhost:8000 \
       --concurrency 1,8,32,128 --requests-per-client 10 --max-tokens 64 --tag inferno_gpu
```

Leave `REDIS_URL` unset for benchmarks so the response cache cannot serve
repeated prompts.

## 2. vLLM

Stop Inferno first so the two do not share the GPU. Install and start vLLM's
OpenAI-compatible server following its current documentation
(https://docs.vllm.ai), serving the same `gpt2` model in half precision on
port 8001. Check the flags against the version you install; they change
between releases.

```bash
python -m bench.loadgen --url http://localhost:8001 --model gpt2 \
       --concurrency 1,8,32,128 --requests-per-client 10 --max-tokens 64 --tag vllm_gpu
```

## 3. Report

Both runs write `bench/results/http_<tag>.csv` with tokens/s, TTFT and
inter-token latency (p50, p99) per concurrency level. For the write-up:

- Plot tokens/s against concurrency for both servers on one chart.
- Report p99 inter-token latency at the concurrency you would actually run.
- Note anything that makes the comparison unequal, for example the HTTP
  gateway hop in front of Inferno, or different maximum batch sizes.
- Run each level at least three times and report the spread.

Expect vLLM to win, mainly because of paged KV memory and optimised kernels
(`docs/design.md`, section 10). The interesting result is the size of the gap
at each concurrency level and which missing feature explains it.

## Naive baseline

`python -m bench.run_local` already includes the no-cache, one-at-a-time
baseline and the single-slot KV-cache baseline, measured in-process.
