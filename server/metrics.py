"""Prometheus metrics for the engine. Plugs into InferenceEngine(metrics=...)."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, REGISTRY

_LATENCY = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
_BATCH = (0, 1, 2, 4, 8, 16, 32, 64, 128)


class EngineMetrics:
    def __init__(self, registry: CollectorRegistry = REGISTRY):
        r = registry
        self.requests = Counter("inferno_requests_total", "Finished requests", ["reason"], registry=r)
        self.rejects = Counter("inferno_requests_rejected_total", "Requests shed because the queue was full", registry=r)
        self.tokens = Counter("inferno_generated_tokens_total", "Tokens generated", registry=r)
        self.ttft = Histogram("inferno_time_to_first_token_seconds", "Submit to first token", buckets=_LATENCY, registry=r)
        self.itl = Histogram("inferno_inter_token_seconds", "Gap between consecutive tokens of a request", buckets=_LATENCY, registry=r)
        self.e2e = Histogram("inferno_request_seconds", "Submit to finish", buckets=_LATENCY, registry=r)
        self.step_time = Histogram("inferno_step_seconds", "One engine step (decode + prefill)", buckets=_LATENCY, registry=r)
        self.decode_batch = Histogram("inferno_decode_batch_size", "Rows decoded per step", buckets=_BATCH, registry=r)
        self.prefill_batch = Histogram("inferno_prefill_batch_size", "Prompts prefilled per step", buckets=_BATCH, registry=r)
        self.queue = Gauge("inferno_queue_depth", "Requests waiting for a slot", registry=r)
        self.active = Gauge("inferno_active_requests", "Requests holding a slot", registry=r)
        self.prefix_hits = Counter("inferno_prefix_cache_hits_total", "Prompts that reused cached prefix KV", registry=r)
        self.prefix_tokens = Counter("inferno_prefix_cache_tokens_saved_total", "Prompt tokens not recomputed", registry=r)

    # --- hooks called by the engine ---------------------------------------------
    def rejected(self):
        self.rejects.inc()

    def finished(self, reason: str, n_tokens: int, seconds: float):
        self.requests.labels(reason).inc()
        self.e2e.observe(seconds)

    def first_token(self, seconds: float):
        self.ttft.observe(seconds)
        self.tokens.inc()

    def inter_token(self, seconds: float):
        self.itl.observe(seconds)
        self.tokens.inc()

    def step(self, n_decode: int, n_prefill: int, seconds: float, queue_depth: int, active: int):
        self.step_time.observe(seconds)
        self.decode_batch.observe(n_decode)
        if n_prefill:
            self.prefill_batch.observe(n_prefill)
        self.queue.set(queue_depth)
        self.active.set(active)

    def prefix_hit(self, tokens: int):
        self.prefix_hits.inc()
        self.prefix_tokens.inc(tokens)
