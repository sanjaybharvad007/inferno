"""Continuous-batching inference loop.

One engine thread owns the model, the KV cache and the scheduler's planning
side. Any number of other threads may call ``submit`` and ``cancel``.

Each ``step``:
  1. asks the scheduler for a plan (who was cancelled, who gets a slot),
  2. runs one decode step for every request that is already running,
  3. prefills the newly admitted prompts in one right-padded batch,
  4. samples a token for each row, streams it out and retires finished requests.

Requests therefore join and leave the batch at token granularity: a short
request never waits for a long one in the same batch to finish.
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import torch

from engine.batcher import make_scheduler
from engine.model import GPT
from engine.prefix_cache import PrefixCache
from engine.sampling import GenParams, make_generator, sample

# on_token(request_id, token_id | None, finish_reason | None)
#   token:  (id, tok, None)      end of stream: (id, None, "stop" | "length" | "cancelled")
TokenCallback = Callable[[int, "int | None", "str | None"], None]


class QueueFull(Exception):
    """The admission queue is at capacity; the caller should shed load."""


class NullMetrics:
    """No-op sink. server/metrics.py provides the Prometheus implementation."""

    def __getattr__(self, name):
        return lambda *a, **k: None


@dataclass
class _Request:
    id: int
    prompt: list[int]
    params: GenParams
    on_token: TokenCallback
    gen: torch.Generator
    t_submit: float
    stops: frozenset[int]
    slot: int = -1
    last_token: int = -1
    n_generated: int = 0
    t_last: float = 0.0
    done: bool = False


@dataclass
class EngineStats:
    steps: int = 0
    tokens_generated: int = 0
    prefill_tokens: int = 0
    requests_finished: dict[str, int] = field(default_factory=lambda: {"stop": 0, "length": 0, "cancelled": 0})


class InferenceEngine:
    def __init__(self, model: GPT, max_slots: int = 16, max_seq_len: int | None = None,
                 max_queue: int = 1024, max_prefill_tokens: int = 2048, aging_ms: int = 1000,
                 prefix_cache: PrefixCache | None = None, metrics=None,
                 scheduler=None, prefer_native_scheduler: bool = True, ignore_eos: bool = False):
        self.model = model.eval()
        self.cfg = model.cfg
        self.max_seq_len = max_seq_len or self.cfg.n_positions
        self.cache = model.new_cache(max_slots, self.max_seq_len)
        self.sched = scheduler or make_scheduler(max_slots, max_queue, max_prefill_tokens, aging_ms,
                                                 prefer_native=prefer_native_scheduler)
        self.prefix_cache = prefix_cache
        self.metrics = metrics or NullMetrics()
        self.stats = EngineStats()
        # ignore_eos: generate exactly max_new_tokens (benchmarks with fixed output length)
        self._eos = frozenset() if ignore_eos else frozenset({self.cfg.eos_token_id})
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._requests: dict[int, _Request] = {}   # submitted, not yet finished
        self._running: dict[int, _Request] = {}    # hold a slot (engine thread only)
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop = False

    # ------------------------------------------------------------------ client side
    def submit(self, prompt_ids: list[int], params: GenParams, on_token: TokenCallback) -> int:
        """Queue a request. Thread-safe. Raises ValueError or QueueFull."""
        params.validate()
        n = len(prompt_ids)
        if n < 1:
            raise ValueError("prompt is empty")
        if n >= self.max_seq_len:
            raise ValueError(f"prompt has {n} tokens; limit is {self.max_seq_len - 1}")
        if any(t < 0 or t >= self.cfg.vocab_size for t in prompt_ids):
            raise ValueError("prompt contains token ids outside the vocabulary")
        rid = next(self._ids)
        now = time.monotonic()
        req = _Request(rid, list(prompt_ids), params, on_token, make_generator(params.seed), now,
                       frozenset(params.stop_token_ids) | self._eos)
        with self._lock:
            self._requests[rid] = req
        if not self.sched.submit(rid, n, params.priority, int(now * 1000)):
            with self._lock:
                del self._requests[rid]
            self.metrics.rejected()
            raise QueueFull("admission queue is full")
        self._wake.set()
        return rid

    def cancel(self, request_id: int) -> None:
        """Stop a request. Thread-safe; a no-op if it already finished."""
        self.sched.cancel(request_id)
        self._wake.set()

    def queue_depth(self) -> int:
        return self.sched.queue_depth()

    def active_count(self) -> int:
        return len(self._running)

    def generate(self, prompt_ids: list[int], params: GenParams | None = None) -> list[int]:
        """Blocking helper: run one request to completion and return its tokens.

        Drives ``step()`` itself when the background thread is not running.
        """
        out: list[int] = []
        done = threading.Event()

        def cb(_rid, tok, reason):
            if tok is not None:
                out.append(tok)
            if reason is not None:
                done.set()

        self.submit(prompt_ids, params or GenParams(), cb)
        if self._thread is None:
            while not done.is_set():
                self.step()
        else:
            done.wait()
        return out

    # ------------------------------------------------------------------ engine side
    def _finish(self, req: _Request, reason: str) -> None:
        if req.done:
            return
        req.done = True
        if req.slot >= 0:
            self.cache.reset(req.slot)
            self._running.pop(req.id, None)
        with self._lock:
            self._requests.pop(req.id, None)
        self.stats.requests_finished[reason] += 1
        self.metrics.finished(reason, req.n_generated, time.monotonic() - req.t_submit)
        req.on_token(req.id, None, reason)

    def _emit(self, reqs: list[_Request], tokens: torch.Tensor) -> None:
        now = time.monotonic()
        for req, tok in zip(reqs, tokens.tolist()):
            if tok in req.stops:
                self.sched.finish(req.id)
                self._finish(req, "stop")
                continue
            if req.n_generated == 0:
                self.metrics.first_token(now - req.t_submit)
            else:
                self.metrics.inter_token(now - req.t_last)
            req.t_last = now
            req.n_generated += 1
            req.last_token = tok
            self.stats.tokens_generated += 1
            req.on_token(req.id, tok, None)
            # stop when the budget is spent or the next token would not fit in the slot
            if (req.n_generated >= req.params.max_new_tokens
                    or len(req.prompt) + req.n_generated > self.max_seq_len):
                self.sched.finish(req.id)
                self._finish(req, "length")

    def _sample(self, logits: torch.Tensor, reqs: list[_Request]) -> torch.Tensor:
        return sample(logits, [r.params for r in reqs], [r.gen for r in reqs])

    @torch.inference_mode()
    def step(self) -> bool:
        """Run one scheduling + model step. Returns False if there was nothing to do."""
        t0 = time.perf_counter()
        plan = self.sched.plan()
        dev = self.model.device

        for rid in plan.dropped:
            req = self._requests.get(rid)
            if req is not None:
                self._finish(req, "cancelled")
        for rid, _slot in plan.evict:
            req = self._running.get(rid)
            if req is not None:
                self._finish(req, "cancelled")

        decoding = list(self._running.values())
        admitted: list[_Request] = []
        for rid, slot in plan.admit:
            req = self._requests[rid]
            req.slot = slot
            self.cache.reset(slot)
            self._running[rid] = req
            admitted.append(req)

        if not decoding and not admitted:
            return False

        if decoding:
            slots = torch.tensor([r.slot for r in decoding], device=dev)
            toks = torch.tensor([[r.last_token] for r in decoding], device=dev)
            logits = self.model.forward_slots(self.cache, slots, toks)
            self._emit(decoding, self._sample(logits, decoding))

        if admitted:
            self._prefill(admitted, dev)

        self.stats.steps += 1
        self.metrics.step(len(decoding), len(admitted), time.perf_counter() - t0,
                          self.sched.queue_depth(), len(self._running))
        return True

    def _prefill(self, reqs: list[_Request], dev) -> None:
        chunks: list[list[int]] = []
        store: list[_Request] = []
        for req in reqs:
            start = 0
            if self.prefix_cache is not None:
                hit = self.prefix_cache.lookup(req.prompt)
                if hit is not None:
                    k, v, start = hit
                    self.cache.restore(req.slot, k, v, start)
                    self.metrics.prefix_hit(start)
                if not self.prefix_cache.covers(req.prompt):
                    store.append(req)
            chunks.append(req.prompt[start:])
        lens = torch.tensor([len(c) for c in chunks], device=dev)
        width = int(lens.max())
        toks = torch.tensor([c + [0] * (width - len(c)) for c in chunks], device=dev)
        slots = torch.tensor([r.slot for r in reqs], device=dev)
        logits = self.model.forward_slots(self.cache, slots, toks, lens)
        self.stats.prefill_tokens += int(lens.sum())
        for req in store:  # snapshot before decode appends to the slot
            k, v = self.cache.snapshot(req.slot, len(req.prompt))
            self.prefix_cache.store(req.prompt, k, v)
        self._emit(reqs, self._sample(logits, reqs))

    # ------------------------------------------------------------------ thread loop
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="inferno-engine", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop:
            if not self.step():
                self._wake.wait(timeout=0.05)
                self._wake.clear()

    def stop(self) -> None:
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
