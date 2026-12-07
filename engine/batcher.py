"""Reference scheduler in pure Python.

This is the specification for the C++ scheduler in ``scheduler/``: both expose
the same interface and must produce identical plans for the same sequence of
calls (enforced by tests/test_scheduler.py). The engine uses the native one
when it has been built and falls back to this one otherwise.

Policy
------
* Requests wait in a priority queue ordered by
  ``score = priority * aging_ms - enqueue_ms`` (higher first, FIFO on ties).
  Because every waiting request ages at the same rate, this static score gives
  exactly the ordering of "priority plus time waited / aging_ms": a low priority
  request overtakes a higher priority one that arrived ``aging_ms`` later per
  priority level, so nothing starves.
* Each step admits waiting requests into free cache slots, in order, until the
  step's prefill token budget is used up. The first admission of a step always
  goes through, so a prompt larger than the budget cannot get stuck. The budget
  bounds how long running requests stall while new prompts are prefilled.
* Cancelling a waiting request removes it; cancelling a running one frees its
  slot at the next plan.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Plan:
    admit: list[tuple[int, int]] = field(default_factory=list)    # (request_id, slot)
    evict: list[tuple[int, int]] = field(default_factory=list)    # cancelled while running
    dropped: list[int] = field(default_factory=list)              # cancelled while waiting


class PyScheduler:
    def __init__(self, max_slots: int, max_queue: int = 1024,
                 max_prefill_tokens: int = 2048, aging_ms: int = 1000):
        self.max_slots = max_slots
        self.max_queue = max_queue
        self.max_prefill_tokens = max_prefill_tokens
        self.aging_ms = aging_ms
        self._lock = threading.Lock()
        self._inbox: list[tuple] = []          # ("submit", id, prompt_len, priority, now_ms) | ("cancel", id)
        self._pending_count = 0                # accepted but not yet admitted/dropped
        self._waiting: dict[int, tuple[int, int, int]] = {}  # id -> (score, seq, prompt_len)
        self._active: dict[int, int] = {}      # id -> slot
        self._free = list(range(max_slots - 1, -1, -1))  # pop() yields lowest slot first
        self._seq = 0

    # ---- thread-safe entry points -------------------------------------------------
    def submit(self, request_id: int, prompt_len: int, priority: int, now_ms: int) -> bool:
        with self._lock:
            if self._pending_count >= self.max_queue:
                return False
            self._pending_count += 1
            self._inbox.append(("submit", request_id, prompt_len, priority, now_ms))
            return True

    def cancel(self, request_id: int) -> None:
        with self._lock:
            self._inbox.append(("cancel", request_id))

    def queue_depth(self) -> int:
        return self._pending_count

    # ---- engine-thread only -------------------------------------------------------
    def active_count(self) -> int:
        return len(self._active)

    def free_slots(self) -> int:
        return len(self._free)

    def finish(self, request_id: int) -> None:
        slot = self._active.pop(request_id, None)
        if slot is not None:
            self._free.append(slot)
            self._free.sort(reverse=True)

    def plan(self) -> Plan:
        plan = Plan()
        with self._lock:
            inbox, self._inbox = self._inbox, []
        dropped = 0
        for op in inbox:
            if op[0] == "submit":
                _, rid, prompt_len, priority, now_ms = op
                self._waiting[rid] = (priority * self.aging_ms - now_ms, self._seq, prompt_len)
                self._seq += 1
            else:
                rid = op[1]
                if rid in self._waiting:
                    del self._waiting[rid]
                    plan.dropped.append(rid)
                    dropped += 1
                elif rid in self._active:
                    plan.evict.append((rid, self._active[rid]))
                    self.finish(rid)  # slot is reusable within this same plan

        admitted = 0
        if self._free and self._waiting:
            order = sorted(self._waiting.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
            budget = self.max_prefill_tokens
            for rid, (_, _, prompt_len) in order:
                if not self._free:
                    break
                if plan.admit and prompt_len > budget:
                    break
                budget -= prompt_len
                slot = self._free.pop()
                self._active[rid] = slot
                del self._waiting[rid]
                plan.admit.append((rid, slot))
                admitted += 1
        if dropped or admitted:
            with self._lock:
                self._pending_count -= dropped + admitted
        return plan


def make_scheduler(max_slots: int, max_queue: int = 1024, max_prefill_tokens: int = 2048,
                   aging_ms: int = 1000, prefer_native: bool = True):
    """Return the C++ scheduler if it is built, else the Python reference."""
    if prefer_native:
        try:
            from engine import _sched  # type: ignore[attr-defined]
            return _sched.Scheduler(max_slots, max_queue, max_prefill_tokens, aging_ms)
        except ImportError:
            pass
    return PyScheduler(max_slots, max_queue, max_prefill_tokens, aging_ms)
