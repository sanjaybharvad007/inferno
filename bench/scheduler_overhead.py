"""Cost of one scheduling step: C++ scheduler vs the Python reference.

    python -m bench.scheduler_overhead

Synthetic steady state: every step, `churn` requests finish and `churn` new
ones arrive, with `backlog` requests waiting. Reports microseconds per step
(submit + finish + plan). Compare the result with the model's step time from
bench/run_local.py to see how much of a step the scheduler accounts for.
"""
from __future__ import annotations

import argparse
import time

from engine.batcher import PyScheduler


def run(sched, slots: int, backlog: int, churn: int, steps: int) -> float:
    next_id = 1
    for _ in range(slots + backlog):
        sched.submit(next_id, 64, next_id % 3, next_id)
        next_id += 1
    running = [rid for rid, _ in sched.plan().admit]
    t0 = time.perf_counter()
    for _ in range(steps):
        for _ in range(churn):
            sched.finish(running.pop(0))
            sched.submit(next_id, 64, next_id % 3, next_id)
            next_id += 1
        running.extend(rid for rid, _ in sched.plan().admit)
    return 1e6 * (time.perf_counter() - t0) / steps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    try:
        from engine import _sched
    except ImportError:
        raise SystemExit("native scheduler not built; run `make scheduler`")

    print(f"{'slots':>6} {'backlog':>8} {'churn':>6} {'python us/step':>15} {'c++ us/step':>12} {'speedup':>8}")
    for slots, backlog, churn in ((8, 16, 1), (32, 256, 2), (128, 1024, 4), (128, 4096, 8)):
        cap = backlog + slots + 64
        py = run(PyScheduler(slots, cap, 1 << 30, 1000), slots, backlog, churn, args.steps)
        cc = run(_sched.Scheduler(slots, cap, 1 << 30, 1000), slots, backlog, churn, args.steps)
        print(f"{slots:>6} {backlog:>8} {churn:>6} {py:>15.1f} {cc:>12.1f} {py / cc:>7.1f}x")


if __name__ == "__main__":
    main()
