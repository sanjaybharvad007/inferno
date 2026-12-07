"""Scheduler policy tests, run against both implementations, plus a parity fuzz."""
import random

import pytest

from engine.batcher import PyScheduler, make_scheduler

try:
    from engine import _sched
    NATIVE = _sched.Scheduler
except ImportError:  # C++ module not built
    NATIVE = None

IMPLS = [PyScheduler] + ([NATIVE] if NATIVE else [])


@pytest.fixture(params=IMPLS, ids=lambda c: c.__module__.split(".")[-1])
def Sched(request):
    return request.param


def test_fifo_and_slot_reuse(Sched):
    s = Sched(2, 1024, 2048, 1000)
    for rid in (1, 2, 3):
        assert s.submit(rid, 10, 0, 100 + rid)
    assert s.plan().admit == [(1, 0), (2, 1)]
    assert (s.queue_depth(), s.active_count(), s.free_slots()) == (1, 2, 0)
    s.finish(1)
    assert s.plan().admit == [(3, 0)]


def test_priority_with_aging(Sched):
    s = Sched(1, 16, 2048, 1000)
    s.submit(1, 5, 0, 0)
    s.submit(2, 5, 1, 500)
    s.submit(3, 5, 1, 1500)
    order = []
    for _ in range(3):
        (rid, _slot), = s.plan().admit
        order.append(rid)
        s.finish(rid)
    assert order == [2, 1, 3]


def test_prefill_budget(Sched):
    s = Sched(8, 64, 50, 1000)
    s.submit(1, 500, 0, 1)
    for rid in (2, 3, 4):
        s.submit(rid, 20, 0, rid)
    assert [len(s.plan().admit) for _ in range(3)] == [1, 2, 1]


def test_cancel_paths(Sched):
    s = Sched(1, 1024, 2048, 1000)
    for rid in (1, 2, 3):
        s.submit(rid, 5, 0, rid)
    s.plan()
    for rid in (2, 1, 1, 777):
        s.cancel(rid)
    p = s.plan()
    assert (p.dropped, p.evict, p.admit) == ([2], [(1, 0)], [(3, 0)])


def test_backpressure(Sched):
    s = Sched(1, 2, 2048, 1000)
    assert s.submit(1, 5, 0, 1) and s.submit(2, 5, 0, 2)
    assert not s.submit(3, 5, 0, 3)
    s.plan()
    assert s.submit(3, 5, 0, 3)


@pytest.mark.skipif(NATIVE is None, reason="native scheduler not built (run `make scheduler`)")
@pytest.mark.parametrize("seed", range(20))
def test_native_matches_python_reference(seed):
    """Random workloads must produce byte-identical plans from both schedulers."""
    rng = random.Random(seed)
    args = (rng.randint(1, 8), rng.randint(4, 64), rng.randint(20, 300), rng.choice([1, 100, 1000]))
    py, cc = PyScheduler(*args), NATIVE(*args)
    next_id, now, running = 1, 0, []
    for _ in range(600):
        now += rng.randint(0, 30)
        roll = rng.random()
        if roll < 0.45:
            a = (next_id, rng.randint(1, 120), rng.randint(-2, 3), now)
            assert py.submit(*a) == cc.submit(*a)
            next_id += 1
        elif roll < 0.60 and next_id > 1:
            rid = rng.randint(1, next_id + 2)
            py.cancel(rid); cc.cancel(rid)
        elif roll < 0.80 and running:
            rid = running.pop(rng.randrange(len(running)))
            py.finish(rid); cc.finish(rid)
        else:
            a, b = py.plan(), cc.plan()
            assert (a.admit, a.evict, a.dropped) == (b.admit, b.evict, b.dropped)
            gone = {rid for rid, _ in a.evict}
            running = [r for r in running if r not in gone] + [rid for rid, _ in a.admit]
        assert (py.queue_depth(), py.active_count(), py.free_slots()) == \
               (cc.queue_depth(), cc.active_count(), cc.free_slots())


def test_make_scheduler_falls_back():
    assert isinstance(make_scheduler(2, prefer_native=False), PyScheduler)
    if NATIVE:
        assert isinstance(make_scheduler(2), NATIVE)
