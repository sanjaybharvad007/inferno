"""Continuous batching: batched output must equal unbatched output."""
import threading

import pytest
import torch

from engine.batcher import PyScheduler
from engine.engine import InferenceEngine, QueueFull
from engine.prefix_cache import PrefixCache
from engine.sampling import GenParams
from tests.conftest import random_prompt


def reference_greedy(model, prompt, max_new, eos):
    """Slow, obviously-correct generation with the stateless forward."""
    ids = list(prompt)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            tok = int(model(torch.tensor([ids]))[0, -1].argmax())
            if tok == eos:
                break
            out.append(tok)
            ids.append(tok)
    return out


class Collector:
    def __init__(self):
        self.tokens, self.reason = {}, {}

    def __call__(self, rid, tok, reason):
        if tok is not None:
            self.tokens.setdefault(rid, []).append(tok)
        if reason is not None:
            self.tokens.setdefault(rid, [])
            self.reason[rid] = reason


def drain(engine, limit=10_000):
    for _ in range(limit):
        if not engine.step() and engine.queue_depth() == 0:
            return
    raise AssertionError("engine did not drain")


@pytest.mark.parametrize("native", [False, True])
def test_batched_equals_unbatched(tiny_model, native):
    if native:
        pytest.importorskip("engine._sched")
    eng = InferenceEngine(tiny_model, max_slots=8, prefer_native_scheduler=native)
    col = Collector()
    prompts = [random_prompt(3 + 5 * i, seed=i) for i in range(32)]
    lengths = [4 + (7 * i) % 23 for i in range(32)]
    ids = [eng.submit(p, GenParams(max_new_tokens=n), col) for p, n in zip(prompts, lengths)]
    drain(eng)
    for rid, p, n in zip(ids, prompts, lengths):
        assert col.tokens[rid] == reference_greedy(tiny_model, p, n, tiny_model.cfg.eos_token_id)
    assert eng.active_count() == 0 and eng.sched.free_slots() == 8


def test_staggered_arrivals_join_running_batch(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=4, prefer_native_scheduler=False)
    col = Collector()
    prompts = [random_prompt(6 + i, seed=100 + i) for i in range(10)]
    ids = []
    for p in prompts:  # one new request every two steps
        ids.append(eng.submit(p, GenParams(max_new_tokens=12), col))
        eng.step()
        eng.step()
    drain(eng)
    for rid, p in zip(ids, prompts):
        assert col.tokens[rid] == reference_greedy(tiny_model, p, 12, tiny_model.cfg.eos_token_id)


def test_cancel_running_request_frees_slot_within_one_step(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=2, prefer_native_scheduler=False)
    col = Collector()
    a = eng.submit(random_prompt(5, 1), GenParams(max_new_tokens=200), col)
    b = eng.submit(random_prompt(5, 2), GenParams(max_new_tokens=200), col)
    c = eng.submit(random_prompt(5, 3), GenParams(max_new_tokens=5), col)
    eng.step(); eng.step()
    assert eng.active_count() == 2 and eng.queue_depth() == 1
    eng.cancel(a)
    eng.step()  # a evicted and c admitted in the same step
    assert col.reason[a] == "cancelled"
    assert c in eng._running and eng.queue_depth() == 0
    eng.cancel(b)
    drain(eng)
    assert col.reason == {a: "cancelled", b: "cancelled", c: col.reason[c]}
    assert col.tokens[c] == reference_greedy(tiny_model, random_prompt(5, 3), 5, tiny_model.cfg.eos_token_id)


def test_cancel_waiting_request(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=1, prefer_native_scheduler=False)
    col = Collector()
    eng.submit(random_prompt(5, 1), GenParams(max_new_tokens=3), col)
    waiting = eng.submit(random_prompt(5, 2), GenParams(max_new_tokens=3), col)
    eng.step()
    eng.cancel(waiting)
    drain(eng)
    assert col.reason[waiting] == "cancelled" and col.tokens[waiting] == []
    eng.cancel(waiting)  # cancelling a finished request is a no-op
    eng.step()


def test_backpressure_when_queue_full(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=1, max_queue=3, prefer_native_scheduler=False)
    col = Collector()
    for i in range(3):
        eng.submit(random_prompt(4, i), GenParams(max_new_tokens=2), col)
    with pytest.raises(QueueFull):
        eng.submit(random_prompt(4, 9), GenParams(max_new_tokens=2), col)
    drain(eng)
    eng.submit(random_prompt(4, 9), GenParams(max_new_tokens=2), col)  # capacity is back
    drain(eng)
    assert len(col.reason) == 4


def test_input_validation(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=1, max_seq_len=16, prefer_native_scheduler=False)
    cb = Collector()
    with pytest.raises(ValueError):
        eng.submit([], GenParams(), cb)
    with pytest.raises(ValueError):
        eng.submit([1] * 16, GenParams(), cb)
    with pytest.raises(ValueError):
        eng.submit([9999], GenParams(), cb)
    with pytest.raises(ValueError):
        eng.submit([1], GenParams(top_p=0.0), cb)


def test_generation_stops_at_context_limit(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=1, max_seq_len=16, prefer_native_scheduler=False)
    col = Collector()
    rid = eng.submit(random_prompt(10, 4), GenParams(max_new_tokens=100), col)
    drain(eng)
    ref = reference_greedy(tiny_model, random_prompt(10, 4), 7, tiny_model.cfg.eos_token_id)
    assert col.tokens[rid] == ref and len(ref) <= 7
    assert col.reason[rid] in ("length", "stop")


def test_stop_token(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=1, prefer_native_scheduler=False)
    prompt = random_prompt(8, 5)
    free = eng.generate(prompt, GenParams(max_new_tokens=20))
    stopped = eng.generate(prompt, GenParams(max_new_tokens=20, stop_token_ids=(free[3],)))
    assert stopped == free[: free.index(free[3])]


def test_seeded_sampling_is_independent_of_batch(tiny_model):
    """A seeded request draws the same tokens alone or among other requests."""
    p = GenParams(max_new_tokens=16, temperature=0.9, top_k=50, top_p=0.95, seed=1234)
    prompt = random_prompt(9, 6)
    alone = InferenceEngine(tiny_model, max_slots=1, prefer_native_scheduler=False).generate(prompt, p)

    eng = InferenceEngine(tiny_model, max_slots=6, prefer_native_scheduler=False)
    col = Collector()
    for i in range(5):
        eng.submit(random_prompt(4 + i, 50 + i), GenParams(max_new_tokens=20, temperature=1.0, seed=i), col)
    rid = eng.submit(prompt, p, col)
    drain(eng)
    assert col.tokens[rid] == alone
    assert alone != reference_greedy(tiny_model, prompt, 16, tiny_model.cfg.eos_token_id)


def test_prefix_cache_gives_identical_output_and_saves_prefill(tiny_model):
    system = random_prompt(40, 7)
    prompts = [system + random_prompt(6, 70 + i) for i in range(4)]
    plain = InferenceEngine(tiny_model, max_slots=2, prefer_native_scheduler=False)
    expected = [plain.generate(p, GenParams(max_new_tokens=10)) for p in prompts]

    pc = PrefixCache(min_tokens=8)
    eng = InferenceEngine(tiny_model, max_slots=2, prefix_cache=pc, prefer_native_scheduler=False)
    got = [eng.generate(p, GenParams(max_new_tokens=10)) for p in prompts]
    assert got == expected
    assert pc.hits == 3 and pc.tokens_saved == 3 * 40
    assert eng.stats.prefill_tokens == plain.stats.prefill_tokens - 120
    # an identical prompt reuses everything but its last token
    assert eng.generate(prompts[0], GenParams(max_new_tokens=10)) == expected[0]
    assert pc.tokens_saved == 120 + 45


def test_prefill_budget_limits_admissions_per_step(tiny_model):
    sched = PyScheduler(max_slots=8, max_prefill_tokens=50)
    eng = InferenceEngine(tiny_model, max_slots=8, scheduler=sched)
    col = Collector()
    for i in range(6):
        eng.submit(random_prompt(20, i), GenParams(max_new_tokens=30), col)
    eng.step()
    assert eng.active_count() == 2  # 20 + 20 fits in 50, a third prompt does not
    eng.step()
    assert eng.active_count() == 4


def test_background_thread_with_concurrent_clients(tiny_model):
    eng = InferenceEngine(tiny_model, max_slots=4, prefer_native_scheduler=False)
    eng.start()
    try:
        results = {}

        def client(i):
            results[i] = eng.generate(random_prompt(5 + i, 200 + i), GenParams(max_new_tokens=8))

        threads = [threading.Thread(target=client, args=(i,)) for i in range(12)]
        [t.start() for t in threads]
        [t.join(timeout=60) for t in threads]
    finally:
        eng.stop()
    for i in range(12):
        assert results[i] == reference_greedy(tiny_model, random_prompt(5 + i, 200 + i), 8, tiny_model.cfg.eos_token_id)
