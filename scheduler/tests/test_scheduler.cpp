#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <thread>
#include <vector>

#include "inferno/scheduler.hpp"

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

using inferno::Plan;
using inferno::Scheduler;
using Pair = std::pair<std::int64_t, int>;

static void test_fifo_admission_and_slot_reuse() {
  Scheduler s(2);
  for (int id = 1; id <= 3; ++id) CHECK(s.submit(id, 10, 0, 100 + id));
  CHECK(s.queue_depth() == 3);
  Plan p = s.plan();
  CHECK((p.admit == std::vector<Pair>{{1, 0}, {2, 1}}));
  CHECK(s.queue_depth() == 1 && s.active_count() == 2 && s.free_slots() == 0);
  CHECK(s.plan().admit.empty());
  s.finish(1);
  p = s.plan();
  CHECK((p.admit == std::vector<Pair>{{3, 0}}));
  CHECK(s.queue_depth() == 0);
  s.finish(99);  // unknown id is a no-op
}

static void test_priority_and_aging() {
  Scheduler s(1, 16, 2048, /*aging_ms=*/1000);
  CHECK(s.submit(1, 5, /*priority=*/0, /*now_ms=*/0));
  CHECK(s.submit(2, 5, 1, 500));    // higher priority, arrived 0.5 s later: wins
  CHECK(s.submit(3, 5, 1, 1500));   // higher priority but 1.5 s later: request 1 has aged past it
  CHECK(s.plan().admit[0].first == 2);
  s.finish(2);
  CHECK(s.plan().admit[0].first == 1);
  s.finish(1);
  CHECK(s.plan().admit[0].first == 3);
}

static void test_prefill_budget() {
  Scheduler s(8, 64, /*max_prefill_tokens=*/50);
  CHECK(s.submit(1, 500, 0, 1));  // larger than the whole budget: still admitted, alone
  CHECK(s.submit(2, 20, 0, 2));
  CHECK(s.submit(3, 20, 0, 3));
  CHECK(s.submit(4, 20, 0, 4));
  CHECK(s.plan().admit.size() == 1);
  Plan p = s.plan();
  CHECK((p.admit == std::vector<Pair>{{2, 1}, {3, 2}}));
  CHECK(s.plan().admit.size() == 1);
}

static void test_cancel_waiting_running_unknown() {
  Scheduler s(1);
  CHECK(s.submit(1, 5, 0, 1));
  CHECK(s.submit(2, 5, 0, 2));
  CHECK(s.submit(3, 5, 0, 3));
  s.plan();        // 1 running; 2, 3 waiting
  s.cancel(2);     // waiting -> dropped
  s.cancel(1);     // running -> evicted, slot reused by 3 in the same plan
  s.cancel(1);     // duplicate: ignored
  s.cancel(777);   // unknown: ignored
  Plan p = s.plan();
  CHECK((p.dropped == std::vector<std::int64_t>{2}));
  CHECK((p.evict == std::vector<Pair>{{1, 0}}));
  CHECK((p.admit == std::vector<Pair>{{3, 0}}));
  CHECK(s.queue_depth() == 0 && s.active_count() == 1);
}

static void test_submit_then_cancel_before_first_plan() {
  Scheduler s(4);
  CHECK(s.submit(1, 5, 0, 1));
  s.cancel(1);
  Plan p = s.plan();
  CHECK(p.admit.empty() && (p.dropped == std::vector<std::int64_t>{1}));
  CHECK(s.queue_depth() == 0 && s.free_slots() == 4);
}

static void test_backpressure() {
  Scheduler s(1, /*max_queue=*/2);
  CHECK(s.submit(1, 5, 0, 1));
  CHECK(s.submit(2, 5, 0, 2));
  CHECK(!s.submit(3, 5, 0, 3));
  s.plan();  // admits 1, one place opens up
  CHECK(s.submit(3, 5, 0, 3));
  CHECK(!s.submit(4, 5, 0, 4));
}

// Many threads submit and cancel while one thread plans and finishes. Every
// accepted request must be accounted for exactly once, and no slot may be
// handed to two running requests.
static void test_concurrent_submit_cancel() {
  constexpr int kThreads = 4, kPerThread = 20'000, kSlots = 8;
  Scheduler s(kSlots, /*max_queue=*/4096);
  std::atomic<int> accepted{0}, producers_left{kThreads};

  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kPerThread; ++i) {
        const std::int64_t id = static_cast<std::int64_t>(t) * kPerThread + i + 1;
        while (!s.submit(id, 1 + i % 40, i % 3, i)) std::this_thread::yield();
        accepted.fetch_add(1);
        if (i % 5 == 0) s.cancel(id);
      }
      producers_left.fetch_sub(1);
    });
  }

  std::set<std::int64_t> settled;       // dropped, evicted or finished
  std::vector<std::int64_t> slot_owner(kSlots, 0);
  int admitted = 0;
  for (;;) {
    const bool done = producers_left.load() == 0;
    Plan p = s.plan();
    for (auto id : p.dropped) CHECK(settled.insert(id).second);
    for (auto [id, slot] : p.evict) {
      CHECK(slot_owner[slot] == id);
      slot_owner[slot] = 0;
      CHECK(settled.insert(id).second);
    }
    for (auto [id, slot] : p.admit) {
      CHECK(slot >= 0 && slot < kSlots && slot_owner[slot] == 0);
      slot_owner[slot] = id;
      ++admitted;
    }
    // finish every other running request each step
    for (int slot = 0; slot < kSlots; slot += 2) {
      if (slot_owner[slot] != 0 && (admitted + slot) % 2 == 0) {
        CHECK(settled.insert(slot_owner[slot]).second);
        s.finish(slot_owner[slot]);
        slot_owner[slot] = 0;
      }
    }
    if (done && s.queue_depth() == 0 && p.admit.empty() && p.dropped.empty() && p.evict.empty()) break;
  }
  for (auto& t : threads) t.join();
  for (int slot = 0; slot < kSlots; ++slot) {
    if (slot_owner[slot] != 0) {
      CHECK(settled.insert(slot_owner[slot]).second);
      s.finish(slot_owner[slot]);
    }
  }
  CHECK(accepted.load() == kThreads * kPerThread);
  CHECK(static_cast<int>(settled.size()) == kThreads * kPerThread);
  CHECK(s.queue_depth() == 0 && s.active_count() == 0 && s.free_slots() == kSlots);
}

int main() {
  test_fifo_admission_and_slot_reuse();
  test_priority_and_aging();
  test_prefill_budget();
  test_cancel_waiting_running_unknown();
  test_submit_then_cancel_before_first_plan();
  test_backpressure();
  test_concurrent_submit_cancel();
  std::puts("scheduler: ok");
  return 0;
}
