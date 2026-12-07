#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "inferno/mpmc_queue.hpp"

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

using inferno::MpmcQueue;

static void test_fifo_and_bounds() {
  MpmcQueue<int> q(5);  // rounds up to 8
  CHECK(q.capacity() == 8);
  CHECK(!q.try_pop());
  for (int i = 0; i < 8; ++i) CHECK(q.try_push(i));
  CHECK(!q.try_push(99));
  for (int i = 0; i < 8; ++i) CHECK(q.try_pop() == i);
  CHECK(!q.try_pop());
  for (int round = 0; round < 100; ++round) {  // wrap around many times
    CHECK(q.try_push(round));
    CHECK(q.try_pop() == round);
  }
}

// Every pushed value is popped exactly once, and each producer's values are
// seen in the order it pushed them.
static void test_concurrent_producers_consumers() {
  constexpr int kProducers = 4, kConsumers = 3, kPerProducer = 50'000;
  MpmcQueue<std::uint64_t> q(256);
  std::atomic<int> producers_left{kProducers};
  std::atomic<std::uint64_t> popped{0};
  std::vector<std::vector<std::uint64_t>> seen(kConsumers);

  std::vector<std::thread> threads;
  for (int p = 0; p < kProducers; ++p) {
    threads.emplace_back([&, p] {
      for (std::uint64_t i = 0; i < kPerProducer; ++i) {
        const std::uint64_t v = (static_cast<std::uint64_t>(p) << 32) | i;
        while (!q.try_push(v)) std::this_thread::yield();
      }
      producers_left.fetch_sub(1);
    });
  }
  for (int c = 0; c < kConsumers; ++c) {
    threads.emplace_back([&, c] {
      for (;;) {
        if (auto v = q.try_pop()) {
          seen[c].push_back(*v);
          popped.fetch_add(1);
        } else if (producers_left.load() == 0 && popped.load() == kProducers * kPerProducer) {
          return;
        } else {
          std::this_thread::yield();
        }
      }
    });
  }
  for (auto& t : threads) t.join();

  std::vector<std::vector<bool>> got(kProducers, std::vector<bool>(kPerProducer, false));
  std::uint64_t total = 0;
  for (const auto& list : seen) {
    std::vector<std::int64_t> last(kProducers, -1);
    for (std::uint64_t v : list) {
      const int p = static_cast<int>(v >> 32);
      const auto i = static_cast<std::int64_t>(v & 0xffffffffu);
      CHECK(!got[p][i]);          // no duplicates
      got[p][i] = true;
      CHECK(i > last[p]);         // per-producer order preserved within a consumer
      last[p] = i;
      ++total;
    }
  }
  CHECK(total == static_cast<std::uint64_t>(kProducers) * kPerProducer);
}

int main() {
  test_fifo_and_bounds();
  test_concurrent_producers_consumers();
  std::puts("mpmc_queue: ok");
  return 0;
}
