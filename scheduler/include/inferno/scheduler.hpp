// Admission and batch-forming scheduler for the inference engine.
//
// Threading model
//   submit(), cancel(), queue_depth()  - any thread (request handlers)
//   plan(), finish(), active_count(),
//   free_slots()                       - the single engine thread
//
// Request handlers never touch the scheduler's ordered state. They append a
// small op to a lock-free inbox; the engine thread drains it at the start of
// each plan(). Submits and cancels share one inbox so a cancel can never be
// observed before the submit it refers to.
//
// The policy is specified by engine/batcher.py (PyScheduler). Both
// implementations must return identical plans for identical call sequences.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "inferno/mpmc_queue.hpp"

namespace inferno {

struct Plan {
  std::vector<std::pair<std::int64_t, int>> admit;  // (request id, slot)
  std::vector<std::pair<std::int64_t, int>> evict;  // cancelled while running
  std::vector<std::int64_t> dropped;                // cancelled while waiting
};

class Scheduler {
 public:
  Scheduler(int max_slots, int max_queue = 1024, int max_prefill_tokens = 2048,
            std::int64_t aging_ms = 1000);

  // Queue a request. Returns false when the queue is at capacity (shed load).
  bool submit(std::int64_t request_id, int prompt_len, int priority, std::int64_t now_ms);
  // Cancel a waiting or running request. Unknown ids are ignored.
  void cancel(std::int64_t request_id);
  // Requests accepted but not yet admitted to a slot.
  int queue_depth() const noexcept { return pending_.load(std::memory_order_relaxed); }

  // Drain the inbox, release cancelled requests, admit waiting ones.
  Plan plan();
  // The engine finished generating for this request; free its slot.
  void finish(std::int64_t request_id);
  int active_count() const noexcept { return static_cast<int>(active_.size()); }
  int free_slots() const noexcept { return static_cast<int>(free_.size()); }

 private:
  struct Op {
    enum class Kind : std::uint8_t { Submit, Cancel } kind;
    std::int64_t id;
    int prompt_len;
    int priority;
    std::int64_t now_ms;
  };
  // Ordered ascending, so (-score, seq) puts the highest score first, FIFO on ties.
  using Key = std::pair<std::int64_t, std::uint64_t>;

  const int max_queue_;
  const int max_prefill_tokens_;
  const std::int64_t aging_ms_;

  MpmcQueue<Op> inbox_;
  std::atomic<int> pending_{0};

  std::map<Key, std::pair<std::int64_t, int>> waiting_;      // key -> (id, prompt_len)
  std::unordered_map<std::int64_t, Key> waiting_index_;      // id -> key
  std::unordered_map<std::int64_t, int> active_;             // id -> slot
  std::priority_queue<int, std::vector<int>, std::greater<>> free_;  // lowest slot first
  std::uint64_t seq_ = 0;
};

}  // namespace inferno
