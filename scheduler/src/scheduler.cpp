#include "inferno/scheduler.hpp"

#include <algorithm>
#include <thread>

namespace inferno {

Scheduler::Scheduler(int max_slots, int max_queue, int max_prefill_tokens, std::int64_t aging_ms)
    : max_queue_(max_queue),
      max_prefill_tokens_(max_prefill_tokens),
      aging_ms_(aging_ms),
      // room for every accepted submit plus a generous burst of cancels
      inbox_(static_cast<std::size_t>(max_queue) * 2 + 1024) {
  for (int s = 0; s < max_slots; ++s) free_.push(s);
}

bool Scheduler::submit(std::int64_t request_id, int prompt_len, int priority, std::int64_t now_ms) {
  if (pending_.fetch_add(1, std::memory_order_relaxed) >= max_queue_) {
    pending_.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }
  if (!inbox_.try_push(Op{Op::Kind::Submit, request_id, prompt_len, priority, now_ms})) {
    pending_.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }
  return true;
}

void Scheduler::cancel(std::int64_t request_id) {
  // A cancel must not be lost. If the inbox is momentarily full, wait for the
  // engine thread to drain it (it does so on every plan()).
  while (!inbox_.try_push(Op{Op::Kind::Cancel, request_id, 0, 0, 0})) std::this_thread::yield();
}

void Scheduler::finish(std::int64_t request_id) {
  auto it = active_.find(request_id);
  if (it == active_.end()) return;
  free_.push(it->second);
  active_.erase(it);
}

Plan Scheduler::plan() {
  Plan plan;
  int settled = 0;  // requests leaving the pending count this call

  while (auto op = inbox_.try_pop()) {
    if (op->kind == Op::Kind::Submit) {
      const Key key{-(static_cast<std::int64_t>(op->priority) * aging_ms_ - op->now_ms), seq_++};
      waiting_.emplace(key, std::make_pair(op->id, op->prompt_len));
      waiting_index_.emplace(op->id, key);
      continue;
    }
    if (auto w = waiting_index_.find(op->id); w != waiting_index_.end()) {
      waiting_.erase(w->second);
      waiting_index_.erase(w);
      plan.dropped.push_back(op->id);
      ++settled;
    } else if (auto a = active_.find(op->id); a != active_.end()) {
      plan.evict.emplace_back(op->id, a->second);
      free_.push(a->second);  // reusable within this same plan
      active_.erase(a);
    }
  }

  int budget = max_prefill_tokens_;
  while (!free_.empty() && !waiting_.empty()) {
    auto head = waiting_.begin();
    const auto [id, prompt_len] = head->second;
    // The first admission of a step always goes through so that a prompt
    // larger than the whole budget cannot be stuck forever.
    if (!plan.admit.empty() && prompt_len > budget) break;
    budget -= prompt_len;
    const int slot = free_.top();
    free_.pop();
    active_.emplace(id, slot);
    waiting_index_.erase(id);
    waiting_.erase(head);
    plan.admit.emplace_back(id, slot);
    ++settled;
  }

  if (settled != 0) pending_.fetch_sub(settled, std::memory_order_relaxed);
  return plan;
}

}  // namespace inferno
