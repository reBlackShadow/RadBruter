#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>

namespace lm {
// One lease covers a complete native CUDA bake, including transfer and encode.
class BakeAdmission {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<uint64_t> queue;
    uint64_t next = 0, failed_before = 0;
    bool active = false;
    std::exception_ptr failure;
  public:
    class Lease {
        BakeAdmission *owner = nullptr;
      public:
        explicit Lease(BakeAdmission *owner = nullptr) : owner(owner) {}
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease() {
            if (!owner) return;
            std::lock_guard lock(owner->mutex);
            owner->active = false;
            owner->changed.notify_all();
        }
    };
    Lease acquire(bool enabled, const std::function<void()> &check,
                  const std::function<void(int)> &queued = {}) {
        if (!enabled) return Lease();
        std::unique_lock lock(mutex);
        auto ticket = next++;
        queue.push_back(ticket);
        if (queued) queued(1);
        try {
            for (;;) {
                check();
                if (ticket < failed_before) std::rethrow_exception(failure);
                if (!active && queue.front() == ticket) break;
                changed.wait_for(lock, std::chrono::milliseconds(50));
            }
        } catch (...) {
            queue.erase(std::find(queue.begin(), queue.end(), ticket));
            if (queued) queued(-1);
            changed.notify_all();
            throw;
        }
        queue.pop_front(); active = true;
        if (queued) queued(-1);
        return Lease(this);
    }
    // Abort the bakes queued right now; a caller that recovers from the failure may queue again.
    void fail(std::exception_ptr error) {
        std::lock_guard lock(mutex);
        failure = error;
        failed_before = next;
        changed.notify_all();
    }
};
} // namespace lm
