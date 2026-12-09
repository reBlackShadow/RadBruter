#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lm {
// A solve performs thousands of evaluations. Keep its helpers alive rather
// than creating threads at each evaluation. Each task owns disjoint outputs;
// arithmetic reductions remain in the caller's original order.
class FittingThreads {
    std::mutex mutex;
    std::condition_variable ready, done;
    std::vector<std::thread> threads;
    std::function<void(size_t, size_t, unsigned)> function;
    std::atomic<size_t> next{0};
    size_t count = 0, grain = 1, epoch = 0;
    unsigned completed = 0;
    bool stopping = false;
    std::exception_ptr failure;
    void work(unsigned worker) {
        try {
            for (;;) {
                size_t first = next.fetch_add(grain, std::memory_order_relaxed);
                if (first >= count) break;
                function(first, std::min(first + grain, count), worker);
            }
        } catch (...) {
            next.store(count, std::memory_order_relaxed);
            std::lock_guard lock(mutex);
            if (!failure) failure = std::current_exception();
        }
    }
    void stop() noexcept {
        { std::lock_guard lock(mutex); stopping = true; }
        ready.notify_all();
        for (auto &thread : threads) thread.join();
    }
  public:
    explicit FittingThreads(unsigned workers) {
        workers = std::clamp(workers, 1u, 8u);
        try {
            for (unsigned worker = 1; worker < workers; ++worker)
                threads.emplace_back([this, worker] {
                    size_t previous = 0;
                    for (;;) {
                        std::unique_lock lock(mutex);
                        ready.wait(lock, [&] { return stopping || epoch != previous; });
                        if (stopping) return;
                        previous = epoch;
                        lock.unlock();
                        work(worker);
                        lock.lock();
                        if (++completed == threads.size()) done.notify_one();
                    }
                });
        } catch (...) { stop(); throw; }
    }
    FittingThreads(const FittingThreads &) = delete;
    FittingThreads &operator=(const FittingThreads &) = delete;
    ~FittingThreads() { stop(); }
    template<class Function> void run(size_t tasks, size_t chunk, Function callback) {
        {
            std::lock_guard lock(mutex);
            function = std::move(callback); count = tasks; grain = std::max(size_t(1), chunk);
            next = 0; completed = 0; failure = nullptr; ++epoch;
        }
        ready.notify_all();
        work(0);
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return completed == threads.size(); });
        function = {};
        if (failure) std::rethrow_exception(failure);
    }
};
} // namespace lm
