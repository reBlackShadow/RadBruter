#pragma once
#include "platform.h"
#include "runtime.h"
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <stdexcept>

namespace lm {
// Append-only records: readers ignore an incomplete tail. No shared file offset,
// cross-process atomics or partially overwritten snapshots are needed.
struct WorkerStatus {
    uint32_t magic = 0x52425331, version = 1, bytes = sizeof(WorkerStatus);
    int32_t phase = -1;
    uint64_t sequence = 0, faces = 0, queries = 0, batches = 0;
    uint64_t capacity = 0, connection_wait_ns = 0, total_faces = 0, end_sequence = 0;
};
static_assert(sizeof(WorkerStatus) == 80);
inline const char *phase_name(int phase) {
    constexpr const char *names[] = {"load", "geometry", "direct", "transfers", "bounce", "encode", "write"};
    return phase >= 0 && phase < LM_PHASE_COUNT ? names[phase] : "finishing";
}
class StatusPublisher {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last{};
    int fd = -2;
    std::atomic<uint64_t> connection_ns{0};
  public:
    WorkerStatus value;
    void connection_wait(uint64_t ns) { connection_ns.fetch_add(ns, std::memory_order_relaxed); }
    uint64_t connection_wait() const { return connection_ns.load(std::memory_order_relaxed); }
    void publish(bool transition = false) {
        if (fd == -2) {
            const char *text = std::getenv("LM_STATUS_FD");
            fd = text ? std::atoi(text) : -1;
        }
        if (fd < 0) return;
        auto now = Clock::now();
        if (!transition && now - last < std::chrono::milliseconds(250)) return;
        last = now;
        value.connection_wait_ns = connection_wait();
        value.end_sequence = ++value.sequence;
        const char *p = reinterpret_cast<const char *>(&value);
        size_t left = sizeof value;
        while (left) {
            auto n = lm::write(fd, p, left);
            if (n <= 0) throw std::runtime_error("Worker status write failed");
            p += n; left -= size_t(n);
        }
    }
    void phase(int next) { value.phase = next; publish(true); }
};
inline StatusPublisher &worker_status() { static StatusPublisher state; return state; }
inline bool read_worker_status(int fd, WorkerStatus &value) {
    FileInfo info{};
    if (file_info(fd, info) || info.st_size < int64_t(sizeof value)) return false;
    auto offset = (info.st_size / int64_t(sizeof value) - 1) * int64_t(sizeof value);
    WorkerStatus next;
    if (read_at(fd, &next, sizeof next, offset) != sizeof next || next.magic != value.magic ||
        next.version != 1 || next.bytes != sizeof next || !next.sequence ||
        next.sequence != next.end_sequence || next.phase < -1 || next.phase >= LM_PHASE_COUNT)
        return false;
    value = next;
    return true;
}
} // namespace lm
