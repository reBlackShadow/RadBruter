#pragma once
#include <algorithm>
#include <cstdint>
#include <cerrno>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#include <ucontext.h>
#endif

namespace lm {
inline constexpr uint64_t gpu_task_stack_bytes = 2u << 20;
inline unsigned gpu_task_capacity(unsigned faces, uint64_t available, uint64_t face_bytes) {
    if (!faces) return 0;
    if (face_bytes > UINT64_MAX - gpu_task_stack_bytes - 65536) throw std::bad_alloc();
    return unsigned(std::max<uint64_t>(1, std::min<uint64_t>({faces, 4096,
        (available / 4) / (gpu_task_stack_bytes + 65536 + face_bytes)})));
}
template <class Prepare, class Release>
auto allocate_gpu_tasks(unsigned &capacity, Prepare prepare, Release release) {
    for (;;) {
        try { return prepare(capacity); }
        catch (const std::bad_alloc &) {
            release();
            if (capacity <= 1) throw;
            capacity /= 2;
        }
    }
}
// Keep the originating compiler's call stack while batching its CUDA work.
// Each face pauses at a device operation; the scheduler submits all waiting
// faces together and resumes them with their own results and style state.
class GpuTasks {
    struct Task {
        GpuTasks *owner;
        unsigned slot;
        bool done = false;
#ifdef _WIN32
        void *context = nullptr;
        ~Task() { if (context) DeleteFiber(context); }
#else
        ucontext_t context{};
        void *stack = MAP_FAILED;
        size_t mapping_size = 0;
        ~Task() { if (stack != MAP_FAILED) munmap(stack, mapping_size); }
#endif
    };
    std::vector<std::unique_ptr<Task>> tasks;
    std::function<void(unsigned)> work;
    std::exception_ptr failure;
    unsigned count, next = 0;
    Task *current = nullptr;
    inline static thread_local GpuTasks *active = nullptr;
#ifdef _WIN32
    void *main = nullptr;
    bool converted = false;
    static void WINAPI enter(void *opaque) { static_cast<Task *>(opaque)->owner->execute(*static_cast<Task *>(opaque)); }
#else
    ucontext_t main{};
    static void enter(unsigned low, unsigned high) {
        auto *task = reinterpret_cast<Task *>(uintptr_t(uint64_t(low) | (uint64_t(high) << 32)));
        task->owner->execute(*task);
    }
#endif
    void execute(Task &task) {
        try {
            while (next < count) { unsigned job = next++; work(job); }
        } catch (...) { failure = std::current_exception(); }
        task.done = true;
        pause();
        std::terminate();
    }
    void resume(Task &task) {
        current = &task;
#ifdef _WIN32
        SwitchToFiber(task.context);
#else
        if (swapcontext(&main, &task.context)) throw std::runtime_error("Cannot resume CUDA batch task");
#endif
        current = nullptr;
    }
  public:
    GpuTasks(unsigned count, unsigned capacity, std::function<void(unsigned)> work)
        : work(std::move(work)), count(count) {
        if (active) throw std::runtime_error("Nested CUDA task scheduler");
        if (count && !capacity) throw std::invalid_argument("Empty CUDA task pool");
#ifdef _WIN32
        converted = !IsThreadAFiber();
        main = converted ? ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH) : GetCurrentFiber();
        if (!main) throw std::runtime_error("Cannot initialize CUDA batch scheduler");
#endif
        try {
            for (unsigned i = 0; i < std::min(count, capacity); ++i) {
                auto task = std::make_unique<Task>();
                task->owner = this; task->slot = i;
#ifdef _WIN32
                task->context = CreateFiberEx(64u << 10, 2u << 20, FIBER_FLAG_FLOAT_SWITCH, enter, task.get());
                if (!task->context) {
                    auto error = GetLastError();
                    if (error == ERROR_NOT_ENOUGH_MEMORY || error == ERROR_OUTOFMEMORY ||
                        error == ERROR_COMMITMENT_LIMIT || error == ERROR_NOT_ENOUGH_QUOTA || error == ERROR_NO_SYSTEM_RESOURCES)
                        throw std::bad_alloc();
                    throw std::runtime_error("Cannot create CUDA batch task");
                }
#else
                if (getcontext(&task->context)) throw std::runtime_error("Cannot initialize CUDA task context");
                long page = sysconf(_SC_PAGESIZE);
                if (page <= 0) throw std::runtime_error("Cannot determine CUDA stack guard size");
                task->mapping_size = gpu_task_stack_bytes + size_t(page);
                task->stack = mmap(nullptr, task->mapping_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (task->stack == MAP_FAILED) {
                    if (errno == ENOMEM) throw std::bad_alloc();
                    throw std::runtime_error("Cannot map CUDA task stack");
                }
                auto usable = static_cast<char *>(task->stack) + page;
                if (mprotect(usable, gpu_task_stack_bytes, PROT_READ | PROT_WRITE))
                    throw std::runtime_error("Cannot protect CUDA task stack");
                task->context.uc_stack.ss_sp = usable; task->context.uc_stack.ss_size = gpu_task_stack_bytes;
                task->context.uc_link = &main;
                uint64_t pointer = reinterpret_cast<uintptr_t>(task.get());
                makecontext(&task->context, reinterpret_cast<void (*)()>(enter), 2, unsigned(pointer), unsigned(pointer >> 32));
#endif
                tasks.push_back(std::move(task));
            }
        } catch (...) {
            tasks.clear();
#ifdef _WIN32
            if (converted) ConvertFiberToThread();
#endif
            throw;
        }
    }
    ~GpuTasks() {
        tasks.clear();
#ifdef _WIN32
        if (converted) ConvertFiberToThread();
#endif
    }
    void run(const std::function<void()> &submit) {
        struct Reset { ~Reset() { active = nullptr; } } reset;
        active = this;
        for (;;) {
            bool waiting = false;
            for (auto &task : tasks) {
                if (task->done) continue;
                resume(*task);
                if (failure) std::rethrow_exception(failure);
                waiting |= !task->done;
            }
            if (!waiting) return;
            submit();
        }
    }
    static unsigned slot() {
        if (!active || !active->current) throw std::runtime_error("CUDA operation outside its task batch");
        return active->current->slot;
    }
    static void pause() {
        if (!active || !active->current) throw std::runtime_error("Cannot pause outside a CUDA task");
#ifdef _WIN32
        SwitchToFiber(active->main);
#else
        if (swapcontext(&active->current->context, &active->main)) throw std::runtime_error("Cannot pause CUDA batch task");
#endif
    }
};
} // namespace lm
