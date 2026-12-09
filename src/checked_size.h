#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
namespace lm {
inline uint64_t size_add(uint64_t a, uint64_t b) {
    if (a > UINT64_MAX - b) throw std::overflow_error("CUDA memory size overflow");
    return a + b;
}
inline uint64_t size_mul(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) throw std::overflow_error("CUDA memory size overflow");
    return a * b;
}
inline void require_memory(const char *stage, uint64_t required, uint64_t available) {
    if (required > available)
        throw std::runtime_error(std::string("CUDA ") + stage + " requires " + std::to_string(required) +
            " bytes; available " + std::to_string(available) + " bytes");
}
} // namespace lm
