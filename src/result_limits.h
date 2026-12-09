#pragma once
#include "bsp_limits.h"
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace lm {
struct ResultLimits { uint32_t patches, lighting; };
inline constexpr ResultLimits qrad_limits{65536, LM_BSP_MAX_LIGHTING_BYTES};
inline constexpr ResultLimits zhlt_limits{65535 * 4, 0x600000};
inline constexpr ResultLimits modern_limits{65535 * 16, LM_BSP_MAX_LIGHTING_BYTES};
inline ResultLimits result_limits(std::string_view family) {
    if (family == "qrad") return qrad_limits;
    if (family == "zhlt") return zhlt_limits;
    if (family == "vhlt" || family == "sdhlt") return modern_limits;
    throw std::invalid_argument("Unknown result compiler");
}
inline uint32_t native_input_capacity(uint32_t bytes, uint32_t default_capacity) {
    // Native readers require capacity strictly greater than the input lump.
    // Their -texdata/-lightdata options use KiB; never shrink a compiler default.
    if (bytes < default_capacity) return default_capacity;
    uint64_t capacity = (uint64_t(bytes) / 1024 + 1) * 1024;
    if (capacity > UINT32_MAX) throw std::overflow_error("BSP input capacity overflow");
    return uint32_t(capacity);
}
inline void validate_result_counts(ResultLimits limits, uint32_t faces, uint32_t expected_faces,
                                   uint32_t lighting, uint32_t patches, uint64_t remaining) {
    if (faces != expected_faces || lighting > limits.lighting || patches > limits.patches ||
        uint64_t(faces) * 20 + lighting + uint64_t(patches) * 8 > remaining)
        throw std::runtime_error("Invalid native worker result");
}
} // namespace lm
