#pragma once
#include "gpu_types.h"
#include <cstdint>

namespace lm {
bool cpu_avx2_available();
bool cpu_avx2_enabled();
bool cpu_gather_qrad(const uint32_t *offsets, const uint32_t *transfers, const float *emission, float *result,
                     unsigned rows, unsigned threads);
bool cpu_gather_native(const uint32_t *offsets, const LMNativeTransfer *transfers,
                       const LMNativePatch *patches, float *result, unsigned rows, bool native_styles,
                       bool bounce_dynamic, unsigned threads);
void cpu_self_test();
void cpu_benchmark();
} // namespace lm
