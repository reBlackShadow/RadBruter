// Only these kernels are compiled for AVX2. Callers and startup retain the x64
// baseline ISA, and cpu.cpp checks CPU and OS support before dispatching here.
#include "cpu.h"
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cstddef>

namespace {
__m256i integer(const void *base, __m256i index, int field, __m256i mask) {
    return _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), static_cast<const int *>(base),
                                       _mm256_add_epi32(index, _mm256_set1_epi32(field)), mask, 4);
}
__m256 real(const void *base, __m256i index, int field, __m256i mask) {
    return _mm256_mask_i32gather_ps(_mm256_setzero_ps(), static_cast<const float *>(base),
                                    _mm256_add_epi32(index, _mm256_set1_epi32(field)),
                                    _mm256_castsi256_ps(mask), 4);
}
__m256 add_masked(__m256 sum, __m256 value, __m256i mask) {
    return _mm256_blendv_ps(sum, _mm256_add_ps(sum, value), _mm256_castsi256_ps(mask));
}
__m256i finite(__m256 value) {
    auto absolute = _mm256_and_ps(value, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    return _mm256_castps_si256(_mm256_cmp_ps(absolute, _mm256_set1_ps(FLT_MAX), _CMP_LE_OQ));
}
struct Rows {
    __m256i position, end, mask, patch;
    unsigned count;
    Rows(const uint32_t *offsets, unsigned first, unsigned rows) : count(std::min(8u, rows - first)) {
        alignas(32) uint32_t starts[8]{}, ends[8]{}, ids[8]{}, valid[8]{};
        for (unsigned lane = 0; lane < count; ++lane) {
            starts[lane] = offsets[first + lane];
            ends[lane] = offsets[first + lane + 1];
            ids[lane] = first + lane;
            valid[lane] = UINT32_MAX;
        }
        position = _mm256_load_si256(reinterpret_cast<const __m256i *>(starts));
        end = _mm256_load_si256(reinterpret_cast<const __m256i *>(ends));
        mask = _mm256_load_si256(reinterpret_cast<const __m256i *>(valid));
        patch = _mm256_load_si256(reinterpret_cast<const __m256i *>(ids));
    }
};
void route(__m256i &style, __m256i override_style, __m256i &mask) {
    auto overridden = _mm256_cmpgt_epi32(override_style, _mm256_set1_epi32(-1));
    auto allowed = _mm256_or_si256(_mm256_cmpeq_epi32(style, _mm256_setzero_si256()),
                                   _mm256_cmpeq_epi32(style, override_style));
    mask = _mm256_and_si256(mask, _mm256_or_si256(_mm256_andnot_si256(overridden, mask), allowed));
    style = _mm256_blendv_epi8(style, override_style, overridden);
}
template <bool NativeStyles>
void native_batch(const uint32_t *offsets, const LMNativeTransfer *transfers, const LMNativePatch *patches,
                  float *result, unsigned first, unsigned rows, bool bounce_dynamic) {
    static_assert(sizeof(LMNativeTransfer) == 20 && sizeof(LMNativePatch) == 168);
    constexpr unsigned styles = NativeStyles ? 64 : 4;
    Rows batch(offsets, first, rows);
    alignas(32) float seed[styles][3][8]{};
    if constexpr (NativeStyles)
        for (unsigned lane = 0; lane < batch.count; ++lane) {
            const auto &p = patches[first + lane];
            for (unsigned slot = 0; slot < 4 && p.totalstyle[slot] != 255; ++slot)
                for (unsigned c = 0; c < 3; ++c)
                    seed[p.totalstyle[slot]][c][lane] += p.total[slot][c];
        }
    __m256 sums[styles][3];
    for (unsigned s = 0; s < styles; ++s)
        for (unsigned c = 0; c < 3; ++c)
            sums[s][c] = _mm256_load_ps(seed[s][c]);
    auto destination =
        integer(patches, _mm256_mullo_epi32(batch.patch, _mm256_set1_epi32(42)), 0, batch.mask);
    for (;;) {
        auto active = _mm256_cmpgt_epi32(batch.end, batch.position);
        if (!_mm256_movemask_ps(_mm256_castsi256_ps(active)))
            break;
        auto transfer = _mm256_mullo_epi32(batch.position, _mm256_set1_epi32(5));
        auto source = _mm256_mullo_epi32(integer(transfers, transfer, 0, active), _mm256_set1_epi32(42));
        __m256 weight[3], reflectivity[3];
        for (unsigned c = 0; c < 3; ++c) {
            weight[c] = real(transfers, transfer, 2 + c, active);
            if constexpr (NativeStyles)
                reflectivity[c] = real(patches, source, 3 + c, active);
        }
        __m256i opaque, bounce;
        if constexpr (NativeStyles) {
            opaque = integer(transfers, transfer, 1, active);
            bounce = integer(patches, source, 2, active);
        }
        // Each SIMD lane follows the original transfer/direct/emission order.
        // No horizontal reduction or fused multiply-add can change rounding.
        for (unsigned pass = NativeStyles ? 0 : 1; pass < 2; ++pass) {
            auto packed_styles = integer(patches, source, pass ? 0 : 1, active);
            auto valid = active;
            for (unsigned slot = 0; slot < 4; ++slot) {
                if (!NativeStyles && !bounce_dynamic && slot)
                    break;
                auto style = _mm256_and_si256(packed_styles, _mm256_set1_epi32(255));
                packed_styles = _mm256_srli_epi32(packed_styles, 8);
                valid = _mm256_andnot_si256(_mm256_cmpeq_epi32(style, _mm256_set1_epi32(255)), valid);
                if (!_mm256_movemask_ps(_mm256_castsi256_ps(valid)))
                    break;
                auto include = valid;
                if constexpr (NativeStyles) {
                    route(style, bounce, include);
                    route(style, opaque, include);
                }
                __m256 value[3];
                for (unsigned c = 0; c < 3; ++c) {
                    value[c] = _mm256_mul_ps(real(patches, source, (pass ? 30 : 18) + slot * 3 + c, include),
                                             weight[c]);
                    if constexpr (NativeStyles)
                        value[c] = _mm256_mul_ps(value[c], reflectivity[c]);
                    include = _mm256_and_si256(include, finite(value[c]));
                }
                if constexpr (NativeStyles) {
                    alignas(32) int routed[8];
                    _mm256_store_si256(reinterpret_cast<__m256i *>(routed), style);
                    unsigned pending = _mm256_movemask_ps(_mm256_castsi256_ps(include));
                    while (pending) {
                        unsigned s = unsigned(routed[std::countr_zero(pending)]);
                        auto selected =
                            _mm256_and_si256(include, _mm256_cmpeq_epi32(style, _mm256_set1_epi32(s)));
                        for (unsigned c = 0; c < 3; ++c)
                            sums[s][c] = add_masked(sums[s][c], value[c], selected);
                        pending &= ~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(selected)));
                    }
                } else {
                    auto slots = destination;
                    for (unsigned s = 0; s < 4; ++s) {
                        auto selected = _mm256_and_si256(
                            include,
                            _mm256_cmpeq_epi32(style, _mm256_and_si256(slots, _mm256_set1_epi32(255))));
                        slots = _mm256_srli_epi32(slots, 8);
                        for (unsigned c = 0; c < 3; ++c)
                            sums[s][c] = add_masked(sums[s][c], value[c], selected);
                    }
                }
            }
        }
        batch.position = _mm256_sub_epi32(batch.position, active);
    }
    for (unsigned s = 0; s < styles; ++s)
        for (unsigned c = 0; c < 3; ++c) {
            _mm256_store_ps(seed[s][c], sums[s][c]);
            for (unsigned lane = 0; lane < batch.count; ++lane)
                result[((first + lane) * styles + s) * 3 + c] = seed[s][c][lane];
        }
}
} // namespace

namespace lm::detail {
void qrad_avx2(const uint32_t *offsets, const uint32_t *transfers, const float *emission, float *result,
               unsigned first, unsigned rows) {
    // QRAD has one RGB value per source. Two padded RGB loads are cheaper than
    // three hardware gathers, while each half still adds transfers in order.
    unsigned end = std::min(first + 8, rows);
    for (unsigned row = first; row < end; row += 2) {
        unsigned a = offsets[row], a_end = offsets[row + 1];
        unsigned b = row + 1 < end ? offsets[row + 1] : 0;
        unsigned b_end = row + 1 < end ? offsets[row + 2] : 0;
        __m256 sum = _mm256_setzero_ps();
        while (a < a_end && b < b_end) {
            uint32_t ta = transfers[a++], tb = transfers[b++];
            auto light = _mm256_set_m128(_mm_load_ps(emission + (tb & 65535u) * 4),
                                         _mm_load_ps(emission + (ta & 65535u) * 4));
            auto weight = _mm256_set_m128(_mm_set1_ps(float(tb >> 16)), _mm_set1_ps(float(ta >> 16)));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(light, weight));
        }
        __m128 low = _mm256_castps256_ps128(sum), high = _mm256_extractf128_ps(sum, 1);
        while (a < a_end) {
            auto t = transfers[a++];
            low = _mm_add_ps(
                low, _mm_mul_ps(_mm_load_ps(emission + (t & 65535u) * 4), _mm_set1_ps(float(t >> 16))));
        }
        while (b < b_end) {
            auto t = transfers[b++];
            high = _mm_add_ps(
                high, _mm_mul_ps(_mm_load_ps(emission + (t & 65535u) * 4), _mm_set1_ps(float(t >> 16))));
        }
        alignas(16) float values[4];
        _mm_store_ps(values, low);
        std::copy(values, values + 3, result + row * 3);
        if (row + 1 < end) {
            _mm_store_ps(values, high);
            std::copy(values, values + 3, result + (row + 1) * 3);
        }
    }
    _mm256_zeroupper();
}
void native_avx2(const uint32_t *offsets, const LMNativeTransfer *transfers, const LMNativePatch *patches,
                 float *result, unsigned first, unsigned rows, bool native_styles, bool bounce_dynamic) {
    if (native_styles)
        native_batch<true>(offsets, transfers, patches, result, first, rows, bounce_dynamic);
    else
        native_batch<false>(offsets, transfers, patches, result, first, rows, bounce_dynamic);
    _mm256_zeroupper();
}
} // namespace lm::detail
