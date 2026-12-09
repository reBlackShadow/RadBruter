#include "cpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace lm::detail {
void qrad_avx2(const uint32_t *, const uint32_t *, const float *, float *, unsigned, unsigned);
void native_avx2(const uint32_t *, const LMNativeTransfer *, const LMNativePatch *, float *, unsigned,
                 unsigned, bool, bool);
} // namespace lm::detail
namespace {
constexpr uint32_t avx_state_bits = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28);
constexpr uint32_t avx2_bits = (1u << 5)
#ifdef _MSC_VER
                               // /arch:AVX2 also permits BMI instructions. Keep its object behind the
                               // complete feature check, including the OS's saved XMM/YMM state.
                               | (1u << 3) | (1u << 8)
#endif
    ;
bool supported(uint32_t leaf1_ecx, uint32_t leaf7_ebx, uint64_t xcr0) {
    return (leaf1_ecx & avx_state_bits) == avx_state_bits && (xcr0 & 6) == 6 &&
           (leaf7_ebx & avx2_bits) == avx2_bits;
}
bool detect_avx2() {
    uint32_t ecx1, ebx7;
    uint64_t xcr0;
#ifdef _MSC_VER
    int info[4];
    __cpuidex(info, 0, 0);
    if (info[0] < 7)
        return false;
    __cpuidex(info, 1, 0);
    ecx1 = uint32_t(info[2]);
    if ((ecx1 & avx_state_bits) != avx_state_bits)
        return false;
    xcr0 = _xgetbv(0);
    __cpuidex(info, 7, 0);
    ebx7 = uint32_t(info[1]);
#else
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx))
        return false;
    ecx1 = ecx;
    if ((ecx1 & avx_state_bits) != avx_state_bits)
        return false;
    // XGETBV is legal only after checking XSAVE and OSXSAVE above.
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    xcr0 = (uint64_t(hi) << 32) | lo;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
        return false;
    ebx7 = ebx;
#endif
    return supported(ecx1, ebx7, xcr0);
}
template <class Function> void batches(unsigned rows, unsigned threads, Function function) {
    unsigned count = (rows + 7) / 8;
    threads = std::min(std::clamp(threads, 1u, 64u), count);
    if (threads <= 1 || count < 16) {
        for (unsigned first = 0; first < rows; first += 8)
            function(first);
        return;
    }
    std::atomic<unsigned> next{0};
    auto run = [&] {
        for (;;) {
            unsigned group = next.fetch_add(1, std::memory_order_relaxed);
            if (group >= count)
                break;
            function(group * 8);
        }
    };
    std::vector<std::jthread> workers;
    for (unsigned t = 1; t < threads; ++t)
        workers.emplace_back(run);
    run();
}
// Test/benchmark references; production fallback remains in the original engines.
void qrad_reference(const uint32_t *offsets, const uint32_t *transfers, const float *emission, float *result,
                    unsigned rows) {
    for (unsigned row = 0; row < rows; ++row) {
        float sum[3]{};
        for (unsigned i = offsets[row]; i < offsets[row + 1]; ++i)
            for (unsigned c = 0; c < 3; ++c) {
                float value = emission[(transfers[i] & 65535u) * 3 + c] * float(transfers[i] >> 16);
                sum[c] += value;
            }
        std::copy(sum, sum + 3, result + row * 3);
    }
}
void native_reference(const uint32_t *offsets, const LMNativeTransfer *transfers,
                      const LMNativePatch *patches, float *result, unsigned rows, bool native_styles,
                      bool bounce_dynamic) {
    unsigned styles = native_styles ? 64 : 4;
    std::fill(result, result + size_t(rows) * styles * 3, 0.0f);
    for (unsigned row = 0; row < rows; ++row) {
        const auto &dest = patches[row];
        float *sum = result + size_t(row) * styles * 3;
        if (native_styles)
            for (unsigned s = 0; s < 4 && dest.totalstyle[s] != 255; ++s)
                for (unsigned c = 0; c < 3; ++c)
                    sum[dest.totalstyle[s] * 3 + c] += dest.total[s][c];
        for (unsigned i = offsets[row]; i < offsets[row + 1]; ++i) {
            const auto &t = transfers[i];
            const auto &source = patches[t.source];
            for (unsigned pass = native_styles ? 0 : 1; pass < 2; ++pass) {
                const auto *slots = pass ? source.totalstyle : source.directstyle;
                for (unsigned s = 0; s < 4 && slots[s] != 255; ++s) {
                    if (!native_styles && !bounce_dynamic && s)
                        break;
                    int style = slots[s];
                    if (native_styles) {
                        if (source.bouncestyle != -1) {
                            if (style != 0 && style != source.bouncestyle)
                                continue;
                            style = source.bouncestyle;
                        }
                        if (t.style != -1) {
                            if (style != 0 && style != t.style)
                                continue;
                            style = t.style;
                        }
                    } else {
                        unsigned slot = 0;
                        while (slot < 4 && dest.totalstyle[slot] != style)
                            ++slot;
                        if (slot == 4)
                            continue;
                        style = slot;
                    }
                    float v[3];
                    for (unsigned c = 0; c < 3; ++c) {
                        v[c] = (pass ? source.emission[s][c] : source.direct[s][c]) * t.weight[c];
                        if (native_styles)
                            v[c] *= source.reflectivity[c];
                    }
                    if (std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]))
                        for (unsigned c = 0; c < 3; ++c)
                            sum[style * 3 + c] += v[c];
                }
            }
        }
    }
}
} // namespace

bool lm::cpu_avx2_available() {
    static const bool available = detect_avx2();
    return available;
}
bool lm::cpu_avx2_enabled() {
    return !std::getenv("LM_DISABLE_AVX2") && !std::getenv("LM_REFERENCE") && cpu_avx2_available();
}
bool lm::cpu_gather_qrad(const uint32_t *offsets, const uint32_t *transfers, const float *emission,
                         float *result, unsigned rows, unsigned threads) {
    if (!cpu_avx2_enabled() || !rows || offsets[rows] > (1u << 28))
        return false;
    struct alignas(16) Light {
        float value[4];
    };
    std::vector<Light> padded(rows);
    for (unsigned i = 0; i < rows; ++i)
        for (unsigned c = 0; c < 3; ++c)
            padded[i].value[c] = emission[i * 3 + c];
    batches(rows, threads, [&](unsigned first) {
        detail::qrad_avx2(offsets, transfers, padded[0].value, result, first, rows);
    });
    return true;
}
bool lm::cpu_gather_native(const uint32_t *offsets, const LMNativeTransfer *transfers,
                           const LMNativePatch *patches, float *result, unsigned rows, bool native_styles,
                           bool bounce_dynamic, unsigned threads) {
    if (!cpu_avx2_enabled() || !rows || offsets[rows] > (1u << 28))
        return false;
    batches(rows, threads, [&](unsigned first) {
        detail::native_avx2(offsets, transfers, patches, result, first, rows, native_styles, bounce_dynamic);
    });
    return true;
}
void lm::cpu_self_test() {
    if (!supported(avx_state_bits, avx2_bits, 6) || supported(avx_state_bits, avx2_bits, 2) ||
        supported(avx_state_bits, avx2_bits, 4) || supported(avx_state_bits, 0, 6))
        throw std::runtime_error("CPU/OS AVX2 capability guard failed");
    for (unsigned bit : {12u, 26u, 27u, 28u})
        if (supported(avx_state_bits & ~(1u << bit), avx2_bits, 6))
            throw std::runtime_error("AVX2 dispatch accepted missing CPU/OS state support");
    if (!cpu_avx2_enabled()) {
        std::cout << "CPU SIMD: baseline fallback; capability guards passed\n";
        return;
    }
    uint32_t random = 17;
    auto sample = [&] {
        random = random * 1664525u + 1013904223u;
        return float(int(random % 20001) - 10000) / 257;
    };
    for (unsigned rows : {1u, 7u, 8u, 9u, 31u, 65u, 137u}) {
        std::vector<uint32_t> offsets(rows + 1), table;
        std::vector<LMNativeTransfer> native_table;
        std::vector<LMNativePatch> patches(rows);
        std::vector<float> emission(rows * 3), expected(rows * 3), actual(rows * 3);
        for (auto &v : emission)
            v = sample();
        emission[0] = std::numeric_limits<float>::denorm_min();
        for (unsigned row = 0; row < rows; ++row) {
            auto &p = patches[row];
            p.bouncestyle = row % 3 ? -1 : 7;
            for (unsigned s = 0; s < 4; ++s) {
                p.totalstyle[s] = p.directstyle[s] = s < 3 ? static_cast<unsigned char>(s ? s * 7 : 0) : 255;
                for (unsigned c = 0; c < 3; ++c) {
                    p.total[s][c] = sample();
                    p.direct[s][c] = sample();
                    p.emission[s][c] = sample();
                }
            }
            for (unsigned c = 0; c < 3; ++c)
                p.reflectivity[c] = std::abs(sample()) / 40;
            for (unsigned i = 0; i < row % 19; ++i) {
                unsigned source = (i * 13 + row * 7) % rows;
                table.push_back(source | ((i * 31 + row) % 65536) << 16);
                native_table.push_back({source, i % 5 ? -1 : 14, {sample(), sample(), sample()}});
            }
            offsets[row + 1] = uint32_t(table.size());
        }
        qrad_reference(offsets.data(), table.data(), emission.data(), expected.data(), rows);
        cpu_gather_qrad(offsets.data(), table.data(), emission.data(), actual.data(), rows, 2);
        if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
            throw std::runtime_error("AVX2 QRAD gather changed rounding, tails or empty rows");
        for (bool native_styles : {false, true})
            for (bool dynamic : {false, true}) {
                actual.resize(size_t(rows) * (native_styles ? 64 : 4) * 3);
                expected.resize(actual.size());
                // All RGB channels must be finite for a contribution to count.
                patches.back().direct[1][1] = std::numeric_limits<float>::infinity();
                native_reference(offsets.data(), native_table.data(), patches.data(), expected.data(), rows,
                                 native_styles, dynamic);
                cpu_gather_native(offsets.data(), native_table.data(), patches.data(), actual.data(), rows,
                                  native_styles, dynamic, 2);
                if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
                    throw std::runtime_error("AVX2 native gather changed RGB/styles, rounding or tails");
            }
    }
    std::cout
        << "CPU SIMD: AVX2 exact agreement, RGB/styles, tails, empty rows and capability guards passed\n";
}
void lm::cpu_benchmark() {
    cpu_self_test();
    if (!cpu_avx2_enabled())
        return;
    constexpr unsigned rows = 2048, count = 192, repeats = 8;
    std::vector<uint32_t> offsets(rows + 1), table;
    std::vector<LMNativeTransfer> native_table;
    std::vector<LMNativePatch> patches(rows);
    std::vector<float> emission(rows * 3), result(rows * 64 * 3);
    for (unsigned row = 0; row < rows; ++row) {
        auto &p = patches[row];
        p.bouncestyle = -1;
        for (unsigned s = 1; s < 4; ++s)
            p.totalstyle[s] = p.directstyle[s] = 255;
        for (unsigned c = 0; c < 3; ++c) {
            emission[row * 3 + c] = p.emission[0][c] = float((row * 7 + c * 3) % 113) / 13;
            p.direct[0][c] = float((row + c) % 17) / 11;
            p.reflectivity[c] = float(c + 1) / 4;
        }
        for (unsigned i = 0; i < count; ++i) {
            unsigned source = (row + i * 13) % rows;
            table.push_back(source | ((i + 1) << 16));
            native_table.push_back({source, -1, {.0123f, .021f, .018f}});
        }
        offsets[row + 1] = uint32_t(table.size());
    }
    auto time = [&](auto function) {
        function();
        auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < repeats; ++i)
            function();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
               repeats;
    };
    auto qr =
        time([&] { qrad_reference(offsets.data(), table.data(), emission.data(), result.data(), rows); });
    auto qa =
        time([&] { cpu_gather_qrad(offsets.data(), table.data(), emission.data(), result.data(), rows, 1); });
    std::cout << "QRAD gather, one thread: baseline " << qr << " ms; AVX2 " << qa << " ms; " << qr / qa
              << "x\n";
    for (bool native_styles : {false, true}) {
        auto scalar = time([&] {
            native_reference(offsets.data(), native_table.data(), patches.data(), result.data(), rows,
                             native_styles, true);
        });
        auto avx = time([&] {
            cpu_gather_native(offsets.data(), native_table.data(), patches.data(), result.data(), rows,
                              native_styles, true, 1);
        });
        std::cout << (native_styles ? "VHLT/SDHLT" : "ZHLT") << " gather, one thread: baseline " << scalar
                  << " ms; AVX2 " << avx << " ms; " << scalar / avx << "x\n";
    }
}
