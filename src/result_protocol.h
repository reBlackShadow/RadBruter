#pragma once
#include "runtime.h"
#include "result_limits.h"
#include <cstring>
#include <span>
#include <string>

namespace lm {
struct ByteCursor {
    std::span<const unsigned char> data;
    size_t pos = 0;
    const unsigned char *take(size_t n) {
        if (pos > data.size() || n > data.size() - pos) throw std::runtime_error("Truncated BSP/worker data");
        auto p = data.data() + pos; pos += n; return p;
    }
    template<class T> T get() { T value; std::memcpy(&value, take(sizeof value), sizeof value); return value; }
};
struct ResultPayload {
    uint32_t protocol = 0, nfaces = 0, lighting_size = 0, npatches = 0;
    lm_stats stats{};
    std::string layout;
    std::span<const unsigned char> faces, lighting, patches;
};
inline ResultPayload read_result_payload(ByteCursor &cursor, std::string_view family,
                                         uint32_t expected_faces, ResultLimits limits) {
    ResultPayload result;
    result.protocol = cursor.get<uint32_t>();
    if (result.protocol != (family == "qrad" ? LM_QRAD_RESULT_MAGIC : LM_NATIVE_RESULT_MAGIC))
        throw std::runtime_error("Bad native worker protocol");
    result.stats = cursor.get<lm_stats>();
    const uint64_t channels = result.stats.native_channel_separable;
    const uint64_t allowed = family == "zhlt" ? LM_NATIVE_SEPARABLE | LM_NATIVE_ACHROMATIC : LM_NATIVE_SEPARABLE;
    if ((channels & ~allowed) || ((channels & LM_NATIVE_ACHROMATIC) && !(channels & LM_NATIVE_SEPARABLE)))
        throw std::runtime_error("Invalid compiler channel certificate");
    result.layout.assign(reinterpret_cast<const char *>(cursor.take(64)), 64);
    if (result.layout.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("Invalid worker structure signature");
    result.nfaces = cursor.get<uint32_t>(); result.lighting_size = cursor.get<uint32_t>();
    result.npatches = cursor.get<uint32_t>();
    validate_result_counts(limits, result.nfaces, expected_faces, result.lighting_size,
        result.npatches, cursor.data.size() - cursor.pos);
    size_t faces_size = size_t(result.nfaces) * 20, patches_size = size_t(result.npatches) * 8;
    result.faces = {cursor.take(faces_size), faces_size};
    result.lighting = {cursor.take(result.lighting_size), result.lighting_size};
    result.patches = {cursor.take(patches_size), patches_size};
    ByteCursor patches{result.patches};
    while (patches.pos < patches.data.size()) {
        auto face = patches.get<int32_t>(), samples = patches.get<int32_t>();
        if (face < 0 || uint32_t(face) >= result.nfaces || samples < 0)
            throw std::runtime_error("Invalid worker patch geometry");
    }
    return result;
}
} // namespace lm
