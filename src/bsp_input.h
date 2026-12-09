#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace lm {
// Blue Shift retains version 30 and all record formats, but exchanges the
// entity and plane directory entries. Only the private compiler input needs
// a corrected directory; keep the source bytes for hashing and integrity checks.
enum class BspLayout { goldsrc, blue_shift };
inline bool entity_prefix(std::span<const unsigned char> data) {
    size_t pos = 0;
    auto space = [&] {
        for (;;) {
            while (pos < data.size() && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n')) ++pos;
            if (pos + 1 >= data.size() || data[pos] != '/' || data[pos + 1] != '/') return;
            while (pos < data.size() && data[pos] != '\n') ++pos;
        }
    };
    space();
    if (pos == data.size() || data[pos++] != '{') return false;
    space();
    if (pos < data.size() && data[pos] == '}') return true;
    if (pos == data.size() || data[pos++] != '"') return false;
    size_t start = pos;
    while (pos < data.size() && data[pos] != '"') {
        if (data[pos] < 32) return false;
        ++pos;
    }
    if (pos == start || pos == data.size()) return false;
    ++pos; space();
    return pos < data.size() && data[pos] == '"';
}
inline bool plane_records(std::span<const unsigned char> data) {
    if (data.empty() || data.size() % 20) return false;
    for (size_t offset = 0; offset < data.size(); offset += 20) {
        float plane[4]; int32_t type;
        std::memcpy(plane, data.data() + offset, sizeof plane);
        std::memcpy(&type, data.data() + offset + 16, sizeof type);
        double length = 0;
        for (unsigned c = 0; c < 3; ++c) {
            if (!std::isfinite(plane[c])) return false;
            length += double(plane[c]) * plane[c];
        }
        if (!std::isfinite(plane[3]) || length < .99 || length > 1.01 || type < 0 || type > 5) return false;
    }
    return true;
}
template<class Header> BspLayout normalize_bsp_header(std::span<const unsigned char> bytes, Header &header) {
    static_assert(sizeof(Header) == 124);
    if (header.version != 30) throw std::runtime_error("Expected a GoldSrc BSP30 map");
    for (const auto &lump : header.lumps)
        if (lump.fileofs < 0 || lump.filelen < 0 || uint64_t(lump.fileofs) + uint64_t(lump.filelen) > bytes.size() ||
            (lump.filelen && size_t(lump.fileofs) < sizeof(Header)))
            throw std::runtime_error("BSP lump outside the file or overlapping its header");
    auto data = [&](unsigned index) { const auto &l = header.lumps[index]; return bytes.subspan(l.fileofs, l.filelen); };
    if (!entity_prefix(data(0)) && entity_prefix(data(1))) {
        if (!plane_records(data(0))) throw std::runtime_error("Invalid Blue Shift BSP plane data");
        std::swap(header.lumps[0], header.lumps[1]);
        return BspLayout::blue_shift;
    }
    return BspLayout::goldsrc;
}
inline constexpr const char *bsp_lump_names[] = {
    "entities", "planes", "textures", "vertices", "visibility", "nodes", "texinfo", "faces",
    "lighting", "clipnodes", "leaves", "marksurfaces", "edges", "surfedges", "models"
};
} // namespace lm
