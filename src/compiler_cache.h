#pragma once
// Private adapter implementation: loaded only in the independently linked RAD
// workers, after their qrad.h. Cached payloads contain no process pointers.
#include <memory>
#include <cctype>
#if defined(LM_SDHLT)
extern int StudioModelCount();
#endif

namespace {
namespace fs = std::filesystem;
struct NativeFile {
    int fd = -1;
    NativeFile(const fs::path &path, int flags) : fd(lm::open_file(path, flags | O_CLOEXEC)) {}
    ~NativeFile() {
        if (fd >= 0)
            lm::close_file(fd);
    }
};
struct NativeMapping {
    void *data = nullptr;
    size_t size = 0;
    ~NativeMapping() {
        if (data)
            lm::unmap(data, size);
    }
};
struct NativeCursor {
    const unsigned char *data;
    size_t size, pos = 0;
    const unsigned char *take(size_t bytes) {
        if (bytes > size - pos)
            throw std::runtime_error("Invalid native transfer cache length");
        auto result = data + pos;
        pos += bytes;
        return result;
    }
    template <class T> T get() {
        T value;
        memcpy(&value, take(sizeof value), sizeof value);
        return value;
    }
};
fs::path native_cache_dir, native_transfer_file;
std::string native_input_key, native_options_key;
std::string native_transfer_layout, native_resident_transfer_key;
uint64_t native_resident_transfer_entries = 0;
bool native_resident_transfer_ready = false, native_resident_transfer_fresh = false;
bool native_resident_transfer_only = false;
std::unique_ptr<NativeFile> native_cache_lock;
Bytes native_audit_payload;
constexpr uint32_t native_transfer_format = 0x4e543032;

void native_append(Bytes &bytes, const void *data, size_t count) {
    if (!count)
        return;
    auto first = static_cast<const unsigned char *>(data);
    bytes.insert(bytes.end(), first, first + count);
}
template <class T> void native_append(Bytes &bytes, const T &value) {
    native_append(bytes, &value, sizeof value);
}

void native_cache_options(int argc, char **argv) {
    Hash hash;
    hash.add(native_transfer_format);
    const std::string identity = std::string(LM_COMPILER_NAME) + LM_COMPILER_COMMIT;
    hash.add(identity.data(), identity.size());
    for (int i = 1; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], "-lights") || !strcmp(argv[i], "-threads")) {
            ++i;
            continue;
        }
#if defined(LM_ZHLT)
        // Options that only change how light is sampled, bounced, scaled or
        // encoded leave hlrad's transfers alone, so the ZHLT settings search
        // reuses one table across its trials. -extra's finer texture-light
        // chop shows in the patch layout, which the signature hashes.
        if (!strcmp(argv[i], "-extra"))
            continue;
        if (!strcmp(argv[i], "-bounce") || !strcmp(argv[i], "-smooth") || !strcmp(argv[i], "-scale") ||
            !strcmp(argv[i], "-gamma") || !strcmp(argv[i], "-sky")) {
            ++i;
            continue;
        }
#endif
        auto size = uint32_t(strlen(argv[i]));
        hash.add(size);
        hash.add(argv[i], size);
    }
    native_options_key = hash.finish();
}
void native_cache_loaded() {
    if (getenv("LM_REFERENCE"))
        return;
    const char *directory = getenv("LM_CACHE_DIR");
    if (!directory || !*directory)
        return;
    lm::FileInfo input{};
    if (lm::file_info(120, input) || input.st_size < 0 || input.st_size > (1LL << 28))
        return;
    Bytes bytes(size_t(input.st_size));
    if (lm::read_at(120, bytes.data(), bytes.size(), 0) != int64_t(bytes.size()))
        return;
    Hash hash;
    hash.add(native_options_key.data(), native_options_key.size());
    hash.add(bytes.data(), bytes.size());
    native_input_key = hash.finish();
    native_cache_dir = directory;
    fs::create_directories(native_cache_dir);
}
size_t native_transfer_stride() {
#if defined(LM_ZHLT)
    return g_rgb_transfers ? sizeof(rgb_transfer_data_t) : sizeof(transfer_data_t);
#else
    return g_rgb_transfers ? vector_size[g_rgbtransfer_compress_type] : float_size[g_transfer_compress_type];
#endif
}
std::string native_transfer_signature() {
    Hash hash;
    hash.add(native_input_key.data(), native_input_key.size());
#if defined(LM_ZHLT)
    if (!native_transfer_layout.empty()) {
        hash.add(uint32_t(2)); hash.add(native_transfer_layout.data(), native_transfer_layout.size());
        hash.add(g_num_patches); hash.add(g_rgb_transfers); hash.add(g_customshadow_with_bouncelight);
        return hash.finish();
    }
#endif
    hash.add(g_num_patches);
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &p = g_patches[i];
        hash.add(p.faceNumber);
        hash.add(p.origin);
        hash.add(p.area);
        hash.add(p.scale);
        hash.add(p.chop);
        hash.add(p.flags);
        hash.add(p.winding->m_NumPoints);
        hash.add(p.winding->m_Points, p.winding->m_NumPoints * sizeof(vec3_t));
    }
    hash.add(g_rgb_transfers);
    hash.add(g_customshadow_with_bouncelight);
#if !defined(LM_ZHLT)
    hash.add(g_transfer_compress_type);
    hash.add(g_rgbtransfer_compress_type);
    // Hash the decoded texture data actually used by alpha shadows, including
    // WAD textures. Paths alone would miss external asset changes between probes.
    hash.add(g_numtextures);
    for (int i = 0; i < g_numtextures; ++i) {
        const auto &texture = g_textures[i];
        bool present = texture.canvas != nullptr;
        hash.add(present);
        if (!present)
            continue;
        if (texture.width < 0 || texture.height < 0 || uint64_t(texture.width) * texture.height > (1u << 28))
            throw std::runtime_error("Invalid native texture size");
        hash.add(texture.width);
        hash.add(texture.height);
        hash.add(texture.palette);
        hash.add(texture.canvas, size_t(texture.width) * texture.height);
        hash.add(texture.reflectivity);
    }
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &p = g_patches[i];
        hash.add(p.exposure);
        hash.add(p.emitter_range);
        hash.add(p.emitter_skylevel);
        hash.add(p.translucent_b);
        hash.add(p.translucent_v);
        hash.add(p.texturereflectivity);
        hash.add(p.bouncereflectivity);
        hash.add(p.bouncestyle);
        hash.add(p.emitmode);
    }
#endif
    return hash.finish();
}
bool native_read_cache(NativeMapping &mapped) {
    NativeFile file(native_transfer_file, O_RDONLY);
    lm::FileInfo info{};
    if (file.fd < 0 || lm::file_info(file.fd, info) || info.st_size < 64 || info.st_size > (2LL << 30))
        return false;
    mapped.size = size_t(info.st_size);
    mapped.data = lm::map_readonly(file.fd, mapped.size);
    if (!mapped.data)
        return false;
    stats.cache_read_bytes += mapped.size;
    stats.cache_verified_bytes += mapped.size - 64;
    Hash hash;
    hash.add(static_cast<const char *>(mapped.data) + 64, mapped.size - 64);
    auto digest = hash.finish();
    return !memcmp(mapped.data, digest.data(), 64);
}
bool native_validate_transfers(NativeCursor cursor, size_t stride) {
    if (cursor.get<uint32_t>() != native_transfer_format || cursor.get<uint32_t>() != g_num_patches ||
        cursor.get<uint32_t>() != stride || cursor.get<uint32_t>() != unsigned(g_rgb_transfers))
        return false;
    for (unsigned row = 0; row < g_num_patches; ++row) {
        auto count = cursor.get<uint32_t>(), entries = cursor.get<uint32_t>();
        if (count > g_num_patches || entries > g_num_patches)
            return false;
        uint64_t sum = 0, end = 0;
        for (unsigned i = 0; i < count; ++i) {
            auto run = cursor.get<transfer_index_t>();
            if (run.index < end || uint64_t(run.index) + run.size + 1 > g_num_patches)
                return false;
            end = uint64_t(run.index) + run.size + 1;
            sum += run.size + 1;
        }
        if (sum != entries)
            return false;
        cursor.take(size_t(entries) * stride);
#if !defined(LM_ZHLT)
        const auto *styles = cursor.take(entries);
        for (unsigned i = 0; i < entries; ++i)
            if (styles[i] != 255 && styles[i] >= ALLSTYLES)
                return false;
#endif
    }
    return cursor.pos == cursor.size;
}
} // namespace

bool lm_native_transfers_load() {
    try {
        native_cache_lock.reset();
        if (native_cache_dir.empty() || !g_num_patches) {
            ++stats.transfer_misses;
            return false;
        }
#if defined(LM_SDHLT)
        // A model entity is not necessarily a shadow caster. Only loaded studio
        // shadow meshes need the original path until their data has its own key.
        if (StudioModelCount()) {
            ++stats.transfer_misses;
            return false;
        }
#endif
        auto signature = native_transfer_signature();
        native_transfer_file = native_cache_dir / ("native-transfers-" + signature);
#if !defined(LM_ZHLT)
        if (native_cuda_enabled && !getenv("LM_AUDIT_NATIVE_TRANSFERS") &&
            !getenv("LM_AUDIT_GPU_GATHER") && !getenv("LM_AUDIT_NATIVE_TRACE")) {
            NativeGpuConfig config; config.mode = 1;
            Hash key; key.add(uint32_t(3)); key.add(signature.data(), signature.size()); key.add(config);
            native_resident_transfer_key = key.finish();
        }
#endif
#if defined(LM_ZHLT)
        if (native_cuda_enabled && !getenv("LM_AUDIT_NATIVE_TRANSFERS") && !getenv("LM_AUDIT_GPU_GATHER")) {
            NativeGpuConfig config; config.bounce_dynamic = g_bounce_dynamic ? 1 : 0;
            Hash key; key.add(uint32_t(1)); key.add(signature.data(), signature.size()); key.add(config);
            native_resident_transfer_key = key.finish();
            struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
            GpuHeader request; request.magic = native_resident_transfers_gpu_magic; request.rows = g_num_patches;
            write_value(connection.fd, request); write_value(connection.fd, config);
            write_all(connection.fd, native_resident_transfer_key.data(), 64);
            GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
            read_all(connection.fd, &native_resident_transfer_entries, sizeof native_resident_transfer_entries);
            if (reply.status != 0 && reply.status != 3) throw std::runtime_error("Invalid resident native transfer response");
            if (native_resident_transfer_entries > (1u << 28) ||
                native_resident_transfer_entries > uint64_t(g_num_patches) * g_num_patches)
                throw std::runtime_error("Invalid resident native transfer size");
            stats.gpu_bytes += sizeof request + sizeof config + 64 + sizeof reply + sizeof native_resident_transfer_entries;
            if (reply.status == 3) {
                native_resident_transfer_ready = true; ++stats.transfer_hits;
                return true;
            }
        }
#endif
        NativeMapping mapped;
        bool valid = native_read_cache(mapped);
        size_t stride = native_transfer_stride();
        NativeCursor cursor{valid ? static_cast<const unsigned char *>(mapped.data) + 64 : nullptr,
                            valid ? mapped.size - 64 : 0};
        if (valid) {
            try {
                valid = native_validate_transfers(cursor, stride);
            } catch (const std::exception &) {
                valid = false;
            }
        }
        if (valid) {
            cursor.take(16);
            for (unsigned row = 0; row < g_num_patches; ++row) {
                auto &p = g_patches[row];
                p.iIndex = cursor.get<uint32_t>();
                p.iData = cursor.get<uint32_t>();
                size_t indices = size_t(p.iIndex) * sizeof(transfer_index_t),
                       bytes = size_t(p.iData) * stride;
                // Validation bounds every row by the two-GiB payload limit.
                p.tIndex =
                    indices ? static_cast<transfer_index_t *>(AllocBlock(static_cast<unsigned long>(indices)))
                            : nullptr;
                if (indices)
                    memcpy(p.tIndex, cursor.take(indices), indices);
                p.tData = nullptr;
                p.tRGBData = nullptr;
                if (bytes) {
                    auto *data =
                        static_cast<unsigned char *>(AllocBlock(static_cast<unsigned long>(bytes + 16)));
                    memset(data + bytes, 0,
                           16); // Compression readers may fetch a word beyond the final item.
                    memcpy(data, cursor.take(bytes), bytes);
                    if (g_rgb_transfers)
                        p.tRGBData = reinterpret_cast<rgb_transfer_data_t *>(data);
                    else
                        p.tData = reinterpret_cast<transfer_data_t *>(data);
                }
#if !defined(LM_ZHLT)
                const auto *styles = cursor.take(p.iData);
                size_t entry = 0;
                for (unsigned i = 0; i < p.iIndex; ++i)
                    for (unsigned k = 0; k <= p.tIndex[i].size; ++k, ++entry)
                        if (styles[entry] != 255)
                            AddStyleToStyleArray(row, p.tIndex[i].index + k, styles[entry]);
#endif
            }
#if !defined(LM_ZHLT)
            CreateFinalStyleArrays("cached dynamic shadow array");
            // Check disk integrity before admitting the matching VRAM table.
            // The encoded host rows remain available for native bookkeeping.
            if (native_cuda_enabled && !native_resident_transfer_key.empty() &&
                !getenv("LM_AUDIT_NATIVE_TRANSFERS") && !getenv("LM_AUDIT_GPU_GATHER") && !getenv("LM_AUDIT_NATIVE_TRACE")) {
                NativeGpuConfig config; config.mode = 1;
                struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
                GpuHeader request; request.magic = native_resident_transfers_gpu_magic; request.rows = g_num_patches;
                write_value(connection.fd, request); write_value(connection.fd, config);
                write_all(connection.fd, native_resident_transfer_key.data(), 64);
                GpuReply reply; uint64_t entries = 0;
                read_all(connection.fd, &reply, sizeof reply); read_all(connection.fd, &entries, sizeof entries);
                if (reply.status != 0 && reply.status != 3) throw std::runtime_error("Invalid modern resident transfer response");
                uint64_t expected = 0; for (unsigned row = 0; row < g_num_patches; ++row) expected += g_patches[row].iData;
                if (entries > (1u << 28) || (reply.status == 3 && entries != expected))
                    throw std::runtime_error("Invalid modern resident transfer count");
                if (reply.status == 3) { native_resident_transfer_entries = entries; native_resident_transfer_ready = true; }
                stats.gpu_bytes += sizeof request + sizeof config + 64 + sizeof reply + sizeof entries;
            }
#endif
            ++stats.transfer_hits;
            return true;
        }
        ++stats.transfer_misses;
        native_cache_lock =
            std::make_unique<NativeFile>(native_transfer_file.string() + ".lock", O_CREAT | O_RDWR);
        if (native_cache_lock->fd < 0 || !lm::try_lock(native_cache_lock->fd)) {
            ++stats.cache_lock_contentions;
            native_cache_lock.reset();
        }
        return false;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return false;
    }
}
static Bytes native_transfer_payload() {
    size_t stride = native_transfer_stride();
    Bytes bytes;
#if defined(LM_ZHLT)
    uint64_t expected = 16;
    for (unsigned row = 0; row < g_num_patches; ++row) {
        const auto &p = g_patches[row];
        expected = lm::size_add(expected, 8);
        expected = lm::size_add(expected, lm::size_mul(p.iIndex, sizeof(transfer_index_t)));
        expected = lm::size_add(expected, lm::size_mul(p.iData, stride));
    }
    if (expected > SIZE_MAX) throw std::overflow_error("Native transfer cache size overflow");
    bytes.reserve(size_t(expected));
#endif
    native_append(bytes, native_transfer_format);
    native_append(bytes, uint32_t(g_num_patches));
    native_append(bytes, uint32_t(stride));
    native_append(bytes, uint32_t(g_rgb_transfers));
#if !defined(LM_ZHLT)
    unsigned fastfind = 0;
#endif
    for (unsigned row = 0; row < g_num_patches; ++row) {
        const auto &p = g_patches[row];
        native_append(bytes, uint32_t(p.iIndex));
        native_append(bytes, uint32_t(p.iData));
        native_append(bytes, p.tIndex, size_t(p.iIndex) * sizeof(transfer_index_t));
        native_append(bytes, g_rgb_transfers ? static_cast<const void *>(p.tRGBData) : p.tData,
                      size_t(p.iData) * stride);
#if !defined(LM_ZHLT)
        for (unsigned i = 0; i < p.iIndex; ++i)
            for (unsigned k = 0; k <= p.tIndex[i].size; ++k) {
                int style;
                GetStyle(row, p.tIndex[i].index + k, style, fastfind);
                native_append(bytes, static_cast<unsigned char>(style));
            }
#endif
    }
    return bytes;
}
bool lm_native_transfers_audit_begin() {
    if (!getenv("LM_AUDIT_NATIVE_TRANSFERS"))
        return false;
    native_audit_payload = native_transfer_payload();
    for (unsigned i = 0; i < g_num_patches; ++i) {
        auto &p = g_patches[i];
        if (p.tIndex)
            FreeBlock(p.tIndex);
        if (p.tData)
            FreeBlock(p.tData);
        if (p.tRGBData)
            FreeBlock(p.tRGBData);
        p.tIndex = nullptr;
        p.tData = nullptr;
        p.tRGBData = nullptr;
        p.iIndex = p.iData = 0;
    }
#if !defined(LM_ZHLT)
    FreeStyleArrays();
#endif
    return true;
}
void lm_native_transfers_audit_end() {
    if (native_transfer_payload() != native_audit_payload)
        Error("Cached transfers or shadow styles differ from %s reconstruction", LM_COMPILER_NAME);
    native_audit_payload.clear();
}
void lm_native_transfers_save() {
    if (native_resident_transfer_only) { native_cache_lock.reset(); return; }
    if (!native_cache_lock)
        return;
    fs::path temporary = native_transfer_file.string() + "." + std::to_string(lm::process_id()) + ".tmp";
    try {
        auto bytes = native_transfer_payload();
        Hash hash;
        hash.add(bytes.data(), bytes.size());
        auto digest = hash.finish();
        {
            NativeFile file(temporary, O_CREAT | O_EXCL | O_WRONLY);
            if (file.fd < 0)
                throw std::runtime_error("Cannot write native transfer cache");
            write_all(file.fd, digest.data(), digest.size());
            write_all(file.fd, bytes.data(), bytes.size());
        }
        lm::atomic_replace(temporary, native_transfer_file);
        stats.cache_write_bytes += bytes.size() + 64;
        native_cache_lock.reset();
    } catch (const std::exception &e) {
        std::error_code ec;
        fs::remove(temporary, ec);
        Error("%s", e.what());
    }
}
