// RadBruter adapter for independently linked upstream RAD engines, September 2026.
#include "runtime.h"
#include "platform.h"
#include "hash.h"
#include "compiler.h"
#include "gpu_protocol.h"
#include "gpu_scene.h"
#include "cpu.h"
#include "avx2_dispatch.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include "qrad.h"
#undef min
#undef max
#include "gpu_tasks.h"
#include "worker_status.h"
#include "result_limits.h"
#include "checked_size.h"
#include "zhlt_cache_keys.h"
#if defined(LM_ZHLT)
static_assert(MAX_PATCHES == lm::zhlt_limits.patches && DEFAULT_MAX_MAP_LIGHTDATA == lm::zhlt_limits.lighting);
#else
static_assert(MAX_PATCHES == lm::modern_limits.patches && DEFAULT_MAX_MAP_LIGHTDATA == lm::modern_limits.lighting);
#endif
#if defined(LM_ZHLT)
extern bool g_bounce_dynamic;
#endif
#if defined(LM_SDHLT)
extern int StudioModelCount(void);
#endif
#if defined(LM_VHLT)
extern bool g_texscale, g_subdivide;
#endif

namespace {
using Bytes = std::vector<unsigned char>;
struct RawFace {
    std::array<std::vector<std::array<float, 6>>, 4> samples;
    std::vector<ZhltLocalSample> local;
    std::array<float, 3> emission{};
    bool local_direct = false, local_indirect = false;
    float floor = 0;
    bool deferred_encoding = false;
};
std::vector<RawFace> raw_faces;
std::vector<dface_t> final_faces;
Bytes final_light;
std::vector<std::array<int32_t, 2>> patch_records;
std::vector<CompilerBoundary> boundaries;
std::string structure;
std::string patch_feedback(64, '0');
lm_stats stats{};
int phase = -1;
using Clock = std::chrono::steady_clock;
Clock::time_point previous;
double previous_cpu = 0;
std::vector<uint32_t> gather_offsets;
std::vector<LMNativeTransfer> gather_transfers;
std::string gather_transfer_key;
std::vector<float> gather_results;
bool audit_gather = false;
bool native_cuda_enabled = false;
bool native_gpu_bounce_complete = false;
struct NativeDirectState {
    int fd = -1;
    unsigned slots = 64, pvs_stride = 0, lights = 0;
    unsigned query_limit = 4096;
    bool audit = false, face_batch = false;
    std::vector<LMNativeDirectQuery> queries;
    std::vector<std::array<unsigned, 2>> destinations;
    std::vector<float> initial;
    Bytes pvs;
    std::vector<LMNativeDirectValue> results;
    LMNativeComposeBatch compositions;
    std::vector<float *> composition_outputs;
    std::vector<LMVhltNormalQuery> normal_queries;
    std::vector<float *> normal_outputs;
    std::vector<unsigned> normal_slots;
    std::vector<std::array<float,6>> normal_cache;
    std::vector<unsigned char> normal_cache_valid;
    std::vector<float> leaf_positions;
    std::vector<unsigned *> leaf_outputs;
    std::vector<LMVhltFragmentQuery> fragment_queries;
    std::vector<LMVhltFragmentResult *> fragment_outputs;
    std::vector<unsigned> fragment_slots;
    std::vector<LMVhltFragmentEvaluation> fragment_cache;
    std::vector<LMVhltCacheLightingJob> cache_jobs;
    std::vector<LMVhltFragmentQuery> cache_queries;
    std::vector<LMVhltCacheCoordinate> cache_coordinates;
    std::vector<LMVhltSurfaceSample> cache_surfaces;
    std::vector<std::vector<LMVhltCacheGeometrySample> *> cache_geometry_outputs;
    std::vector<LMNativeDirectOutput *> cache_lighting_outputs;
    bool cache_submitting = false;
    std::vector<LMNativeFilterBatch *> filter_jobs;
    std::vector<LMNativeFeedbackBatch *> filter_feedback_jobs;
    std::vector<LMNativeFinishBatch *> finish_jobs;
    std::vector<LMVhltCoordinateJob> coordinate_jobs;
    std::vector<std::vector<LMVhltCacheCoordinate> *> coordinate_outputs;
    std::vector<LMVhltBackPositionQuery> back_position_queries;
    std::vector<float *> back_position_outputs;
    std::vector<LMVhltSamplePropagationJob> sample_propagation_jobs;
    std::vector<LMVhltSurfaceSample> sample_propagation_samples;
    std::vector<std::vector<LMVhltSurfaceSample> *> sample_propagation_outputs;
#if defined(LM_ZHLT)
    struct FaceQueries {
        int face = -1;
        unsigned cursor = 0, end = 0, next = 0;
        std::vector<unsigned> indices;
        std::vector<LMNativeDirectValue> results;
    };
    std::vector<FaceQueries> faces;
#endif
    ~NativeDirectState() { if (fd >= 0) lm::close_file(fd); }
};
NativeDirectState *native_direct = nullptr;
bool native_direct_reference_active = false;
bool native_normal_reference_active = false;
#if defined(LM_ZHLT)
constexpr unsigned gather_styles = MAXLIGHTMAPS;
#else
constexpr unsigned gather_styles = ALLSTYLES;
static_assert(ALLSTYLES == 64);
#endif
static_assert(MAXLIGHTMAPS == 4 && sizeof(vec3_t) == 3 * sizeof(float));

void write_all(int fd, const void *data, size_t size) {
    auto p = static_cast<const char *>(data);
    while (size) {
        auto n = lm::write(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("Compiler transport write failed");
        p += n;
        size -= n;
    }
}
template <class T> void write_value(int fd, const T &value) {
    write_all(fd, &value, sizeof value);
}
using Hash = lm::Hash;
void read_all(int fd, void *data, size_t size) {
    auto p = static_cast<char *>(data);
    while (size) {
        auto n = lm::read(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("Compiler CUDA transport read failed");
        p += n;
        size -= n;
    }
}
} // namespace
#include "compiler_cache.h"
#if !defined(LM_ZHLT)
LMNativeGeometryBatch native_geometry_scene() {
    LMNativeGeometryBatch batch;
    auto &config = batch.config;
    auto &scene = batch.shadow;
    lm_native_export_shadow_scene(scene);
#if defined(LM_SDHLT)
    lm_native_export_studio_scene(scene);
#endif
    config.trace = lm_shadow_config(scene);
    batch.bsp.resize(g_numnodes); batch.contents.resize(g_numleafs);
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = g_dnodes[i]; const auto &plane = g_dplanes[node.planenum];
        auto &out = batch.bsp[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = node.children[0]; out.children[1] = node.children[1];
    }
    for (int i = 0; i < g_numleafs; ++i) batch.contents[i] = g_dleafs[i].contents;
    batch.patches.resize(g_num_patches);
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &patch = g_patches[i]; const auto *plane = getPlaneFromFaceNumber(patch.faceNumber);
        auto &out = batch.patches[i];
        memcpy(out.plane.origin, patch.origin, sizeof out.plane.origin);
        memcpy(out.plane.normal, plane->normal, sizeof out.plane.normal);
        memcpy(out.plane.offset, g_face_offset[patch.faceNumber], sizeof out.plane.offset);
        out.plane.distance = plane->dist; out.plane.area = patch.area; out.plane.face = patch.faceNumber;
        out.emitter_range = patch.emitter_range; out.exposure = patch.exposure; out.skylevel = patch.emitter_skylevel;
        out.leaf = patch.leafnum;
        out.back = patch.translucent_b; memcpy(out.translucent, patch.translucent_v, sizeof out.translucent);
        int texture = g_texinfo[g_dfaces[patch.faceNumber].texinfo].miptex;
        out.lighting_power = g_lightingconeinfo[texture][0]; out.lighting_scale = g_lightingconeinfo[texture][1];
        out.first = uint32_t(batch.vertices.size() / 3); out.count = patch.winding->m_NumPoints;
        const float *points = &patch.winding->m_Points[0][0];
        batch.vertices.insert(batch.vertices.end(), points, points + size_t(out.count) * 3);
    }
    batch.sky_offsets.push_back(0);
    for (unsigned level = 0; level <= SKYLEVELMAX; ++level) {
        unsigned count = g_numskynormals[level];
        if (count) {
            const float *directions = &g_skynormals[level][0][0];
            batch.sky_normals.insert(batch.sky_normals.end(), directions, directions + size_t(count) * 3);
            batch.sky_weights.insert(batch.sky_weights.end(), g_skynormalsizes[level], g_skynormalsizes[level] + count);
        }
        batch.sky_offsets.push_back(uint32_t(batch.sky_weights.size()));
    }
    config.leaves = g_numleafs; config.patches = g_num_patches; config.vertices = uint32_t(batch.vertices.size() / 3);
    config.sky_levels = SKYLEVELMAX + 1; config.sky_vectors = uint32_t(batch.sky_weights.size());
    return batch;
}
void native_geometry_audit() {
    if (!g_num_patches) return;
    auto batch = native_geometry_scene();
    batch.queries.resize(192);
    for (unsigned i = 0; i < batch.queries.size(); ++i) {
        auto &query = batch.queries[i];
        query.patch = (i * 13 + 1) % g_num_patches;
        const auto &receiver = batch.patches[i % g_num_patches];
        memcpy(query.position, receiver.plane.origin, sizeof query.position);
        memcpy(query.normal, receiver.plane.normal, sizeof query.normal);
        if (i % 3 == 0) {
            const auto &emitter = batch.patches[query.patch];
            memcpy(query.position, emitter.plane.origin, sizeof query.position);
            query.normal[0] = .57735026f; query.normal[1] = .57735026f; query.normal[2] = .57735026f;
        }
        query.power = i % 5 == 0 ? 1.3f : 1.0f;
        query.scale = i % 7 == 0 ? .7f : 1.0f;
    }
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header;
    header.magic = native_geometry_gpu_magic; header.rows = uint32_t(batch.queries.size());
    write_value(fd, header); write_value(fd, batch.config);
    lm_geometry_arrays(batch, [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); });
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA geometry audit failed");
    std::vector<LMNativeGeometryResult> results(batch.queries.size());
    read_all(fd, results.data(), results.size() * sizeof(results[0]));
    for (unsigned i = 0; i < batch.queries.size(); ++i) {
        const auto &query = batch.queries[i]; const auto &patch = g_patches[query.patch];
        LMNativeGeometryResult expected;
        GetAlternateOrigin(query.position, query.normal, &patch, expected.origin);
        expected.sight_area = CalcSightArea(query.position, query.normal, patch.winding, patch.emitter_skylevel,
                                           query.power, query.scale);
        if (memcmp(&expected, &results[i], sizeof expected))
            throw std::runtime_error("Native CUDA geometry differs from CPU at query " + std::to_string(i) +
                "; area=" + std::to_string(results[i].sight_area) + "/" + std::to_string(expected.sight_area));
    }
}
std::vector<LMNativeTraceResult> lm_native_trace_gpu(const LMNativeShadowScene &scene,
                                                    const std::vector<LMTraceRay> &rays) {
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    auto config = lm_shadow_config(scene);
    GpuHeader header;
    header.magic = native_trace_gpu_magic; header.rows = uint32_t(rays.size());
    write_value(fd, header); write_value(fd, config);
    auto send = [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); };
    lm_shadow_arrays(scene, send); send(rays);
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA tracing failed");
    std::vector<LMNativeTraceResult> results(rays.size());
    read_all(fd, results.data(), results.size() * sizeof(results[0]));
    return results;
}
void native_trace_audit() {
    LMNativeShadowScene scene;
    lm_native_export_shadow_scene(scene);
#if defined(LM_SDHLT)
    lm_native_export_studio_scene(scene);
#endif
    LMNativeTraceConfig config = lm_shadow_config(scene);
    std::vector<LMTraceRay> rays(8192);
    uint32_t seed = 0x574f524c;
    auto random = [&] {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        return float(int(seed & 65535) - 32768) / 32;
    };
    for (unsigned i = 0; i < rays.size(); ++i) {
        auto &ray = rays[i];
        for (unsigned c = 0; c < 3; ++c) { ray.start[c] = random(); ray.stop[c] = random(); }
        if (g_num_patches && i % 2) {
            memcpy(ray.start, g_patches[i % g_num_patches].origin, sizeof ray.start);
            memcpy(ray.stop, g_patches[(i * 37 + 3) % g_num_patches].origin, sizeof ray.stop);
        }
        if (i < unsigned(g_numplanes)) {
            const auto &plane = g_dplanes[i];
            float epsilon = float(int(i % 7) - 3) * .01f;
            for (unsigned c = 0; c < 3; ++c) {
                ray.start[c] = plane.normal[c] * (plane.dist + epsilon);
                ray.stop[c] = plane.normal[c] * (plane.dist - epsilon);
            }
        }
    }
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header;
    header.magic = native_trace_gpu_magic; header.rows = uint32_t(rays.size());
    write_value(fd, header); write_value(fd, config);
    auto send = [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); };
    lm_shadow_arrays(scene, send); send(rays);
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA tracing audit failed");
    std::vector<LMNativeTraceResult> results(rays.size());
    read_all(fd, results.data(), results.size() * sizeof(results[0]));
    for (unsigned i = 0; i < rays.size(); ++i) {
        LMNativeTraceResult expected{};
        const auto &ray = rays[i];
        memcpy(expected.skyhit, ray.stop, sizeof expected.skyhit);
        expected.contents = TestLine(ray.start, ray.stop, expected.skyhit);
        expected.opaque = TestSegmentAgainstOpaqueList(ray.start, ray.stop, expected.transparency, expected.style);
        if (memcmp(&expected, &results[i], sizeof expected))
            throw std::runtime_error("Native CUDA tracing differs from CPU at ray " + std::to_string(i));
    }
}
bool native_modern_cuda_transfers(int method) {
    if (!native_cuda_enabled) return false;
    if (!g_num_patches) return true;
    if (getenv("LM_AUDIT_NATIVE_TRACE")) {
        native_trace_audit(); native_geometry_audit();
#if defined(LM_SDHLT)
        lm_native_studio_audit();
#endif
    }
    auto geometry = native_geometry_scene();
    LMNativeTransferBuildConfig config{};
    config.geometry = geometry.config; config.method = method; config.rgb = g_rgb_transfers;
    config.codec = g_rgb_transfers ? unsigned(g_rgbtransfer_compress_type) : unsigned(g_transfer_compress_type);
    config.shadows = g_customshadow_with_bouncelight; config.visbytes = g_visdatasize;
    config.world_leaves = g_dmodels[0].visleafs; config.translucent_depth = g_translucentdepth;
    const bool handoff = !getenv("LM_AUDIT_NATIVE_TRANSFERS") && !getenv("LM_AUDIT_GPU_GATHER") && !getenv("LM_AUDIT_NATIVE_TRACE");
    const bool omit_raw = handoff && std::all_of(geometry.shadow.models.begin(), geometry.shadow.models.end(),
        [](const auto &model) { return model.style == -1; });
    config.reserved = omit_raw ? 1u : 0u;
    if (handoff && (native_cache_dir.empty() || native_resident_transfer_key.empty())) {
        Hash key; key.add(uint32_t(3)); key.add(Clock::now().time_since_epoch().count()); key.add(config);
        native_resident_transfer_key = key.finish();
    }
    std::vector<int32_t> leaf_offsets(g_numleafs);
    for (int i = 0; i < g_numleafs; ++i) leaf_offsets[i] = g_dleafs[i].visofs;
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header;
    header.magic = handoff ? native_transfer_handoff_gpu_magic : native_transfers_gpu_magic; header.rows = g_num_patches;
    write_value(fd, header); write_value(fd, config);
    uint64_t bytes = sizeof header + sizeof config;
    if (handoff) { write_all(fd, native_resident_transfer_key.data(), 64); bytes += 64; }
    lm_geometry_arrays(geometry, [&](const auto &values) {
        size_t size = values.size() * sizeof(values[0]); write_all(fd, values.data(), size); bytes += size;
    });
    write_all(fd, leaf_offsets.data(), leaf_offsets.size() * 4);
    write_all(fd, g_dvisdata, g_visdatasize); bytes += leaf_offsets.size() * 4 + g_visdatasize;
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA transfer construction failed");
    if (reply.reserved != unsigned(handoff)) throw std::runtime_error("Invalid native CUDA transfer handoff");
    auto receive = [&](auto &values) {
        size_t size = values.size() * sizeof(values[0]); read_all(fd, values.data(), size); bytes += size;
    };
    gather_offsets.resize(size_t(g_num_patches) + 1); receive(gather_offsets);
    if (gather_offsets.front() || gather_offsets.back() > (1u << 28) ||
        !std::is_sorted(gather_offsets.begin(), gather_offsets.end()))
        throw std::runtime_error("Invalid native CUDA transfer offsets");
    unsigned entries = gather_offsets.back();
    gather_transfers.resize(omit_raw ? 0 : entries); receive(gather_transfers);
    std::vector<unsigned> index_counts(g_num_patches), indices(entries);
    receive(index_counts); receive(indices);
    size_t stride = config.rgb ? vector_size[g_rgbtransfer_compress_type] : float_size[g_transfer_compress_type];
    Bytes encoded(size_t(entries) * stride); receive(encoded);
    std::array<unsigned long long, 2> counts; receive(counts);
    for (unsigned row = 0; row < g_num_patches; ++row) {
        auto &patch = g_patches[row];
        unsigned first = gather_offsets[row], count = gather_offsets[row + 1] - first;
        if (index_counts[row] > count) throw std::runtime_error("Invalid native CUDA compressed index count");
        patch.iIndex = index_counts[row]; patch.iData = count;
        size_t index_bytes = size_t(patch.iIndex) * sizeof(transfer_index_t), data_bytes = size_t(count) * stride;
        patch.tIndex = index_bytes ? static_cast<transfer_index_t *>(AllocBlock(index_bytes)) : nullptr;
        if (index_bytes) memcpy(patch.tIndex, indices.data() + first, index_bytes);
        patch.tData = nullptr; patch.tRGBData = nullptr;
        if (data_bytes) {
            auto *data = static_cast<unsigned char *>(AllocBlock(data_bytes + 16));
            memcpy(data, encoded.data() + size_t(first) * stride, data_bytes);
            memset(data + data_bytes, 0, 16);
            if (config.rgb) patch.tRGBData = reinterpret_cast<rgb_transfer_data_t *>(data);
            else patch.tData = reinterpret_cast<transfer_data_t *>(data);
        }
        if (!omit_raw) for (unsigned i = first; i < gather_offsets[row + 1]; ++i) {
            const auto &entry = gather_transfers[i];
            if (entry.source >= g_num_patches || entry.style < -1 || entry.style >= 64)
                throw std::runtime_error("Invalid native CUDA transfer source or style");
            if (entry.style != -1) AddStyleToStyleArray(row, entry.source, entry.style);
        }
    }
    CreateFinalStyleArrays("CUDA dynamic shadow array");
    if (handoff) {
        native_resident_transfer_entries = entries;
        native_resident_transfer_ready = native_resident_transfer_fresh = true;
    }
    ++stats.gpu_transfer_builds; ++stats.gpu_trace_calls;
    stats.gpu_trace_rays += counts[1]; stats.gpu_bytes += bytes; stats.gpu_seconds += reply.seconds;
    return true;
}
#endif
bool lm_native_build_cuda_transfers(int method) {
#if !defined(LM_ZHLT)
    return native_modern_cuda_transfers(method);
#else
    if (!native_cuda_enabled) return false;
    if (!g_num_patches) return true;
    try {
        LMQradTransferConfig config{};
        config.patches = g_num_patches; config.nodes = g_numnodes;
        config.leaves = g_numleafs; config.faces = g_numfaces; config.visbytes = g_visdatasize;
        config.world_leaves = g_dmodels[0].visleafs;
        config.first_brush_face = g_nummodels >= 2 ? g_dmodels[1].firstface : g_numfaces;
        std::vector<LMTraceNode> bsp(g_numnodes), trace(g_numnodes);
        for (int i = 0; i < g_numnodes; ++i) {
            const auto &node = g_dnodes[i];
            const auto &plane = g_dplanes[node.planenum];
            auto &out = bsp[i];
            memcpy(out.normal, plane.normal, sizeof out.normal);
            out.dist = plane.dist; out.type = plane.type;
            for (unsigned side = 0; side < 2; ++side) out.children[side] = node.children[side];
            trace[i] = out;
            for (unsigned side = 0; side < 2; ++side)
                if (out.children[side] < 0)
                    trace[i].children[side] = g_dleafs[-out.children[side] - 1].contents;
        }
        std::vector<int32_t> leaf_offsets(g_numleafs);
        std::vector<std::vector<uint32_t>> by_face(g_numfaces);
        for (int i = 0; i < g_numleafs; ++i) {
            const auto &leaf = g_dleafs[i];
            leaf_offsets[i] = leaf.visofs;
            for (unsigned j = 0; j < leaf.nummarksurfaces; ++j)
                by_face.at(g_dmarksurfaces[leaf.firstmarksurface + j]).push_back(i);
        }
        std::vector<uint32_t> face_offsets{0}, face_leaves;
        for (const auto &leaves : by_face) {
            face_leaves.insert(face_leaves.end(), leaves.begin(), leaves.end());
            face_offsets.push_back(uint32_t(face_leaves.size()));
        }
        config.marks = uint32_t(face_leaves.size());
        std::vector<LMQradTransferPatch> patches(g_num_patches);
        for (unsigned i = 0; i < g_num_patches; ++i) {
            const auto &patch = g_patches[i];
            const auto *plane = getPlaneFromFaceNumber(patch.faceNumber);
            auto &out = patches[i];
            memcpy(out.origin, patch.origin, sizeof out.origin);
            memcpy(out.normal, plane->normal, sizeof out.normal);
            memcpy(out.offset, g_face_offset[patch.faceNumber], sizeof out.offset);
            out.distance = plane->dist; out.area = patch.area; out.face = patch.faceNumber;
        }
        LMZhltTransferConfig native{};
        native.method = method; native.rgb = g_rgb_transfers;
        native.shadows = g_customshadow_with_bouncelight;
        std::vector<LMZhltOpaqueFace> opaque(g_opaque_face_count);
        std::vector<float> vertices;
        for (unsigned i = 0; i < g_opaque_face_count; ++i) {
            const auto &face = g_opaque_face_list[i];
            auto &out = opaque[i];
            memcpy(out.normal, face.plane.normal, sizeof out.normal);
            out.distance = face.plane.dist;
            memcpy(out.mins, face.mins, sizeof out.mins); memcpy(out.maxs, face.maxs, sizeof out.maxs);
            memcpy(out.transparency, face.transparency_scale, sizeof out.transparency);
            out.transparent = face.transparency; out.face = face.facenum;
            out.first = uint32_t(vertices.size() / 3); out.count = face.winding->m_NumPoints;
            const auto *points = &face.winding->m_Points[0][0];
            vertices.insert(vertices.end(), points, points + size_t(out.count) * 3);
        }
        native.opaque_faces = uint32_t(opaque.size()); native.vertices = uint32_t(vertices.size() / 3);
        struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        int fd = connection.fd;
        GpuHeader header;
        const bool resident_only = !getenv("LM_AUDIT_NATIVE_TRANSFERS") && !getenv("LM_AUDIT_GPU_GATHER") &&
            !getenv("LM_AUDIT_NATIVE_TRACE") && !getenv("RB_TEST_ZHLT_HOST_TRANSFERS");
        header.magic = resident_only ? zhlt_resident_transfer_build_gpu_magic : zhlt_transfers_gpu_magic;
        header.rows = g_num_patches;
        write_value(fd, header); write_value(fd, config);
        uint64_t bytes = sizeof header + sizeof config;
        auto send = [&](const auto &values) {
            size_t size = values.size() * sizeof(values[0]); write_all(fd, values.data(), size); bytes += size;
        };
        send(bsp); send(trace); send(leaf_offsets); send(face_offsets); send(face_leaves); send(patches);
        write_all(fd, g_dvisdata, g_visdatasize); bytes += g_visdatasize;
        write_value(fd, native); send(opaque); send(vertices);
        if (native_resident_transfer_key.empty() && !getenv("LM_AUDIT_NATIVE_TRANSFERS") &&
            !getenv("LM_AUDIT_GPU_GATHER")) {
            // This key is created only after choosing fresh construction. No
            // cache lookup is performed, including during uncached validation.
            // Pass this bake's newly built table straight to its bounce stage.
            Hash key; key.add(uint32_t(2)); key.add(Clock::now().time_since_epoch().count());
            key.add(config); key.add(native);
            native_resident_transfer_key = key.finish();
        }
        const auto handoff_key = native_resident_transfer_key.empty() ? std::string(64, '0') : native_resident_transfer_key;
        write_all(fd, handoff_key.data(), handoff_key.size()); bytes += handoff_key.size();
        GpuReply reply;
        read_all(fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("ZHLT CUDA visibility/transfer construction failed");
        std::vector<uint32_t> offsets(size_t(g_num_patches) + 1);
        auto receive = [&](auto &values) {
            size_t size = values.size() * sizeof(values[0]); read_all(fd, values.data(), size); bytes += size;
        };
        receive(offsets);
        if (offsets.front() || offsets.back() > (1u << 28) || !std::is_sorted(offsets.begin(), offsets.end()))
            throw std::runtime_error("Invalid ZHLT CUDA transfer offsets");
        if (resident_only) {
            std::array<uint64_t, 2> counts; receive(counts);
            if (reply.reserved != 1 || native_resident_transfer_key.empty())
                throw std::runtime_error("ZHLT resident transfer construction did not publish its fresh table");
            native_resident_transfer_entries = offsets.back();
            native_resident_transfer_ready = native_resident_transfer_fresh = native_resident_transfer_only = true;
            ++stats.gpu_transfer_builds; ++stats.gpu_trace_calls;
            stats.gpu_trace_rays += counts[1]; stats.gpu_bytes += bytes; stats.gpu_seconds += reply.seconds;
            return true;
        }
        static_assert(sizeof(transfer_data_t) == 4 && sizeof(rgb_transfer_data_t) == 6 && sizeof(transfer_index_t) == 4);
        size_t stride = native.rgb ? sizeof(rgb_transfer_data_t) : sizeof(transfer_data_t);
        Bytes weights(lm::size_mul(offsets.back(), stride)); receive(weights);
        std::vector<uint32_t> index_counts(g_num_patches);
        receive(index_counts);
        uint64_t index_count = 0;
        for (unsigned i = 0; i < g_num_patches; ++i) {
            if (index_counts[i] > offsets[i + 1] - offsets[i]) throw std::runtime_error("Invalid ZHLT CUDA compressed index count");
            index_count = lm::size_add(index_count, index_counts[i]);
        }
        if (index_count > offsets.back()) throw std::runtime_error("Invalid ZHLT CUDA compressed transfer size");
        std::vector<uint32_t> indices(size_t(index_count), 0); receive(indices);
        std::array<uint64_t, 2> counts;
        receive(counts);
        if (reply.reserved > 1 || (reply.reserved && native_resident_transfer_key.empty()))
            throw std::runtime_error("Invalid ZHLT transfer handoff");
        if (reply.reserved) {
            native_resident_transfer_entries = offsets.back();
            native_resident_transfer_ready = native_resident_transfer_fresh = true;
        }
        size_t first_index = 0;
        for (unsigned i = 0; i < g_num_patches; ++i) {
            auto &patch = g_patches[i];
            unsigned count = offsets[i + 1] - offsets[i];
            if (index_counts[i] > count) throw std::runtime_error("Invalid ZHLT CUDA compressed index count");
            patch.iData = count; patch.iIndex = index_counts[i];
            size_t index_bytes = size_t(patch.iIndex) * sizeof(transfer_index_t);
            patch.tIndex = index_bytes ? static_cast<transfer_index_t *>(AllocBlock(index_bytes)) : nullptr;
            if (index_bytes) memcpy(patch.tIndex, indices.data() + first_index, index_bytes);
            first_index += patch.iIndex;
            uint64_t covered = 0, previous_end = 0;
            for (unsigned j = 0; j < patch.iIndex; ++j) {
                const auto &run = patch.tIndex[j]; uint64_t end = uint64_t(run.index) + run.size + 1;
                if (run.index < previous_end || end > g_num_patches) throw std::runtime_error("Invalid ZHLT CUDA transfer index");
                previous_end = end; covered += run.size + 1;
            }
            if (covered != count) throw std::runtime_error("Invalid ZHLT CUDA transfer index coverage");
            if (native.rgb)
                patch.tRGBData = count ? static_cast<rgb_transfer_data_t *>(AllocBlock(size_t(count) * sizeof(rgb_transfer_data_t))) : nullptr;
            else patch.tData = count ? static_cast<transfer_data_t *>(AllocBlock(size_t(count) * sizeof(transfer_data_t))) : nullptr;
            if (count) memcpy(native.rgb ? static_cast<void *>(patch.tRGBData) : static_cast<void *>(patch.tData),
                weights.data() + size_t(offsets[i]) * stride, size_t(count) * stride);
        }
        ++stats.gpu_transfer_builds;
        ++stats.gpu_trace_calls;
        stats.gpu_trace_rays += counts[1];
        stats.gpu_bytes += bytes; stats.gpu_seconds += reply.seconds;
        return true;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return false;
    }
#endif
}
#if defined(LM_ZHLT)
static const LMNativeDirectValue &native_zhlt_face_query(int face, const float *position, const float *normal) {
    auto &state = *native_direct;
    unsigned slot = lm::GpuTasks::slot();
    auto &cached = state.faces.at(slot);
    const auto &samples = lm_native_zhlt_sample_data();
    if (cached.face != face) {
        if (cached.face != -1) throw std::runtime_error("ZHLT CUDA face queries were not consumed");
        const auto &mapping = samples.mappings.at(face);
        if (uint64_t(mapping.query_first) + mapping.queries > samples.queries.size())
            throw std::runtime_error("Invalid ZHLT CUDA face query range");
        cached.face = face; cached.cursor = mapping.query_first; cached.end = mapping.query_first + mapping.queries;
    }
    if (cached.next == cached.indices.size()) {
        decltype(cached.indices)().swap(cached.indices);
        decltype(cached.results)().swap(cached.results);
        cached.next = 0;
        while (state.queries.size() >= state.query_limit) lm::GpuTasks::pause();
        while (cached.cursor < cached.end && state.queries.size() < state.query_limit) {
            unsigned index = cached.cursor++;
            const auto &source = samples.queries[index];
            if (!source.weight) continue;
            LMNativeDirectQuery query{};
            query.face = face; query.pvs_row = source.leaf;
            if (query.pvs_row >= samples.config.leaves) throw std::runtime_error("Invalid ZHLT CUDA query PVS row");
            memcpy(query.position, source.position, sizeof query.position);
            memcpy(query.normal, source.normal, sizeof query.normal);
            memset(query.styles, 255, sizeof query.styles);
            state.queries.push_back(query);
            state.destinations.push_back({slot, unsigned(cached.indices.size())});
            cached.indices.push_back(index);
        }
        if (cached.indices.empty()) throw std::runtime_error("Missing ZHLT CUDA face query");
        cached.results.resize(cached.indices.size());
        lm::GpuTasks::pause();
    }
    const auto &expected = samples.queries[cached.indices.at(cached.next)];
    if (memcmp(position, expected.position, sizeof expected.position) || memcmp(normal, expected.normal, sizeof expected.normal))
        throw std::runtime_error("ZHLT CUDA face query order differs on face " + std::to_string(face));
    return cached.results.at(cached.next++);
}
#endif
bool lm_native_vhlt_leaf(const float *position, unsigned &leaf) {
    if (!native_cuda_enabled || native_direct_reference_active) return false;
    if (native_direct) {
        auto &state = *native_direct;
        const auto &cached = state.fragment_cache.at(lm::GpuTasks::slot());
        if (cached.active && !memcmp(cached.placement.position, position, 3 * sizeof(float))) {
            leaf = cached.leaf; return true;
        }
        state.leaf_positions.insert(state.leaf_positions.end(), position, position + 3); state.leaf_outputs.push_back(&leaf);
        lm::GpuTasks::pause(); return true;
    }
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader frame; frame.magic = vhlt_leaf_gpu_magic; frame.rows = 1;
    write_value(connection.fd, frame); write_all(connection.fd, position, 3 * sizeof(float));
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA BSP leaf classification failed");
    read_all(connection.fd, &leaf, sizeof leaf);
    ++stats.gpu_leaf_calls; ++stats.gpu_leaf_points; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += 3 * sizeof(float) + sizeof leaf; return true;
}
bool lm_native_vhlt_normal(int face, const float *position, float *normal, bool reverse) {
    if (!native_cuda_enabled || native_direct_reference_active || native_normal_reference_active) return false;
    LMVhltNormalQuery query{}; query.face = unsigned(face); query.reverse = reverse; memcpy(query.position, position, sizeof query.position);
    if (native_direct) {
        unsigned slot = lm::GpuTasks::slot();
        const auto &cached = native_direct->fragment_cache.at(slot);
        if (!reverse && cached.active && cached.placement.surface == unsigned(face) &&
            !memcmp(cached.placement.point, position, 3 * sizeof(float))) {
            memcpy(normal, cached.normal, 3 * sizeof(float)); return true;
        }
        if (reverse && native_direct->normal_cache_valid.at(slot) &&
            !memcmp(native_direct->normal_cache[slot].data(), position, 3*sizeof(float))) {
            memcpy(normal,native_direct->normal_cache[slot].data()+3,3*sizeof(float)); return true;
        }
        native_direct->normal_queries.push_back(query); native_direct->normal_outputs.push_back(normal);
        native_direct->normal_slots.push_back(slot);
        lm::GpuTasks::pause(); return true;
    }
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader frame; frame.magic = vhlt_normals_gpu_magic; frame.rows = 1;
    write_value(connection.fd, frame); write_value(connection.fd, query);
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA lighting normal evaluation failed");
    float result[6]; read_all(connection.fd, result, sizeof result);
    memcpy(normal,result+(reverse?3:0),3*sizeof(float));
    ++stats.gpu_normal_calls; ++stats.gpu_normal_points; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += sizeof query + sizeof result; return true;
}
bool lm_native_vhlt_back_position(const LMVhltBackPositionQuery &query, float *output) {
    if (!native_cuda_enabled) return false;
    if (!native_direct || native_direct_reference_active) throw std::runtime_error("VHLT CUDA back position requested outside the face scheduler");
    native_direct->back_position_queries.push_back(query); native_direct->back_position_outputs.push_back(output);
    lm::GpuTasks::pause(); return true;
}
void lm_native_vhlt_propagate_samples(unsigned width, unsigned height, std::vector<LMVhltSurfaceSample> &samples) {
    if (!native_cuda_enabled || !native_direct || native_direct_reference_active || uint64_t(width) * height != samples.size())
        throw std::runtime_error("VHLT CUDA sample propagation requested outside the face scheduler");
    auto &state = *native_direct;
    LMVhltSamplePropagationJob job{unsigned(state.sample_propagation_samples.size()), unsigned(samples.size()), width, height};
    state.sample_propagation_jobs.push_back(job); state.sample_propagation_outputs.push_back(&samples);
    state.sample_propagation_samples.insert(state.sample_propagation_samples.end(), samples.begin(), samples.end());
    lm::GpuTasks::pause();
}
bool lm_native_vhlt_fragment_sample(const LMVhltFragmentQuery &query, LMVhltFragmentResult &result) {
    if (!native_cuda_enabled || native_direct_reference_active) return false;
    if (!native_direct) throw std::runtime_error("VHLT CUDA fragment query outside direct session");
    native_direct->fragment_queries.push_back(query); native_direct->fragment_outputs.push_back(&result);
    native_direct->fragment_slots.push_back(lm::GpuTasks::slot());
    lm::GpuTasks::pause(); return true;
}
bool lm_native_vhlt_fragment_samples(const std::vector<LMVhltFragmentQuery> &queries,
    std::vector<LMVhltFragmentResult> &results) {
    if (!native_cuda_enabled || native_direct_reference_active) return false;
    if (!native_direct || queries.empty() || queries.size() > (1u << 26))
        throw std::runtime_error("Invalid VHLT CUDA surface query batch");
    results.resize(queries.size());
    auto &state = *native_direct; unsigned slot = lm::GpuTasks::slot();
    state.fragment_queries.insert(state.fragment_queries.end(), queries.begin(), queries.end());
    for (auto &result : results) {
        state.fragment_outputs.push_back(&result); state.fragment_slots.push_back(slot);
    }
    lm::GpuTasks::pause(); return true;
}
void lm_native_vhlt_cache_geometry(unsigned surface_width, const std::vector<LMVhltFragmentQuery> &queries,
    const std::vector<LMVhltCacheCoordinate> &coordinates, const std::vector<LMVhltSurfaceSample> &surfaces,
    std::vector<LMVhltCacheGeometrySample> &result, unsigned texture, LMNativeDirectOutput *lighting) {
    if (!native_cuda_enabled || !native_direct || queries.size() != coordinates.size())
        throw std::runtime_error("VHLT CUDA cache geometry outside direct session");
    auto &state = *native_direct;
    if (lighting && !state.cache_submitting) {
        unsigned surface_first = unsigned(state.cache_surfaces.size());
        LMVhltCacheLightingJob job{unsigned(state.cache_queries.size()), unsigned(queries.size()), texture};
        state.cache_jobs.push_back(job); state.cache_geometry_outputs.push_back(&result); state.cache_lighting_outputs.push_back(lighting);
        state.cache_queries.insert(state.cache_queries.end(), queries.begin(), queries.end());
        for (auto coordinate : coordinates) {
            uint64_t nearest = surface_first + uint64_t(unsigned(coordinate.nearest[0])) + uint64_t(surface_width) * unsigned(coordinate.nearest[1]);
            if (coordinate.nearest[0] < 0 || coordinate.nearest[1] < 0 || nearest >= uint64_t(surface_first) + surfaces.size() || nearest > INT_MAX)
                throw std::runtime_error("Invalid VHLT batched cache surface index");
            coordinate.nearest[0] = int(nearest); coordinate.nearest[1] = 0; state.cache_coordinates.push_back(coordinate);
        }
        state.cache_surfaces.insert(state.cache_surfaces.end(), surfaces.begin(), surfaces.end());
        lm::GpuTasks::pause(); return;
    }
    const auto start = Clock::now(); int fd = native_direct->fd;
    GpuHeader frame; frame.magic = state.cache_submitting ? vhlt_cache_batch_gpu_magic : lighting ? vhlt_cache_lighting_gpu_magic : vhlt_cache_geometry_gpu_magic;
    frame.rows = unsigned(queries.size()); frame.entries = surfaces.size();
    write_value(fd, frame); write_value(fd, surface_width);
    if (state.cache_submitting) {
        write_value(fd, unsigned(state.cache_jobs.size())); write_all(fd, state.cache_jobs.data(), state.cache_jobs.size() * sizeof(state.cache_jobs[0]));
        stats.gpu_bytes += state.cache_jobs.size() * sizeof(state.cache_jobs[0]);
    } else if (lighting) write_value(fd, texture);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    send(queries); send(coordinates); send(surfaces); GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA cache geometry failed");
    result.resize(queries.size()); read_all(fd, result.data(), result.size() * sizeof(result[0]));
    for (const auto &sample : result) {
        if (sample.surface >= unsigned(g_numfaces) || sample.leaf >= unsigned(g_numleafs) || sample.wallflags > 3)
            throw std::runtime_error("Invalid VHLT CUDA cache geometry result");
        for (float value : sample.position) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA cache position");
        for (float value : sample.normal) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA cache normal");
    }
    ++stats.gpu_fragment_calls; stats.gpu_fragment_samples += queries.size();
    ++stats.gpu_normal_calls; stats.gpu_normal_points += queries.size(); ++stats.gpu_leaf_calls; stats.gpu_leaf_points += queries.size();
    stats.native_seconds[LM_NATIVE_FACES] += std::chrono::duration<double>(Clock::now() - start).count();
    stats.native_gpu_seconds[LM_NATIVE_FACES] += reply.seconds; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += result.size() * sizeof(result[0]);
    if (lighting) {
        *lighting = {}; size_t active = 0;
        for (const auto &sample : result) if (!(sample.wallflags & 2)) ++active;
        for (size_t first = 0; first < active;) {
            const auto direct_start = Clock::now(); unsigned rows = unsigned(std::min<size_t>(vhlt_cache_direct_query_limit, active - first));
            read_all(fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT combined cache lighting failed");
            std::vector<unsigned> counts(rows); read_all(fd, counts.data(), counts.size() * sizeof(counts[0]));
            size_t total = 0;
            for (unsigned count : counts) { if (count > 64) throw std::runtime_error("Invalid VHLT combined cache style count"); total += count; }
            size_t offset = lighting->styles.size(); lighting->styles.resize(offset + total); lighting->light.resize((offset + total) * 3);
            read_all(fd, lighting->styles.data() + offset, total); read_all(fd, lighting->light.data() + offset * 3, total * 3 * sizeof(float));
            lighting->counts.insert(lighting->counts.end(), counts.begin(), counts.end());
            ++stats.gpu_direct_calls; stats.gpu_direct_pairs += uint64_t(rows) * native_direct->lights;
            stats.native_seconds[LM_NATIVE_DIRECT] += std::chrono::duration<double>(Clock::now() - direct_start).count();
            stats.native_gpu_seconds[LM_NATIVE_DIRECT] += reply.seconds; stats.gpu_seconds += reply.seconds;
            stats.gpu_bytes += size_t(rows) * sizeof(unsigned) + total * (1 + 3 * sizeof(float));
            auto &status = lm::worker_status(); status.value.queries += rows; ++status.value.batches; status.publish();
            first += rows;
        }
    }
}
void lm_native_vhlt_cache_lighting(const std::vector<LMNativeDirectQuery> &queries,
    const std::vector<unsigned char> &pvs, LMNativeDirectOutput &result) {
    if (!native_cuda_enabled || !native_direct || pvs.size() != queries.size() * native_direct->pvs_stride)
        throw std::runtime_error("Invalid VHLT CUDA cache lighting session/input");
    result = {}; int fd = native_direct->fd;
    for (size_t first = 0; first < queries.size();) {
        const auto start = Clock::now(); unsigned rows = unsigned(std::min<size_t>(4096, queries.size() - first));
        GpuHeader frame; frame.magic = native_direct_gpu_magic; frame.rows = rows;
        write_value(fd, frame); write_all(fd, queries.data() + first, size_t(rows) * sizeof(queries[0]));
        write_all(fd, pvs.data() + first * native_direct->pvs_stride, size_t(rows) * native_direct->pvs_stride);
        GpuReply reply; read_all(fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("VHLT CUDA cache direct lighting failed");
        std::vector<unsigned> counts(rows); read_all(fd, counts.data(), counts.size() * sizeof(counts[0]));
        size_t total = 0;
        for (unsigned count : counts) { if (count > 64) throw std::runtime_error("Invalid VHLT CUDA cache lighting count"); total += count; }
        size_t offset = result.styles.size(); result.styles.resize(offset + total); result.light.resize((offset + total) * 3);
        read_all(fd, result.styles.data() + offset, total); read_all(fd, result.light.data() + offset * 3, total * 3 * sizeof(float));
        result.counts.insert(result.counts.end(), counts.begin(), counts.end());
        ++stats.gpu_direct_calls; stats.gpu_direct_pairs += uint64_t(rows) * native_direct->lights;
        stats.native_seconds[LM_NATIVE_DIRECT] += std::chrono::duration<double>(Clock::now() - start).count();
        stats.native_gpu_seconds[LM_NATIVE_DIRECT] += reply.seconds; stats.gpu_seconds += reply.seconds;
        stats.gpu_bytes += size_t(rows) * (sizeof(queries[0]) + native_direct->pvs_stride + sizeof(unsigned)) + total * (1 + 3 * sizeof(float));
        auto &status = lm::worker_status(); status.value.queries += rows; ++status.value.batches; status.publish();
        first += rows;
    }
}
bool lm_native_compose_value(const float *front, const float *back, const float *initial,
                             const float *translucent, const unsigned char *styles, float *output,
                             bool additive, bool drawnudge, unsigned wallflags) {
    if (!native_cuda_enabled || native_direct_reference_active) return false;
    if (!native_direct) throw std::runtime_error("Native CUDA composition outside its direct session");
    auto &state = *native_direct; auto &batch = state.compositions;
    LMNativeComposeJob job{};
    job.first = unsigned(batch.front.size()); job.zero_slot = ~0u;
    while (job.styles < 64 && styles[job.styles] != 255) {
        if (!styles[job.styles]) job.zero_slot = job.styles;
        ++job.styles;
    }
    if (!job.styles || (additive && !initial)) throw std::runtime_error("Invalid native CUDA composition styles/seed");
    if (translucent) memcpy(job.translucent, translucent, sizeof job.translucent);
    job.has_back = back != nullptr; job.additive = additive; job.drawnudge = drawnudge; job.wallflags = wallflags;
    unsigned components = job.styles * 3;
    batch.front.insert(batch.front.end(), front, front + components);
    if (back) batch.back.insert(batch.back.end(), back, back + components);
    else batch.back.resize(batch.back.size() + components, 0);
    if (initial) batch.initial.insert(batch.initial.end(), initial, initial + components);
    else batch.initial.resize(batch.initial.size() + components, 0);
    batch.jobs.push_back(job); state.composition_outputs.push_back(output);
    lm::GpuTasks::pause();
    return true;
}
bool lm_native_direct_query(int face, int texture, int step, const float *position, const float *normal,
                            const unsigned char *pvs, float *light, unsigned char *styles) {
    if (!native_cuda_enabled || native_direct_reference_active) return false;
    if (!native_direct) throw std::runtime_error("Native CUDA direct query outside its batch");
    auto &state = *native_direct;
    std::array<float, 64 * 3> expected;
    unsigned char expected_styles[64];
    bool audit = state.audit;
    if (audit) { memcpy(expected.data(), light, size_t(state.slots) * 3 * 4); memcpy(expected_styles, styles, state.slots); }
    unsigned result_count = 0;
#if defined(LM_ZHLT)
    if (state.face_batch) {
        if (texture || step || std::any_of(light, light + 12, [](float value) { return value != 0; }))
            throw std::runtime_error("ZHLT face batching requires an empty direct sample");
        const auto &result = native_zhlt_face_query(face, position, normal);
        result_count = lm_replay_zhlt_sample(result, light, styles);
    } else
#endif
    {
    unsigned slot = lm::GpuTasks::slot();
    LMNativeDirectQuery query{};
    memcpy(query.position, position, sizeof query.position); memcpy(query.normal, normal, sizeof query.normal);
    query.face = face; query.texture = texture; query.step = step;
    memset(query.styles, 255, sizeof query.styles); memcpy(query.styles, styles, state.slots);
    while (query.initial_styles < state.slots && styles[query.initial_styles] != 255) ++query.initial_styles;
    query.initial = unsigned(state.initial.size());
    state.initial.insert(state.initial.end(), light, light + query.initial_styles * 3);
    state.pvs.insert(state.pvs.end(), pvs, pvs + state.pvs_stride);
    state.queries.push_back(query); state.destinations.push_back({slot, 0});
    lm::GpuTasks::pause();
    const auto &result = state.results[slot];
    memcpy(styles, result.styles, state.slots); memcpy(light, result.light, size_t(result.count) * 3 * 4);
    result_count = result.count;
    }
    if (audit) {
        native_direct_reference_active = true;
        struct Reset { ~Reset() { native_direct_reference_active = false; } } reset;
        lm_native_direct_reference(face, texture, step, position, normal, pvs, expected.data(), expected_styles);
        if (memcmp(expected_styles, styles, state.slots))
            throw std::runtime_error("Native CUDA direct styles differ from CPU on face " + std::to_string(face));
        for (unsigned i = 0; i < result_count * 3; ++i) if (memcmp(expected.data() + i, light + i, 4)) {
            char message[512];
            snprintf(message, sizeof message,
                "Native CUDA direct differs at face %d, component %u, step %d: %.9g / %.9g; position %.9g %.9g %.9g; normal %.9g %.9g %.9g",
                face, i, step, double(light[i]), double(expected[i]), double(position[0]), double(position[1]), double(position[2]),
                double(normal[0]), double(normal[1]), double(normal[2]));
            throw std::runtime_error(message);
        }
    }
    return true;
}
#if defined(LM_ZHLT)
#include "zhlt_facelight_client.h"
#endif
bool lm_native_build_cuda_facelights(void (*build)(int)) {
    if (!native_cuda_enabled) return false;
    lm_native_prepare_cuda_samples();
#if defined(LM_VHLT)
    {
        LMVhltFragmentBatch fragments; lm_native_export_vhlt_fragment_scene(fragments);
        struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        GpuHeader header; header.magic = vhlt_fragment_scene_gpu_magic; header.rows = fragments.config.faces; header.entries = fragments.config.edges;
        write_value(connection.fd, header); write_value(connection.fd, fragments.config);
        write_all(connection.fd, fragments.edge_ranges.data(), fragments.edge_ranges.size() * sizeof(unsigned));
        write_all(connection.fd, fragments.edges.data(), fragments.edges.size() * sizeof(fragments.edges[0]));
        GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("VHLT CUDA fragment scene setup failed");
        ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
        stats.gpu_bytes += fragments.edge_ranges.size() * sizeof(unsigned) + fragments.edges.size() * sizeof(fragments.edges[0]);
    }
#endif
    LMNativeDirectBatch batch;
#if defined(LM_ZHLT)
    auto &geometry = batch.geometry;
    lm_native_export_shadow_scene(geometry.shadow);
    geometry.config.trace = lm_shadow_config(geometry.shadow); geometry.config.leaves = g_numleafs;
    geometry.bsp.resize(g_numnodes); geometry.contents.resize(g_numleafs); geometry.sky_offsets = {0};
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = g_dnodes[i]; const auto &plane = g_dplanes[node.planenum];
        auto &out = geometry.bsp[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = node.children[0]; out.children[1] = node.children[1];
    }
    for (int i = 0; i < g_numleafs; ++i) geometry.contents[i] = g_dleafs[i].contents;
#else
    batch.geometry = native_geometry_scene();
#endif
    lm_native_export_direct_scene(batch);
    batch.config.geometry = batch.geometry.config;
#if defined(LM_ZHLT)
    return lm_complete_zhlt_facelights(batch, build);
#endif
#if defined(LM_ZHLT)
    if (lm_zhlt_batchable_styles(batch.lights)) {
        const auto &samples = lm_native_zhlt_sample_data();
        batch.config.face_batch = 1; batch.config.pvs_rows = samples.config.leaves;
        if (g_visdatasize) batch.pvs = samples.pvs;
        else batch.pvs.assign(size_t(batch.config.pvs_rows) * batch.config.pvs_stride, 255);
        if (batch.pvs.size() != size_t(batch.config.pvs_rows) * batch.config.pvs_stride)
            throw std::runtime_error("Invalid ZHLT CUDA resident PVS table");
    }
#endif
    NativeDirectState state;
    state.slots = batch.config.family ? 64 : 4; state.pvs_stride = batch.config.pvs_stride; state.lights = batch.config.lights;
    state.face_batch = batch.config.face_batch != 0;
    state.query_limit = state.face_batch ? native_direct_face_query_limit : 4096;
    if (state.face_batch) if (const char *limit = getenv("LM_NATIVE_QUERY_LIMIT")) {
        char *end = nullptr;
        auto parsed = strtoul(limit, &end, 10);
        if (!parsed || parsed > native_direct_face_query_limit || !end || *end)
            throw std::invalid_argument("Invalid private query limit");
        state.query_limit = unsigned(parsed);
    }
    state.audit = getenv("LM_AUDIT_NATIVE_DIRECT") != nullptr;
    state.fd = lm::connect_stream(getenv("LM_GPU_SOCKET"));
    GpuHeader header;
    header.magic = native_direct_gpu_magic; header.rows = g_numfaces;
    write_value(state.fd, header); write_value(state.fd, batch.config);
    stats.gpu_bytes += sizeof header + sizeof batch.config;
    lm_direct_arrays(batch, [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(state.fd, values.data(), bytes); stats.gpu_bytes += bytes;
    });
    GpuReply ready;
    read_all(state.fd, &ready, sizeof ready);
    if (ready.status) throw std::runtime_error("Native CUDA direct setup failed");
    ++stats.gpu_scene_uploads; stats.gpu_seconds += ready.seconds;
    // The device owns the scene now. Release transport copies before starting
    // face tasks, whose original light-cache allocations can be substantial.
    batch = {};
    native_direct = &state;
    struct Reset { ~Reset() { native_direct = nullptr; } } reset;
    auto &status = lm::worker_status();
    status.value.total_faces = g_numfaces;
    uint64_t face_bytes = lm_native_face_task_bytes() + sizeof(LMNativeDirectValue) +
        sizeof(LMNativeDirectQuery) + sizeof(unsigned) + state.slots * 3 * sizeof(float) + state.pvs_stride;
    unsigned capacity = lm::gpu_task_capacity(g_numfaces, lm::available_resources().second, face_bytes);
    if (const char *limit = getenv("LM_NATIVE_BATCH_LIMIT")) {
        char *end = nullptr;
        auto parsed = strtoul(limit, &end, 10);
        if (!parsed || parsed > 4096 || !end || *end) throw std::invalid_argument("Invalid private batch limit");
        capacity = std::min(capacity, unsigned(parsed));
    }
    auto tasks = lm::allocate_gpu_tasks(capacity, [&](unsigned selected) {
            state.results.resize(selected);
            state.normal_cache.resize(selected); state.normal_cache_valid.resize(selected,0);
            state.fragment_cache.resize(selected);
            state.queries.reserve(state.query_limit); state.destinations.reserve(state.query_limit);
            if (!state.face_batch) {
                state.initial.reserve(size_t(selected) * state.slots * 3);
                state.pvs.reserve(size_t(selected) * state.pvs_stride);
            }
#if defined(LM_ZHLT)
            if (state.face_batch) state.faces.resize(selected);
#endif
            return std::make_unique<lm::GpuTasks>(g_numfaces, selected, [&](unsigned face) {
                build(int(face));
#if defined(LM_ZHLT)
                if (state.face_batch) {
                    auto &cached = state.faces[lm::GpuTasks::slot()];
                    const auto &samples = lm_native_zhlt_sample_data();
                    while (cached.cursor < cached.end && !samples.queries[cached.cursor].weight) ++cached.cursor;
                    if (cached.next != cached.indices.size() || cached.cursor != cached.end)
                        throw std::runtime_error("Unconsumed ZHLT CUDA face queries");
                    cached = {};
                }
#endif
                ++status.value.faces; status.publish();
            });
        }, [&] {
            // Release failed reservations before trying the smaller pool.
            decltype(state.results)().swap(state.results); decltype(state.queries)().swap(state.queries);
            decltype(state.destinations)().swap(state.destinations); decltype(state.initial)().swap(state.initial);
            Bytes().swap(state.pvs);
#if defined(LM_ZHLT)
            decltype(state.faces)().swap(state.faces);
#endif
        });
    status.value.capacity = capacity; status.publish();
    tasks->run([&] {
        bool submitted_normals = false;
        if (!state.coordinate_jobs.empty()) {
            uint64_t points = 0;
            for (auto &job : state.coordinate_jobs) { job.first = points; points += uint64_t(job.mapping.width) * job.mapping.height; }
            GpuHeader frame; frame.magic = vhlt_coordinate_batch_gpu_magic; frame.rows = unsigned(state.coordinate_jobs.size()); frame.entries = points;
            write_value(state.fd, frame); write_all(state.fd, state.coordinate_jobs.data(), state.coordinate_jobs.size() * sizeof(state.coordinate_jobs[0]));
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT coordinate batch failed");
            std::vector<LMVhltCacheCoordinate> output(size_t(points), LMVhltCacheCoordinate{});
            read_all(state.fd, output.data(), output.size() * sizeof(output[0]));
            for (unsigned i = 0; i < state.coordinate_jobs.size(); ++i) {
                const auto &job = state.coordinate_jobs[i]; auto &dest = *state.coordinate_outputs[i];
                dest.assign(output.begin() + job.first, output.begin() + job.first + uint64_t(job.mapping.width) * job.mapping.height);
                ++stats.gpu_cache_coordinate_calls; stats.gpu_cache_coordinate_points += dest.size();
            }
            stats.gpu_seconds += reply.seconds; stats.gpu_bytes += state.coordinate_jobs.size() * sizeof(state.coordinate_jobs[0]) + output.size() * sizeof(output[0]);
            state.coordinate_jobs.clear(); state.coordinate_outputs.clear(); submitted_normals = true;
        }
        if (!state.cache_jobs.empty()) {
            std::vector<LMVhltCacheGeometrySample> geometry; LMNativeDirectOutput lighting;
            state.cache_submitting = true;
            lm_native_vhlt_cache_geometry(unsigned(state.cache_surfaces.size()), state.cache_queries, state.cache_coordinates,
                state.cache_surfaces, geometry, 0, &lighting);
            state.cache_submitting = false;
            size_t row = 0, color = 0;
            for (unsigned job_id = 0; job_id < state.cache_jobs.size(); ++job_id) {
                const auto &job = state.cache_jobs[job_id]; auto &out = *state.cache_lighting_outputs[job_id]; out = {};
                state.cache_geometry_outputs[job_id]->assign(geometry.begin() + job.first, geometry.begin() + job.first + job.count);
                for (unsigned i = job.first; i < job.first + job.count; ++i) if (!(geometry[i].wallflags & 2)) {
                    unsigned count = lighting.counts.at(row++); out.counts.push_back(count);
                    out.styles.insert(out.styles.end(), lighting.styles.begin() + color, lighting.styles.begin() + color + count);
                    out.light.insert(out.light.end(), lighting.light.begin() + color * 3, lighting.light.begin() + (color + count) * 3); color += count;
                }
            }
            if (row != lighting.counts.size() || color != lighting.styles.size()) throw std::runtime_error("Unconsumed VHLT cache batch output");
            state.cache_jobs.clear(); state.cache_queries.clear(); state.cache_coordinates.clear(); state.cache_surfaces.clear();
            state.cache_geometry_outputs.clear(); state.cache_lighting_outputs.clear(); submitted_normals = true;
        }
        if (!state.filter_jobs.empty()) {
            GpuHeader frame; frame.magic = vhlt_filter_feedback_batch_gpu_magic; frame.rows = unsigned(state.filter_jobs.size());
            std::vector<LMVhltFilterFeedbackJob> jobs; std::vector<float> colors, normals, vertices;
            std::vector<unsigned> flags; std::vector<unsigned char> styles; std::vector<LMNativeFeedbackPatch> patches;
            uint64_t output = 0, weights = 0, totals = 0, workspace = 0;
            for (unsigned i = 0; i < frame.rows; ++i) {
                const auto &filter = *state.filter_jobs[i]; const auto &feedback = *state.filter_feedback_jobs[i];
                LMVhltFilterFeedbackJob job{}; job.filter = filter.config; job.feedback = feedback.config;
                job.light = colors.size(); job.normal = normals.size(); job.flags = flags.size(); job.output = output;
                job.weights = weights; job.totals = totals; job.patches = patches.size(); job.vertices = vertices.size();
                job.styles = styles.size(); job.workspace = workspace;
                jobs.push_back(job); colors.insert(colors.end(), filter.light.begin(), filter.light.end());
                normals.insert(normals.end(), filter.normals.begin(), filter.normals.end()); flags.insert(flags.end(), filter.wallflags.begin(), filter.wallflags.end());
                vertices.insert(vertices.end(), feedback.vertices.begin(), feedback.vertices.end()); styles.insert(styles.end(), feedback.styles.begin(), feedback.styles.end());
                patches.insert(patches.end(), feedback.patches.begin(), feedback.patches.end());
                output += uint64_t(filter.config.samples) * filter.config.styles * 3;
                uint64_t diameter = 2ull * filter.config.side + 1; weights += uint64_t(filter.config.samples) * diameter * diameter;
                totals += filter.config.samples; workspace += uint64_t(feedback.config.patches) * feedback.config.capacity * 9;
            }
            frame.entries = colors.size(); write_value(state.fd, frame);
            auto send = [&](const auto &values) {
                size_t bytes = values.size() * sizeof(values[0]); write_all(state.fd, values.data(), bytes); stats.gpu_bytes += bytes;
            };
            send(jobs); send(colors); send(normals); send(flags); send(patches); send(vertices); send(styles);
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT filter/feedback batch failed");
            colors.resize(size_t(output)); read_all(state.fd, colors.data(), colors.size() * sizeof(colors[0]));
            read_all(state.fd, patches.data(), patches.size() * sizeof(patches[0]));
            for (unsigned i = 0; i < frame.rows; ++i) {
                const auto &job = jobs[i]; auto &filter = *state.filter_jobs[i]; auto &feedback = *state.filter_feedback_jobs[i];
                filter.result.assign(colors.begin() + job.output, colors.begin() + job.output + uint64_t(job.filter.samples) * job.filter.styles * 3);
                feedback.patches.assign(patches.begin() + job.patches, patches.begin() + job.patches + job.feedback.patches);
                ++stats.gpu_filter_calls; stats.gpu_filter_samples += job.filter.samples;
                ++stats.gpu_feedback_calls; stats.gpu_feedback_patches += job.feedback.patches;
            }
            stats.gpu_seconds += reply.seconds; stats.gpu_bytes += colors.size() * sizeof(colors[0]) + patches.size() * sizeof(patches[0]);
            state.filter_jobs.clear(); state.filter_feedback_jobs.clear(); submitted_normals = true;
        }
        if (!state.finish_jobs.empty()) {
            GpuHeader frame; frame.magic = vhlt_finish_batch_gpu_magic; frame.rows = unsigned(state.finish_jobs.size());
            std::vector<LMVhltFinishJob> jobs; std::vector<float> colors; std::vector<unsigned char> styles;
            std::vector<LMNativeFinishPatch> patches;
            for (auto *batch : state.finish_jobs) {
                LMVhltFinishJob job{batch->config, colors.size(), patches.size()}; jobs.push_back(job);
                colors.insert(colors.end(), batch->light.begin(), batch->light.end());
                styles.insert(styles.end(), batch->styles.begin(), batch->styles.end()); patches.insert(patches.end(), batch->patches.begin(), batch->patches.end());
            }
            frame.entries = colors.size(); write_value(state.fd, frame);
            auto send = [&](const auto &values) {
                size_t bytes = values.size() * sizeof(values[0]); write_all(state.fd, values.data(), bytes); stats.gpu_bytes += bytes;
            };
            send(jobs); send(styles); send(colors); send(patches);
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT finish batch failed");
            std::vector<LMNativeFinishResult> metadata(frame.rows); read_all(state.fd, metadata.data(), metadata.size() * sizeof(metadata[0]));
            read_all(state.fd, colors.data(), colors.size() * sizeof(colors[0])); read_all(state.fd, patches.data(), patches.size() * sizeof(patches[0]));
            for (unsigned i = 0; i < frame.rows; ++i) {
                auto &batch = *state.finish_jobs[i]; const auto &job = jobs[i]; batch.result = metadata[i];
                batch.light.assign(colors.begin() + job.light, colors.begin() + job.light + uint64_t(job.config.samples) * job.config.capacity * 3);
                batch.patches.assign(patches.begin() + job.patches, patches.begin() + job.patches + job.config.patches);
                ++stats.gpu_face_finish_calls; stats.gpu_face_finish_patches += job.config.patches;
            }
            stats.gpu_seconds += reply.seconds;
            stats.gpu_bytes += metadata.size() * sizeof(metadata[0]) + colors.size() * sizeof(colors[0]) + patches.size() * sizeof(patches[0]);
            state.finish_jobs.clear(); submitted_normals = true;
        }
        if (!state.sample_propagation_jobs.empty()) {
            GpuHeader frame; frame.magic = vhlt_sample_propagation_gpu_magic; frame.rows = unsigned(state.sample_propagation_jobs.size());
            frame.entries = state.sample_propagation_samples.size(); write_value(state.fd, frame);
            write_all(state.fd, state.sample_propagation_jobs.data(), state.sample_propagation_jobs.size() * sizeof(state.sample_propagation_jobs[0]));
            write_all(state.fd, state.sample_propagation_samples.data(), state.sample_propagation_samples.size() * sizeof(state.sample_propagation_samples[0]));
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT CUDA sample propagation failed");
            read_all(state.fd, state.sample_propagation_samples.data(), state.sample_propagation_samples.size() * sizeof(state.sample_propagation_samples[0]));
            for (unsigned i = 0; i < state.sample_propagation_jobs.size(); ++i) {
                const auto &job = state.sample_propagation_jobs[i]; auto &output = *state.sample_propagation_outputs[i];
                memcpy(output.data(), state.sample_propagation_samples.data() + job.first, size_t(job.count) * sizeof(output[0]));
            }
            stats.gpu_seconds += reply.seconds; stats.gpu_bytes += state.sample_propagation_jobs.size() * sizeof(state.sample_propagation_jobs[0]) +
                state.sample_propagation_samples.size() * sizeof(state.sample_propagation_samples[0]) * 2;
            state.sample_propagation_jobs.clear(); state.sample_propagation_samples.clear(); state.sample_propagation_outputs.clear(); submitted_normals = true;
        }
        if (!state.back_position_queries.empty()) {
            GpuHeader frame; frame.magic = vhlt_back_position_gpu_magic; frame.rows = unsigned(state.back_position_queries.size());
            write_value(state.fd, frame); write_all(state.fd, state.back_position_queries.data(), state.back_position_queries.size() * sizeof(state.back_position_queries[0]));
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT CUDA translucent back position failed");
            std::vector<std::array<float, 3>> values(frame.rows); read_all(state.fd, values.data(), values.size() * sizeof(values[0]));
            for (unsigned i = 0; i < values.size(); ++i) memcpy(state.back_position_outputs[i], values[i].data(), sizeof(values[i]));
            stats.gpu_seconds += reply.seconds;
            stats.gpu_bytes += state.back_position_queries.size() * sizeof(state.back_position_queries[0]) + values.size() * sizeof(values[0]);
            state.back_position_queries.clear(); state.back_position_outputs.clear(); submitted_normals = true;
        }
        if (!state.fragment_queries.empty()) {
            const auto fragment_batch_start = Clock::now();
            GpuHeader frame; frame.magic = vhlt_fragment_evaluation_gpu_magic; frame.rows = unsigned(state.fragment_queries.size());
            write_value(state.fd, frame); write_all(state.fd, state.fragment_queries.data(), state.fragment_queries.size() * sizeof(state.fragment_queries[0]));
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT CUDA fragment placement failed");
            std::vector<LMVhltFragmentEvaluation> values(state.fragment_queries.size());
            read_all(state.fd, values.data(), values.size() * sizeof(values[0]));
            for (unsigned i = 0; i < values.size(); ++i) {
                const auto &placement = values[i].placement;
                if (placement.surface >= unsigned(g_numfaces) || placement.found > 1 || placement.nudged > 1 || placement.fragments > 100 ||
                    values[i].active > 1 || (values[i].active && values[i].leaf >= unsigned(g_numleafs)))
                    throw std::runtime_error("Invalid VHLT CUDA sample placement result");
                *state.fragment_outputs[i] = placement;
                unsigned slot = state.fragment_slots[i]; state.fragment_cache[slot] = values[i];
                if (values[i].active) {
                    memcpy(state.normal_cache[slot].data(), values[i].normal, sizeof values[i].normal); state.normal_cache_valid[slot] = 1;
                    ++stats.gpu_normal_points; ++stats.gpu_leaf_points;
                }
            }
            ++stats.gpu_normal_calls; ++stats.gpu_leaf_calls;
            ++stats.gpu_fragment_calls; stats.gpu_fragment_samples += values.size(); stats.gpu_seconds += reply.seconds;
            stats.native_seconds[LM_NATIVE_FACES] += std::chrono::duration<double>(Clock::now() - fragment_batch_start).count();
            stats.native_gpu_seconds[LM_NATIVE_FACES] += reply.seconds;
            stats.gpu_bytes += state.fragment_queries.size() * sizeof(state.fragment_queries[0]) + values.size() * sizeof(values[0]);
            state.fragment_queries.clear(); state.fragment_outputs.clear(); state.fragment_slots.clear(); submitted_normals = true;
        }
        if (!state.leaf_outputs.empty()) {
            GpuHeader frame; frame.magic = vhlt_leaf_gpu_magic; frame.rows = unsigned(state.leaf_outputs.size());
            write_value(state.fd, frame); write_all(state.fd, state.leaf_positions.data(), state.leaf_positions.size() * sizeof(float));
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT CUDA BSP leaf classification failed");
            std::vector<unsigned> leaves(frame.rows); read_all(state.fd, leaves.data(), leaves.size() * sizeof(unsigned));
            for (unsigned i = 0; i < frame.rows; ++i) *state.leaf_outputs[i] = leaves[i];
            ++stats.gpu_leaf_calls; stats.gpu_leaf_points += frame.rows; stats.gpu_seconds += reply.seconds;
            stats.gpu_bytes += state.leaf_positions.size() * sizeof(float) + leaves.size() * sizeof(unsigned);
            state.leaf_positions.clear(); state.leaf_outputs.clear(); submitted_normals = true;
        }
        if (!state.normal_queries.empty()) {
            GpuHeader frame; frame.magic = vhlt_normals_gpu_magic; frame.rows = unsigned(state.normal_queries.size());
            write_value(state.fd, frame);
            write_all(state.fd, state.normal_queries.data(), state.normal_queries.size() * sizeof(state.normal_queries[0]));
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("VHLT CUDA lighting normal evaluation failed");
            std::vector<float> values(state.normal_queries.size() * 6);
            read_all(state.fd, values.data(), values.size() * sizeof(float));
            for (unsigned i = 0; i < state.normal_outputs.size(); ++i) {
                const float *value=values.data()+size_t(i)*6; unsigned slot=state.normal_slots[i];
                memcpy(state.normal_outputs[i],value+(state.normal_queries[i].reverse?3:0),3*sizeof(float));
                memcpy(state.normal_cache[slot].data(),value,6*sizeof(float));state.normal_cache_valid[slot]=1;
            }
            ++stats.gpu_normal_calls; stats.gpu_normal_points += state.normal_queries.size(); stats.gpu_seconds += reply.seconds;
            stats.gpu_bytes += state.normal_queries.size()*sizeof(state.normal_queries[0]) + values.size()*sizeof(float);
            state.normal_queries.clear(); state.normal_outputs.clear(); state.normal_slots.clear(); submitted_normals = true;
        }
        if (!state.compositions.jobs.empty()) {
            auto &compositions = state.compositions;
            GpuHeader frame; frame.magic = native_compose_gpu_magic;
            frame.rows = unsigned(compositions.jobs.size()); frame.entries = compositions.front.size();
            write_value(state.fd, frame);
            auto send = [&](const auto &values) {
                size_t bytes = values.size() * sizeof(values[0]);
                write_all(state.fd, values.data(), bytes); stats.gpu_bytes += bytes;
            };
            send(compositions.jobs); send(compositions.front); send(compositions.back); send(compositions.initial);
            GpuReply reply; read_all(state.fd, &reply, sizeof reply);
            if (reply.status) throw std::runtime_error("Native CUDA sample composition failed");
            compositions.result.resize(compositions.front.size());
            read_all(state.fd, compositions.result.data(), compositions.result.size() * sizeof(float));
            for (unsigned i = 0; i < compositions.jobs.size(); ++i) {
                const auto &job = compositions.jobs[i];
                memcpy(state.composition_outputs[i], compositions.result.data() + job.first, job.styles * 3 * sizeof(float));
            }
            ++stats.gpu_compose_calls; stats.gpu_compose_rows += compositions.jobs.size();
            stats.gpu_seconds += reply.seconds; stats.gpu_bytes += compositions.result.size() * sizeof(float);
            compositions.jobs.clear(); compositions.front.clear(); compositions.back.clear(); compositions.initial.clear();
            compositions.result.clear(); state.composition_outputs.clear();
            if (state.queries.empty()) return;
        }
        if (submitted_normals && state.queries.empty()) return;
        GpuHeader frame;
        const auto direct_batch_start = Clock::now();
        frame.magic = native_direct_gpu_magic; frame.rows = unsigned(state.queries.size()); frame.entries = state.initial.size();
        if (!frame.rows || frame.rows > state.query_limit) throw std::runtime_error("Invalid native CUDA query batch");
        write_value(state.fd, frame);
        auto send = [&](const auto &values) {
            size_t bytes = values.size() * sizeof(values[0]); write_all(state.fd, values.data(), bytes); stats.gpu_bytes += bytes;
        };
        send(state.queries); send(state.pvs); send(state.initial);
        GpuReply reply;
        read_all(state.fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("Native CUDA direct calculation failed");
        std::vector<unsigned> counts(frame.rows);
        read_all(state.fd, counts.data(), counts.size() * 4);
        size_t total = 0;
        for (unsigned count : counts) {
            if (count > (state.face_batch ? 64 : state.slots)) throw std::runtime_error("Invalid native CUDA direct style count");
            total += count;
        }
        Bytes styles(total); std::vector<float> light(total * 3);
        read_all(state.fd, styles.data(), styles.size()); read_all(state.fd, light.data(), light.size() * 4);
        size_t offset = 0;
        for (unsigned i = 0; i < frame.rows; ++i) {
            auto destination = state.destinations[i];
#if defined(LM_ZHLT)
            auto &result = state.face_batch ? state.faces.at(destination[0]).results.at(destination[1])
                                            : state.results.at(destination[0]);
#else
            auto &result = state.results.at(destination[0]);
#endif
            result.count = counts[i]; memset(result.styles, 255, sizeof result.styles);
            if (counts[i]) {
                memcpy(result.styles, styles.data() + offset, counts[i]);
                memcpy(result.light, light.data() + offset * 3, size_t(counts[i]) * 12);
            }
            offset += counts[i];
        }
        ++stats.gpu_direct_calls; stats.gpu_direct_pairs += uint64_t(frame.rows) * state.lights;
        stats.native_seconds[LM_NATIVE_DIRECT] += std::chrono::duration<double>(Clock::now() - direct_batch_start).count();
        stats.native_gpu_seconds[LM_NATIVE_DIRECT] += reply.seconds;
        status.value.queries += frame.rows; ++status.value.batches; status.publish();
        stats.gpu_seconds += reply.seconds; stats.gpu_bytes += counts.size() * 4 + styles.size() + light.size() * 4;
        state.queries.clear(); state.destinations.clear(); state.initial.clear(); state.pvs.clear();
    });
    GpuHeader end;
    end.magic = native_direct_gpu_magic;
    write_value(state.fd, end);
    read_all(state.fd, &ready, sizeof ready);
    if (ready.status) throw std::runtime_error("Native CUDA direct completion failed");
    status.publish();
    return true;
}
void lm_native_filter_samples(LMNativeFilterBatch &batch, LMNativeFeedbackBatch *feedback) {
    if (!native_cuda_enabled || !native_direct)
        throw std::runtime_error("Native CUDA sample filter outside its direct session");
    if (feedback) {
        native_direct->filter_jobs.push_back(&batch); native_direct->filter_feedback_jobs.push_back(feedback);
        lm::GpuTasks::pause(); return;
    }
    int fd = native_direct->fd;
    GpuHeader frame;
    frame.magic = feedback ? vhlt_filter_feedback_gpu_magic : native_filter_gpu_magic;
    frame.rows = batch.config.samples; frame.entries = batch.light.size();
    write_value(fd, frame); write_value(fd, batch.config);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]);
        write_all(fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    send(batch.light); send(batch.normals); send(batch.wallflags);
    GpuReply reply;
    if (feedback) {
        GpuHeader child; child.magic = native_feedback_gpu_magic; child.rows = feedback->config.patches;
        child.entries = size_t(feedback->config.samples) * feedback->config.styles * 3;
        write_value(fd, child); write_value(fd, feedback->config);
        send(feedback->patches); send(feedback->vertices); send(feedback->styles);
        read_all(fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("VHLT combined filtering/patch feedback failed");
        read_all(fd, feedback->patches.data(), feedback->patches.size() * sizeof(feedback->patches[0]));
        ++stats.gpu_feedback_calls; stats.gpu_feedback_patches += feedback->patches.size();
        stats.gpu_bytes += feedback->patches.size() * sizeof(feedback->patches[0]);
    }
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA sample filtering failed");
    batch.result.resize(size_t(batch.config.samples) * batch.config.styles * 3);
    read_all(fd, batch.result.data(), batch.result.size() * sizeof(float));
    ++stats.gpu_filter_calls; stats.gpu_filter_samples += batch.config.samples;
    stats.gpu_seconds += reply.seconds; stats.gpu_bytes += batch.result.size() * sizeof(float);
}
void lm_native_feedback_samples(LMNativeFeedbackBatch &batch) {
    if (!native_cuda_enabled || !native_direct)
        throw std::runtime_error("Native CUDA patch feedback outside its direct session");
    int fd = native_direct->fd;
    GpuHeader frame;
    frame.magic = native_feedback_gpu_magic; frame.rows = batch.config.patches; frame.entries = batch.light.size();
    write_value(fd, frame); write_value(fd, batch.config);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]);
        write_all(fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    send(batch.patches); send(batch.vertices); send(batch.light); send(batch.styles);
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA patch feedback failed");
    read_all(fd, batch.patches.data(), batch.patches.size() * sizeof(batch.patches[0]));
    ++stats.gpu_feedback_calls; stats.gpu_feedback_patches += batch.patches.size();
    stats.gpu_seconds += reply.seconds; stats.gpu_bytes += batch.patches.size() * sizeof(batch.patches[0]);
}
void lm_native_finish_samples(LMNativeFinishBatch &batch) {
    if (!native_cuda_enabled || !native_direct)
        throw std::runtime_error("Native CUDA face finishing outside its direct session");
#if defined(LM_VHLT)
    if (!getenv("LM_AUDIT_VHLT_FINISH")) {
        native_direct->finish_jobs.push_back(&batch); lm::GpuTasks::pause(); return;
    }
#endif
    int fd = native_direct->fd;
    GpuHeader frame;
    frame.magic = native_finish_gpu_magic; frame.rows = batch.config.samples; frame.entries = batch.light.size();
    write_value(fd, frame); write_value(fd, batch.config);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]);
        write_all(fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    send(batch.styles); send(batch.light); send(batch.patches);
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA face finishing failed");
    read_all(fd, &batch.result, sizeof batch.result);
    read_all(fd, batch.light.data(), batch.light.size() * sizeof(float));
    read_all(fd, batch.patches.data(), batch.patches.size() * sizeof(batch.patches[0]));
    ++stats.gpu_face_finish_calls; stats.gpu_face_finish_patches += batch.patches.size();
    stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += sizeof batch.result + batch.light.size() * sizeof(float) + batch.patches.size() * sizeof(batch.patches[0]);
}
bool lm_native_build_cuda_sky() {
#if defined(LM_ZHLT)
    return false;
#else
    if (!native_cuda_enabled) return false;
    static_assert(SKYLEVELMAX == 8);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header;
    header.magic = native_sky_gpu_magic; header.rows = SKYLEVELMAX;
    write_value(fd, header);
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA sky construction failed");
    std::vector<float> normals(87396 * 3), weights(87396);
    read_all(fd, normals.data(), normals.size() * 4); read_all(fd, weights.data(), weights.size() * 4);
    if (getenv("LM_AUDIT_NATIVE_SKY")) {
        native_cuda_enabled = false;
        struct Reset { ~Reset() { native_cuda_enabled = true; } } reset;
        BuildDiffuseNormals();
        size_t first = 0;
        for (unsigned level = 1; level <= SKYLEVELMAX; ++level) {
            unsigned count = (1u << (level * 2)) + 2;
            if (g_numskynormals[level] != int(count) ||
                memcmp(g_skynormals[level], normals.data() + first * 3, size_t(count) * sizeof(vec3_t)) ||
                memcmp(g_skynormalsizes[level], weights.data() + first, size_t(count) * sizeof(float)))
                throw std::runtime_error("CUDA sky directions or weights differ from native CPU at level " + std::to_string(level));
            free(g_skynormals[level]); free(g_skynormalsizes[level]); first += count;
        }
    }
    g_numskynormals[0] = 0; g_skynormals[0] = nullptr; g_skynormalsizes[0] = nullptr;
    size_t first = 0;
    for (unsigned level = 1; level <= SKYLEVELMAX; ++level) {
        unsigned count = (1u << (level * 2)) + 2;
        g_numskynormals[level] = count;
        g_skynormals[level] = static_cast<vec3_t *>(malloc(size_t(count) * sizeof(vec3_t)));
        g_skynormalsizes[level] = static_cast<float *>(malloc(size_t(count) * sizeof(float)));
        if (!g_skynormals[level] || !g_skynormalsizes[level]) throw std::runtime_error("Cannot allocate native sky transport");
        memcpy(g_skynormals[level], normals.data() + first * 3, size_t(count) * sizeof(vec3_t));
        memcpy(g_skynormalsizes[level], weights.data() + first, size_t(count) * sizeof(float)); first += count;
    }
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds; stats.gpu_bytes += (normals.size() + weights.size()) * 4;
    return true;
#endif
}
void lm_native_cuda_reflectivity() {
#if !defined(LM_ZHLT)
    if (!native_cuda_enabled || !g_numtextures) return;
    LMNativeReflectBatch batch;
    batch.config.textures = g_numtextures; batch.config.gamma = g_texreflectgamma; batch.config.scale = g_texreflectscale;
    batch.textures.resize(g_numtextures); batch.reflectivity.resize(size_t(g_numtextures) * 3);
    for (int i = 0; i < g_numtextures; ++i) {
        const auto &texture = g_textures[i]; auto &out = batch.textures[i];
        uint64_t count = uint64_t(texture.width) * texture.height;
        if (!count || count > (1u << 29) || batch.pixels.size() + count > (1u << 30))
            throw std::runtime_error("Invalid native texture reflectivity dimensions");
        out.first = unsigned(batch.pixels.size()); out.count = unsigned(count); out.masked = texture.name[0] == '{';
        memcpy(out.palette, texture.palette, sizeof out.palette);
        batch.pixels.insert(batch.pixels.end(), texture.canvas, texture.canvas + count);
    }
    batch.config.pixels = unsigned(batch.pixels.size());
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header; header.magic = native_reflect_gpu_magic; header.rows = batch.config.textures; header.entries = batch.config.pixels;
    write_value(fd, header); write_value(fd, batch.config);
    write_all(fd, batch.textures.data(), batch.textures.size() * sizeof(batch.textures[0]));
    write_all(fd, batch.pixels.data(), batch.pixels.size());
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA texture reflectivity failed");
    read_all(fd, batch.reflectivity.data(), batch.reflectivity.size() * sizeof(float));
    for (int i = 0; i < g_numtextures; ++i) {
        auto &texture = g_textures[i]; const float *value = batch.reflectivity.data() + size_t(i) * 3;
        if (getenv("LM_AUDIT_NATIVE_REFLECTIVITY") && memcmp(texture.reflectivity, value, sizeof texture.reflectivity))
            throw std::runtime_error("CUDA texture reflectivity differs from CPU for " + std::string(texture.name));
        memcpy(texture.reflectivity, value, sizeof texture.reflectivity);
    }
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += batch.textures.size() * sizeof(batch.textures[0]) + batch.pixels.size() + batch.reflectivity.size() * sizeof(float);
#endif
}
void lm_native_convert_zhlt_texlights(const LMZhltTexlightInput *input, unsigned count, float *output) {
    if (!native_cuda_enabled) throw std::logic_error("ZHLT CUDA texlight conversion requires CUDA");
    if (!count || count > (1u << 24)) throw std::invalid_argument("Invalid ZHLT texlight recipe count");
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header; header.magic = zhlt_texlights_gpu_magic; header.rows = count;
    write_value(connection.fd, header); write_all(connection.fd, input, size_t(count) * sizeof(input[0]));
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA texlight conversion failed");
    read_all(connection.fd, output, size_t(count) * 3 * sizeof(float));
    if (getenv("LM_AUDIT_NATIVE_LIGHTS")) for (unsigned i = 0; i < count; ++i) {
        for (unsigned c = 0; c < 3; ++c) {
            float expected = input[i].value[input[i].arguments == 1 ? 0 : c];
            if (input[i].arguments == 4) expected *= input[i].value[3] / 255.0;
            if (memcmp(&expected, output + size_t(i) * 3 + c, sizeof expected))
                throw std::runtime_error("ZHLT CUDA texlight conversion differs from CPU at recipe " + std::to_string(i));
        }
    }
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += size_t(count) * (sizeof(input[0]) + 3 * sizeof(float));
}
bool lm_native_create_cuda_lights() {
    if (!native_cuda_enabled) return false;
    LMNativeLightBatch batch;
    lm_native_export_light_inputs(batch);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header; header.magic = native_lights_gpu_magic; header.rows = batch.config.entities; header.entries = batch.config.patches;
    write_value(fd, header); write_value(fd, batch.config);
    lm_light_arrays(batch, [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); });
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA light construction failed");
    unsigned suns = 0; read_all(fd, &suns, sizeof suns);
    if (suns > (1u << 24)) throw std::runtime_error("Invalid CUDA sunlight count");
    batch.lights.resize(size_t(batch.config.patches) * 2 + batch.config.entities);
    batch.sun_normals.resize(size_t(suns) * 3); batch.sun_weights.resize(suns);
    read_all(fd, batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]));
    read_all(fd, batch.sun_normals.data(), batch.sun_normals.size() * sizeof(float));
    read_all(fd, batch.sun_weights.data(), batch.sun_weights.size() * sizeof(float));
    read_all(fd, batch.coring.data(), sizeof batch.coring);
    if (getenv("LM_AUDIT_NATIVE_LIGHTS")) {
        native_cuda_enabled = false;
        struct Reset { ~Reset() { native_cuda_enabled = true; } } reset;
        CreateDirectLights();
    }
    lm_native_accept_lights(batch);
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    lm_light_arrays(batch, [&](const auto &values) { stats.gpu_bytes += values.size() * sizeof(values[0]); });
    stats.gpu_bytes += batch.lights.size() * sizeof(batch.lights[0]) + (batch.sun_normals.size() + batch.sun_weights.size()) * sizeof(float);
    return true;
}
bool lm_native_copy_cuda_light() {
#if defined(LM_ZHLT)
    return false;
#else
    if (!native_cuda_enabled) return false;
    LMNativeCopyBatch batch;
    bool used = false;
    for (int i = 0; i < g_numentities; ++i) {
        auto *destination = &g_entities[i];
        const char *target = ValueForKey(destination, "zhlt_copylight");
        if (!*target) continue;
        used = true;
        auto *source = FindTargetEntity(target);
        if (!source) { Warning("target entity '%s' not found", target); continue; }
        LMNativeCopyQuery query{};
        GetVectorForKey(source, "origin", query.from); GetVectorForKey(destination, "origin", query.to);
        batch.queries.push_back(query);
    }
    if (batch.queries.empty()) {
        if (used) Log("Adjust mdl light: modified 0 samples for 0 entities\n");
        return true;
    }
    batch.nodes.resize(g_numnodes);
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = g_dnodes[i]; const auto &plane = g_dplanes[node.planenum]; auto &out = batch.nodes[i];
        memcpy(out.plane.normal, plane.normal, sizeof out.plane.normal); out.plane.dist = plane.dist; out.plane.type = plane.type;
        out.plane.children[0] = node.children[0]; out.plane.children[1] = node.children[1];
        out.first = node.firstface; out.count = node.numfaces;
    }
    batch.faces.resize(g_numfaces);
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i];
        memcpy(out.texture, g_texinfo[face.texinfo].vecs, sizeof out.texture);
        memcpy(out.extent_texture, g_texinfo[ParseTexinfoForFace(&face)].vecs, sizeof out.extent_texture);
        out.light_offset = face.lightofs; out.sky = !strncmp(GetTextureByNumber(face.texinfo), "sky", 3);
        memcpy(out.styles, face.styles, sizeof out.styles);
        out.original_grid = lm_original_grid(i, out.grid_mins, out.grid_size);
        out.first = unsigned(batch.vertices.size() / 3); out.count = face.numedges;
        for (int edge = 0; edge < face.numedges; ++edge) {
            int index = g_dsurfedges[face.firstedge + edge];
            const float *point = g_dvertexes[g_dedges[index < 0 ? -index : index].v[index < 0 ? 1 : 0]].point;
            batch.vertices.insert(batch.vertices.end(), point, point + 3);
        }
    }
    batch.light.assign(g_dlightdata, g_dlightdata + g_lightdatasize);
    batch.counts.resize(batch.queries.size());
    batch.config = {unsigned(batch.nodes.size()), unsigned(batch.faces.size()), unsigned(batch.vertices.size() / 3),
        unsigned(batch.queries.size()), unsigned(batch.light.size())};
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header; header.magic = native_copy_gpu_magic; header.rows = batch.config.queries; header.entries = batch.config.bytes;
    write_value(fd, header); write_value(fd, batch.config);
    lm_copy_arrays(batch, [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); });
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA model-light copying failed");
    read_all(fd, batch.light.data(), batch.light.size());
    read_all(fd, batch.counts.data(), batch.counts.size() * sizeof(int));
    if (getenv("LM_AUDIT_NATIVE_COPYLIGHT")) {
        native_cuda_enabled = false;
        struct Reset { ~Reset() { native_cuda_enabled = true; } } reset;
        MdlLightHack();
        if (memcmp(g_dlightdata, batch.light.data(), batch.light.size()))
            throw std::runtime_error("CUDA model-light copies differ from native CPU");
    }
    memcpy(g_dlightdata, batch.light.data(), batch.light.size());
    int entities = 0, samples = 0;
    for (size_t i = 0; i < batch.counts.size(); ++i) {
        if (batch.counts[i] < 0) {
            const auto &query = batch.queries[i];
            Warning("can not copy light from (%f,%f,%f)", query.from[0], query.from[1], query.from[2]);
        } else { ++entities; samples += batch.counts[i]; }
    }
    Log("Adjust mdl light: modified %d samples for %d entities\n", samples, entities);
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    lm_copy_arrays(batch, [&](const auto &values) { stats.gpu_bytes += values.size() * sizeof(values[0]); });
    stats.gpu_bytes += batch.light.size() + batch.counts.size() * sizeof(int);
    return true;
#endif
}
bool lm_native_build_cuda_triangulations() {
#if defined(LM_VHLT)
    if (!native_cuda_enabled) return false;
    const auto start=Clock::now();LMVhltTrianBatch batch;lm_native_export_vhlt_triangulations(batch);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header;header.magic=vhlt_triangulations_gpu_magic;header.rows=batch.config.faces;header.entries=batch.config.patches;
    write_value(connection.fd,header);write_value(connection.fd,batch.config);
    auto send=[&](const auto &values){size_t bytes=values.size()*sizeof(values[0]);write_all(connection.fd,values.data(),bytes);stats.gpu_bytes+=bytes;};
    send(batch.faces);send(batch.edges);send(batch.patches);send(batch.indices);send(batch.vertex_neighbors);send(batch.vertices);
    GpuReply reply;read_all(connection.fd,&reply,sizeof reply);
    if(reply.status)throw std::runtime_error("VHLT CUDA triangulation construction failed");
    read_all(connection.fd,&batch.totals,sizeof batch.totals);
    uint64_t neighbor_capacity=0;for(const auto &face:batch.faces)neighbor_capacity+=face.neighbor_capacity;
    if(neighbor_capacity>UINT32_MAX||batch.totals.walls>(1u<<28)||batch.totals.used_capacity>(1u<<28)||
       batch.totals.wedges>(1u<<28)||batch.totals.hulls>(1u<<28))throw std::runtime_error("Invalid VHLT CUDA triangulation sizes");
    batch.face_results.resize(batch.config.faces);batch.neighbors.resize(size_t(neighbor_capacity));batch.used.resize(batch.totals.used_capacity);
    batch.walls.resize(batch.totals.walls);batch.locals.resize(batch.config.patches);batch.wedges.resize(batch.totals.wedges);batch.hulls.resize(batch.totals.hulls);
    auto read=[&](auto &values){size_t bytes=values.size()*sizeof(values[0]);read_all(connection.fd,values.data(),bytes);stats.gpu_bytes+=bytes;};
    read(batch.face_results);read(batch.neighbors);read(batch.walls);read(batch.locals);read(batch.wedges);read(batch.hulls);read(batch.used);
    for(unsigned f=0;f<batch.config.faces;++f) {
        const auto &out=batch.face_results[f];
        if(out.neighbor_first!=batch.faces[f].neighbor_first||out.neighbor_count>batch.faces[f].neighbor_capacity||
           uint64_t(out.neighbor_first)+out.neighbor_count>batch.neighbors.size()||uint64_t(out.wall_first)+out.wall_count>batch.walls.size()||
           out.used_count>out.candidates||uint64_t(out.used_first)+out.used_count>batch.used.size())
            throw std::runtime_error("Invalid VHLT CUDA face triangulation ranges");
        for(unsigned i=0;i<out.neighbor_count;++i)if(batch.neighbors[out.neighbor_first+i]>=batch.config.faces)
            throw std::runtime_error("Invalid VHLT CUDA triangulation neighbor");
        for(unsigned i=0;i<out.used_count;++i)if(batch.used[out.used_first+i]>=batch.config.patches)
            throw std::runtime_error("Invalid VHLT CUDA triangulation used patch");
    }
    for(unsigned p=0;p<batch.config.patches;++p) {
        const auto &out=batch.locals[p];
        if(out.patchnum!=int(p)||uint64_t(out.wedges)+out.wedge_count>batch.wedges.size()||uint64_t(out.hulls)+out.hull_count>batch.hulls.size()||
           out.vertices!=batch.patches[p].first||out.vertex_count!=batch.patches[p].count)
            throw std::runtime_error("Invalid VHLT CUDA local triangulation ranges");
    }
    for(const auto &wedge:batch.wedges)if(wedge.shape<0||wedge.shape>4||wedge.leftpatchnum<0||unsigned(wedge.leftpatchnum)>=batch.config.patches)
        throw std::runtime_error("Invalid VHLT CUDA interpolation wedge");
    bool audit=getenv("LM_AUDIT_VHLT_TRIANGULATIONS")!=nullptr;
    if(audit) {
        // The original construction must also use the original CPU normals.
        native_cuda_enabled=false;struct Reset {~Reset(){native_cuda_enabled=true;}} reset;
        lm_native_accept_vhlt_triangulations(batch,true);
    }else lm_native_accept_vhlt_triangulations(batch,false);
    ++stats.gpu_triangulation_calls;stats.gpu_triangulation_patches+=batch.config.patches;stats.gpu_seconds+=reply.seconds;
    stats.native_seconds[LM_NATIVE_INTERPOLATION]+=std::chrono::duration<double>(Clock::now()-start).count();
    stats.native_gpu_seconds[LM_NATIVE_INTERPOLATION]+=reply.seconds;return true;
#else
    return false;
#endif
}
bool lm_native_prepare_cuda_lightmap_layout() {
#if defined(LM_ZHLT)
    if (!native_cuda_enabled) return false;
    std::vector<LMZhltLightmapLayout> faces; lm_native_export_zhlt_layout(faces);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header; header.magic = zhlt_layout_gpu_magic; header.rows = unsigned(faces.size());
    write_value(connection.fd, header); write_all(connection.fd, faces.data(), faces.size() * sizeof(faces[0]));
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA lightmap layout failed");
    unsigned bytes = 0; read_all(connection.fd, &bytes, sizeof bytes);
    read_all(connection.fd, faces.data(), faces.size() * sizeof(faces[0]));
    if (bytes > lm::zhlt_limits.lighting) throw std::runtime_error("Invalid ZHLT CUDA lightmap size");
    lm_native_accept_zhlt_layout(faces, bytes, getenv("LM_AUDIT_NATIVE_INTERPOLATION") != nullptr);
    stats.gpu_bytes += faces.size() * sizeof(faces[0]) * 2 + sizeof(bytes); stats.gpu_seconds += reply.seconds;
    return true;
#else
    return false;
#endif
}
bool lm_native_process_cuda_lightmaps() {
#if defined(LM_ZHLT)
    if (!native_cuda_enabled) return false;
    auto stage_start = Clock::now();
    LMZhltInterpolationBatch batch;
    lm_native_export_zhlt_interpolation(batch); lm_native_export_lightmap_samples(batch.samples);
    if (stats.native_channel_separable) {
        // Keep interpolation products far below float overflow. The legacy
        // interpolator discards all three channels if any one is non-finite;
        // that unusual regime must retain the explicit cross-channel probe.
        auto bounded = [](float value, float limit) { return std::isfinite(value) && std::fabs(value) <= limit; };
        bool safe = bounded(batch.config.direct_scale, 1e6f);
        for (const auto &face : batch.faces) for (float value : face.normal) safe &= bounded(value, 2);
        for (const auto &patch : batch.patches) {
            for (float value : patch.origin) safe &= bounded(value, 1e6f);
            for (unsigned s = 0; s < 4 && patch.light.styles[s] != 255; ++s) {
                safe &= patch.light.styles[s] == 0;
                for (float value : patch.light.light[s]) safe &= bounded(value, 1e12f);
            }
        }
        for (const auto &sample : batch.samples) {
            for (float value : sample.position) safe &= bounded(value, 1e6f);
            for (float value : sample.light) safe &= bounded(value, 1e12f);
        }
        if (!safe) stats.native_channel_separable = 0;
    }
    if (batch.samples.empty()) return true;
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header;
    header.magic = native_cache_dir.empty() || batch.config.audit || getenv("RB_TEST_ZHLT_INTERPOLATION_REFERENCE") ? zhlt_interpolation_gpu_magic :
        zhlt_cached_interpolation_plan_gpu_magic;
    header.rows = unsigned(batch.samples.size());
    write_value(fd, header); write_value(fd, batch.config);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    lm_zhlt_interpolation_inputs(batch, send);
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status || reply.reserved > 1) throw std::runtime_error("ZHLT CUDA interpolation failed");
    std::vector<LMZhltInterpResult> result(batch.samples.size());
    read_all(fd, result.data(), result.size() * sizeof(result[0]));
    if (batch.config.audit) {
        LMZhltInterpConfig built{}; read_all(fd, &built, sizeof built);
        if (built.faces != batch.config.faces || built.patches != batch.config.patches ||
            built.points > (1u << 26) || built.walls > (1u << 24) || built.max_points > built.points)
            throw std::runtime_error("Invalid ZHLT CUDA triangulation audit result");
        batch.config = built; batch.points.resize(built.points); batch.walls.resize(built.walls);
        auto receive = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
        receive(batch.faces); receive(batch.points); receive(batch.walls);
        lm_native_audit_zhlt_triangulations(batch);
        int face = -1; lerpTriangulation_t *triangle = nullptr;
        struct Release { lerpTriangulation_t *&p; ~Release() { if (p) FreeTriangulation(p); } } release{triangle};
        for (size_t i = 0; i < batch.samples.size(); ++i) {
            const auto &sample = batch.samples[i];
            LMZhltInterpResult expected{};
            VectorScale(sample.light, g_direct_scale, expected.light);
            expected.floor = batch.faces[sample.surface].floor * 128;
            if (g_numbounce) {
                if (face != sample.surface) {
                    if (triangle) FreeTriangulation(triangle);
                    face = sample.surface; triangle = CreateTriangulation(face);
                }
                vec3_t point, indirect;
                VectorCopy(sample.position, point); SampleTriangulation(triangle, point, indirect, sample.style);
                if (isPointFinite(indirect)) {
                    VectorCopy(indirect, expected.indirect);
                    VectorAdd(expected.light, indirect, expected.light);
                }
            }
            if (memcmp(&expected, &result[i], sizeof expected)) {
                char message[384];
                snprintf(message, sizeof message, "ZHLT CUDA interpolation differs at sample %zu, face %d: %.9g %.9g %.9g / %.9g %.9g %.9g",
                    i, sample.surface, double(result[i].light[0]), double(result[i].light[1]), double(result[i].light[2]),
                    double(expected.light[0]), double(expected.light[1]), double(expected.light[2]));
                throw std::runtime_error(message);
            }
        }
    }
    lm_native_defer_zhlt_samples(result);
    stats.native_seconds[LM_NATIVE_INTERPOLATION] += std::chrono::duration<double>(Clock::now() - stage_start).count();
    stats.native_gpu_seconds[LM_NATIVE_INTERPOLATION] += reply.seconds;
    ++stats.gpu_indirect_calls; stats.gpu_indirect_samples += batch.samples.size();
    if (!reply.reserved) ++stats.gpu_plan_uploads;
    stats.gpu_bytes += result.size() * sizeof(result[0]); stats.gpu_seconds += reply.seconds;
    return true;
#else
    if (!native_cuda_enabled) return false;
    LMNativeInterpolationBatch batch;
    lm_native_export_interpolation(batch); lm_native_export_lightmap_samples(batch.samples);
    if (batch.samples.empty()) return true;
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header;
    header.magic = native_interpolation_gpu_magic; header.rows = unsigned(batch.samples.size());
    write_value(fd, header); write_value(fd, batch.config);
    lm_interpolation_arrays(batch, [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(fd, values.data(), bytes); stats.gpu_bytes += bytes;
    });
    GpuReply reply;
    read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("Native CUDA interpolation failed");
    std::vector<float> result(batch.samples.size() * 3);
    read_all(fd, result.data(), result.size() * 4);
    if (getenv("LM_AUDIT_NATIVE_INTERPOLATION")) {
        native_normal_reference_active = true;
        struct ResetNormalReference { ~ResetNormalReference() { native_normal_reference_active = false; } } reset_normal_reference;
        for (size_t i = 0; i < batch.samples.size(); ++i) {
            const auto &sample = batch.samples[i];
            vec3_t expected;
            VectorScale(sample.light, g_direct_scale, expected);
            if (sample.surface >= 0 && sample.surface < g_numfaces && !batch.surfaces[sample.surface].special) {
                vec3_t indirect, sum;
                InterpolateSampleLight(sample.position, sample.surface, 1, &sample.style, &indirect);
                VectorAdd(expected, indirect, sum);
                if (VectorMaximum(sum) >= g_corings[sample.style]) VectorCopy(sum, expected);
            }
            if (memcmp(expected, result.data() + i * 3, sizeof expected)) {
                char message[384];
                snprintf(message, sizeof message, "Native CUDA interpolation differs at sample %zu, surface %d: %.9g %.9g %.9g / %.9g %.9g %.9g",
                    i, sample.surface, double(result[i*3]), double(result[i*3+1]), double(result[i*3+2]),
                    double(expected[0]), double(expected[1]), double(expected[2]));
                throw std::runtime_error(message);
            }
        }
    }
    lm_native_accept_lightmap_samples(result);
    ++stats.gpu_indirect_calls; stats.gpu_indirect_samples += batch.samples.size(); ++stats.gpu_plan_uploads;
    stats.gpu_bytes += result.size() * 4; stats.gpu_seconds += reply.seconds;
    return true;
#endif
}
void native_bounce_impl(const float *emission, bool entire_run) {
    gather_results.clear();
    const char *path = getenv("LM_GPU_SOCKET");
    bool gpu = path && *path;
    if (!g_num_patches || (!gpu && !lm::cpu_avx2_enabled()))
        return;
    try {
        NativeGpuConfig config;
#if defined(LM_ZHLT)
        config.bounce_dynamic = g_bounce_dynamic ? 1 : 0;
#else
        config.mode = 1;
#endif
        if (native_resident_transfer_ready) {
            if (!entire_run) throw std::logic_error("Resident transfers require the complete CUDA bounce path");
            gather_transfer_key = native_resident_transfer_key;
        }
        if (gather_offsets.empty() && !native_resident_transfer_ready) {
            gather_offsets.push_back(0);
            unsigned fastfind = 0;
            for (unsigned row = 0; row < g_num_patches; ++row) {
                const auto &p = g_patches[row];
                auto scalar = p.tData;
                auto rgb = p.tRGBData;
                for (unsigned index = 0; index < p.iIndex; ++index) {
                    const auto &run = p.tIndex[index];
                    for (unsigned k = 0; k <= run.size; ++k) {
                        LMNativeTransfer t{};
                        t.source = run.index + k;
                        t.style = -1;
                        if (t.source >= g_num_patches)
                            throw std::runtime_error("Invalid native transfer source");
#if defined(LM_ZHLT)
                        for (unsigned c = 0; c < 3; ++c)
                            t.weight[c] = g_rgb_transfers ? (*rgb)[c] : *scalar;
                        if (g_rgb_transfers)
                            ++rgb;
                        else
                            ++scalar;
#else
                        GetStyle(row, t.source, t.style, fastfind);
                        if (g_rgb_transfers) {
                            vector_decompress(g_rgbtransfer_compress_type, rgb, &t.weight[0], &t.weight[1],
                                              &t.weight[2]);
                            rgb += vector_size[g_rgbtransfer_compress_type];
                        } else {
                            float_decompress(g_transfer_compress_type, scalar, &t.weight[0]);
                            t.weight[1] = t.weight[2] = t.weight[0];
                            scalar += float_size[g_transfer_compress_type];
                        }
#endif
                        gather_transfers.push_back(t);
                    }
                }
                if (gather_transfers.size() > (1ULL << 28))
                    throw std::runtime_error("Native CUDA transfer limit exceeded");
                gather_offsets.push_back(uint32_t(gather_transfers.size()));
            }
            if (gpu && !native_resident_transfer_key.empty()) gather_transfer_key = native_resident_transfer_key;
            else if (gpu) {
                Hash hash;
                hash.add(config);
                hash.add(gather_offsets.data(), gather_offsets.size() * sizeof(uint32_t));
                hash.add(gather_transfers.data(), gather_transfers.size() * sizeof(LMNativeTransfer));
                gather_transfer_key = hash.finish();
            }
        }
        if (gpu && gather_transfer_key.empty()) {
            Hash hash;
            hash.add(config);
            hash.add(gather_offsets.data(), gather_offsets.size() * sizeof(uint32_t));
            hash.add(gather_transfers.data(), gather_transfers.size() * sizeof(LMNativeTransfer));
            gather_transfer_key = hash.finish();
        }
#if defined(LM_ZHLT)
        // ZHLT mutates destination styles while other CPU threads read them.
        // Keep that upstream behavior for passes that introduce new styles.
        if (!entire_run) for (unsigned row = 0; row < g_num_patches; ++row) {
            const auto &dest = g_patches[row];
            for (unsigned i = gather_offsets[row]; i < gather_offsets[row + 1]; ++i) {
                const auto &source = g_patches[gather_transfers[i].source];
                for (unsigned s = 0; s < MAXLIGHTMAPS && source.totalstyle[s] != 255; ++s) {
                    if (!g_bounce_dynamic && s)
                        break;
                    unsigned d = 0;
                    while (d < MAXLIGHTMAPS && dest.totalstyle[d] != 255 &&
                           dest.totalstyle[d] != source.totalstyle[s])
                        ++d;
                    if (d == MAXLIGHTMAPS || dest.totalstyle[d] == 255)
                        return;
                }
            }
        }
#endif
        std::vector<LMNativePatch> patches(g_num_patches);
        for (unsigned i = 0; i < g_num_patches; ++i) {
            const auto &p = g_patches[i];
            auto &out = patches[i];
            // ZHLT uses int slots; VHLT/SDHLT use bytes.
            for (unsigned s = 0; s < MAXLIGHTMAPS; ++s)
                out.totalstyle[s] = static_cast<unsigned char>(p.totalstyle[s]);
            if (emission)
                memcpy(out.emission, emission + i * MAXLIGHTMAPS * 3, sizeof out.emission);
            memcpy(out.total, p.totallight, sizeof out.total);
            memcpy(out.direct, p.directlight, sizeof out.direct);
#if !defined(LM_ZHLT)
            memcpy(out.directstyle, p.directstyle, sizeof out.directstyle);
            memcpy(out.reflectivity, p.bouncereflectivity, sizeof out.reflectivity);
            out.bouncestyle = p.bouncestyle;
#endif
        }
        if (!gpu) {
            gather_results.resize(size_t(g_num_patches) * gather_styles * 3);
            if (!lm::cpu_gather_native(gather_offsets.data(), gather_transfers.data(), patches.data(),
                                       gather_results.data(), g_num_patches, config.mode != 0,
                                       config.bounce_dynamic != 0, unsigned(std::max(1, g_numthreads)))) {
                gather_results.clear();
                return;
            }
            ++stats.cpu_avx2_calls;
            stats.cpu_avx2_patches += g_num_patches;
            audit_gather = getenv("LM_AUDIT_CPU_GATHER") != nullptr;
            return;
        }
        struct Connection {
            int fd;
            ~Connection() { lm::close_file(fd); }
        } connection{lm::connect_stream(path)};
        int fd = connection.fd;
        GpuHeader header;
        header.magic = entire_run ? native_bounces_gpu_magic : native_gpu_magic;
        header.rows = g_num_patches;
        header.entries = native_resident_transfer_ready ? native_resident_transfer_entries : gather_transfers.size();
        write_value(fd, header);
        write_value(fd, config);
        if (entire_run) {
            NativeGpuRun run;
            run.bounces = g_numbounce;
            run.epsilon = NORMAL_EPSILON;
#if defined(LM_ZHLT)
            run.transfer_scale = TRANSFER_SCALE;
#endif
            write_value(fd, run);
        }
        const char *cache_path = getenv("LM_CACHE_DIR");
        const bool fresh_handoff = native_resident_transfer_ready && native_resident_transfer_fresh;
        const auto key = entire_run && (!cache_path || !*cache_path) && !fresh_handoff ? std::string(64, '0')
                                                                                    : gather_transfer_key;
        write_all(fd, key.data(), key.size());
        GpuReply reply;
        read_all(fd, &reply, sizeof reply);
        if (reply.status == 1) {
            if (native_resident_transfer_ready)
                throw std::runtime_error("Resident transfers changed during an admitted native bake");
            write_all(fd, gather_offsets.data(), gather_offsets.size() * sizeof(uint32_t));
            write_all(fd, gather_transfers.data(), gather_transfers.size() * sizeof(LMNativeTransfer));
            ++stats.gpu_transfer_uploads;
            stats.gpu_bytes +=
                gather_offsets.size() * sizeof(uint32_t) + gather_transfers.size() * sizeof(LMNativeTransfer);
        } else if (reply.status == 3) {
            if (native_resident_transfer_fresh) {
                ++stats.gpu_transfer_handoffs; native_resident_transfer_fresh = false;
            } else ++stats.gpu_transfer_reuses;
        } else
            throw std::runtime_error("CUDA worker rejected native transfers");
        write_all(fd, patches.data(), patches.size() * sizeof(LMNativePatch));
        read_all(fd, &reply, sizeof reply);
        if (reply.status)
            throw std::runtime_error("Native CUDA radiosity calculation failed");
        if (entire_run) {
            read_all(fd, patches.data(), patches.size() * sizeof(LMNativePatch));
            for (unsigned i = 0; i < g_num_patches; ++i) {
                auto &dest = g_patches[i];
                const auto &result = patches[i];
                for (unsigned s = 0; s < MAXLIGHTMAPS; ++s) {
                    if (result.totalstyle[s] != 255 && result.totalstyle[s] >= 64)
                        throw std::runtime_error("CUDA returned an invalid native light style");
                    dest.totalstyle[s] = result.totalstyle[s];
                }
                memcpy(dest.totallight, result.total, sizeof result.total);
            }
            stats.gpu_calls += g_numbounce;
            ++stats.gpu_bounce_runs;
            stats.gpu_transfer_reuses += g_numbounce - 1;
            stats.gpu_bytes += patches.size() * sizeof(LMNativePatch) * 2;
            stats.gpu_seconds += reply.seconds;
            native_gpu_bounce_complete = true;
            return;
        }
        gather_results.resize(size_t(g_num_patches) * gather_styles * 3);
        read_all(fd, gather_results.data(), gather_results.size() * sizeof(float));
        ++stats.gpu_calls;
        stats.gpu_bytes += patches.size() * sizeof(LMNativePatch) + gather_results.size() * sizeof(float);
        stats.gpu_seconds += reply.seconds;
        audit_gather = getenv("LM_AUDIT_GPU_GATHER") != nullptr;
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
void lm_native_bounce(const float *emission) {
    native_bounce_impl(emission, false);
}
bool lm_native_run_cuda_bounces() {
    // Explicit conformance audits retain the independently evaluated CPU path.
    if (!native_cuda_enabled || getenv("LM_AUDIT_GPU_GATHER"))
        return false;
    auto start = Clock::now(); double gpu_start = stats.gpu_seconds;
    if (g_num_patches && g_numbounce)
        native_bounce_impl(nullptr, true);
    else
        native_gpu_bounce_complete = true;
    if (!native_gpu_bounce_complete)
        Error("CUDA bounce pipeline did not complete");
    stats.native_seconds[LM_NATIVE_BOUNCES] += std::chrono::duration<double>(Clock::now() - start).count();
    stats.native_gpu_seconds[LM_NATIVE_BOUNCES] += stats.gpu_seconds - gpu_start;
    return true;
}
bool lm_native_gpu_bounced() {
    return native_gpu_bounce_complete;
}
bool lm_native_cuda_active() {
    return native_cuda_enabled;
}
bool lm_native_cuda_geometry_active() {
#if defined(LM_ZHLT)
    return native_cuda_enabled;
#else
    return false;
#endif
}
bool lm_native_build_cuda_geometry() {
    if (!lm_native_cuda_geometry_active()) return false;
#if defined(LM_ZHLT)
    LMZhltGeometryBatch batch;
    lm_native_export_zhlt_geometry(batch);
    batch.config.cache = !native_cache_dir.empty();
    native_transfer_layout = lm::zhlt_transfer_layout_key(batch);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header; header.magic = zhlt_geometry_gpu_magic; header.rows = batch.config.faces; header.entries = batch.config.edges;
    write_value(fd, header); write_value(fd, batch.config);
    lm_zhlt_geometry_inputs(batch, [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); });
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA patch geometry construction failed");
    stats.geometry_hits += reply.reserved != 0;
    read_all(fd, &batch.totals, sizeof batch.totals);
    const auto &t = batch.totals;
    if (t.status || t.patches > MAX_PATCHES || t.points > (1u << 25) || t.winding_points > (1u << 24))
        throw std::runtime_error("Invalid ZHLT CUDA patch geometry size");
    batch.model_results.resize(batch.config.models); batch.face_results.resize(batch.config.faces);
    batch.edge_results.resize(batch.config.edge_ids);
    batch.patches.resize(t.patches); batch.vertices.resize(size_t(t.points) * 3);
    batch.winding_vertices.resize(size_t(t.winding_points) * 3);
    batch.patch_order.resize(t.patches); batch.face_heads.resize(batch.config.faces); batch.next.resize(t.patches);
    lm_zhlt_geometry_outputs(batch, [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); });
    lm_native_accept_zhlt_geometry(batch);
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    lm_zhlt_geometry_inputs(batch, [&](const auto &values) { stats.gpu_bytes += values.size() * sizeof(values[0]); });
    lm_zhlt_geometry_outputs(batch, [&](const auto &values) { stats.gpu_bytes += values.size() * sizeof(values[0]); });
#endif
    return true;
}
namespace {
struct VhltPatchConnection {
    int fd = -1;
    ~VhltPatchConnection() { lm::close_file(fd); }
};
std::unique_ptr<VhltPatchConnection> vhlt_patch_connection;
std::unique_ptr<VhltPatchConnection> vhlt_position_connection;
struct VhltPositionResults {
    std::vector<LMVhltPositionMap> mappings;
    std::vector<unsigned> offsets;
    std::vector<LMVhltPosition> grid;
};
std::unique_ptr<VhltPositionResults> vhlt_cached_positions;
}
bool lm_native_build_cuda_position_maps() {
#if defined(LM_VHLT)
    const auto position_stage_start = Clock::now(); const double position_gpu_start = stats.gpu_seconds;
    if (!native_cuda_enabled) return false;
    if (vhlt_position_connection) throw std::runtime_error("VHLT position session already active");
    LMNativeShadowScene shadow; lm_native_export_shadow_scene(shadow);
    LMVhltPositionConfig c{}; c.trace = lm_shadow_config(shadow); c.nodes = g_numnodes;
    c.leaves = g_numleafs; c.faces = g_numfaces; c.fast = g_fastmode;
    auto connection = std::make_unique<VhltPatchConnection>(); connection->fd = lm::connect_stream(getenv("LM_GPU_SOCKET"));
    GpuHeader header; header.magic = vhlt_position_scene_gpu_magic; header.rows = c.faces; header.entries = c.nodes;
    write_value(connection->fd, header); write_value(connection->fd, c);
    const int position_fd = connection->fd;
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(position_fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    lm_shadow_arrays(shadow, send);
    std::vector<LMTraceNode> nodes(c.nodes); std::vector<int> contents(c.leaves);
    for (unsigned i = 0; i < c.nodes; ++i) {
        const auto &source = g_dnodes[i]; const auto &plane = g_dplanes[source.planenum]; auto &out = nodes[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = source.children[0]; out.children[1] = source.children[1];
    }
    for (unsigned i = 0; i < c.leaves; ++i) contents[i] = g_dleafs[i].contents;
    send(nodes); send(contents); GpuReply reply; read_all(connection->fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA position scene initialization failed");
    ++stats.gpu_scene_uploads; vhlt_position_connection = std::move(connection);
    std::vector<LMVhltSmoothFace> descriptors; std::vector<float> vertices;
    lm_native_export_vhlt_position_inputs(descriptors, vertices);
    GpuHeader frame; frame.magic = vhlt_position_batch_gpu_magic; frame.rows = c.faces; frame.entries = vertices.size() / 3;
    write_value(vhlt_position_connection->fd, frame); send(descriptors); send(vertices);
    read_all(vhlt_position_connection->fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA position batch construction failed");
    auto cached = std::make_unique<VhltPositionResults>(); cached->mappings.resize(c.faces); cached->offsets.resize(size_t(c.faces) + 1);
    read_all(vhlt_position_connection->fd, cached->mappings.data(), cached->mappings.size() * sizeof(cached->mappings[0]));
    read_all(vhlt_position_connection->fd, cached->offsets.data(), cached->offsets.size() * sizeof(cached->offsets[0]));
    if (cached->offsets.front() || cached->offsets.back() > (1u << 30))
        throw std::runtime_error("Invalid VHLT CUDA position batch extent");
    for (unsigned face = 0; face < c.faces; ++face) {
        const auto &map = cached->mappings[face]; uint64_t points = map.valid ? uint64_t(map.width) * map.height : 0;
        if (map.valid > 1 || map.face_id != face || map.winding.count > 128 || map.world_winding.count > 128 ||
            map.texture_winding.count > 128 || (map.valid && (!map.width || !map.height || points > 99999999)) ||
            uint64_t(cached->offsets[face]) + points != cached->offsets[face + 1])
            throw std::runtime_error("Invalid VHLT CUDA position batch mapping");
    }
    cached->grid.resize(cached->offsets.back()); stats.gpu_seconds += reply.seconds;
    for (unsigned first = 0; first < cached->grid.size();) {
        unsigned rows = unsigned(std::min<size_t>(65536, cached->grid.size() - first));
        read_all(vhlt_position_connection->fd, &reply, sizeof reply);
        if (reply.status || reply.reserved != rows) throw std::runtime_error("VHLT CUDA position batch placement failed");
        read_all(vhlt_position_connection->fd, cached->grid.data() + first, size_t(rows) * sizeof(cached->grid[0]));
        stats.gpu_seconds += reply.seconds; first += rows;
    }
    for (const auto &position : cached->grid) {
        if (position.flags & ~3u) throw std::runtime_error("Invalid VHLT CUDA position batch flags");
        if (position.flags & 1u) {
            if (!std::isfinite(position.s) || !std::isfinite(position.t)) throw std::runtime_error("Invalid VHLT CUDA position batch coordinates");
            for (float v : position.position) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT CUDA position batch world point");
        }
    }
    ++stats.gpu_position_map_calls; stats.gpu_position_map_points += cached->grid.size();
    stats.gpu_bytes += cached->mappings.size() * sizeof(cached->mappings[0]) + cached->offsets.size() * sizeof(cached->offsets[0]) +
        cached->grid.size() * sizeof(cached->grid[0]);
    vhlt_cached_positions = std::move(cached);
    for (int face = 0; face < g_numfaces; ++face) FindFacePositions(face);
    vhlt_cached_positions.reset();
    GpuHeader finish; finish.magic = vhlt_position_end_gpu_magic;
    write_value(vhlt_position_connection->fd, finish); read_all(vhlt_position_connection->fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA position map session failed");
    vhlt_position_connection.reset();
    stats.native_seconds[LM_NATIVE_SAMPLES] += std::chrono::duration<double>(Clock::now() - position_stage_start).count();
    stats.native_gpu_seconds[LM_NATIVE_SAMPLES] += stats.gpu_seconds - position_gpu_start;
    return true;
#else
    return false;
#endif
}
void lm_native_vhlt_position_map(const LMVhltSmoothFace &face, unsigned face_id,
    const std::vector<float> &vertices, LMVhltPositionMap &mapping, std::vector<LMVhltPosition> &grid) {
    if (!native_cuda_enabled || !vhlt_position_connection || vertices.size() % 3)
        throw std::runtime_error("VHLT CUDA position map outside valid session");
    if (vhlt_cached_positions) {
        mapping = vhlt_cached_positions->mappings.at(face_id);
        auto first = vhlt_cached_positions->offsets.at(face_id), last = vhlt_cached_positions->offsets.at(size_t(face_id) + 1);
        grid.assign(vhlt_cached_positions->grid.begin() + first, vhlt_cached_positions->grid.begin() + last);
        return;
    }
    int fd = vhlt_position_connection->fd; GpuHeader header; header.magic = vhlt_position_face_gpu_magic;
    header.rows = face_id; header.entries = vertices.size() / 3;
    write_value(fd, header); write_value(fd, face); write_all(fd, vertices.data(), vertices.size() * sizeof(float));
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA position map construction failed");
    read_all(fd, &mapping, sizeof mapping);
    uint64_t points = mapping.valid ? uint64_t(mapping.width) * mapping.height : 0;
    if (mapping.valid > 1 || mapping.face_id != face_id || mapping.winding.count > 128 ||
        mapping.world_winding.count > 128 || mapping.texture_winding.count > 128 ||
        (mapping.valid && (!mapping.width || !mapping.height || points > 99999999)))
        throw std::runtime_error("Invalid VHLT CUDA position map dimensions");
    grid.resize(size_t(points)); stats.gpu_seconds += reply.seconds;
    for (unsigned first = 0; first < points;) {
        unsigned rows = unsigned(std::min<uint64_t>(4096, points - first));
        read_all(fd, &reply, sizeof reply);
        if (reply.status || reply.reserved != rows) throw std::runtime_error("VHLT CUDA position grid placement failed");
        read_all(fd, grid.data() + first, size_t(rows) * sizeof(grid[0])); stats.gpu_seconds += reply.seconds; first += rows;
    }
    for (const auto &position : grid) {
        if (position.flags & ~3u) throw std::runtime_error("Invalid VHLT CUDA position flags");
        if (position.flags & 1u) {
            if (!std::isfinite(position.s) || !std::isfinite(position.t)) throw std::runtime_error("Invalid VHLT CUDA position coordinates");
            for (float v : position.position) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT CUDA world position");
        }
    }
    ++stats.gpu_position_map_calls; stats.gpu_position_map_points += points;
    stats.gpu_bytes += sizeof(face) + sizeof(mapping) + vertices.size() * sizeof(float) + grid.size() * sizeof(grid[0]);
}
void lm_native_audit_vhlt_position_map(int face) {
#if defined(LM_VHLT)
    bool original = native_cuda_enabled; native_cuda_enabled = false;
    try { lm_native_reference_vhlt_positions(face); }
    catch (...) { native_cuda_enabled = original; throw; }
    native_cuda_enabled = original;
#endif
}
void lm_native_vhlt_patch_begin() {
#if defined(LM_VHLT)
    if (!native_cuda_enabled) return;
    if (vhlt_patch_connection) throw std::runtime_error("VHLT CUDA patch session already active");
    LMNativeShadowScene shadow; lm_native_export_shadow_scene(shadow);
    LMVhltPatchConfig c{}; c.trace = lm_shadow_config(shadow); c.nodes = g_numnodes; c.leaves = g_numleafs;
    c.texscale = g_texscale; c.subdivide = g_subdivide; c.chop = g_chop; c.texchop = g_texchop;
    c.threshold = g_dlight_threshold; c.reflect_gamma = g_texreflectgamma; c.reflect_scale = g_texreflectscale;
    c.no_emitter_range = g_noemitterrange;
    auto connection = std::make_unique<VhltPatchConnection>(); connection->fd = lm::connect_stream(getenv("LM_GPU_SOCKET"));
    GpuHeader header; header.magic = vhlt_patch_scene_gpu_magic; header.rows = c.nodes; header.entries = c.leaves;
    write_value(connection->fd, header); write_value(connection->fd, c);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(connection->fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    lm_shadow_arrays(shadow, send);
    std::vector<LMTraceNode> nodes(c.nodes); std::vector<int> contents(c.leaves);
    for (unsigned i = 0; i < c.nodes; ++i) {
        const auto &source = g_dnodes[i]; const auto &plane = g_dplanes[source.planenum]; auto &out = nodes[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = source.children[0]; out.children[1] = source.children[1];
    }
    for (unsigned i = 0; i < c.leaves; ++i) contents[i] = g_dleafs[i].contents;
    send(nodes); send(contents); GpuReply reply; read_all(connection->fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA patch scene initialization failed");
    ++stats.gpu_scene_uploads; vhlt_patch_connection = std::move(connection);
#endif
}
void lm_native_vhlt_patch_end() {
    if (!vhlt_patch_connection) return;
    GpuHeader header; header.magic = vhlt_patch_end_gpu_magic;
    write_value(vhlt_patch_connection->fd, header); GpuReply reply;
    read_all(vhlt_patch_connection->fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA patch session failed");
    vhlt_patch_connection.reset();
}
void lm_native_vhlt_patch_geometry(const LMVhltPatchJob &job, LMVhltPatchSummary &summary,
                                   std::vector<LMVhltPatchResult> &patches) {
    if (!native_cuda_enabled || !vhlt_patch_connection) throw std::runtime_error("VHLT CUDA patch geometry outside patch session");
    int fd = vhlt_patch_connection->fd; GpuHeader header; header.magic = vhlt_patch_face_gpu_magic; header.rows = 1;
    write_value(fd, header); write_value(fd, job); GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA patch geometry failed");
    read_all(fd, &summary, sizeof summary);
    if (summary.patches > 4096) throw std::runtime_error("Invalid VHLT CUDA patch count");
    patches.resize(summary.patches); read_all(fd, patches.data(), patches.size() * sizeof(patches[0]));
    for (const auto &patch : patches)
        if (patch.winding.count < 3 || patch.winding.count > 128 || patch.leaf >= unsigned(g_numleafs) || patch.flags > 1 ||
            patch.sky_level < 5 || patch.sky_level > 7 || !std::isfinite(patch.area) || !std::isfinite(patch.exposure))
            throw std::runtime_error("Invalid VHLT CUDA patch geometry result");
    ++stats.gpu_patch_geometry_calls; stats.gpu_patch_geometry_patches += patches.size(); stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += sizeof(job) + sizeof(summary) + patches.size() * sizeof(patches[0]);
}
void lm_native_vhlt_patch_batch(const std::vector<LMVhltPatchJob> &jobs,
    std::vector<LMVhltPatchSummary> &summaries, std::vector<unsigned> &offsets, std::vector<LMVhltPatchResult> &patches) {
    if (!native_cuda_enabled || !vhlt_patch_connection || jobs.empty() || jobs.size() > unsigned(g_numfaces))
        throw std::runtime_error("Invalid VHLT CUDA patch batch session");
    int fd = vhlt_patch_connection->fd; GpuHeader frame; frame.magic = vhlt_patch_batch_gpu_magic; frame.rows = unsigned(jobs.size());
    write_value(fd, frame); write_all(fd, jobs.data(), jobs.size() * sizeof(jobs[0]));
    GpuReply reply; read_all(fd, &reply, sizeof reply); if (reply.status) throw std::runtime_error("VHLT CUDA patch batch failed");
    summaries.resize(jobs.size()); offsets.resize(jobs.size() + 1);
    read_all(fd, summaries.data(), summaries.size() * sizeof(summaries[0])); read_all(fd, offsets.data(), offsets.size() * sizeof(unsigned));
    if (offsets.front() || offsets.back() > (1u << 20)) throw std::runtime_error("Invalid VHLT CUDA patch batch extent");
    for (unsigned i = 0; i < summaries.size(); ++i)
        if (summaries[i].patches > 4096 || uint64_t(offsets[i]) + summaries[i].patches != offsets[i + 1])
            throw std::runtime_error("Invalid VHLT CUDA patch batch offsets");
    patches.resize(offsets.back()); read_all(fd, patches.data(), patches.size() * sizeof(patches[0]));
    for (const auto &patch : patches)
        if (patch.winding.count < 3 || patch.winding.count > 128 || patch.leaf >= unsigned(g_numleafs) || patch.flags > 1 ||
            patch.sky_level < 5 || patch.sky_level > 7 || !std::isfinite(patch.area) || !std::isfinite(patch.exposure))
            throw std::runtime_error("Invalid VHLT CUDA batch patch result");
    ++stats.gpu_patch_geometry_calls; stats.gpu_patch_geometry_patches += patches.size(); stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += jobs.size() * sizeof(jobs[0]) + summaries.size() * sizeof(summaries[0]) + offsets.size() * sizeof(unsigned) + patches.size() * sizeof(patches[0]);
}
void lm_native_vhlt_patch_winding(const std::vector<float> &vertices, const std::vector<float> &endpoints,
                                 const float *offset, LMVhltPatchWindingResult &result) {
    if (!native_cuda_enabled || !vhlt_patch_connection || vertices.size() % 3 || endpoints.size() != vertices.size() * 2)
        throw std::runtime_error("VHLT raw winding outside valid CUDA patch session");
    unsigned count = unsigned(vertices.size() / 3); int fd = vhlt_patch_connection->fd;
    GpuHeader frame; frame.magic = vhlt_patch_winding_gpu_magic; frame.rows = count; frame.entries = uint64_t(count) * 2;
    write_value(fd, frame); write_all(fd, vertices.data(), vertices.size() * sizeof(float));
    write_all(fd, endpoints.data(), endpoints.size() * sizeof(float)); write_all(fd, offset, sizeof(float) * 3);
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA raw winding preparation failed");
    read_all(fd, &result, sizeof result);
    if (result.winding.count > 128) throw std::runtime_error("Invalid VHLT CUDA cleaned winding size");
    ++stats.gpu_patch_geometry_calls; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += (vertices.size() + endpoints.size() + 3) * sizeof(float) + sizeof result;
}
void lm_native_vhlt_model_windings(const std::vector<LMVhltWindingRange> &ranges,
    const std::vector<float> &vertices, const std::vector<float> &endpoints, const float *offset,
    std::vector<LMVhltPatchWindingResult> &result) {
    if (!native_cuda_enabled || !vhlt_patch_connection || vertices.size() % 3 || endpoints.size() != vertices.size() * 2)
        throw std::runtime_error("VHLT model windings outside valid CUDA patch session");
    int fd = vhlt_patch_connection->fd;
    GpuHeader frame; frame.magic = vhlt_patch_winding_batch_gpu_magic; frame.rows = unsigned(ranges.size()); frame.entries = vertices.size() / 3;
    write_value(fd, frame); write_all(fd, ranges.data(), ranges.size() * sizeof(ranges[0]));
    write_all(fd, vertices.data(), vertices.size() * sizeof(float)); write_all(fd, endpoints.data(), endpoints.size() * sizeof(float));
    write_all(fd, offset, 3 * sizeof(float)); GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA model winding preparation failed");
    result.resize(ranges.size()); read_all(fd, result.data(), result.size() * sizeof(result[0]));
    for (const auto &winding : result) {
        if (winding.winding.count > 128) throw std::runtime_error("Invalid VHLT CUDA model winding count");
        for (float value : winding.center) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA model center");
    }
    ++stats.gpu_patch_geometry_calls; stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += ranges.size() * sizeof(ranges[0]) + (vertices.size() + endpoints.size()) * sizeof(float) +
        result.size() * sizeof(result[0]) + 3 * sizeof(float);
}
void lm_native_vhlt_layout(LMVhltLayoutBatch &batch) {
    if (!native_cuda_enabled) throw std::runtime_error("VHLT CUDA lightmap layout requested on CPU backend");
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header; header.magic = vhlt_layout_gpu_magic; header.rows = batch.config.faces; header.entries = batch.config.samples;
    write_value(connection.fd, header); write_value(connection.fd, batch.config);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(connection.fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    send(batch.faces); send(batch.patches); send(batch.indices); send(batch.light);
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA lightmap layout failed");
    batch.results.resize(batch.config.faces);
    read_all(connection.fd, &batch.totals, sizeof batch.totals);
    read_all(connection.fd, batch.results.data(), batch.results.size() * sizeof(batch.results[0]));
    if (batch.totals.bytes > batch.config.limit) throw std::runtime_error("Invalid VHLT CUDA lightmap size");
    for (unsigned f = 0; f < batch.config.faces; ++f) {
        const auto &out = batch.results[f];
        if (batch.faces[f].special) {
            if (memcmp(out.styles, batch.faces[f].styles, sizeof out.styles) || out.offset != batch.faces[f].offset)
                throw std::runtime_error("Invalid VHLT CUDA special face layout");
            continue;
        }
        bool ended = false;
        for (unsigned slot = 0; slot < 4; ++slot) {
            if (out.styles[slot] == 255) { ended = true; continue; }
            if (ended || out.styles[slot] >= 64 || out.slots[slot] < -1 || out.slots[slot] >= 4 ||
                (out.slots[slot] >= 0 && batch.faces[f].styles[out.slots[slot]] != out.styles[slot]))
                throw std::runtime_error("Invalid VHLT CUDA selected lightmap style");
        }
        if (out.styles[0] != 0 || out.offset < 0 || unsigned(out.offset) > batch.totals.bytes)
            throw std::runtime_error("Invalid VHLT CUDA lightmap offset");
    }
    ++stats.gpu_layout_calls; stats.gpu_layout_faces += batch.results.size(); stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += sizeof batch.totals + batch.results.size() * sizeof(batch.results[0]);
}
void lm_native_vhlt_smoothing(LMVhltSmoothBatch &batch) {
    if (!native_cuda_enabled) throw std::runtime_error("VHLT CUDA smoothing requested on CPU backend");
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header; header.magic = vhlt_smoothing_gpu_magic; header.rows = batch.config.edges; header.entries = batch.config.occurrences;
    write_value(connection.fd, header); write_value(connection.fd, batch.config);
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]); write_all(connection.fd, values.data(), bytes); stats.gpu_bytes += bytes;
    };
    send(batch.faces); send(batch.edges); send(batch.vertices); send(batch.occurrences); send(batch.edge_offsets); send(batch.visits);
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA smoothing construction failed");
    read_all(connection.fd, batch.edges.data(), batch.edges.size() * sizeof(batch.edges[0]));
    batch.neighbors.resize(size_t(batch.config.edges) * 2 * 198, -1);
    for (unsigned i = 0; i < batch.edges.size(); ++i) for (unsigned side = 0; side < 2; ++side) {
        unsigned count = batch.edges[i].neighbor_count[side];
        if (count > 198) throw std::runtime_error("Invalid VHLT CUDA smoothing neighbor count");
        auto *out = batch.neighbors.data() + (size_t(i)*2+side)*198;
        read_all(connection.fd, out, count * sizeof(int));
        for (unsigned n = 0; n < count; ++n) if (out[n] < 0 || unsigned(out[n]) >= batch.config.faces)
            throw std::runtime_error("Invalid VHLT CUDA smoothing neighbor face");
        stats.gpu_bytes += count * sizeof(int);
    }
    ++stats.gpu_smoothing_calls; stats.gpu_smoothing_edges += batch.edges.size();
    stats.gpu_seconds += reply.seconds; stats.gpu_bytes += batch.edges.size() * sizeof(batch.edges[0]);
}
void lm_native_prepare_cuda_samples() {
#if defined(LM_VHLT)
    if (!native_cuda_enabled) return;
    auto stage_start = Clock::now();
    {
        LMVhltPvsBatch pvs; lm_native_export_vhlt_pvs(pvs);
        struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        GpuHeader header; header.magic = vhlt_pvs_setup_gpu_magic; header.rows = pvs.config.leaves; header.entries = pvs.config.bytes;
        write_value(connection.fd, header); write_value(connection.fd, pvs.config);
        auto send = [&](const auto &values) {
            size_t bytes = values.size() * sizeof(values[0]); write_all(connection.fd, values.data(), bytes); stats.gpu_bytes += bytes;
        };
        send(pvs.nodes); send(pvs.offsets); send(pvs.compressed);
        GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("VHLT CUDA visibility preparation failed");
        pvs.decoded.resize(size_t(pvs.config.leaves) * ((pvs.config.world_leaves + 7) / 8));
        read_all(connection.fd, pvs.decoded.data(), pvs.decoded.size());
        ++stats.gpu_pvs_setup_calls; stats.gpu_seconds += reply.seconds; stats.gpu_bytes += pvs.decoded.size();
        stats.native_gpu_seconds[LM_NATIVE_SAMPLES] += reply.seconds;
        lm_native_accept_vhlt_pvs(std::move(pvs));
    }
    LMVhltSampleBatch batch; lm_native_export_vhlt_samples(batch);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header; header.magic = vhlt_sample_mapping_gpu_magic;
    header.rows = batch.config.faces; header.entries = batch.config.vertices;
    write_value(connection.fd, header); write_value(connection.fd, batch.config);
    write_all(connection.fd, batch.faces.data(), batch.faces.size() * sizeof(batch.faces[0]));
    write_all(connection.fd, batch.vertices.data(), batch.vertices.size() * sizeof(float));
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA sample mapping preparation failed");
    batch.mappings.resize(batch.faces.size());
    read_all(connection.fd, batch.mappings.data(), batch.mappings.size() * sizeof(batch.mappings[0]));
    lm_native_accept_vhlt_samples(batch);
    ++stats.gpu_sample_prep_calls; stats.gpu_sample_prep_faces += batch.faces.size();
    stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += batch.faces.size() * sizeof(batch.faces[0]) + batch.vertices.size() * sizeof(float) +
                       batch.mappings.size() * sizeof(batch.mappings[0]);
    stats.native_seconds[LM_NATIVE_SAMPLES] += std::chrono::duration<double>(Clock::now() - stage_start).count();
    stats.native_gpu_seconds[LM_NATIVE_SAMPLES] += reply.seconds;
#elif defined(LM_ZHLT)
    if (!native_cuda_enabled) return;
    auto stage_start = Clock::now();
    LMZhltSampleBatch batch; lm_native_export_zhlt_samples(batch);
    batch.config.cache = !native_cache_dir.empty();
    if (batch.config.cache) batch.query_key = lm::zhlt_samples_key(batch);
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    int fd = connection.fd;
    GpuHeader header; header.magic = zhlt_samples_gpu_magic; header.rows = batch.config.faces; header.entries = batch.config.edges;
    write_value(fd, header); write_value(fd, batch.config);
    lm_zhlt_sample_inputs(batch, [&](const auto &values) { write_all(fd, values.data(), values.size() * sizeof(values[0])); });
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("ZHLT CUDA sample construction failed");
    stats.direct_hits += reply.reserved != 0;
    unsigned counts[2]; read_all(fd, counts, sizeof counts);
    if (counts[0] > (1u << 24) || counts[1] > (1u << 28) || counts[1] != counts[0] * (batch.config.extra ? 9u : 1u))
        throw std::runtime_error("Invalid ZHLT CUDA sample counts");
    batch.mappings.resize(batch.config.faces); batch.points.resize(size_t(counts[0]) * 3);
    batch.owners.resize(counts[0]); batch.leaves.resize(counts[0]); batch.queries.resize(counts[1]);
    batch.pvs.resize(size_t(batch.config.leaves) * ((batch.config.leaves + 7) / 8));
    lm_zhlt_sample_outputs(batch, [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); });
    ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
    lm_zhlt_sample_inputs(batch, [&](const auto &values) { stats.gpu_bytes += values.size() * sizeof(values[0]); });
    lm_zhlt_sample_outputs(batch, [&](const auto &values) { stats.gpu_bytes += values.size() * sizeof(values[0]); });
    lm_native_accept_zhlt_samples(batch);
    stats.native_seconds[LM_NATIVE_SAMPLES] += std::chrono::duration<double>(Clock::now() - stage_start).count();
    stats.native_gpu_seconds[LM_NATIVE_SAMPLES] += reply.seconds;
#endif
}
void lm_native_vhlt_cache_coordinates(const LMVhltSampleMapping &mapping, std::vector<LMVhltCacheCoordinate> &coordinates) {
    if (!native_cuda_enabled || !native_direct) throw std::runtime_error("VHLT CUDA cache coordinates outside direct session");
    uint64_t points = uint64_t(mapping.width) * mapping.height;
    if (!points || points > (1u << 26)) throw std::runtime_error("Invalid VHLT CUDA cache coordinate count");
    native_direct->coordinate_jobs.push_back({mapping, 0}); native_direct->coordinate_outputs.push_back(&coordinates);
    lm::GpuTasks::pause();
}
void lm_native_vhlt_parameters(const std::vector<LMVhltParameter> &input, std::vector<std::array<float, 3>> &output) {
    const char *socket = getenv("LM_GPU_SOCKET");
    if (!native_cuda_enabled && (!socket || !*socket || getenv("LM_REFERENCE")))
        throw std::runtime_error("VHLT CUDA material conversion requested on CPU");
    if (input.empty()) { output.clear(); return; }
    auto wire = input;
#ifdef _WIN32
    for (auto &value : wire) value.math_mode = _get_FMA3_enable() ? 1u : 0u;
#else
    for (auto &value : wire) value.math_mode = 0;
#endif
    struct Connection { int fd = -1; bool owned = false; ~Connection() { if (owned) lm::close_file(fd); } } connection;
    if (vhlt_patch_connection) connection.fd = vhlt_patch_connection->fd;
    else { connection.fd = lm::connect_stream(getenv("LM_GPU_SOCKET")); connection.owned = true; }
    GpuHeader header; header.magic = vhlt_parameter_gpu_magic; header.rows = unsigned(input.size());
    write_value(connection.fd, header); write_all(connection.fd, wire.data(), wire.size() * sizeof(wire[0]));
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA material conversion failed");
    output.resize(input.size()); read_all(connection.fd, output.data(), output.size() * sizeof(output[0]));
    stats.gpu_seconds += reply.seconds; stats.gpu_bytes += input.size() * sizeof(input[0]) + output.size() * sizeof(output[0]);
}
float lm_native_vhlt_smoothing_threshold(double angle) {
    const char *socket = getenv("LM_GPU_SOCKET");
    if (!socket || !*socket || getenv("LM_REFERENCE")) return float(std::cos(angle * (3.14159265358979323846 / 180.0)));
    std::vector<LMVhltParameter> input(1); std::vector<std::array<float, 3>> output; input[0].first = angle;
    lm_native_vhlt_parameters(input, output);
    if (getenv("LM_AUDIT_NATIVE_LIGHTS")) {
        float expected = float(std::cos(angle * (3.14159265358979323846 / 180.0)));
        if (memcmp(&expected, &output[0][0], sizeof(float))) throw std::runtime_error("VHLT CUDA global smoothing conversion differs");
    }
    return output[0][0];
}
float lm_native_vhlt_scaled_parameter(float value) {
    const char *socket = getenv("LM_GPU_SOCKET");
    if (!socket || !*socket || getenv("LM_REFERENCE")) return value * 128;
    std::vector<LMVhltParameter> input(1); std::vector<std::array<float, 3>> output;
    input[0].first = value; input[0].operation = 5; lm_native_vhlt_parameters(input, output);
    if (getenv("LM_AUDIT_NATIVE_LIGHTS")) {
        float expected = value * 128;
        if (memcmp(&expected, &output[0][0], sizeof(float))) throw std::runtime_error("VHLT CUDA ambient/maximum parameter conversion differs");
    }
    return output[0][0];
}
unsigned lm_native_vhlt_texlight(const LMVhltTexlightFace &face, const std::vector<float> &vertices,
    const std::vector<LMVhltTexlightCandidate> &candidates) {
    if (!native_cuda_enabled || !vhlt_patch_connection || vertices.size() % 3 || vertices.size() < 9 || candidates.empty())
        throw std::runtime_error("VHLT CUDA texture-light selection requested outside patch construction");
    int fd = vhlt_patch_connection->fd;
    GpuHeader header; header.magic = vhlt_texlight_select_gpu_magic;
    header.rows = unsigned(vertices.size() / 3); header.entries = candidates.size();
    write_value(fd, header); write_value(fd, face); write_all(fd, vertices.data(), vertices.size() * sizeof(float));
    write_all(fd, candidates.data(), candidates.size() * sizeof(candidates[0]));
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA texture-light selection failed");
    unsigned selected; read_all(fd, &selected, sizeof selected);
    if (selected != ~0u && selected >= candidates.size()) throw std::runtime_error("Invalid VHLT CUDA texture-light result");
    stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += sizeof face + vertices.size() * sizeof(float) + candidates.size() * sizeof(candidates[0]) + sizeof selected;
    return selected;
}
void lm_native_vhlt_opaque_geometry(LMVhltOpaqueBatch &batch) {
    if (!native_cuda_enabled) throw std::runtime_error("VHLT CUDA opaque construction requested on CPU");
    struct Connection { int fd; ~Connection() { lm::close_file(fd); } } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header; header.magic = vhlt_opaque_scene_gpu_magic; header.rows = batch.config.faces; header.entries = batch.config.points;
    write_value(connection.fd, header); write_value(connection.fd, batch.config);
    auto send = [&](const auto &values) { write_all(connection.fd, values.data(), values.size() * sizeof(values[0])); stats.gpu_bytes += values.size() * sizeof(values[0]); };
    send(batch.faces); send(batch.nodes); send(batch.models); send(batch.points);
    GpuReply reply; read_all(connection.fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("VHLT CUDA opaque construction failed");
    auto receive = [&](auto &values) { read_all(connection.fd, values.data(), values.size() * sizeof(values[0])); stats.gpu_bytes += values.size() * sizeof(values[0]); };
    receive(batch.faces); receive(batch.nodes); receive(batch.models); receive(batch.points);
    batch.edges.resize(batch.config.points); receive(batch.edges); stats.gpu_seconds += reply.seconds;
}
bool lm_native_gather_result(int patch, float *result) {
    if (gather_results.empty() || audit_gather)
        return false;
    memcpy(result, gather_results.data() + size_t(patch) * gather_styles * 3,
           gather_styles * 3 * sizeof(float));
    return true;
}
void lm_native_gather_check(int patch, const float *result) {
    if (gather_results.empty() || !audit_gather)
        return;
    unsigned styles = gather_styles;
#if defined(LM_ZHLT)
    styles = 0;
    while (styles < MAXLIGHTMAPS && g_patches[patch].totalstyle[styles] != 255)
        ++styles;
#endif
    if (memcmp(result, gather_results.data() + size_t(patch) * gather_styles * 3, styles * 3 * sizeof(float)))
        Error("Accelerated radiosity differs from %s gather at patch %d", LM_COMPILER_NAME, patch);
}
extern "C" void lm_mark(int next) {
    lm::worker_status().phase(next);
    auto now = Clock::now();
    double cpu = lm::cpu_seconds();
    if (phase >= 0) {
        stats.seconds[phase] += std::chrono::duration<double>(now - previous).count();
        stats.cpu_seconds[phase] += cpu - previous_cpu;
    }
    phase = next;
    previous = now;
    previous_cpu = cpu;
}
void lm_native_loaded() {
    const char *socket = getenv("LM_GPU_SOCKET");
    native_cuda_enabled = socket && *socket && !getenv("LM_REFERENCE");
    raw_faces.resize(g_numfaces);
    native_cache_loaded();
}
void lm_native_structure() {
    Hash hash;
    std::unique_ptr<Hash> feedback;
    if (getenv("LM_TEST_PATCH_FEEDBACK")) feedback = std::make_unique<Hash>();
    hash.add(g_num_patches);
    patch_records.resize(g_num_patches);
    std::vector<bool> seen(g_numfaces, false);
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &p = g_patches[i];
        if (feedback) {
            feedback->add(p.samples); feedback->add(p.totalstyle);
            for (unsigned slot = 0; slot < MAXLIGHTMAPS; ++slot) if (p.totalstyle[slot] != 255) {
                feedback->add(p.totallight[slot]);
#if defined(LM_ZHLT)
                feedback->add(p.directlight[slot]); feedback->add(p.samplelight[slot]);
#endif
            }
#if !defined(LM_ZHLT)
            feedback->add(p.directstyle);
            for (unsigned slot = 0; slot < MAXLIGHTMAPS; ++slot)
                if (p.directstyle[slot] != 255) feedback->add(p.directlight[slot]);
#endif
        }
#if defined(LM_ZHLT)
        if (p.emitstyle || p.totalstyle[0] != 0 || p.totalstyle[1] != 255) stats.native_channel_separable = 0;
#endif
        hash.add(p.faceNumber);
        hash.add(p.origin);
        hash.add(p.area);
        hash.add(p.scale);
        hash.add(p.chop);
        hash.add(p.flags);
        hash.add(p.samples);
        hash.add(p.winding->m_NumPoints);
        hash.add(p.winding->m_Points, p.winding->m_NumPoints * sizeof(vec3_t));
#if defined(HLRAD_TEXLIGHTTHRESHOLD_FIX) || defined(LM_SDHLT)
        hash.add(p.emitmode);
#else
        bool casting = VectorAvg(p.baselight) >= g_dlight_threshold;
        hash.add(casting);
#endif
        hash.add(p.emitstyle);
        hash.add(p.totalstyle);
        patch_records[i] = {p.faceNumber, 0};
        if (!seen[p.faceNumber]) {
            seen[p.faceNumber] = true;
            CompilerBoundary boundary;
            boundary.face = p.faceNumber;
#if defined(LM_VHLT) || defined(LM_SDHLT)
            // light_surface overrides RAD emission on this face.
            if (g_face_texlights[p.faceNumber])
                continue;
            for (int c = 0; c < 3; ++c)
                boundary.weight[c] = p.texturereflectivity[c] / 3;
#endif
            boundaries.push_back(boundary);
        }
    }
    structure = hash.finish();
    if (feedback) patch_feedback = feedback->finish();
}
void lm_native_local_direct(int face, int sample, int count, const float *direct, const float *emission) {
    auto &data = raw_faces.at(face);
    if (!sample) data.local.resize(count);
    memcpy(data.local.at(sample).direct, direct, sizeof data.local.at(sample).direct);
    memcpy(data.emission.data(), emission, sizeof data.emission);
    data.local_direct = true;
}
void lm_native_local_indirect(int face, int sample, int count, const float *indirect) {
    auto &data = raw_faces.at(face);
    if (data.local.size() != size_t(count) || !data.local_direct) return;
    memcpy(data.local.at(sample).indirect, indirect, sizeof data.local.at(sample).indirect);
    data.local_indirect = true;
}
void lm_native_sample(int face, int slot, int sample, int count, const float *raw, float floor) {
    auto &data = raw_faces.at(face);
    data.floor = floor;
    auto &values = data.samples.at(slot);
    if (!sample)
        values.resize(count);
    for (int c = 0; c < 3; ++c)
        values.at(sample)[3 + c] = raw[c];
}
bool lm_native_defer_encoding(int face, int slot, int sample, int count, const float *raw, float floor) {
    if (!native_cuda_enabled)
        return false;
    lm_native_sample(face, slot, sample, count, raw, floor);
    raw_faces.at(face).deferred_encoding = true;
    return true;
}
void native_encode_lightmaps() {
    std::vector<LMEncodeSample> samples;
    std::vector<std::pair<unsigned, unsigned>> destinations;
    for (unsigned face = 0; face < raw_faces.size(); ++face) {
        const auto &data = raw_faces[face];
        if (!data.deferred_encoding)
            continue;
        unsigned styles = 0;
        while (styles < 4 && !data.samples[styles].empty())
            ++styles;
        if (!styles || g_dfaces[face].lightofs < 0)
            throw std::runtime_error("Invalid deferred native lightmap");
        for (unsigned s = 1; s < styles; ++s)
            if (data.samples[s].size() != data.samples[0].size())
                throw std::runtime_error("Native encoding styles have different sample counts");
        for (unsigned i = 0; i < data.samples[0].size(); ++i) {
            LMEncodeSample input{};
            input.floor = data.floor;
            input.styles = styles;
            for (unsigned s = 0; s < styles; ++s)
                memcpy(input.light[s], &data.samples[s][i][3], sizeof input.light[s]);
            samples.push_back(input);
            destinations.emplace_back(face, i);
        }
    }
    if (samples.empty())
        return;
    LMEncodeConfig config{};
    std::vector<LMEncodeJitterGroup> jitter_groups;
    for (unsigned c = 0; c < 3; ++c) {
        config.scale[c] = g_colour_lightscale[c];
        config.gamma[c] = g_colour_qgamma[c];
#if ((defined(LM_ZHLT) || defined(LM_VHLT)) && defined(_WIN32)) || (defined(LM_VHLT) && defined(__GLIBC__))
        config.colour_jitter[c] = g_colour_jitter_hack[c];
        config.mono_jitter[c] = g_jitter_hack[c];
#else
        if (g_colour_jitter_hack[c] || g_jitter_hack[c])
            throw std::runtime_error("CUDA lightmap encoding does not yet support random jitter");
#endif
    }
#if ((defined(LM_ZHLT) || defined(LM_VHLT)) && defined(_WIN32)) || (defined(LM_VHLT) && defined(__GLIBC__))
    if (g_colour_jitter_hack[0] || g_colour_jitter_hack[1] || g_colour_jitter_hack[2] ||
        g_jitter_hack[0] || g_jitter_hack[1] || g_jitter_hack[2]) {
        for (unsigned row = 0; row < destinations.size();) {
            const unsigned first = row, face = destinations[row].first;
            while (row < destinations.size() && destinations[row].first == face) ++row;
            jitter_groups.push_back({first, row - first});
        }
        config.jitter_seed = 1; config.jitter_groups = unsigned(jitter_groups.size());
#if defined(LM_VHLT)
#if defined(__GLIBC__)
        config.jitter_mode = 2;
#else
        config.jitter_mode = 1;
#endif
#endif
    }
#endif
#if defined(LM_ZHLT)
    config.preclip = g_maxlight;
    config.postclip = -1;
#else
    config.preclip = -1;
    config.postclip = g_limitthreshold;
    config.minimum = g_minlight;
    config.additive_styles = 1;
    config.draw_overload = g_drawoverload ? 1 : 0;
#endif
    struct Connection {
        int fd;
        ~Connection() { lm::close_file(fd); }
    } connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    if (samples.size() > (1u << 24))
        throw std::runtime_error("Native CUDA encoding sample limit exceeded");
    GpuHeader header;
#if defined(LM_ZHLT)
    header.magic = zhlt_encode_bytes_gpu_magic;
#else
    header.magic = encode_gpu_magic;
#endif
    header.rows = static_cast<uint32_t>(samples.size());
    write_value(connection.fd, header);
    write_value(connection.fd, config);
    write_all(connection.fd, samples.data(), samples.size() * sizeof(LMEncodeSample));
    write_all(connection.fd, jitter_groups.data(), jitter_groups.size() * sizeof(jitter_groups[0]));
    GpuReply reply;
    read_all(connection.fd, &reply, sizeof reply);
    if (reply.status)
        throw std::runtime_error("Native CUDA lightmap encoding failed");
#if defined(LM_ZHLT)
    // Ordinary ZHLT encoding changes bytes only: its raw values are already
    // present in raw_faces. Return bytes without echoing the four raw RGB styles.
    std::vector<LMEncodeBytes> results(samples.size());
#else
    std::vector<LMEncodeResult> results(samples.size());
#endif
    read_all(connection.fd, results.data(), results.size() * sizeof(results[0]));
    for (size_t index = 0; index < results.size(); ++index) {
        auto [face, sample] = destinations[index];
        auto &data = raw_faces[face];
        for (unsigned s = 0; s < samples[index].styles; ++s) {
            size_t offset = g_dfaces[face].lightofs + (s * data.samples[0].size() + sample) * 3;
            if (offset + 3 > size_t(g_lightdatasize))
                throw std::runtime_error("Native CUDA encoding output lies outside the lightmap");
#if !defined(LM_ZHLT)
            memcpy(&data.samples[s][sample][3], results[index].raw[s], sizeof results[index].raw[s]);
#endif
            memcpy(g_dlightdata + offset, results[index].bytes[s], sizeof results[index].bytes[s]);
        }
        data.deferred_encoding = false;
    }
    ++stats.gpu_encode_calls;
    stats.gpu_encode_samples += samples.size();
    stats.gpu_bytes += samples.size() * sizeof(LMEncodeSample) + results.size() * sizeof(results[0]);
    stats.gpu_seconds += reply.seconds;
}
void lm_native_flush_encoding() {
    if (native_cuda_enabled) native_encode_lightmaps();
}
void lm_native_capture() {
    native_encode_lightmaps();
    final_faces.assign(g_dfaces, g_dfaces + g_numfaces);
    final_light.assign(g_dlightdata, g_dlightdata + g_lightdatasize);
}
void lm_native_finish() {
    if (final_faces.empty())
        lm_native_capture();
    lm_mark(-1);
    CompilerEncoding encoding;
    for (int c = 0; c < 3; ++c) {
        encoding.scale[c] = g_colour_lightscale[c];
        encoding.gamma[c] = g_colour_qgamma[c];
    }
    encoding.direct_scale = g_direct_scale;
    encoding.casting_threshold = g_dlight_threshold;
    encoding.bounces = g_numbounce;
#if defined(LM_ZHLT)
    encoding.preclip = g_maxlight;
    encoding.postclip = -1;
#else
    encoding.preclip = -1;
    encoding.postclip = g_limitthreshold;
    encoding.minimum = g_minlight;
    encoding.rounding = .5;
#endif
    int fd = atoi(getenv("LM_RESULT_FD"));
    auto limits = lm::result_limits(LM_COMPILER_NAME);
    stats.gpu_direct_queries = lm::worker_status().value.queries;
    stats.gpu_batch_capacity = lm::worker_status().value.capacity;
    stats.gpu_connection_wait_ns = lm::worker_status().connection_wait();
    stats.gpu_direct_faces = lm::worker_status().value.faces;
    limits.lighting = uint32_t(g_max_map_lightdata);
    lm::validate_result_counts(limits, uint32_t(final_faces.size()), uint32_t(g_numfaces),
        uint32_t(final_light.size()), uint32_t(patch_records.size()), UINT64_MAX);
    write_value(fd, uint32_t(LM_NATIVE_RESULT_MAGIC));
    write_value(fd, stats);
    write_all(fd, structure.data(), 64);
    uint32_t counts[3] = {uint32_t(final_faces.size()), uint32_t(final_light.size()),
                          uint32_t(patch_records.size())};
    write_all(fd, counts, sizeof counts);
    write_all(fd, final_faces.data(), final_faces.size() * sizeof(dface_t));
    write_all(fd, final_light.data(), final_light.size());
    write_all(fd, patch_records.data(), patch_records.size() * sizeof(patch_records[0]));
    write_value(fd, encoding);
    for (const auto &face : raw_faces)
        write_value(fd, face.floor);
    write_value(fd, uint32_t(boundaries.size()));
    write_all(fd, boundaries.data(), boundaries.size() * sizeof(CompilerBoundary));
    write_all(fd, patch_feedback.data(), patch_feedback.size());
    std::vector<unsigned> local_faces;
#if defined(LM_ZHLT)
    if (native_cuda_enabled && stats.native_channel_separable && getenv("LM_CACHE_DIR"))
        for (unsigned i = 0; i < raw_faces.size(); ++i) {
            const auto &face = raw_faces[i];
            if (face.local_direct && face.local_indirect && !face.local.empty() &&
                face.local.size() == face.samples[0].size() && final_faces[i].styles[0] == 0 &&
                final_faces[i].styles[1] == 255) local_faces.push_back(i);
        }
#endif
    write_value(fd, uint32_t(local_faces.size()));
    for (unsigned i : local_faces) {
        const auto &face = raw_faces[i];
        write_value(fd, uint32_t(i)); write_value(fd, uint32_t(face.local.size()));
        write_all(fd, face.emission.data(), sizeof face.emission);
        write_all(fd, face.local.data(), face.local.size() * sizeof(ZhltLocalSample));
    }
    fd = atoi(getenv("LM_FLOAT_FD"));
    for (size_t face = 0; face < raw_faces.size(); ++face)
        for (int slot = 0; slot < 4; ++slot) {
            const auto &samples = raw_faces[face].samples[slot];
            if (samples.empty())
                continue;
            int32_t header[3] = {int32_t(face), final_faces[face].styles[slot], int32_t(samples.size())};
            write_all(fd, header, sizeof header);
            write_all(fd, samples.data(), samples.size() * sizeof(samples[0]));
        }
}
int native_rad_main(int argc, char **argv);
extern "C" int lm_original_grid(int face, int *mins, int *size) {
    try {
        return lm::original_grid(face, g_numfaces, mins, size);
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
    return 0;
}
RB_APPLICATION_MAIN(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        printf("%s %s\n", LM_COMPILER_NAME, LM_COMPILER_COMMIT);
        return 0;
    }
    try {
#ifdef LM_ZHLT
        if (auto result = lm::dispatch_avx2("radbruter-zhlt", argc, argv)) return *result;
#elif defined(LM_VHLT)
        if (auto result = lm::dispatch_avx2("radbruter-vhlt", argc, argv)) return *result;
#endif
        if (argc == 2 && !strcmp(argv[1], "--engine-isa")) {
            printf("%s CPU engine ISA: %s\n", LM_COMPILER_NAME, lm::cpu_engine_isa());
            return 0;
        }
        lm::initialize_process();
        if (!getenv("LM_RESULT_FD") || !getenv("LM_FLOAT_FD") || !getenv("LM_BSP_INPUT"))
            throw std::runtime_error("Start this compiler through radbruter");
        bool explicit_rad = false;
        for (int i = 1; i + 1 < argc; ++i)
            if (!strcmp(argv[i], "-lights")) {
                auto path = std::filesystem::weakly_canonical(argv[i + 1]);
                auto relative = path.lexically_relative(std::filesystem::canonical(std::filesystem::current_path()));
                if (relative.empty() || *relative.begin() == "..")
                    throw std::runtime_error("RAD files must stay inside this project");
                explicit_rad = true;
            }
        if (!explicit_rad)
            throw std::runtime_error("An explicit generated RAD is required");
        lm_mark(LM_LOAD);
        native_cache_options(argc, argv);
        return native_rad_main(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
