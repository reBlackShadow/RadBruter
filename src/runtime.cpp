#include "worker_status.h"
#include "result_limits.h"
#include "checked_size.h"
#include "runtime.h"
#include "platform.h"
#include "checked_cast.h"
#include "hash.h"
#include "zhlt_cache_keys.h"
#include "gpu_protocol.h"
#include "gpu_scene.h"
#include "cpu.h"
extern "C" {
#include "qrad.h"
extern float maxchop, minchop;
extern qboolean texscale;
extern vec3_t emitlight[MAX_PATCHES], addlight[MAX_PATCHES];
extern void GatherLight(int thread);
extern LMTraceNode *tnodes;
extern byte *vismatrix;
extern int TestLine_r(int, vec3_t, vec3_t);
extern float r_avertexnormals[162][3];
extern dplane_t backplanes[MAX_MAP_PLANES];
extern float totalarea;
extern FILE *lm_float_dump;
extern entity_t *EntityForModel(int);
extern qboolean IsSky(dface_t *);
extern void BaseLightForFace(dface_t *, vec3_t, vec3_t);
extern void MakeBackplanes(void), MakePatches(void), PairEdges(void), SubdividePatches(void);
extern entity_t *FindTargetEntity(char *);
}
#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include "gpu_api.h"
#include "kernels.h"

namespace fs = std::filesystem;
extern "C" {
int lm_reference_mode = 0;
int lm_audit_gpu_direct = 0;
}
namespace {
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<unsigned char>;
using Hash = lm::Hash;
struct FD {
    int value = -1;
    explicit FD(int value = -1) : value(value) {}
    ~FD() {
        if (value >= 0)
            lm::close_file(value);
    }
    FD(const FD &) = delete;
    FD &operator=(const FD &) = delete;
};
void write_all(int fd, const void *data, size_t size) {
    auto p = static_cast<const char *>(data);
    while (size) {
        int64_t n = lm::write(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("IPC/write failed");
        p += n;
        size -= n;
    }
}
void read_all(int fd, void *data, size_t size) {
    auto p = static_cast<char *>(data);
    while (size) {
        int64_t n = lm::read(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("IPC/read failed");
        p += n;
        size -= n;
    }
}
void append(Bytes &out, const void *data, size_t bytes) {
    if (!bytes)
        return;
    const auto *p = static_cast<const unsigned char *>(data);
    out.insert(out.end(), p, p + bytes);
}
template <class T> void append(Bytes &out, const T &value) {
    append(out, &value, sizeof value);
}
struct Cursor {
    std::span<const unsigned char> data;
    size_t pos = 0;
    template <class T> explicit Cursor(const T &value) : data(value.data(), value.size()) {}
    const void *take(size_t size) {
        if (size > data.size() - pos)
            throw std::runtime_error("Truncated cache");
        const void *p = data.data() + pos;
        pos += size;
        return p;
    }
    template <class T> T get() {
        T v;
        memcpy(&v, take(sizeof v), sizeof v);
        return v;
    }
};
struct CachedBytes {
    void *mapping = nullptr;
    size_t length = 0;
    ~CachedBytes() { reset(); }
    void reset() {
        if (mapping != nullptr) lm::unmap(mapping, length);
        mapping = nullptr;
        length = 0;
    }
    const unsigned char *data() const {
        return static_cast<const unsigned char *>(mapping) + 64;
    }
    size_t size() const { return length ? length - 64 : 0; }
    CachedBytes() = default;
    CachedBytes(const CachedBytes &) = delete;
    CachedBytes &operator=(const CachedBytes &) = delete;
};
lm_stats stats{};
std::mutex gpu_stats_mutex;
std::recursive_mutex qrad_thread_mutex;
std::atomic<int> qrad_next{0}, qrad_progress{-1};
int qrad_work_count = 0;
bool qrad_show_progress = false;
bool gpu_worker_enabled = false;
bool gpu_bounce_complete = false;
struct EncodeFace {
    size_t first = 0, count = 0;
    unsigned styles = 0;
};
std::vector<EncodeFace> encode_faces;
std::vector<LMEncodeSample> encode_samples;
std::vector<LMQradEncodeBaseSample> encode_base_samples;
std::vector<std::array<float, 6>> encode_dump;
bool encode_prepared = false, encode_base_only = false;
Clock::time_point previous;
double previous_cpu = 0;
int phase = -1;
std::string geometry_key, world_key, transfer_scene_key, transfer_key, source_structure_key;
fs::path cache_dir;
std::unique_ptr<FD> geometry_lock, transfer_lock;
std::unique_ptr<FD> resident_qrad_bounce;
using PatchIdentity = std::array<char, 64>;
std::vector<PatchIdentity> visibility_identities;
std::vector<int32_t> visibility_mapping;
std::unique_ptr<CachedBytes> previous_visibility;
const byte *previous_visibility_bits = nullptr;
uint32_t previous_visibility_rows = 0;
std::string visibility_scene, visibility_snapshot;
fs::path visibility_directory;
bool audit_visibility = false;
thread_local uint64_t reused_visibility_rays = 0, new_visibility_rays = 0;
struct DirectFace {
    std::vector<uint32_t> offsets;
    std::vector<lm_direct_hit> hits;
    std::vector<std::array<float, 3>> sky;
    std::span<const uint32_t> loaded_offsets;
    std::span<const lm_direct_hit> loaded_hits;
    std::span<const std::array<float, 3>> loaded_sky;
};
std::vector<DirectFace> direct_faces;
CachedBytes direct_payload, transfer_payload;
std::span<const uint32_t> transfer_offsets, transfer_table;
std::vector<Bytes> sample_membership;
Bytes original_qrad_styles;
std::vector<Bytes> frozen_membership;
std::atomic<bool> direct_collecting{false};
std::atomic<size_t> direct_bytes{0};
bool direct_loaded = false;
std::string direct_key;
std::unique_ptr<FD> direct_lock;
constexpr size_t direct_budget = 512ULL << 20;
bool direct_overflow = false;
struct DirectSample {
    float position[3], normal[3];
};
struct DirectVisibilityFace {
    std::vector<DirectSample> samples;
    std::vector<uint32_t> offsets;
    std::vector<LMTraceRay> rays;
    Bytes visibility;
    int lookup_point = -1;
    size_t cursor = 0;
};
std::vector<DirectVisibilityFace> direct_visibility_faces;
std::vector<uint32_t> indirect_offsets;
std::vector<LMIndirectResult> indirect_results;
struct DirectGpuBatch {
    LMQradDirectConfig config{};
    bool samples_reused = false;
    std::string sampling_hash;
    std::vector<LMTraceNode> nodes;
    std::vector<int> leaf_offsets;
    Bytes vis;
    std::vector<LMQradDirectLight> lights;
    std::vector<LMQradDirectSample> queries;
    std::vector<LMQradDirectGroup> groups;
    std::vector<LMQradDirectPatch> patches;
    std::vector<uint32_t> face_offsets;
    std::vector<float> baselight;
    Bytes target_styles;
    std::array<float, 162 * 3> sky{};
};
void move_qrad_direct_samples(DirectGpuBatch &from, DirectGpuBatch &to) {
    to.sampling_hash = std::move(from.sampling_hash);
    to.nodes = std::move(from.nodes); to.leaf_offsets = std::move(from.leaf_offsets);
    to.vis = std::move(from.vis); to.queries = std::move(from.queries);
    to.groups = std::move(from.groups); to.face_offsets = std::move(from.face_offsets);
}
struct TransferGpuBatch {
    LMQradTransferConfig config{};
    bool zhlt = false;
    LMZhltTransferConfig native{};
    std::vector<LMZhltOpaqueFace> opaque;
    std::vector<float> vertices;
    Bytes native_weights;
    std::vector<uint32_t> native_index_counts, native_indices;
    std::vector<LMTraceNode> bsp, nodes;
    std::vector<int32_t> leaf_offsets, mapping;
    std::vector<uint32_t> face_offsets, face_leaves;
    std::vector<LMQradTransferPatch> patches;
    Bytes vis, previous, matrix;
    std::vector<uint32_t> offsets, transfers;
    std::array<uint64_t, 2> counts{};
};
struct QradGeometryBatch {
    LMQradGeometryConfig config{};
    std::vector<LMQradGeometryFace> faces;
    std::vector<LMQradGeometryEdge> edges;
    std::vector<unsigned> edge_offsets, occurrences, order;
    std::vector<LMQradGeometryFaceResult> face_results;
    std::vector<LMQradGeometryEdgeResult> edge_results;
    std::vector<LMQradGeometryPatch> patches;
    std::vector<float> vertices;
    LMQradGeometryTotals totals{};
};
std::unique_ptr<QradGeometryBatch> current_qrad_geometry;
struct QradSampleBatch {
    LMQradSampleConfig config{};
    std::vector<LMQradGeometryFace> faces;
    std::vector<LMQradGeometryEdge> edges;
    std::vector<LMQradGeometryFaceResult> geometry;
    std::vector<LMQradGeometryEdgeResult> shared;
    std::vector<LMQradSampleGrid> grids;
    std::vector<LMTraceNode> nodes;
    std::vector<int> leaf_offsets;
    std::vector<LMQradSampleMapping> mappings;
    std::vector<LMQradDirectGroup> groups;
    std::vector<LMQradDirectSample> queries;
};
struct QradLightBatch {
    LMQradLightConfig config{};
    std::vector<LMTraceNode> nodes;
    std::vector<LMQradLightPatch> patches;
    std::vector<LMQradLightEntity> entities;
    std::vector<LMQradDirectLight> lights;
    Bytes active;
};
struct QradPlanBatch {
    LMQradPlanConfig config{};
    std::vector<LMQradGeometryFace> faces;
    std::vector<LMQradGeometryEdge> edges;
    std::vector<LMQradGeometryEdgeResult> shared;
    std::vector<unsigned> roots, next, offsets;
    std::vector<float> origins, positions;
    std::vector<LMIndirectSample> plans;
};
std::vector<uint32_t> gpu_built_transfer_offsets, gpu_built_transfers;
void size_native_shadow(LMNativeShadowScene &scene, const LMNativeTraceConfig &c) {
    if (c.sdhlt > 1 || c.studio_models > 65535 || c.studio_facets > (1u << 24) ||
        c.studio_planes > (1u << 26) || c.studio_nodes > (1u << 20) || c.studio_links > (1u << 24))
        throw std::runtime_error("Invalid CUDA studio scene sizes");
    scene.sdhlt = c.sdhlt != 0;
    scene.nodes.resize(c.nodes); scene.opaque_nodes.resize(c.opaque_nodes); scene.faces.resize(c.faces);
    scene.models.resize(c.models); scene.edges.resize(c.edges); scene.canvas.resize(c.canvas);
    scene.studio_models.resize(c.studio_models); scene.studio_facets.resize(c.studio_facets);
    scene.studio_planes.resize(c.studio_planes); scene.studio_nodes.resize(c.studio_nodes);
    scene.studio_links.resize(c.studio_links);
}
void validate_native_studio(const LMNativeShadowScene &scene) {
    for (const auto &model : scene.studio_models)
        if (uint64_t(model.first) + model.count > scene.studio_facets.size() ||
            model.root < -1 || (model.root >= 0 && unsigned(model.root) >= scene.studio_nodes.size()))
            throw std::runtime_error("Invalid CUDA studio model");
    for (const auto &facet : scene.studio_facets)
        if (uint64_t(facet.first) + facet.count > scene.studio_planes.size() || facet.texture > 2 ||
            (facet.texture == 1 && (!facet.width || !facet.height ||
             uint64_t(facet.canvas) + uint64_t(facet.width) * facet.height > scene.canvas.size())))
            throw std::runtime_error("Invalid CUDA studio facet");
    for (const auto &node : scene.studio_nodes)
        if (node.axis < -1 || node.axis > 2 || uint64_t(node.first) + node.count > scene.studio_links.size() ||
            (node.axis >= 0 && (node.children[0] < 0 || node.children[1] < 0 ||
             unsigned(node.children[0]) >= scene.studio_nodes.size() || unsigned(node.children[1]) >= scene.studio_nodes.size())))
            throw std::runtime_error("Invalid CUDA studio tree");
    for (unsigned facet : scene.studio_links)
        if (facet >= scene.studio_facets.size()) throw std::runtime_error("Invalid CUDA studio facet link");
}
struct DirectGpuFace {
    std::vector<LMQradDirectSample> queries;
    std::vector<LMQradDirectGroup> groups;
};
std::vector<DirectGpuFace> gpu_direct_faces;
bool gpu_direct_collecting = false;
thread_local bool gpu_prepass = false, gpu_visibility_ready = false;
void build_gpu_visibility(int face);

bool valid_indirect_plan(const LMIndirectSample &p, uint64_t patch_count) {
    if (p.kind > 3 || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.x2) ||
        !std::isfinite(p.y1))
        return false;
    unsigned used = p.kind == 2 ? 3 : p.kind == 3 ? 2 : p.kind;
    for (unsigned i = 0; i < used; ++i)
        if (p.patch[i] >= patch_count)
            return false;
    return true;
}

std::string nonlighting_key() {
    Hash hash;
    auto lump = [&hash](const auto *data, int count) {
        hash.add(count);
        hash.add(data, size_t(count) * sizeof *data);
    };
    lump(dmodels, nummodels);
    lump(dplanes, numplanes);
    lump(dvertexes, numvertexes);
    lump(dnodes, numnodes);
    lump(texinfo, numtexinfo);
    hash.add(numfaces);
    for (int i = 0; i < numfaces; ++i)
        hash.add(&dfaces[i], offsetof(dface_t, styles));
    lump(dclipnodes, numclipnodes);
    lump(dleafs, numleafs);
    lump(dmarksurfaces, nummarksurfaces);
    lump(dedges, numedges);
    lump(dsurfedges, numsurfedges);
    lump(dvisdata, visdatasize);
    lump(dtexdata, texdatasize);
    lump(dentdata, entdatasize);
    return hash.finish();
}

std::unique_ptr<FD> lock_cache(const fs::path &file) {
    auto fd =
        std::make_unique<FD>(lm::open_file((file.string() + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600));
    if (fd->value < 0)
        throw std::runtime_error("Cannot lock lighting cache");
    if (!lm::try_lock(fd->value)) {
        ++stats.cache_lock_contentions;
        return nullptr;
    }
    return fd;
}
bool load_cache(const fs::path &file, CachedBytes &payload) {
    payload.reset();
    FD fd(lm::open_file(file.c_str(), O_RDONLY | O_CLOEXEC));
    lm::FileInfo info{};
    if (fd.value < 0 || lm::file_info(fd.value, info) || !lm::regular_file(info) ||
        info.st_size < 64 || uint64_t(info.st_size) > (2ULL << 30)) return false;
    payload.length = info.st_size;
    payload.mapping = lm::map_readonly(fd.value, payload.length);
    if (payload.mapping == nullptr) { payload.length = 0; return false; }
    // Cache entries are immutable and atomically published in a private run directory.
    // Verify their checksum once per inode/version, then share read-only mapped pages.
    bool reusable_stamp = false;
    auto stamp = lm::file_stamp(fd.value, info, &reusable_stamp);
    std::array<uint64_t, 7> checked{};
    // Immutable verification records avoid replacing a file another worker is reading.
    auto marker_path = file.parent_path() / ("verified-" + lm::sha256(stamp.data(), sizeof stamp));
    FD marker;
    // A just-created marker can be held briefly by antivirus or indexing scanners; only a
    // missing marker means the entry was never verified.
    for (int attempt = 0; reusable_stamp && attempt < 5 && marker.value < 0; ++attempt) {
        if (attempt) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        marker.value = lm::open_file(marker_path, O_RDONLY | O_CLOEXEC);
        if (marker.value < 0 && errno == ENOENT) break;
    }
    lm::FileInfo marker_info{};
    bool verified = marker.value >= 0 && !lm::file_info(marker.value, marker_info) &&
                    marker_info.st_size == int64_t(sizeof checked) &&
                    lm::read_at(marker.value, checked.data(), sizeof checked, 0) == int64_t(sizeof checked) &&
                    checked == stamp;
    stats.cache_read_bytes += payload.length;
    if (!verified) {
        stats.cache_verified_bytes += payload.size();
        if (lm::sha256(payload.data(), payload.size()) !=
            std::string(static_cast<const char *>(payload.mapping), 64)) {
            payload.reset();
            return false;
        }
        FD record(reusable_stamp ? lm::open_file(marker_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC) : -1);
        // A missing or incomplete hint only causes the next reader to hash again.
        if (record.value >= 0) lm::write(record.value, stamp.data(), sizeof stamp);
    }
    return true;
}
void save_cache(const fs::path &file, const Bytes &payload) {
    fs::path temporary = file.string() + "." + std::to_string(lm::process_id()) + ".tmp";
    try {
        FD fd(lm::open_file(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
        if (fd.value < 0)
            throw std::system_error(errno, std::generic_category(), "Cannot create lighting cache: " + temporary.string());
        auto digest = lm::sha256(payload.data(), payload.size());
        write_all(fd.value, digest.data(), digest.size());
        write_all(fd.value, payload.data(), payload.size());
        lm::atomic_replace(temporary, file);
        stats.cache_write_bytes += payload.size() + 64;
    } catch (...) {
        fs::remove(temporary);
        throw;
    }
}
void hash_patch_geometry(Hash &hash, const patch_t &p) {
    // Preserve the byte stream while batching tiny cryptographic API calls.
    unsigned char fields[128]; size_t bytes = 0;
    auto append_field = [&](const auto &value) {
        if (sizeof(value) > sizeof fields - bytes) throw std::logic_error("Patch hash header overflow");
        memcpy(fields + bytes, &value, sizeof value); bytes += sizeof value;
    };
    append_field(p.origin); append_field(p.normal); append_field(p.area); append_field(p.sky);
    append_field(p.faceNumber); append_field(p.mins); append_field(p.maxs);
    append_field(p.plane->dist); append_field(face_offset[p.faceNumber]); append_field(p.winding->numpoints);
    hash.add(fields, bytes);
    hash.add(p.winding->p, size_t(p.winding->numpoints) * sizeof(vec3_t));
}
std::string patch_key(bool structural = false, bool transport = false) {
    Hash hash;
    const auto &scene = transport ? transfer_scene_key : world_key;
    hash.add(scene.data(), scene.size());
    const uint32_t version = 6;
    hash.add(version);
    hash.add(num_patches);
    if (structural) {
        hash.add(maxchop);
        hash.add(minchop);
        hash.add(texscale);
    }
    for (unsigned i = 0; i < num_patches; ++i) {
        const auto &p = patches[i];
        hash_patch_geometry(hash, p);
        if (structural) {
            hash.add(p.chop);
            hash.add(p.scale);
            hash.add(p.samples);
            hash.add(lm_emission_class(p.baselight));
        }
    }
    if (structural)
        for (const auto &face : sample_membership) {
            hash.add(face.size());
            hash.add(face.data(), face.size());
        }
    return hash.finish();
}
std::string sampling_key() {
    Hash hash;
    auto patches = patch_key();
    hash.add(patches.data(), patches.size());
    hash.add(extra);
    hash.add(smoothing_threshold);
    return hash.finish();
}

void prepare_direct_cache() {
    direct_faces.clear();
    direct_payload.reset();
    direct_faces.resize(numfaces);
    direct_loaded = false;
    direct_collecting = false;
    direct_bytes = 0;
    direct_overflow = false;
    if (cache_dir.empty())
        return;
    Hash hash;
    hash.add(world_key.data(), world_key.size());
    hash.add(uint32_t(2));
    hash.add(extra);
    hash.add(smoothing_threshold);
    hash.add(indirect_sun);
    uint32_t count = 0;
    for (int leaf = 1; leaf < numleafs; ++leaf)
        for (auto light = directlights[leaf]; light; light = light->next) {
            if (light->type == emit_skylight)
                hash.add(light->intensity); // Entity sky colors are fixed within this entry.
            hash.add(leaf);
            hash.add(light->type);
            hash.add(light->style);
            hash.add(light->origin);
            hash.add(light->normal);
            hash.add(light->stopdot);
            hash.add(light->stopdot2);
            ++count;
        }
    direct_key = hash.finish();
    auto file = cache_dir / ("direct-" + direct_key);
    if (load_cache(file, direct_payload)) {
        try {
            Cursor cursor{direct_payload};
            if (cursor.get<uint32_t>() != uint32_t(numfaces))
                throw std::runtime_error("Face count changed");
            for (auto &face : direct_faces) {
                auto points = cursor.get<uint32_t>(), hits = cursor.get<uint32_t>(), sky = cursor.get<uint32_t>();
                if (!points || points > 65536 || hits > (1u << 26) || sky > points * 2)
                    throw std::runtime_error("Invalid direct cache size");
                face.loaded_offsets = {static_cast<const uint32_t *>(cursor.take(size_t(points) * 4)), points};
                face.loaded_hits = {static_cast<const lm_direct_hit *>(cursor.take(size_t(hits) * sizeof(lm_direct_hit))), hits};
                face.loaded_sky = {static_cast<const std::array<float, 3> *>(cursor.take(size_t(sky) * 12)), sky};
                if (face.loaded_offsets.front() != 0 || face.loaded_offsets.back() != hits ||
                    !std::is_sorted(face.loaded_offsets.begin(), face.loaded_offsets.end()))
                    throw std::runtime_error("Invalid direct cache offsets");
                for (auto hit : face.loaded_hits)
                    if ((hit.light & LM_LIGHT_INDEX) >= count ||
                        ((hit.light & ~LM_LIGHT_INDEX) ?
                         ((hit.light & ~LM_LIGHT_INDEX) == ~LM_LIGHT_INDEX || hit.sky >= sky) :
                         !std::isfinite(hit.ratio)))
                        throw std::runtime_error("Invalid cached light");
                for (const auto &value : face.loaded_sky)
                    for (float channel : value)
                        if (!std::isfinite(channel)) throw std::runtime_error("Invalid cached sky light");
            }
            if (cursor.pos != direct_payload.size())
                throw std::runtime_error("Trailing direct cache data");
            direct_loaded = true;
            ++stats.direct_hits;
            direct_lock.reset();
            return;
        } catch (const std::runtime_error &) {
            direct_faces.clear();
            direct_faces.resize(numfaces);
        }
    }
    ++stats.direct_misses;
    // Readers use immutable, atomically published cache files without an
    // exclusive lock. Only a producer needs the non-blocking publication lock.
    CachedBytes marker;
    if (load_cache(file.string() + ".oversize", marker) && marker.size() == sizeof(size_t)) {
        size_t previous_budget;
        memcpy(&previous_budget, marker.data(), sizeof previous_budget);
        if (previous_budget >= direct_budget)
            return;
    }
    direct_lock = lock_cache(file);
    direct_collecting = bool(direct_lock);
}

void abandon_direct_cache() {
    if (!direct_collecting.exchange(false))
        return;
    direct_overflow = true;
    ++stats.direct_overflows;
    Bytes marker;
    append(marker, direct_budget);
    save_cache(cache_dir / ("direct-" + direct_key + ".oversize"), marker);
    direct_lock.reset(); // Release immediately, not at the end of the CPU stage.
}

void finish_direct_cache() {
    if (direct_lock && direct_collecting) {
        Bytes payload;
        append(payload, uint32_t(numfaces));
        for (auto &face : direct_faces) {
            face.offsets.push_back(lm::checked_cast<uint32_t>(face.hits.size()));
            append(payload, uint32_t(face.offsets.size()));
            append(payload, uint32_t(face.hits.size()));
            append(payload, uint32_t(face.sky.size()));
            append(payload, face.offsets.data(), face.offsets.size() * 4);
            append(payload, face.hits.data(), face.hits.size() * sizeof(lm_direct_hit));
            append(payload, face.sky.data(), face.sky.size() * 12);
        }
        save_cache(cache_dir / ("direct-" + direct_key), payload);
    }
    direct_collecting = false;
    direct_loaded = false;
    direct_faces.clear();
    direct_payload.reset();
    direct_lock.reset();
}
static_assert(sizeof(GpuHeader) == 16 && sizeof(lm_stats) == 800);
static_assert(sizeof(LMVhltTrianConfig)==32&&sizeof(LMVhltTrianFace)==68&&sizeof(LMVhltTrianEdge)==112);
static_assert(sizeof(LMVhltTrianPatch)==24&&sizeof(LMVhltTrianWall)==48&&sizeof(LMVhltTrianFaceResult)==28);
static_assert(sizeof(LMVhltPvsConfig) == 16);
static_assert(sizeof(LMVhltLayoutConfig) == 304 && sizeof(LMVhltLayoutFace) == 40 && sizeof(LMVhltLayoutPatch) == 52);
static_assert(sizeof(LMVhltLayoutResult) == 24 && sizeof(LMVhltLayoutTotals) == 20);
static_assert(sizeof(LMVhltSmoothFace) == 120 && sizeof(LMVhltSmoothEdge) == 172 && sizeof(LMVhltSmoothConfig) == 32);
static_assert(sizeof(LMVhltNormalQuery) == 20);
static_assert(sizeof(LMVhltSampleFace) == 112 && sizeof(LMVhltSampleConfig) == 24);
static_assert(sizeof(LMVhltSampleMapping) == 128 && sizeof(LMVhltCacheCoordinate) == 40);
static_assert(sizeof(LMNativeComposeJob) == 40);
static_assert(sizeof(LMNativeFilterConfig) == 48);
static_assert(sizeof(LMNativeFeedbackConfig) == 88 && sizeof(LMNativeFeedbackPatch) == 1612);
static_assert(sizeof(LMNativeFinishConfig) == 432 && sizeof(LMNativeFinishPatch) == 2292 && sizeof(LMNativeFinishResult) == 112);
static_assert(sizeof(LMNativeTransfer) == 20 && sizeof(LMNativePatch) == 168);
static_assert(sizeof(transfer_t) == 4 && sizeof(float) == 4 && sizeof(void *) == 8);
static_assert(sizeof(LMTraceNode) == 32 && sizeof(LMTraceRay) == 32);
static_assert(sizeof(LMWinding128) == 1540 && sizeof(LMZhltStripFrame) == 1544);
static_assert(sizeof(LMIndirectSample) == 32 && sizeof(LMIndirectResult) == 16);
static_assert(std::endian::native == std::endian::little);

void cuda_check(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char *text = nullptr;
        lm::gpu_api().cuGetErrorString(code, &text);
        throw std::runtime_error(std::string("CUDA: ") + (text ? text : "unknown error"));
    }
}
void nvrtc_check(nvrtcResult code) {
    if (code != NVRTC_SUCCESS)
        throw std::runtime_error(std::string("NVRTC: ") + lm::gpu_api().nvrtcGetErrorString(code));
}
CUfunction copy_buffer_kernel = nullptr, fill_buffer_kernel = nullptr;
void copy_gpu_buffer(CUdeviceptr source, CUdeviceptr destination, uint64_t size, CUstream stream) {
    if (!size)
        return;
    if (!copy_buffer_kernel)
        throw std::runtime_error("CUDA copy kernel is not initialized");
    unsigned blocks = unsigned(std::min<uint64_t>(1024, (size + 4095) / 4096));
    void *args[] = {&source, &destination, &size};
    cuda_check(lm::gpu_api().cuLaunchKernel(copy_buffer_kernel, blocks, 1, 1, 256, 1, 1, 0,
                                           stream, args, nullptr));
}
const char *gpu_allocation_stage = "buffer allocation";
// Opt-in device timings distinguish tracing from ordered accumulation without
// adding synchronization to ordinary bakes. Collect after the existing result
// synchronization and reuse the timing events for subsequent batches.
struct GpuKernelProfile {
    struct Interval { const char *name; CUevent first = nullptr, last = nullptr; };
    const char *path;
    std::vector<Interval> intervals;
    std::map<std::string, double> seconds;
    std::map<std::string, double> service_seconds;
    std::map<std::string, uint64_t> counters;
    size_t used = 0;
    uint64_t queries = 0, frames = 0;
    double cpu_start = lm::cpu_seconds();
    unsigned minimum = UINT_MAX, maximum = 0;
    explicit GpuKernelProfile(const char *path = getenv("LM_GPU_KERNEL_PROFILE")) : path(path) {}
    ~GpuKernelProfile() {
        for (auto &interval : intervals) {
            if (interval.first) lm::gpu_api().cuEventDestroy(interval.first);
            if (interval.last) lm::gpu_api().cuEventDestroy(interval.last);
        }
    }
    void begin(const char *name, CUstream stream) {
        if (!path) return;
        if (used == intervals.size()) {
            intervals.push_back({name});
            cuda_check(lm::gpu_api().cuEventCreate(&intervals.back().first, CU_EVENT_DEFAULT));
            cuda_check(lm::gpu_api().cuEventCreate(&intervals.back().last, CU_EVENT_DEFAULT));
        }
        intervals[used].name = name;
        cuda_check(lm::gpu_api().cuEventRecord(intervals[used].first, stream));
    }
    void end(CUstream stream) {
        if (!path) return;
        cuda_check(lm::gpu_api().cuEventRecord(intervals[used++].last, stream));
    }
    void collect(unsigned rows) {
        if (!path) return;
        for (size_t i = 0; i < used; ++i) {
            float elapsed = 0;
            cuda_check(lm::gpu_api().cuEventElapsedTime(&elapsed, intervals[i].first, intervals[i].last));
            seconds[intervals[i].name] += double(elapsed) / 1000;
        }
        used = 0; queries += rows; ++frames;
        minimum = std::min(minimum, rows); maximum = std::max(maximum, rows);
    }
    template<class F> void service(const char *name, F work) {
        if (!path) { work(); return; }
        const auto start = Clock::now(); work();
        service_seconds[name] += std::chrono::duration<double>(Clock::now() - start).count();
    }
    void save(unsigned lights, unsigned skies, unsigned softsky) const {
        if (!path) return;
        std::ofstream output(fs::u8path(path));
        output << "{\"queries\":" << queries << ",\"frames\":" << frames
            << ",\"min_rows\":" << minimum << ",\"max_rows\":" << maximum
            << ",\"lights\":" << lights << ",\"skies\":" << skies
            << ",\"softsky\":" << softsky << ",\"service_cpu_seconds\":" << lm::cpu_seconds() - cpu_start
            << ",\"kernel_seconds\":{";
        bool comma = false;
        for (const auto &[name, elapsed] : seconds) {
            output << (comma ? "," : "") << "\"" << name << "\":" << elapsed; comma = true;
        }
        output << "},\"service_wall_seconds\":{"; comma = false;
        for (const auto &[name, elapsed] : service_seconds) {
            output << (comma ? "," : "") << "\"" << name << "\":" << elapsed; comma = true;
        }
        output << "},\"counters\":{"; comma = false;
        for (const auto &[name, count] : counters) {
            output << (comma ? "," : "") << "\"" << name << "\":" << count; comma = true;
        }
        output << "}}\n";
    }
};
struct GpuMemoryStage {
    const char *previous;
    explicit GpuMemoryStage(const char *stage) : previous(gpu_allocation_stage) { gpu_allocation_stage = stage; }
    ~GpuMemoryStage() { gpu_allocation_stage = previous; }
};
void require_gpu_memory(uint64_t bytes) {
    size_t available = 0, total = 0;
    cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
    // WDDM reports no free memory for a new process while another one saturates the device;
    // the allocation itself still decides, with the same message on a real shortage.
    if (!available) return;
    lm::require_memory(gpu_allocation_stage, bytes, available);
}
struct DeviceBuffer {
    // Kernels operate on VRAM. Pinned host memory is only a transfer staging
    // area, and never a substitute for the resident computational buffers.
    CUdeviceptr ptr = 0;
    CUdeviceptr staging = 0;
    void *host = nullptr;
    size_t capacity = 0;
    CUevent staged = nullptr; // completion of the last copy that read the staging area
    bool host_staging = true;
    explicit DeviceBuffer(bool host_staging = true) : host_staging(host_staging) {}
    void swap(DeviceBuffer &other) noexcept {
        std::swap(ptr, other.ptr); std::swap(staging, other.staging); std::swap(host, other.host);
        std::swap(capacity, other.capacity); std::swap(staged, other.staged);
        std::swap(host_staging, other.host_staging);
    }
    ~DeviceBuffer() {
        if (staged)
            lm::gpu_api().cuEventDestroy(staged);
        if (ptr)
            lm::gpu_api().cuMemFree(ptr);
        if (host)
            lm::gpu_api().cuMemFreeHost(host);
    }
    void reserve(size_t size) {
        if (size <= capacity)
            return;
        // Queued work may still address the old allocation; growth is rare.
        if (ptr || host)
            cuda_check(lm::gpu_api().cuCtxSynchronize());
        if (ptr) {
            cuda_check(lm::gpu_api().cuMemFree(ptr));
            ptr = 0;
        }
        if (host) {
            cuda_check(lm::gpu_api().cuMemFreeHost(host));
            host = nullptr;
            staging = 0;
            capacity = 0;
        }
        capacity = 0;
        require_gpu_memory(size);
        auto allocated = lm::gpu_api().cuMemAlloc(&ptr, size);
        if (allocated == CUDA_ERROR_OUT_OF_MEMORY) {
            size_t available = 0, total = 0;
            cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
            throw std::runtime_error(std::string("CUDA ") + gpu_allocation_stage + " allocation failed: requires " +
                std::to_string(size) + " bytes; available " + std::to_string(available) + " bytes");
        }
        cuda_check(allocated);
        if (host_staging) {
            cuda_check(lm::gpu_api().cuMemHostAlloc(&host, size, CU_MEMHOSTALLOC_DEVICEMAP));
            cuda_check(lm::gpu_api().cuMemHostGetDevicePointer(&staging, host, 0));
        }
        capacity = size;
    }
    void upload(const void *data, size_t size, CUstream stream, CUdevice) {
        if (!size)
            return;
        if (!host_staging) throw std::logic_error("Upload requires a CUDA staging buffer");
        reserve(size);
        // Only the previous upload of this buffer reads the staging area; the stream may keep running.
        if (staged)
            cuda_check(lm::gpu_api().cuEventSynchronize(staged));
        else
            cuda_check(lm::gpu_api().cuEventCreate(&staged, CU_EVENT_DISABLE_TIMING));
        memcpy(host, data, size);
        copy_gpu_buffer(staging, ptr, size, stream);
        cuda_check(lm::gpu_api().cuEventRecord(staged, stream));
    }
    // Queue the device-to-staging copy; read() after one stream synchronization covers several buffers.
    void stage(size_t size, CUstream stream) {
        if (size && !host_staging) throw std::logic_error("Download requires a CUDA staging buffer");
        if (size)
            copy_gpu_buffer(ptr, staging, size, stream);
    }
    void read(void *data, size_t size) const {
        if (size && !host_staging) throw std::logic_error("Read requires a CUDA staging buffer");
        if (size)
            memcpy(data, host, size);
    }
    void download(void *data, size_t size, CUstream stream) {
        if (!size)
            return;
        stage(size, stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
        read(data, size);
    }
    void initialize(size_t size, CUstream stream, unsigned value = 255) {
        reserve(size);
        if (!size)
            return;
        uint64_t bytes = size;
        unsigned blocks = unsigned(std::min<uint64_t>(1024, (bytes + 4095) / 4096));
        void *args[] = {&ptr, &bytes, &value};
        cuda_check(lm::gpu_api().cuLaunchKernel(fill_buffer_kernel, blocks, 1, 1, 256, 1, 1,
                                               0, stream, args, nullptr));
    }
};
struct StudioBuffers {
    DeviceBuffer models, facets, planes, nodes, links;
    LMStudioDeviceScene upload(const LMNativeShadowScene &source, CUstream stream, CUdevice device,
                                CUdeviceptr canvas) {
        auto copy = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        copy(models, source.studio_models); copy(facets, source.studio_facets);
        copy(planes, source.studio_planes); copy(nodes, source.studio_nodes); copy(links, source.studio_links);
        LMStudioDeviceScene out{};
        out.models = reinterpret_cast<const LMStudioModel *>(models.ptr);
        out.facets = reinterpret_cast<const LMStudioFacet *>(facets.ptr);
        out.planes = reinterpret_cast<const LMStudioPlane *>(planes.ptr);
        out.nodes = reinterpret_cast<const LMStudioNode *>(nodes.ptr);
        out.links = reinterpret_cast<const unsigned *>(links.ptr);
        out.canvas = reinterpret_cast<const unsigned char *>(canvas);
        out.model_count = unsigned(source.studio_models.size()); out.facet_count = unsigned(source.studio_facets.size());
        out.plane_count = unsigned(source.studio_planes.size()); out.node_count = unsigned(source.studio_nodes.size());
        out.link_count = unsigned(source.studio_links.size()); out.mode_override = -1;
        return out;
    }
};
struct NativeGeometryBuffers {
    DeviceBuffer bsp, nodes, contents, models, opaque_nodes, faces, edges, canvas, patches;
    DeviceBuffer vertices, sky_offsets, sky_normals, sky_weights;
    StudioBuffers studio;
    LMNativeTransferDeviceScene upload(const LMNativeGeometryBatch &source, CUstream stream, CUdevice device) {
        auto copy = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        copy(bsp, source.bsp); copy(nodes, source.shadow.nodes); copy(contents, source.contents);
        copy(models, source.shadow.models); copy(opaque_nodes, source.shadow.opaque_nodes); copy(faces, source.shadow.faces);
        copy(edges, source.shadow.edges); copy(canvas, source.shadow.canvas); copy(patches, source.patches);
        copy(vertices, source.vertices); copy(sky_offsets, source.sky_offsets);
        copy(sky_normals, source.sky_normals); copy(sky_weights, source.sky_weights);
        LMNativeTransferDeviceScene out{};
        out.config.geometry = source.config;
        out.bsp = reinterpret_cast<decltype(out.bsp)>(bsp.ptr); out.nodes = reinterpret_cast<decltype(out.nodes)>(nodes.ptr);
        out.contents = reinterpret_cast<decltype(out.contents)>(contents.ptr); out.models = reinterpret_cast<decltype(out.models)>(models.ptr);
        out.opaque_nodes = reinterpret_cast<decltype(out.opaque_nodes)>(opaque_nodes.ptr); out.faces = reinterpret_cast<decltype(out.faces)>(faces.ptr);
        out.edges = reinterpret_cast<decltype(out.edges)>(edges.ptr); out.canvas = reinterpret_cast<decltype(out.canvas)>(canvas.ptr);
        out.patches = reinterpret_cast<decltype(out.patches)>(patches.ptr); out.vertices = reinterpret_cast<decltype(out.vertices)>(vertices.ptr);
        out.sky_offsets = reinterpret_cast<decltype(out.sky_offsets)>(sky_offsets.ptr);
        out.sky_normals = reinterpret_cast<decltype(out.sky_normals)>(sky_normals.ptr);
        out.sky_weights = reinterpret_cast<decltype(out.sky_weights)>(sky_weights.ptr);
        out.studio = studio.upload(source.shadow, stream, device, canvas.ptr);
        return out;
    }
};
struct ZhltDirectFrame {
    std::string key;
    bool ready = false;
    uint64_t bytes = 0;
    DeviceBuffer offsets{false}, weights{false}, sun{false};
};
struct NativeDirectBuffers {
    NativeGeometryBuffers geometry;
    LMNativeTransferDeviceScene geometry_scene{};
    std::string scene_key;
    DeviceBuffer lights, faces, cones, sun_normals, sun_weights, legacy_faces, legacy_vertices, legacy_sky, pvs_table;
    DeviceBuffer sky_lights, queries, masks, initial, counts, offsets, out_styles, out_light, errors;
    DeviceBuffer values{false}, pairs{false}, sums{false}, sky_choice{false};
    DeviceBuffer modern_sky_pairs{false}, modern_step_indices[2];
    DeviceBuffer replay_styles, replay_light, wide_ranges, wide_styles{false};
};
struct FitDeviceModel {
    uint64_t id = 0;
    unsigned rows = 0, parameters = 0;
    DeviceBuffer base, target, floor;
    std::array<DeviceBuffer, 3> matrix;
    DeviceBuffer x, losses{false}, gradient{false}, partial{false}, output, errors;
    DeviceBuffer memo{false};
    DeviceBuffer activity{false};
};
class GPU {
    CUdevice device = 0;
    CUcontext context = nullptr;
    // Declared before every device buffer, so it releases the retained context
    // after their destructors, including when initialization throws.
    struct PrimaryContext {
        CUdevice device = 0;
        bool retained = false;
        ~PrimaryContext() { if (retained) lm::gpu_api().cuDevicePrimaryCtxRelease(device); }
    } primary;
    CUmodule module = nullptr;
    std::string module_image;
    CUfunction gather = nullptr;
    CUfunction fit_rows_kernel = nullptr, fit_reduce_kernel = nullptr, fit_finish_kernel = nullptr;
    CUfunction fit_reduce_colors_kernel = nullptr;
    CUfunction fit_activity_kernel = nullptr, fit_reduce_sparse_kernel = nullptr;
    CUfunction fit_nnls_gram_warp = nullptr;
    std::array<CUfunction, 2> fit_sparse_rows{};
    std::array<CUfunction, 4> fit_specialized_rows{};
    CUfunction fit_initialize_solver = nullptr, fit_advance_solver = nullptr;
    CUfunction fit_nnls_gram = nullptr, fit_nnls_solve = nullptr, fit_nnls_weights = nullptr;
    CUfunction fit_nnls_prepare = nullptr;
    CUfunction qrad_texlights_kernel = nullptr;
    CUfunction encoding_jitter_kernel = nullptr;
    std::unique_ptr<FitDeviceModel> fit_model;
    std::array<DeviceBuffer, 13> recovery_buffers;
    std::map<std::string, CUfunction> recovery_kernels;
    CUfunction qrad_initialize = nullptr, qrad_collect = nullptr;
    CUfunction native_gather = nullptr;
    CUfunction modern_native_gather = nullptr;
    CUfunction native_initialize = nullptr, native_collect = nullptr;
    CUfunction native_style_detect = nullptr, native_style_resolve = nullptr;
    CUfunction native_style_reset = nullptr;
    CUfunction trace_kernel = nullptr;
    CUfunction interpolate_kernel = nullptr;
    CUfunction encode_kernel = nullptr;
    CUfunction direct_pvs_kernel = nullptr, direct_styles_kernel = nullptr, direct_light_kernel = nullptr;
    CUfunction direct_replay_kernel = nullptr;
    CUfunction direct_light_lists_kernel = nullptr;
    CUfunction direct_combine_kernel = nullptr, direct_patches_kernel = nullptr, direct_finish_kernel = nullptr;
    CUfunction transfer_prepare_kernel = nullptr, transfer_visibility_kernel = nullptr;
    CUfunction transfer_count_kernel = nullptr, transfer_prefix_kernel = nullptr;
    CUfunction transfer_write_kernel = nullptr, transfer_swap_kernel = nullptr;
    CUfunction zhlt_visibility_kernel = nullptr, zhlt_count_kernel = nullptr;
    CUfunction zhlt_write_kernel = nullptr, zhlt_swap_kernel = nullptr;
    CUfunction zhlt_compress_kernel = nullptr;
    CUfunction zhlt_pack_weights_kernel = nullptr, zhlt_pack_indices_kernel = nullptr;
    CUfunction native_trace_kernel = nullptr;
    CUfunction native_geometry_kernel = nullptr;
    CUfunction native_tile_kernel = nullptr, native_tile_count_kernel = nullptr, native_tile_compact_kernel = nullptr;
    CUfunction native_transfer_encode_kernel = nullptr;
    CUfunction native_direct_pairs_kernel = nullptr, native_direct_accumulate_kernel = nullptr, native_direct_finish_kernel = nullptr;
    CUfunction modern_direct_initialize_kernel = nullptr, modern_direct_accumulate_kernel = nullptr, modern_sky_rays_kernel = nullptr;
    CUfunction vhlt_sky_accumulate_kernel = nullptr;
    CUfunction native_direct_count_kernel = nullptr, native_direct_compact_kernel = nullptr;
    CUfunction vhlt_direct_pack_kernel = nullptr;
    CUfunction zhlt_direct_weights_kernel = nullptr, zhlt_direct_replay_kernel = nullptr, zhlt_direct_replay_wide_kernel = nullptr;
    CUfunction zhlt_direct_small_accumulate = nullptr, zhlt_direct_small_finish = nullptr;
    CUfunction native_interpolation_kernel = nullptr;
    CUfunction zhlt_interpolation_kernel = nullptr;
    CUfunction zhlt_interpolation_plan_build_kernel = nullptr, zhlt_interpolation_plan_replay_kernel = nullptr;
    DeviceBuffer zhlt_interpolation_faces, zhlt_interpolation_patches, zhlt_interpolation_samples, zhlt_interpolation_output;
    DeviceBuffer zhlt_interpolation_plans{false};
    std::string zhlt_interpolation_plan_key;
    CUfunction zhlt_triangulation_count_kernel = nullptr, zhlt_triangulation_prefix_kernel = nullptr;
    CUfunction zhlt_triangulation_build_kernel = nullptr;
    CUfunction zhlt_layout_styles_kernel = nullptr, zhlt_layout_prefix_kernel = nullptr;
    CUfunction vhlt_layout_maximum_kernel = nullptr, vhlt_layout_select_kernel = nullptr;
    CUfunction vhlt_pvs_kernel = nullptr, vhlt_leaf_kernel = nullptr;
    CUfunction vhlt_trian_neighbors_kernel=nullptr,vhlt_trian_smoothing_kernel=nullptr,vhlt_trian_walls_kernel=nullptr;
    CUfunction vhlt_trian_face_prefix_kernel=nullptr,vhlt_trian_locals_kernel=nullptr,vhlt_trian_local_prefix_kernel=nullptr,vhlt_trian_used_kernel=nullptr;
    DeviceBuffer vhlt_pvs_nodes;
    DeviceBuffer vhlt_pvs_decoded;
    LMVhltPvsConfig vhlt_pvs_config{};
    CUfunction qrad_geometry_kernel = nullptr, qrad_geometry_prefix_kernel = nullptr, qrad_geometry_edges_kernel = nullptr;
    CUfunction qrad_sample_mapping_kernel = nullptr, qrad_sample_prefix_kernel = nullptr;
    CUfunction qrad_sample_points_kernel = nullptr, qrad_sample_queries_kernel = nullptr;
    CUfunction qrad_create_lights_kernel = nullptr;
    CUfunction qrad_plan_kernel = nullptr;
    CUfunction sky_initialize_kernel = nullptr, sky_edge_prefix_kernel = nullptr, sky_split_edges_kernel = nullptr;
    CUfunction sky_split_triangles_kernel = nullptr, sky_measure_kernel = nullptr, sky_weight_prefix_kernel = nullptr;
    CUfunction sky_scatter_kernel = nullptr, sky_finish_kernel = nullptr;
    CUfunction copy_extent_kernel = nullptr, copy_sample_kernel = nullptr, copy_apply_kernel = nullptr;
    CUfunction native_create_lights_kernel = nullptr, native_light_prefix_kernel = nullptr, native_sun_kernel = nullptr;
    CUfunction zhlt_texlights_kernel = nullptr;
    CUfunction native_reflect_palette_kernel = nullptr, native_reflect_sum_kernel = nullptr;
    CUfunction native_filter_prepare_kernel = nullptr, native_filter_accumulate_kernel = nullptr;
    CUfunction native_feedback_kernel = nullptr;
    CUfunction vhlt_filter_prepare_batch_kernel = nullptr, vhlt_filter_accumulate_batch_kernel = nullptr, vhlt_feedback_batch_kernel = nullptr;
    CUfunction native_finish_prepare_kernel = nullptr, native_finish_add_kernel = nullptr;
    CUfunction vhlt_finish_inherit_kernel = nullptr;
    CUfunction native_finish_maximum_kernel = nullptr, native_finish_patch_kernel = nullptr, native_finish_face_kernel = nullptr;
    CUfunction native_compose_kernel = nullptr;
    CUfunction vhlt_sample_mapping_kernel = nullptr, vhlt_cache_coordinate_kernel = nullptr;
    CUfunction vhlt_patch_build_kernel = nullptr, vhlt_patch_finish_kernel = nullptr;
    CUfunction vhlt_patch_winding_kernel = nullptr;
    CUfunction vhlt_model_winding_kernel = nullptr;
    CUfunction vhlt_patch_batch_build_kernel = nullptr, vhlt_patch_batch_finish_kernel = nullptr, vhlt_patch_area_prefix_kernel = nullptr;
    DeviceBuffer vhlt_patch_jobs, vhlt_patch_summaries, vhlt_patch_offsets, vhlt_patch_batch_output;
    DeviceBuffer vhlt_patch_batch_strips{false}, vhlt_patch_batch_workspace{false};
    CUfunction vhlt_position_prepare_kernel = nullptr, vhlt_position_grid_kernel = nullptr;
    CUfunction vhlt_position_prepare_batch_kernel = nullptr, vhlt_position_grid_batch_kernel = nullptr;
    std::vector<std::unique_ptr<DeviceBuffer>> vhlt_position_maps, vhlt_position_grids;
    std::vector<CUdeviceptr> vhlt_position_map_views, vhlt_position_grid_views;
    DeviceBuffer vhlt_position_bulk_maps, vhlt_position_bulk_grids{false};
    CUfunction vhlt_fragment_pack_kernel = nullptr, vhlt_fragment_place_kernel = nullptr;
    CUfunction vhlt_fragment_evaluate_kernel = nullptr;
    CUfunction vhlt_cache_geometry_kernel = nullptr;
    CUfunction vhlt_parameter_kernel = nullptr;
    CUfunction native_math_mode_kernel = nullptr;
    CUfunction vhlt_texlight_kernel = nullptr;
    CUfunction vhlt_opaque_prepare_kernel = nullptr, vhlt_opaque_merge_kernel = nullptr;
    CUfunction vhlt_opaque_edge_kernel = nullptr, vhlt_opaque_bounds_kernel = nullptr;
    CUfunction vhlt_back_position_kernel = nullptr;
    CUfunction vhlt_sample_propagation_kernel = nullptr;
    DeviceBuffer vhlt_fragment_faces, vhlt_fragment_edges;
    // Query workspaces survive batches. Only inputs/results need host staging;
    // fragment geometry, priorities and clipping scratch stay entirely in VRAM.
    DeviceBuffer vhlt_fragment_input, vhlt_fragment_output, vhlt_fragment_errors;
    DeviceBuffer vhlt_fragment_evaluation;
    DeviceBuffer vhlt_fragment_work{false}, vhlt_fragment_priorities{false}, vhlt_fragment_scratch{false};
    // Auxiliary direct operations are submitted sequentially on this stream
    // and return only after their result copy completes. Reuse their transport
    // slots; retain device-only workspaces separately from staged results.
    DeviceBuffer vhlt_aux_input[4], vhlt_aux_output[3];
    DeviceBuffer vhlt_filter_indices{false}, vhlt_filter_weights{false}, vhlt_filter_totals{false};
    DeviceBuffer vhlt_feedback_workspace{false}, vhlt_finish_maxima{false};
    DeviceBuffer vhlt_batch_light, vhlt_batch_normals, vhlt_batch_flags, vhlt_batch_patches, vhlt_batch_vertices, vhlt_batch_styles, vhlt_batch_output;
    DeviceBuffer vhlt_batch_filter_jobs;
    DeviceBuffer vhlt_coordinate_jobs, vhlt_coordinate_output;
    CUfunction vhlt_coordinate_batch_kernel = nullptr;
    DeviceBuffer vhlt_batch_indices{false}, vhlt_batch_weights{false}, vhlt_batch_totals{false}, vhlt_batch_workspace{false};
    DeviceBuffer vhlt_batch_finish_light, vhlt_batch_finish_styles, vhlt_batch_finish_patches, vhlt_batch_finish_metadata;
    DeviceBuffer vhlt_batch_finish_maxima{false};
    DeviceBuffer vhlt_batch_finish_jobs;
    CUfunction vhlt_finish_prepare_batch_kernel = nullptr, vhlt_finish_maximum_batch_kernel = nullptr, vhlt_finish_patch_batch_kernel = nullptr, vhlt_finish_face_batch_kernel = nullptr;
    LMVhltFragmentConfig vhlt_fragment_config{};
    CUfunction vhlt_smooth_face_kernel = nullptr, vhlt_smooth_edge_kernel = nullptr;
    CUfunction vhlt_vertex_normal_kernel = nullptr, vhlt_smooth_final_kernel = nullptr;
    CUfunction vhlt_normal_scene_kernel = nullptr, vhlt_normal_kernel = nullptr;
    DeviceBuffer vhlt_normal_faces, vhlt_normal_edges;
    unsigned vhlt_normal_face_count = 0;
    CUfunction zhlt_face_bounds_kernel = nullptr, zhlt_face_light_kernel = nullptr;
    CUfunction zhlt_wide_faces_kernel = nullptr;
    std::vector<float> native_sky_normals, native_sky_weights;
    CUstream stream = nullptr;
    DeviceBuffer emission, output;
    DeviceBuffer qrad_bounce_patches;
    // Keep each stage's input/output lifetime separate.
    DeviceBuffer interpolation_light, interpolation_output;
    DeviceBuffer encode_input, encode_output;
    DeviceBuffer direct_nodes, direct_lights, direct_queries, direct_groups, direct_patches;
    DeviceBuffer direct_leaf_offsets, direct_vis, direct_sky, direct_styles;
    // Device-only intermediate results never need a pinned host mirror.
    DeviceBuffer direct_pvs{false}, direct_votes{false}, direct_query_light{false};
    DeviceBuffer direct_raw, direct_base, direct_membership, direct_face_offsets, direct_baselight;
    DeviceBuffer direct_errors;
    DeviceBuffer qrad_direct_cache_rows, qrad_direct_cache_weights{false}, qrad_direct_cached_pairs;
    DeviceBuffer qrad_direct_partial_indices;
    unsigned qrad_direct_partial_count = 0;
    DeviceBuffer qrad_visible_offsets, qrad_visible_lights{false};
    bool qrad_visible_ready = false;
    std::string qrad_direct_cache_key, qrad_direct_light_key;
    unsigned qrad_direct_cache_slots = 0;
    bool qrad_direct_cache_ready = false, qrad_direct_cache_planned = false;
    GpuKernelProfile qrad_kernel_profile{getenv("LM_QRAD_KERNEL_PROFILE")};
    struct QradGeometryCache {
        std::string key;
        QradGeometryBatch output;
        uint64_t bytes = 0, used = 0;
    };
    std::vector<QradGeometryCache> qrad_geometry_cache;
    uint64_t qrad_geometry_cache_bytes = 0, qrad_geometry_cache_clock = 0;
    // One immutable transfer table may survive compatible cached requests.
    // Emission, ray and interpolation inputs remain fresh on every request.
    DeviceBuffer nodes, offsets, transfers, plans;
    DeviceBuffer ray_input, ray_output;
    std::string resident_transfer_key;
    std::string resident_plan_key;
    unsigned resident_plan_rows = 0, resident_plan_patches = 0;
    uint32_t resident_rows = 0;
    size_t resident_entries = 0;
    DeviceBuffer native_offsets, native_transfers, native_patches, native_output;
    DeviceBuffer native_style_changed;
    LMZhltGeometryBatch zhlt_cached_geometry;
    LMZhltSampleBatch zhlt_cached_samples;
    std::string zhlt_geometry_cache_key, zhlt_samples_cache_key;
    std::string zhlt_direct_cache_key;
    std::vector<std::unique_ptr<ZhltDirectFrame>> zhlt_direct_frames;
    uint64_t zhlt_direct_cache_bytes = 0, zhlt_direct_cache_budget = 0;
    bool zhlt_direct_cache_saturated = false;
    std::unique_ptr<NativeDirectBuffers> zhlt_direct_workspace;
    std::array<DeviceBuffer, 11> zhlt_light_buffers;
    std::array<DeviceBuffer, 13> zhlt_face_buffers;
    std::string native_key;
    uint32_t native_rows = 0;
    size_t native_entries = 0;
    bool native_transfer_style_zero = false;

  public:
    GpuKernelProfile &qrad_profile() { return qrad_kernel_profile; }
    GPU() {
        auto initialized = lm::gpu_api().cuInit(0);
        if (initialized == CUDA_ERROR_NO_DEVICE) throw lm::GpuUnavailable("No visible CUDA device");
        cuda_check(initialized);
        int devices = 0;
        cuda_check(lm::gpu_api().cuDeviceGetCount(&devices));
        if (!devices) throw lm::GpuUnavailable("No visible CUDA device");
        cuda_check(lm::gpu_api().cuDeviceGet(&device, 0));
        unsigned scheduling = getenv("LM_GPU_SCHED_AUTO") ? CU_CTX_SCHED_AUTO : CU_CTX_SCHED_BLOCKING_SYNC;
        cuda_check(lm::gpu_api().cuDevicePrimaryCtxSetFlags(device, scheduling));
        cuda_check(lm::gpu_api().cuDevicePrimaryCtxRetain(&context, device));
        primary.device = device; primary.retained = true;
        cuda_check(lm::gpu_api().cuCtxSetCurrent(context));
        cuda_check(lm::gpu_api().cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 8192));
        cuda_check(lm::gpu_api().cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        int major, minor;
        cuda_check(lm::gpu_api().cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        cuda_check(lm::gpu_api().cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        std::string arch = "--gpu-architecture=compute_" + std::to_string(major * 10 + minor);
        std::vector<const char *> options{arch.c_str(), "--std=c++17", "--fmad=false", "-DLM_ENABLE_ZHLT_GEOMETRY_PORT=1"};
        fs::path kernel_cache;
        int compiler_major = 0, compiler_minor = 0;
        nvrtc_check(lm::gpu_api().nvrtcVersion(&compiler_major, &compiler_minor));
        // Compiler candidates and later runs share the same immutable device
        // program. Recompiling every CUDA service delayed compiler detection.
        // Include all source, target and compile options in the artifact key.
        try {
            Hash key;
            key.add(uint32_t(1)); key.add(compiler_major); key.add(compiler_minor);
            key.add(lm_cuda_source, strlen(lm_cuda_source));
            for (const auto *option : options) key.add(option, strlen(option) + 1);
            auto directory = fs::temp_directory_path() / "radbruter-cuda-kernels";
            fs::create_directories(directory);
            kernel_cache = directory / (key.finish() + ".ptx");
            CachedBytes cached;
            if (load_cache(kernel_cache, cached) && cached.size() >= 32 && cached.size() <= (64u << 20) &&
                cached.data()[cached.size() - 1] == 0) {
                module_image.assign(reinterpret_cast<const char *>(cached.data()), cached.size());
            }
        } catch (const std::bad_alloc &) { throw; }
        catch (const std::exception &) { kernel_cache.clear(); module_image.clear(); }
        if (!module_image.empty()) {
            auto status = lm::gpu_api().cuModuleLoadData(&module, module_image.data());
            if (status == CUDA_ERROR_INVALID_PTX || status == CUDA_ERROR_INVALID_IMAGE || status == CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
                module = nullptr; module_image.clear();
            } else cuda_check(status);
        }
        if (!module) {
            nvrtcProgram program = nullptr;
            nvrtc_check(lm::gpu_api().nvrtcCreateProgram(&program, lm_cuda_source, "radbruter.cu", 0, nullptr, nullptr));
            struct ReleaseProgram {
                nvrtcProgram &program;
                ~ReleaseProgram() { lm::gpu_api().nvrtcDestroyProgram(&program); }
            } release{program};
            auto status = lm::gpu_api().nvrtcCompileProgram(program, int(options.size()), options.data());
            if (status != NVRTC_SUCCESS) {
                size_t size;
                lm::gpu_api().nvrtcGetProgramLogSize(program, &size);
                std::string log(size, '\0');
                lm::gpu_api().nvrtcGetProgramLog(program, log.data());
                throw std::runtime_error("CUDA kernel compilation failed: " + log);
            }
            size_t size;
            nvrtc_check(lm::gpu_api().nvrtcGetPTXSize(program, &size));
            module_image.resize(size);
            nvrtc_check(lm::gpu_api().nvrtcGetPTX(program, module_image.data()));
            cuda_check(lm::gpu_api().cuModuleLoadData(&module, module_image.data()));
            if (!kernel_cache.empty()) try {
                auto writer = lock_cache(kernel_cache);
                if (writer) save_cache(kernel_cache, Bytes(module_image.begin(), module_image.end()));
            } catch (const std::bad_alloc &) { throw; }
            catch (const std::exception &) { /* A read-only cache never prevents CUDA execution. */ }
        }
        cuda_check(lm::gpu_api().cuModuleGetFunction(&copy_buffer_kernel, module, "copy_buffer"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fill_buffer_kernel, module, "fill_buffer"));
        cuda_check(lm::gpu_api().cuFuncLoad(copy_buffer_kernel));
        cuda_check(lm::gpu_api().cuFuncLoad(fill_buffer_kernel));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&gather, module, "gather_light"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_rows_kernel, module, "fitting_rows"));
        const char *row_names[]{"fitting_rows_native", "fitting_rows_native_memo", "fitting_rows_qrad", "fitting_rows_qrad_memo"};
        for (unsigned i = 0; i < 4; ++i) {
            cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_specialized_rows[i], module, row_names[i]));
            cuda_check(lm::gpu_api().cuFuncLoad(fit_specialized_rows[i]));
        }
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_reduce_kernel, module, "fitting_reduce"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_reduce_colors_kernel, module, "fitting_reduce_colors"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_activity_kernel, module, "build_fitting_activity"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_reduce_sparse_kernel, module, "fitting_reduce_sparse"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_sparse_rows[0], module, "fitting_rows_native_sparse"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_sparse_rows[1], module, "fitting_rows_native_sparse_memo"));
        for (auto kernel : {fit_activity_kernel, fit_reduce_sparse_kernel, fit_sparse_rows[0], fit_sparse_rows[1]})
            cuda_check(lm::gpu_api().cuFuncLoad(kernel));
        cuda_check(lm::gpu_api().cuFuncLoad(fit_reduce_colors_kernel));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_finish_kernel, module, "fitting_finish"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_initialize_solver, module, "initialize_fitting_solver"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_advance_solver, module, "advance_fitting_solver"));
        cuda_check(lm::gpu_api().cuFuncLoad(fit_initialize_solver));
        cuda_check(lm::gpu_api().cuFuncLoad(fit_advance_solver));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_nnls_gram, module, "fitting_nnls_gram"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_nnls_gram_warp, module, "fitting_nnls_gram_warp"));
        cuda_check(lm::gpu_api().cuFuncLoad(fit_nnls_gram_warp));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_nnls_solve, module, "fitting_nnls_solve"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_nnls_weights, module, "fitting_nnls_weights"));
        for (auto kernel : {fit_nnls_gram, fit_nnls_solve, fit_nnls_weights}) cuda_check(lm::gpu_api().cuFuncLoad(kernel));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&fit_nnls_prepare, module, "fitting_nnls_prepare"));
        cuda_check(lm::gpu_api().cuFuncLoad(fit_nnls_prepare));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_texlights_kernel, module, "convert_qrad_texlights"));
        cuda_check(lm::gpu_api().cuFuncLoad(qrad_texlights_kernel));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&encoding_jitter_kernel, module, "prepare_encoding_jitter"));
        cuda_check(lm::gpu_api().cuFuncLoad(encoding_jitter_kernel));
        for (auto kernel : {fit_rows_kernel, fit_reduce_kernel, fit_finish_kernel})
            cuda_check(lm::gpu_api().cuFuncLoad(kernel));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_initialize, module, "initialize_qrad_bounces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_collect, module, "collect_qrad_bounce"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_gather, module, "gather_native"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&modern_native_gather, module, "gather_modern_native_channels"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_initialize, module, "initialize_native_bounces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_collect, module, "collect_native_bounce"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_style_detect, module, "detect_native_style_changes"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_style_resolve, module, "resolve_native_styles"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_style_reset, module, "reset_native_style_changes"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&trace_kernel, module, "trace_rays"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&interpolate_kernel, module, "interpolate_light"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&encode_kernel, module, "encode_lightmaps"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_pvs_kernel, module, "decompress_direct_pvs"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_styles_kernel, module, "choose_direct_styles"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_light_kernel, module, "calculate_direct_light"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_replay_kernel, module, "replay_direct_light"));
        cuda_check(lm::gpu_api().cuFuncLoad(direct_replay_kernel));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_light_lists_kernel, module, "build_direct_light_lists"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_combine_kernel, module, "combine_direct_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_patches_kernel, module, "collect_direct_patches"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&direct_finish_kernel, module, "finish_direct_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&transfer_prepare_kernel, module, "prepare_qrad_transfer_rows"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&transfer_visibility_kernel, module, "build_qrad_visibility"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&transfer_count_kernel, module, "count_qrad_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&transfer_prefix_kernel, module, "prefix_qrad_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&transfer_write_kernel, module, "write_qrad_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&transfer_swap_kernel, module, "swap_qrad_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_visibility_kernel, module, "build_zhlt_visibility"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_count_kernel, module, "count_zhlt_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_write_kernel, module, "write_zhlt_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_swap_kernel, module, "swap_zhlt_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_compress_kernel, module, "compress_zhlt_indices"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_pack_weights_kernel, module, "pack_zhlt_transfer_weights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_pack_indices_kernel, module, "pack_zhlt_transfer_indices"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_trace_kernel, module, "trace_native_rays"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_geometry_kernel, module, "calculate_native_geometry"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_tile_kernel, module, "build_native_transfer_tile"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_tile_count_kernel, module, "count_native_transfer_tile"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_tile_compact_kernel, module, "compact_native_transfer_tile"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_transfer_encode_kernel, module, "encode_native_transfers"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_face_bounds_kernel, module, "zhlt_face_patch_bounds"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_face_light_kernel, module, "finish_zhlt_facelights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_wide_faces_kernel, module, "evaluate_zhlt_wide_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_direct_pairs_kernel, module, "evaluate_native_direct_pairs"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_direct_accumulate_kernel, module, "accumulate_native_direct"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&modern_direct_initialize_kernel, module, "initialize_modern_direct"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&modern_direct_accumulate_kernel, module, "accumulate_modern_direct_pairs"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&modern_sky_rays_kernel, module, "evaluate_vhlt_sky_rays"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_sky_accumulate_kernel, module, "accumulate_vhlt_sky_rays"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_direct_finish_kernel, module, "finish_native_direct"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_direct_count_kernel, module, "count_native_direct"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_direct_compact_kernel, module, "compact_native_direct"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_direct_pack_kernel, module, "pack_vhlt_direct_rows"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_direct_weights_kernel, module, "build_zhlt_direct_weights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_direct_replay_kernel, module, "replay_zhlt_direct_weights_4"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_direct_replay_wide_kernel, module, "replay_zhlt_direct_weights_64"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_direct_small_accumulate, module, "accumulate_zhlt_direct_small"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_direct_small_finish, module, "finish_zhlt_direct_small"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_interpolation_kernel, module, "calculate_native_interpolation"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_interpolation_kernel, module, "calculate_zhlt_interpolation"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_interpolation_plan_build_kernel, module, "build_zhlt_interpolation_plans"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_interpolation_plan_replay_kernel, module, "replay_zhlt_interpolation_plans"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_triangulation_count_kernel, module, "count_zhlt_triangulations"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_triangulation_prefix_kernel, module, "prefix_zhlt_triangulations"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_triangulation_build_kernel, module, "build_zhlt_triangulations"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_layout_styles_kernel, module, "merge_zhlt_lightmap_styles"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_layout_prefix_kernel, module, "prefix_zhlt_lightmap_layout"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_layout_maximum_kernel, module, "maximum_vhlt_layout"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_layout_select_kernel, module, "select_vhlt_layout"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_pvs_kernel, module, "decompress_vhlt_pvs"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_leaf_kernel, module, "classify_vhlt_leaves"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_neighbors_kernel,module,"prepare_vhlt_trian_neighbors"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_smoothing_kernel,module,"pack_vhlt_trian_smoothing"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_walls_kernel,module,"build_vhlt_trian_walls"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_face_prefix_kernel,module,"prefix_vhlt_trian_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_locals_kernel,module,"build_vhlt_trian_locals"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_local_prefix_kernel,module,"prefix_vhlt_trian_locals"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_trian_used_kernel,module,"collect_vhlt_trian_used"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_geometry_kernel, module, "build_qrad_patch_geometry"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_geometry_prefix_kernel, module, "prefix_qrad_patch_geometry"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_geometry_edges_kernel, module, "pair_qrad_edges"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_sample_mapping_kernel, module, "prepare_qrad_sample_mappings"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_sample_prefix_kernel, module, "prefix_qrad_sample_mappings"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_sample_points_kernel, module, "place_qrad_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_sample_queries_kernel, module, "build_qrad_sample_queries"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_create_lights_kernel, module, "create_qrad_lights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&qrad_plan_kernel, module, "build_qrad_interpolation_plans"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_initialize_kernel, module, "initialize_native_sky"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_edge_prefix_kernel, module, "prefix_native_sky_edges"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_split_edges_kernel, module, "split_native_sky_edges"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_split_triangles_kernel, module, "split_native_sky_triangles"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_measure_kernel, module, "measure_native_sky"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_weight_prefix_kernel, module, "prefix_native_sky_weights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_scatter_kernel, module, "scatter_native_sky_incidence"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&sky_finish_kernel, module, "finish_native_sky"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&copy_extent_kernel, module, "prepare_native_copy_extents"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&copy_sample_kernel, module, "find_native_copy_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&copy_apply_kernel, module, "apply_native_copy_light"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_create_lights_kernel, module, "create_native_lights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&zhlt_texlights_kernel, module, "convert_zhlt_texlights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_light_prefix_kernel, module, "prefix_native_lights"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_sun_kernel, module, "finish_native_sun_normals"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_reflect_palette_kernel, module, "prepare_native_reflectivity"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_reflect_sum_kernel, module, "sum_native_reflectivity"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_filter_prepare_kernel, module, "prepare_native_filter"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_filter_accumulate_kernel, module, "accumulate_native_filter"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_feedback_kernel, module, "collect_native_feedback"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_filter_prepare_batch_kernel, module, "prepare_vhlt_filter_batch"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_filter_accumulate_batch_kernel, module, "accumulate_vhlt_filter_batch"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_feedback_batch_kernel, module, "collect_vhlt_feedback_batch"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_finish_prepare_kernel, module, "prepare_native_finish"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_finish_inherit_kernel, module, "inherit_vhlt_finish_discard"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_finish_prepare_batch_kernel, module, "prepare_add_vhlt_finish_batches"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_finish_maximum_batch_kernel, module, "maximum_vhlt_finish_batches"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_finish_patch_batch_kernel, module, "choose_vhlt_finish_batch_patches"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_finish_face_batch_kernel, module, "choose_vhlt_finish_batch_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_finish_add_kernel, module, "add_native_finish_light"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_finish_maximum_kernel, module, "maximum_native_finish_light"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_finish_patch_kernel, module, "choose_native_finish_patch"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_finish_face_kernel, module, "choose_native_finish_face"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_compose_kernel, module, "compose_native_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_sample_mapping_kernel, module, "prepare_vhlt_sample_mappings"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_cache_coordinate_kernel, module, "build_vhlt_cache_coordinates"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_coordinate_batch_kernel, module, "build_vhlt_coordinate_batches"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_patch_build_kernel, module, "build_vhlt_patch_face"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_patch_finish_kernel, module, "finish_vhlt_patch_geometry"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_patch_winding_kernel, module, "prepare_vhlt_patch_winding"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_model_winding_kernel, module, "prepare_vhlt_model_windings"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_patch_batch_build_kernel, module, "build_vhlt_patch_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_patch_batch_finish_kernel, module, "finish_vhlt_patch_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_patch_area_prefix_kernel, module, "accumulate_vhlt_patch_areas"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_position_prepare_kernel, module, "prepare_vhlt_position_map"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_position_grid_kernel, module, "calculate_vhlt_positions"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_position_prepare_batch_kernel, module, "prepare_vhlt_position_maps"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_position_grid_batch_kernel, module, "calculate_vhlt_position_maps"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_fragment_pack_kernel, module, "pack_vhlt_fragment_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_fragment_place_kernel, module, "place_vhlt_fragment_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_fragment_evaluate_kernel, module, "evaluate_vhlt_fragment_positions"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_cache_geometry_kernel, module, "finalize_vhlt_cache_geometry"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_parameter_kernel, module, "convert_vhlt_parameters"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&native_math_mode_kernel, module, "set_native_math_mode"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_texlight_kernel, module, "select_vhlt_texlight"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_opaque_prepare_kernel, module, "prepare_vhlt_opaque_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_opaque_merge_kernel, module, "merge_vhlt_opaque_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_opaque_edge_kernel, module, "finish_vhlt_opaque_edges"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_opaque_bounds_kernel, module, "expand_vhlt_opaque_bounds"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_back_position_kernel, module, "calculate_vhlt_back_positions"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_sample_propagation_kernel, module, "propagate_vhlt_samples"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_smooth_face_kernel, module, "prepare_vhlt_smooth_faces"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_smooth_edge_kernel, module, "prepare_vhlt_smooth_edges"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_vertex_normal_kernel, module, "build_vhlt_vertex_normals"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_smooth_final_kernel, module, "finalize_vhlt_smooth_edges"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_normal_scene_kernel, module, "pack_vhlt_normal_scene"));
        cuda_check(lm::gpu_api().cuModuleGetFunction(&vhlt_normal_kernel, module, "calculate_vhlt_normals"));
        // Keep the module image alive and finish loading every kernel before
        // servicing requests, including tracing after gathering/interpolation.
        cuda_check(lm::gpu_api().cuFuncLoad(gather));
        cuda_check(lm::gpu_api().cuFuncLoad(qrad_initialize));
        cuda_check(lm::gpu_api().cuFuncLoad(qrad_collect));
        cuda_check(lm::gpu_api().cuFuncLoad(native_gather));
        cuda_check(lm::gpu_api().cuFuncLoad(native_initialize));
        cuda_check(lm::gpu_api().cuFuncLoad(native_collect));
        cuda_check(lm::gpu_api().cuFuncLoad(native_style_detect));
        cuda_check(lm::gpu_api().cuFuncLoad(native_style_resolve));
        cuda_check(lm::gpu_api().cuFuncLoad(native_style_reset));
        cuda_check(lm::gpu_api().cuFuncLoad(trace_kernel));
        cuda_check(lm::gpu_api().cuFuncLoad(interpolate_kernel));
        cuda_check(lm::gpu_api().cuFuncLoad(encode_kernel));
        for (auto kernel : {direct_pvs_kernel, direct_styles_kernel, direct_light_kernel, direct_light_lists_kernel,
                            direct_combine_kernel, direct_patches_kernel, direct_finish_kernel,
                            transfer_prepare_kernel, transfer_visibility_kernel, transfer_count_kernel,
                            transfer_prefix_kernel, transfer_write_kernel, transfer_swap_kernel,
                            zhlt_visibility_kernel, zhlt_count_kernel, zhlt_write_kernel, zhlt_swap_kernel,
                            zhlt_compress_kernel, zhlt_pack_weights_kernel, zhlt_pack_indices_kernel,
                            native_trace_kernel, native_geometry_kernel, native_tile_kernel,
                            native_tile_count_kernel, native_tile_compact_kernel, native_transfer_encode_kernel,
                            native_direct_pairs_kernel, native_direct_accumulate_kernel, native_direct_finish_kernel,
                            modern_direct_initialize_kernel, modern_direct_accumulate_kernel, modern_sky_rays_kernel,
                            vhlt_sky_accumulate_kernel,
                            native_direct_count_kernel, native_direct_compact_kernel,
                            vhlt_direct_pack_kernel,
                            zhlt_direct_weights_kernel, zhlt_direct_replay_kernel, zhlt_direct_replay_wide_kernel,
                            zhlt_direct_small_accumulate, zhlt_direct_small_finish,
                            native_interpolation_kernel, zhlt_interpolation_kernel,
                            zhlt_interpolation_plan_build_kernel, zhlt_interpolation_plan_replay_kernel,
                            zhlt_triangulation_count_kernel, zhlt_triangulation_prefix_kernel, zhlt_triangulation_build_kernel,
                            zhlt_layout_styles_kernel, zhlt_layout_prefix_kernel,
                            vhlt_layout_maximum_kernel, vhlt_layout_select_kernel,
                            vhlt_pvs_kernel, vhlt_leaf_kernel,
                            vhlt_trian_neighbors_kernel,vhlt_trian_smoothing_kernel,vhlt_trian_walls_kernel,vhlt_trian_face_prefix_kernel,
                            vhlt_trian_locals_kernel,vhlt_trian_local_prefix_kernel,vhlt_trian_used_kernel,
                            qrad_geometry_kernel, qrad_geometry_prefix_kernel, qrad_geometry_edges_kernel,
                            qrad_sample_mapping_kernel, qrad_sample_prefix_kernel, qrad_sample_points_kernel, qrad_sample_queries_kernel,
                            qrad_create_lights_kernel, qrad_plan_kernel, sky_initialize_kernel, sky_edge_prefix_kernel,
                            sky_split_edges_kernel, sky_split_triangles_kernel, sky_measure_kernel, sky_weight_prefix_kernel,
                            sky_scatter_kernel, sky_finish_kernel, copy_extent_kernel, copy_sample_kernel, copy_apply_kernel,
                            native_create_lights_kernel, native_light_prefix_kernel, native_sun_kernel, zhlt_texlights_kernel,
                            native_reflect_palette_kernel, native_reflect_sum_kernel})
            cuda_check(lm::gpu_api().cuFuncLoad(kernel));
        cuda_check(lm::gpu_api().cuCtxSynchronize());
    }
    ~GPU() {
        if (stream)
            lm::gpu_api().cuStreamDestroy(stream);
        if (module)
            lm::gpu_api().cuModuleUnload(module);
        // The primary member releases the context after all DeviceBuffers destruct.
    }
    #include "gpu_fit_solver.h"
    #include "gpu_recovery_math.h"
    #include "gpu_fit_nnls.h"
    void convert_qrad_texlights(const std::vector<LMZhltTexlightInput> &input, std::vector<float> &result) {
        DeviceBuffer source, output;
        unsigned count = lm::checked_cast<unsigned>(input.size());
        source.upload(input.data(), input.size() * sizeof(input[0]), stream, device);
        result.resize(input.size() * 3); output.reserve(result.size() * sizeof(float));
        void *args[]{&source.ptr, &count, &output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_texlights_kernel, (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
        output.download(result.data(), result.size() * sizeof(float), stream);
    }
    void fitting_session(int fd, uint64_t id, LMFitConfig config) {
        const unsigned rows = config.rows, parameters = config.parameters;
        if (!id || !rows || rows > (1u << 24) || !parameters || parameters > 1024 ||
            config.interval > 1 || config.cauchy > 1 || config.qrad > 1 || config.reserved ||
            !std::isfinite(config.width) || config.width <= 0 ||
            !std::isfinite(config.margin) || !std::isfinite(config.preclip) || !std::isfinite(config.postclip) ||
            !std::isfinite(config.minimum) || config.minimum < 0 || config.minimum > 255 || !std::isfinite(config.rounding))
            throw std::runtime_error("Invalid CUDA fitting dimensions or settings");
        for (unsigned c = 0; c < 3; ++c)
            if (!std::isfinite(config.scale[c]) || config.scale[c] < 0 || !std::isfinite(config.gamma[c]) || config.gamma[c] <= 0)
                throw std::runtime_error("Invalid CUDA fitting encoder");
        const bool reused = fit_model && fit_model->id == id && fit_model->rows == rows && fit_model->parameters == parameters;
        GpuReply ready; ready.status = reused ? 0 : 1;
        write_all(fd, &ready, sizeof ready);
        if (!reused) {
            fit_model.reset();
            GpuMemoryStage stage("fitting model");
            require_gpu_memory(lm::size_mul(uint64_t(rows) * (14ull + 3ull * parameters), sizeof(double)));
            auto model = std::make_unique<FitDeviceModel>();
            model->id = id; model->rows = rows; model->parameters = parameters;
            auto receive = [&](DeviceBuffer &buffer, size_t count) {
                std::vector<double> data(count);
                read_all(fd, data.data(), data.size() * sizeof(double));
                buffer.upload(data.data(), data.size() * sizeof(double), stream, device);
            };
            receive(model->base, size_t(rows) * 3); receive(model->target, size_t(rows) * 3);
            receive(model->floor, rows);
            for (auto &matrix : model->matrix) receive(matrix, size_t(rows) * parameters);
            model->losses.reserve(size_t(rows) * 4 * 8); model->gradient.reserve(size_t(rows) * 3 * 8);
            fit_model = std::move(model);
        }
        auto &model = *fit_model;
        unsigned components = parameters * 3 + 1, blocks = std::min(64u, (rows + 255) / 256);
        model.partial.reserve(size_t(components) * blocks * 8); model.output.reserve(size_t(components) * 8);
        std::vector<double> x(parameters * 3), result(components);
        for (;;) {
            unsigned command = 0; read_all(fd, &command, sizeof command);
            if (!command) {
                cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
                GpuReply done; write_all(fd, &done, sizeof done); return;
            }
            if (command == 2 || command == 3) { solve_fitting(fd, model, config, blocks, components, command == 3); continue; }
            if (command != 1) throw std::runtime_error("Invalid CUDA fitting command");
            read_all(fd, x.data(), x.size() * 8);
            const auto start = Clock::now();
            model.x.upload(x.data(), x.size() * 8, stream, device); model.errors.initialize(4, stream, 0);
            CUdeviceptr solver_state = 0;
            CUdeviceptr memo = 0;
            void *evaluate[] = {&model.base.ptr, &model.target.ptr, &model.floor.ptr,
                &model.matrix[0].ptr, &model.matrix[1].ptr, &model.matrix[2].ptr, &model.x.ptr, &config,
                &model.losses.ptr, &model.gradient.ptr, &model.errors.ptr, &solver_state, &memo};
            cuda_check(lm::gpu_api().cuLaunchKernel(fit_rows_kernel, (rows + 255) / 256, 1, 1, 256, 1, 1, 0, stream, evaluate, nullptr));
            void *reduce[] = {&model.losses.ptr, &model.gradient.ptr, &model.matrix[0].ptr,
                &model.matrix[1].ptr, &model.matrix[2].ptr, &config.rows, &model.partial.ptr, &solver_state};
            cuda_check(lm::gpu_api().cuLaunchKernel(fit_reduce_kernel, blocks, components, 1, 256, 1, 1, 0, stream, reduce, nullptr));
            void *finish[] = {&model.partial.ptr, &blocks, &components, &config.rows, &model.output.ptr, &solver_state};
            cuda_check(lm::gpu_api().cuLaunchKernel(fit_finish_kernel, (components + 127) / 128, 1, 1, 128, 1, 1, 0, stream, finish, nullptr));
            model.errors.stage(4, stream); model.output.stage(result.size() * 8, stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            unsigned error = 0; model.errors.read(&error, 4); model.output.read(result.data(), result.size() * 8);
            if (error || !std::all_of(result.begin(), result.end(), [](double v) { return std::isfinite(v); }))
                throw std::runtime_error("CUDA fitting produced non-finite loss or gradient");
            GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            write_all(fd, &reply, sizeof reply); write_all(fd, result.data(), result.size() * 8);
        }
    }
    void native_trace(const LMNativeShadowScene &scene, LMNativeTraceConfig config,
                       const std::vector<LMTraceRay> &rays, std::vector<LMNativeTraceResult> &result) {
        DeviceBuffer nodes, opaque_nodes, faces, models, edges, canvas, queries, output, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(nodes, scene.nodes); upload(opaque_nodes, scene.opaque_nodes); upload(faces, scene.faces);
        upload(models, scene.models); upload(edges, scene.edges); upload(canvas, scene.canvas);
        StudioBuffers studio_buffers;
        auto studio = studio_buffers.upload(scene, stream, device, canvas.ptr);
        upload(queries, rays);
        result.resize(rays.size());
        output.reserve(result.size() * sizeof(result[0]));
        errors.initialize(4, stream, 0);
        unsigned count = lm::checked_cast<unsigned>(rays.size());
        void *args[] = {&nodes.ptr, &opaque_nodes.ptr, &faces.ptr, &models.ptr, &edges.ptr,
            &canvas.ptr, &config, &studio, &queries.ptr, &count, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_trace_kernel, (count + 63) / 64, 1, 1,
                                               64, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0;
        errors.download(&error, 4, stream);
        if (error) throw std::runtime_error("Native CUDA tracing failed (" + std::to_string(error) + ")");
        output.download(result.data(), result.size() * sizeof(result[0]), stream);
    }
    void native_geometry(const LMNativeGeometryBatch &batch, std::vector<LMNativeGeometryResult> &result) {
        DeviceBuffer bsp, contents, models, opaque_nodes, faces, edges, canvas, patches, vertices;
        DeviceBuffer sky_offsets, sky_normals, sky_weights, queries, output, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(bsp, batch.bsp); upload(contents, batch.contents); upload(models, batch.shadow.models);
        upload(opaque_nodes, batch.shadow.opaque_nodes); upload(faces, batch.shadow.faces);
        upload(edges, batch.shadow.edges); upload(canvas, batch.shadow.canvas);
        upload(patches, batch.patches); upload(vertices, batch.vertices); upload(sky_offsets, batch.sky_offsets);
        upload(sky_normals, batch.sky_normals); upload(sky_weights, batch.sky_weights); upload(queries, batch.queries);
        unsigned count = lm::checked_cast<unsigned>(batch.queries.size());
        auto config = batch.config;
        result.resize(count);
        output.reserve(result.size() * sizeof(result[0])); errors.initialize(4, stream, 0);
        void *args[] = {&bsp.ptr, &contents.ptr, &models.ptr, &opaque_nodes.ptr, &faces.ptr, &edges.ptr,
            &canvas.ptr, &patches.ptr, &vertices.ptr, &sky_offsets.ptr, &sky_normals.ptr, &sky_weights.ptr,
            &config, &queries.ptr, &count, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_geometry_kernel, (count + 63) / 64, 1, 1,
                                               64, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0;
        errors.download(&error, 4, stream);
        if (error) throw std::runtime_error("Native CUDA geometry failed (" + std::to_string(error) + ")");
        output.download(result.data(), result.size() * sizeof(result[0]), stream);
    }
    bool zhlt_samples(LMZhltSampleBatch &batch) {
        std::string key;
        if (batch.config.cache) {
            key = lm::zhlt_samples_key(batch);
            if (key == zhlt_samples_cache_key) {
                lm::copy_zhlt_sample_results(zhlt_cached_samples, batch); return true;
            }
        }
        auto function = [&](const char *name) {
            CUfunction result = nullptr; cuda_check(lm::gpu_api().cuModuleGetFunction(&result, module, name)); return result;
        };
        auto mapping_kernel = function("prepare_zhlt_sample_mappings"), prefix_kernel = function("prefix_zhlt_sample_mappings");
        auto centers_kernel = function("prepare_zhlt_sample_centers");
        auto points_kernel = function("place_zhlt_sample_points"), queries_kernel = function("prepare_zhlt_sample_queries");
        DeviceBuffer faces, edges, shared, bsp, trace, contents, opaque, opaque_vertices;
        DeviceBuffer leaf_offsets, vis, pvs;
        DeviceBuffer mappings, points, owners, leaves, centers, flags, queries, totals, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        auto launch = [&](CUfunction kernel, unsigned count, void **args) {
            if (count) cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (count + 31) / 32, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
        };
        auto &c = batch.config;
        upload(faces, batch.faces); upload(edges, batch.edges); upload(shared, batch.shared);
        upload(bsp, batch.bsp); upload(trace, batch.trace); upload(contents, batch.contents);
        upload(opaque, batch.opaque); upload(opaque_vertices, batch.opaque_vertices);
        upload(leaf_offsets, batch.leaf_offsets); upload(vis, batch.vis);
        mappings.reserve(size_t(c.faces) * sizeof(LMZhltSampleMapping)); totals.reserve(8); errors.initialize(4, stream, 0);
        auto check = [&](const char *stage) {
            unsigned error = 0; errors.download(&error, 4, stream);
            if (error) throw std::runtime_error(std::string("ZHLT CUDA sample ") + stage + " failed (" + std::to_string(error) + ")");
        };
        batch.pvs.resize(size_t(c.leaves) * ((c.leaves + 7) / 8)); pvs.reserve(batch.pvs.size());
        void *pvs_args[] = {&leaf_offsets.ptr, &vis.ptr, &c.leaves, &c.world_leaves, &c.visbytes, &pvs.ptr, &errors.ptr};
        launch(direct_pvs_kernel, c.leaves, pvs_args); check("PVS decoding");
        pvs.download(batch.pvs.data(), batch.pvs.size(), stream);
        void *prepare[] = {&faces.ptr, &edges.ptr, &c, &mappings.ptr, &errors.ptr};
        launch(mapping_kernel, c.faces, prepare); check("mapping");
        void *prefix[] = {&mappings.ptr, &c.faces, &totals.ptr, &errors.ptr};
        launch(prefix_kernel, 1, prefix); check("count");
        unsigned counts[2]{}; totals.download(counts, 8, stream);
        points.reserve(size_t(counts[0]) * 3 * 4); owners.reserve(size_t(counts[0]) * 4);
        leaves.reserve(size_t(counts[0]) * 4); centers.reserve(size_t(c.faces) * sizeof(LMZhltSampleCenter));
        flags.reserve(size_t(counts[0]) * 4);
        void *center_args[] = {&faces.ptr, &mappings.ptr, &bsp.ptr, &contents.ptr, &c, &centers.ptr, &owners.ptr, &errors.ptr};
        launch(centers_kernel, c.faces, center_args);
        void *place[] = {&faces.ptr, &mappings.ptr, &bsp.ptr, &contents.ptr, &trace.ptr, &opaque.ptr, &opaque_vertices.ptr,
            &c, &centers.ptr, &counts[0], &points.ptr, &owners.ptr, &leaves.ptr, &flags.ptr, &errors.ptr};
        launch(points_kernel, counts[0], place); check("placement");
        batch.mappings.resize(c.faces); batch.points.resize(size_t(counts[0]) * 3);
        batch.owners.resize(counts[0]); batch.leaves.resize(counts[0]); batch.queries.resize(counts[1]);
        auto download = [&](DeviceBuffer &buffer, auto &values) { buffer.download(values.data(), values.size() * sizeof(values[0]), stream); };
        download(mappings, batch.mappings); download(points, batch.points); download(owners, batch.owners); download(leaves, batch.leaves);
        constexpr unsigned capacity = 65536;
        queries.reserve(size_t(std::min(capacity, counts[1])) * sizeof(LMZhltSampleQuery));
        for (unsigned first = 0; first < counts[1]; first += capacity) {
            unsigned count = std::min(capacity, counts[1] - first);
            void *args[] = {&faces.ptr, &mappings.ptr, &edges.ptr, &shared.ptr, &points.ptr, &owners.ptr, &leaves.ptr,
                &c, &first, &count, &queries.ptr};
            launch(queries_kernel, count, args);
            queries.download(batch.queries.data() + first, size_t(count) * sizeof(LMZhltSampleQuery), stream);
        }
        if (batch.config.cache) {
            uint64_t bytes = 0;
            lm_zhlt_sample_outputs(batch, [&](const auto &v) { bytes = lm::size_add(bytes, lm::size_mul(v.size(), sizeof(v[0]))); });
            if (bytes <= std::min<uint64_t>(256u << 20, lm::available_resources().second / 32)) {
                LMZhltSampleBatch cached; lm::copy_zhlt_sample_results(batch, cached);
                zhlt_cached_samples = std::move(cached); zhlt_samples_cache_key = std::move(key);
            }
        }
        return false;
    }
    bool zhlt_geometry(LMZhltGeometryBatch &batch) {
        std::string key;
        if (batch.config.cache) {
            key = lm::zhlt_geometry_key(batch);
            if (key == zhlt_geometry_cache_key) {
                lm::copy_zhlt_geometry_results(zhlt_cached_geometry, batch); return true;
            }
        }
        auto function = [&](const char *name) {
            CUfunction result = nullptr;
            cuda_check(lm::gpu_api().cuModuleGetFunction(&result, module, name));
            return result;
        };
        auto prepare_models = function("prepare_zhlt_geometry_models");
        auto prepare_faces = function("prepare_zhlt_geometry_faces");
        auto subdivide = function("subdivide_zhlt_geometry");
        auto prefix = function("prefix_zhlt_geometry");
        auto pack = function("pack_zhlt_face_windings");
        auto sort = function("sort_zhlt_geometry");
        auto collect = function("collect_zhlt_geometry_status");
        auto pair = function("pair_zhlt_geometry_edges");
        DeviceBuffer models, faces, edges, nodes, contents, face_order, model_results, face_results, windings;
        DeviceBuffer edge_offsets, occurrences, edge_results;
        DeviceBuffer ids, status, totals, patches, vertices, winding_vertices, patch_order, heads, next;
        DeviceBuffer stacks{false}, distances{false}, temporary{false};
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        auto launch = [&](CUfunction kernel, unsigned count, void **args) {
            if (count) cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (count + 31) / 32, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
        };
        auto &c = batch.config;
        upload(models, batch.models); upload(faces, batch.faces); upload(edges, batch.edges);
        upload(nodes, batch.nodes); upload(contents, batch.contents); upload(face_order, batch.face_order);
        upload(edge_offsets, batch.edge_offsets); upload(occurrences, batch.occurrences);
        model_results.reserve(size_t(c.models) * sizeof(LMZhltGeometryModelResult));
        face_results.reserve(size_t(c.faces) * sizeof(LMZhltGeometryFaceResult));
        windings.reserve(size_t(c.faces) * sizeof(LMWinding128));
        void *model_args[] = {&models.ptr, &c.models, &model_results.ptr};
        launch(prepare_models, c.models, model_args);
        void *face_args[] = {&faces.ptr, &edges.ptr, &model_results.ptr, &nodes.ptr, &contents.ptr, &c, &face_results.ptr, &windings.ptr};
        launch(prepare_faces, c.faces, face_args);
        edge_results.reserve(size_t(c.edge_ids) * sizeof(LMZhltGeometryEdgeResult));
        void *pair_args[] = {&faces.ptr, &face_results.ptr, &edge_offsets.ptr, &occurrences.ptr, &c, &edge_results.ptr};
        launch(pair, c.edge_ids, pair_args);
        batch.face_results.resize(c.faces);
        face_results.download(batch.face_results.data(), batch.face_results.size() * sizeof(batch.face_results[0]), stream);
        std::vector<unsigned> active;
        for (unsigned id : batch.face_order) {
            if (batch.face_results[id].status) throw std::runtime_error("ZHLT CUDA face preparation failed at face " + std::to_string(id));
            if (batch.face_results[id].patches) active.push_back(id);
        }
        auto run_subdivision = [&](unsigned generate) {
            GpuMemoryStage memory_stage("ZHLT subdivision workspace");
            size_t available = 0, total = 0; cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
            uint64_t budget = std::min<uint64_t>(1ull << 30, available ? lm::size_add(available, stacks.capacity) / 8 : 256u << 20);
            unsigned tile_limit = available ? 4096 : 128;
            auto remaining = active;
            for (unsigned capacity = 64; !remaining.empty(); capacity *= 2) {
                if (capacity > 16384) throw std::runtime_error("ZHLT CUDA subdivision exceeded the native winding limit");
                size_t scratch_per_face = size_t(capacity) * 2 * sizeof(LMZhltStripFrame);
                unsigned tile = unsigned(std::max<uint64_t>(1, std::min<uint64_t>(tile_limit, budget / scratch_per_face)));
                stacks.reserve(std::min<size_t>(remaining.size(), tile) * scratch_per_face);
                std::vector<unsigned> retry;
                for (size_t first = 0; first < remaining.size(); first += tile) {
                    unsigned count = unsigned(std::min<size_t>(tile, remaining.size() - first));
                    ids.upload(remaining.data() + first, size_t(count) * 4, stream, device); status.reserve(size_t(count) * 4);
                    void *args[] = {&faces.ptr, &model_results.ptr, &nodes.ptr, &contents.ptr, &c, &ids.ptr, &count, &capacity,
                        &generate, &stacks.ptr, &windings.ptr, &face_results.ptr, &patches.ptr, &vertices.ptr};
                    launch(subdivide, count, args);
                    void *collect_args[] = {&ids.ptr, &count, &face_results.ptr, &status.ptr};
                    launch(collect, count, collect_args);
                    std::vector<unsigned> errors(count); status.download(errors.data(), size_t(count) * 4, stream);
                    for (unsigned i = 0; i < count; ++i) {
                        unsigned id = remaining[first + i];
                        if (errors[i] & ~4u) throw std::runtime_error("ZHLT CUDA subdivision failed at face " +
                            std::to_string(id) + " (" + std::to_string(errors[i]) + ")");
                        if (errors[i]) retry.push_back(id);
                    }
                }
                remaining = std::move(retry);
            }
        };
        run_subdivision(0);
        totals.reserve(sizeof batch.totals);
        void *prefix_args[] = {&face_order.ptr, &c, &face_results.ptr, &totals.ptr};
        launch(prefix, 1, prefix_args);
        totals.download(&batch.totals, sizeof batch.totals, stream);
        if (batch.totals.status) throw std::runtime_error("ZHLT CUDA geometry exceeds native patch or vertex limits");
        auto &t = batch.totals;
        patches.reserve(size_t(t.patches) * sizeof(LMZhltGeometryPatch)); vertices.reserve(size_t(t.points) * 3 * 4);
        winding_vertices.reserve(size_t(t.winding_points) * 3 * 4);
        run_subdivision(1);
        void *pack_args[] = {&windings.ptr, &face_results.ptr, &c.faces, &winding_vertices.ptr};
        launch(pack, c.faces, pack_args);
        patch_order.reserve(size_t(t.patches) * 4); next.reserve(size_t(t.patches) * 4); heads.reserve(size_t(c.faces) * 4);
        distances.reserve(size_t(t.patches) * sizeof(LMZhltDistance)); temporary.reserve(size_t(t.patches) * sizeof(LMZhltDistance));
        void *sort_args[] = {&patches.ptr, &t.patches, &c.faces, &distances.ptr, &temporary.ptr,
            &patch_order.ptr, &heads.ptr, &next.ptr};
        launch(sort, 1, sort_args);
        batch.model_results.resize(c.models); batch.edge_results.resize(c.edge_ids); batch.patches.resize(t.patches);
        batch.vertices.resize(size_t(t.points) * 3); batch.winding_vertices.resize(size_t(t.winding_points) * 3);
        batch.patch_order.resize(t.patches); batch.face_heads.resize(c.faces); batch.next.resize(t.patches);
        auto download = [&](DeviceBuffer &buffer, auto &values) {
            buffer.download(values.data(), values.size() * sizeof(values[0]), stream);
        };
        download(model_results, batch.model_results); download(face_results, batch.face_results);
        download(edge_results, batch.edge_results);
        download(patches, batch.patches); download(vertices, batch.vertices); download(winding_vertices, batch.winding_vertices);
        download(patch_order, batch.patch_order); download(heads, batch.face_heads); download(next, batch.next);
        if (batch.config.cache) {
            uint64_t bytes = 0;
            lm_zhlt_geometry_outputs(batch, [&](const auto &v) { bytes = lm::size_add(bytes, lm::size_mul(v.size(), sizeof(v[0]))); });
            if (bytes <= std::min<uint64_t>(256u << 20, lm::available_resources().second / 32)) {
                LMZhltGeometryBatch cached; lm::copy_zhlt_geometry_results(batch, cached);
                zhlt_cached_geometry = std::move(cached); zhlt_geometry_cache_key = std::move(key);
            }
        }
        return false;
    }
    void native_filter_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "filter"))
            throw std::runtime_error("Injected VHLT CUDA sample filter failure");
#endif
        LMNativeFilterBatch batch;
        auto &c = batch.config;
        read_all(fd, &c, sizeof c);
        uint64_t points = uint64_t(c.grid_width) * c.grid_height;
        uint64_t components = points * c.styles * 3;
        uint64_t diameter = 2ull * c.side + 1, window = diameter * diameter;
        if (frame.rows != c.samples || frame.entries != components || !points || points > (1u << 26) ||
            !c.grid_width || !c.grid_height || !c.sample_width || !c.samples || c.samples > (1u << 20) ||
            c.samples % c.sample_width || !c.styles || c.styles > 64 || !c.density || c.density > 64 ||
            c.side > 32767 || c.offset < c.side || c.bleedfix > 1 || c.drawnudge > 1 ||
            !std::isfinite(c.blur) || c.blur < 0 || !std::isfinite(c.epsilon) || c.epsilon <= 0 ||
            uint64_t(c.sample_width - 1) * c.density + c.offset + c.side >= c.grid_width ||
            uint64_t(c.samples / c.sample_width - 1) * c.density + c.offset + c.side >= c.grid_height)
            throw std::runtime_error("Invalid native CUDA sample filter input");
        auto output_components = uint64_t(c.samples) * c.styles * 3;
        auto weight_count = lm::size_mul(c.samples, window);
        auto light_bytes = lm::size_mul(components, sizeof(float));
        auto normal_bytes = lm::size_mul(points, 3 * sizeof(float));
        auto flag_bytes = lm::size_mul(points, sizeof(unsigned));
        auto output_bytes = lm::size_mul(output_components, sizeof(float));
        auto weight_bytes = lm::size_mul(weight_count, sizeof(float) + sizeof(unsigned));
        auto total_bytes = lm::size_mul(c.samples, sizeof(float));
        GpuMemoryStage memory_stage("VHLT sample filtering");
        require_gpu_memory(lm::size_add(lm::size_add(light_bytes, normal_bytes),
            lm::size_add(lm::size_add(flag_bytes, output_bytes), lm::size_add(weight_bytes, total_bytes))));
        batch.light.resize(size_t(components)); batch.normals.resize(size_t(points) * 3);
        batch.wallflags.resize(size_t(points)); batch.result.resize(size_t(output_components));
        read_all(fd, batch.light.data(), size_t(light_bytes));
        read_all(fd, batch.normals.data(), size_t(normal_bytes));
        read_all(fd, batch.wallflags.data(), size_t(flag_bytes));
        auto start = Clock::now();
        auto &light = vhlt_aux_input[0], &normals = vhlt_aux_input[1], &flags = vhlt_aux_input[2];
        auto &indices = vhlt_filter_indices, &weights = vhlt_filter_weights, &totals = vhlt_filter_totals;
        auto &result = vhlt_aux_output[0];
        light.upload(batch.light.data(), size_t(light_bytes), stream, device);
        normals.upload(batch.normals.data(), size_t(normal_bytes), stream, device);
        flags.upload(batch.wallflags.data(), size_t(flag_bytes), stream, device);
        indices.reserve(size_t(weight_bytes / 2)); weights.reserve(size_t(weight_bytes / 2));
        totals.reserve(size_t(total_bytes)); result.reserve(size_t(output_bytes));
        void *prepare[] = {&normals.ptr, &flags.ptr, &c, &indices.ptr, &weights.ptr, &totals.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_filter_prepare_kernel, (c.samples + 63) / 64,
            1, 1, 64, 1, 1, 0, stream, prepare, nullptr));
        void *accumulate[] = {&light.ptr, &c, &indices.ptr, &weights.ptr, &totals.ptr, &result.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_filter_accumulate_kernel, unsigned((output_components + 127) / 128),
            1, 1, 128, 1, 1, 0, stream, accumulate, nullptr));
        if (frame.magic == vhlt_filter_feedback_gpu_magic) {
            result.stage(size_t(output_bytes), stream);
            GpuHeader feedback{}; read_all(fd, &feedback, sizeof feedback);
            if (feedback.magic != native_feedback_gpu_magic || feedback.entries != output_components)
                throw std::runtime_error("Invalid combined VHLT filter/feedback frame");
            native_feedback_session(fd, feedback, &result);
            result.read(batch.result.data(), size_t(output_bytes));
        } else result.download(batch.result.data(), size_t(output_bytes), stream);
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply);
        write_all(fd, batch.result.data(), size_t(output_bytes));
    }
    void native_feedback_session(int fd, const GpuHeader &frame, DeviceBuffer *resident_light = nullptr) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "feedback"))
            throw std::runtime_error("Injected VHLT CUDA patch feedback failure");
#endif
        LMNativeFeedbackBatch batch;
        auto &c = batch.config;
        read_all(fd, &c, sizeof c);
        uint64_t components = uint64_t(c.samples) * c.styles * 3;
        if (frame.rows != c.patches || frame.entries != components || !c.patches || c.patches > (1u << 20) ||
            !c.vertices || c.vertices > (1u << 26) || !c.width || !c.samples || c.samples > (1u << 20) ||
            c.samples % c.width || !c.styles || c.styles > 64 || c.capacity < 16 || c.capacity > (1u << 20) ||
            !std::isfinite(c.epsilon) || c.epsilon <= 0)
            throw std::runtime_error("Invalid native CUDA patch feedback input");
        for (unsigned axis = 0; axis < 2; ++axis) {
            int64_t minimum = int64_t(c.texmins[axis]) * 16;
            uint64_t extent = axis ? c.samples / c.width : c.width;
            if (minimum < INT32_MIN || minimum + int64_t(extent - 1) * 16 > INT32_MAX)
                throw std::runtime_error("Invalid native CUDA patch feedback sample coordinates");
            for (float value : c.worldtotex[axis]) if (!std::isfinite(value))
                throw std::runtime_error("Invalid native CUDA patch feedback texture vector");
        }
        for (unsigned channel = 0; channel < 3; ++channel)
            if (!std::isfinite(c.texorg[channel]) || !std::isfinite(c.face_offset[channel]))
                throw std::runtime_error("Invalid native CUDA patch feedback texture origin");
        uint64_t patch_bytes = lm::size_mul(c.patches, sizeof(LMNativeFeedbackPatch));
        uint64_t vertex_bytes = lm::size_mul(c.vertices, 3 * sizeof(float));
        uint64_t light_bytes = lm::size_mul(components, sizeof(float));
        uint64_t workspace_bytes = lm::size_mul(lm::size_mul(c.patches, c.capacity), 9 * sizeof(float));
        GpuMemoryStage memory_stage("VHLT patch feedback");
        require_gpu_memory(lm::size_add(lm::size_add(patch_bytes, vertex_bytes),
            lm::size_add(lm::size_add(light_bytes, workspace_bytes), c.styles + sizeof(unsigned))));
        batch.patches.resize(c.patches); batch.vertices.resize(size_t(c.vertices) * 3);
        if (!resident_light) batch.light.resize(size_t(components)); batch.styles.resize(c.styles);
        read_all(fd, batch.patches.data(), size_t(patch_bytes));
        read_all(fd, batch.vertices.data(), size_t(vertex_bytes));
        if (!resident_light) read_all(fd, batch.light.data(), size_t(light_bytes));
        read_all(fd, batch.styles.data(), batch.styles.size());
        std::array<bool, 256> seen{};
        for (unsigned char style : batch.styles) {
            if (style == 255 || seen[style]) throw std::runtime_error("Invalid native CUDA patch feedback style order");
            seen[style] = true;
        }
        for (const auto &patch : batch.patches) {
            if (uint64_t(patch.first) + patch.count > c.vertices || patch.count > c.capacity - 16 ||
                !std::isfinite(patch.samples)) throw std::runtime_error("Invalid native CUDA patch feedback winding");
            seen.fill(false); bool ended = false;
            for (unsigned char style : patch.styles) {
                if (style == 255) { ended = true; continue; }
                if (ended || seen[style]) throw std::runtime_error("Invalid native CUDA patch feedback patch styles");
                seen[style] = true;
            }
        }
        for (float value : batch.vertices) if (!std::isfinite(value))
            throw std::runtime_error("Invalid native CUDA patch feedback vertex");
        auto start = Clock::now();
        auto &patches = vhlt_aux_input[0], &vertices = vhlt_aux_input[1], &styles = vhlt_aux_input[3];
        auto &light = resident_light ? *resident_light : vhlt_aux_input[2];
        auto &workspace = vhlt_feedback_workspace, &errors = vhlt_aux_output[2];
        patches.upload(batch.patches.data(), size_t(patch_bytes), stream, device);
        vertices.upload(batch.vertices.data(), size_t(vertex_bytes), stream, device);
        if (!resident_light) light.upload(batch.light.data(), size_t(light_bytes), stream, device);
        styles.upload(batch.styles.data(), batch.styles.size(), stream, device);
        workspace.reserve(size_t(workspace_bytes)); errors.initialize(sizeof(unsigned), stream, 0);
        // Bound each launch while preserving sample order and keeping all
        // partial sums resident. Normalize once, after the final sample tile.
        for (unsigned first = 0; first < c.samples;) {
            unsigned count = std::min(128u, c.samples - first);
            void *args[] = {&patches.ptr, &vertices.ptr, &light.ptr, &styles.ptr, &c,
                           &workspace.ptr, &errors.ptr, &first, &count};
            cuda_check(lm::gpu_api().cuLaunchKernel(native_feedback_kernel, (c.patches + 31) / 32,
                1, 1, 32, 1, 1, 0, stream, args, nullptr));
            first += count;
        }
        unsigned error = 0; errors.stage(4, stream); patches.stage(size_t(patch_bytes), stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4);
        if (error) throw std::runtime_error("Native CUDA patch feedback rejected winding/style workspace (" + std::to_string(error) + ")");
        patches.read(batch.patches.data(), size_t(patch_bytes));
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, batch.patches.data(), size_t(patch_bytes));
    }
    #include "gpu_vhlt_patch.h"
    #include "gpu_vhlt_patch_batch.h"
    #include "gpu_vhlt_filter_batch.h"
    #include "gpu_vhlt_finish_batch.h"
    #include "gpu_vhlt_positions.h"
    #include "gpu_vhlt_fragments.h"
    #include "gpu_vhlt_parameters.h"
    #include "gpu_vhlt_texlight.h"
    #include "gpu_vhlt_opaque.h"
    #include "gpu_vhlt_back_positions.h"
    #include "gpu_vhlt_sample_propagation.h"
    void vhlt_triangulations_session(int fd,const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if(const char *fault=getenv("RB_TEST_GPU_FAULT");fault&&!strcmp(fault,"triangulations"))
            throw std::runtime_error("Injected VHLT CUDA triangulation construction failure");
#endif
        LMVhltTrianBatch batch;auto &c=batch.config;read_all(fd,&c,sizeof c);
        if(!c.faces||c.faces>65536||c.edges>(1u<<24)||c.patches>65535u*4||c.indices!=c.patches||
           c.vertex_neighbors>(1u<<26)||c.vertices>(1u<<28)||c.enabled>1||c.windows_math>1||
           frame.rows!=c.faces||frame.entries!=c.patches)throw std::runtime_error("Invalid VHLT CUDA triangulation dimensions");
        GpuMemoryStage memory_stage("VHLT interpolation construction");
        uint64_t input_bytes=0;
        for(uint64_t bytes:{lm::size_mul(c.faces,sizeof(LMVhltTrianFace)),lm::size_mul(c.edges,sizeof(LMVhltTrianEdge)),
                           lm::size_mul(c.patches,sizeof(LMVhltTrianPatch)),lm::size_mul(c.indices,sizeof(unsigned)),
                           lm::size_mul(c.vertex_neighbors,sizeof(unsigned)),lm::size_mul(c.vertices,3*sizeof(float))})input_bytes=lm::size_add(input_bytes,bytes);
        require_gpu_memory(input_bytes);
        batch.faces.resize(c.faces);batch.edges.resize(c.edges);batch.patches.resize(c.patches);batch.indices.resize(c.indices);
        batch.vertex_neighbors.resize(c.vertex_neighbors);batch.vertices.resize(size_t(c.vertices)*3);
        auto read=[&](auto &values){read_all(fd,values.data(),values.size()*sizeof(values[0]));};
        read(batch.faces);read(batch.edges);read(batch.patches);read(batch.indices);read(batch.vertex_neighbors);read(batch.vertices);
        uint64_t neighbor_capacity=0,edge_count=0,index_count=0;unsigned max_winding=0;
        std::vector<bool> seen(c.patches);
        for(unsigned f=0;f<c.faces;++f) {
            const auto &face=batch.faces[f];
            if(face.smooth.first!=edge_count||uint64_t(face.smooth.first)+face.smooth.count>c.edges||face.smooth.special>1||
               face.patch_first!=index_count||uint64_t(face.patch_first)+face.patch_count>c.indices||
               face.neighbor_first!=neighbor_capacity||!face.neighbor_capacity||face.neighbor_capacity>c.faces)
                throw std::runtime_error("Invalid VHLT CUDA triangulation face topology");
            for(float v:face.smooth.normal)if(!std::isfinite(v))throw std::runtime_error("Invalid VHLT triangulation face normal");
            for(float v:face.smooth.offset)if(!std::isfinite(v))throw std::runtime_error("Invalid VHLT triangulation face offset");
            for(float v:face.smooth.center)if(!std::isfinite(v))throw std::runtime_error("Invalid VHLT triangulation face center");
            if(!std::isfinite(face.distance))throw std::runtime_error("Invalid VHLT triangulation face distance");
            neighbor_capacity+=face.neighbor_capacity;edge_count+=face.smooth.count;index_count+=face.patch_count;
            for(unsigned p=0;p<face.patch_count;++p) {
                unsigned id=batch.indices[face.patch_first+p];
                if(id>=c.patches||seen[id]||batch.patches[id].face!=f)throw std::runtime_error("Invalid VHLT triangulation patch ownership");seen[id]=true;
            }
        }
        if(neighbor_capacity>UINT32_MAX||edge_count!=c.edges||index_count!=c.indices)throw std::runtime_error("Invalid VHLT triangulation topology totals");
        for(const auto &edge:batch.edges) {
            if(edge.smooth.smooth>1||edge.smooth.coplanar>1||
               (edge.smooth.smooth&&(edge.other<0||unsigned(edge.other)>=c.faces)))throw std::runtime_error("Invalid VHLT triangulation smoothing adjacency");
            for(unsigned side=0;side<2;++side)if(uint64_t(edge.neighbor_first[side])+edge.neighbor_count[side]>c.vertex_neighbors)
                throw std::runtime_error("Invalid VHLT triangulation vertex neighbors");
            for(const auto &point:edge.vertices)for(float v:point)if(!std::isfinite(v))throw std::runtime_error("Invalid VHLT triangulation edge vertex");
        }
        for(unsigned id:batch.vertex_neighbors)if(id>=c.faces)throw std::runtime_error("Invalid VHLT triangulation neighbor face");
        for(const auto &patch:batch.patches) {
            if(patch.face>=c.faces||patch.count<3||uint64_t(patch.first)+patch.count>c.vertices)
                throw std::runtime_error("Invalid VHLT triangulation winding");
            max_winding=std::max(max_winding,patch.count);
            for(float v:patch.origin)if(!std::isfinite(v))throw std::runtime_error("Invalid VHLT triangulation patch origin");
        }
        for(float v:batch.vertices)if(!std::isfinite(v))throw std::runtime_error("Invalid VHLT triangulation winding vertex");
        uint64_t fixed_bytes=input_bytes;
        for(uint64_t bytes:{lm::size_mul(c.faces,sizeof(LMVhltTrianFaceResult)+sizeof(LMNativeSmoothFace)),
                           lm::size_mul(c.edges,sizeof(LMNativeSmoothEdge)),lm::size_mul(c.patches,sizeof(LMNativeInterpLocal)),
                           lm::size_mul(neighbor_capacity,sizeof(unsigned)),uint64_t(sizeof(LMVhltTrianTotals)+sizeof(unsigned))})fixed_bytes=lm::size_add(fixed_bytes,bytes);
        require_gpu_memory(fixed_bytes);
        const auto start=Clock::now();DeviceBuffer faces,edges,patches,indices,vertex_neighbors,vertices,face_results,neighbors,surfaces,smooth_edges,locals,walls,totals,errors,used,wedges,hulls;
        DeviceBuffer workspace{false};
        auto upload=[&](DeviceBuffer &buffer,const auto &values){buffer.upload(values.data(),values.size()*sizeof(values[0]),stream,device);};
        upload(faces,batch.faces);upload(edges,batch.edges);upload(patches,batch.patches);upload(indices,batch.indices);upload(vertex_neighbors,batch.vertex_neighbors);upload(vertices,batch.vertices);
        face_results.reserve(size_t(c.faces)*sizeof(LMVhltTrianFaceResult));neighbors.initialize(size_t(neighbor_capacity)*sizeof(unsigned),stream,0);
        surfaces.reserve(size_t(c.faces)*sizeof(LMNativeSmoothFace));smooth_edges.reserve(size_t(c.edges)*sizeof(LMNativeSmoothEdge));
        locals.reserve(size_t(c.patches)*sizeof(LMNativeInterpLocal));totals.reserve(sizeof(LMVhltTrianTotals));errors.initialize(sizeof(unsigned),stream,0);
        auto launch=[&](CUfunction kernel,unsigned count,void **args){if(count)cuda_check(lm::gpu_api().cuLaunchKernel(kernel,(count+63)/64,1,1,64,1,1,0,stream,args,nullptr));};
        void *neighbor_args[]={&faces.ptr,&edges.ptr,&vertex_neighbors.ptr,&c,&face_results.ptr,&neighbors.ptr,&errors.ptr};
        launch(vhlt_trian_neighbors_kernel,c.faces,neighbor_args);
        void *smooth_args[]={&faces.ptr,&edges.ptr,&c.faces,&c.edges,&surfaces.ptr,&smooth_edges.ptr};launch(vhlt_trian_smoothing_kernel,std::max(c.faces,c.edges),smooth_args);
        unsigned emit=0;void *wall_args[]={&faces.ptr,&edges.ptr,&c,&face_results.ptr,&neighbors.ptr,&walls.ptr,&emit};launch(vhlt_trian_walls_kernel,c.faces,wall_args);
        void *face_prefix_args[]={&face_results.ptr,&c.faces,&totals.ptr,&errors.ptr};launch(vhlt_trian_face_prefix_kernel,1,face_prefix_args);
        auto check=[&](){unsigned error=0;errors.download(&error,sizeof error,stream);if(error)throw std::runtime_error("VHLT CUDA triangulation workspace rejected ("+std::to_string(error)+")");};
        check();totals.download(&batch.totals,sizeof batch.totals,stream);
        batch.face_results.resize(c.faces);face_results.download(batch.face_results.data(),batch.face_results.size()*sizeof(batch.face_results[0]),stream);
        unsigned point_capacity=std::max(1u,max_winding+2);
        for(const auto &face:batch.face_results)point_capacity=std::max(point_capacity,face.candidates);
        if(max_winding>UINT32_MAX/5)throw std::runtime_error("VHLT winding workspace overflow");
        LMVhltTrianWorkspace capacity{point_capacity,std::max(8u,max_winding*5)};
        uint64_t stride=lm::size_add(lm::size_mul(capacity.points,2*sizeof(LMNativeInterpWedge)+sizeof(float)+sizeof(int)*4),
                                   lm::size_add(lm::size_mul(capacity.winding,2*sizeof(LMNativeInterpHull)+11*sizeof(float)),2*sizeof(LMNativeInterpHull)+2*sizeof(float)));
        uint64_t wall_bytes=lm::size_mul(batch.totals.walls,sizeof(LMVhltTrianWall)),used_bytes=lm::size_mul(batch.totals.used_capacity,sizeof(unsigned));
        require_gpu_memory(lm::size_add(lm::size_add(wall_bytes,used_bytes),stride));
        walls.reserve(size_t(wall_bytes));used.initialize(size_t(used_bytes),stream,0);emit=1;launch(vhlt_trian_walls_kernel,c.faces,wall_args);
        size_t free_memory=0,total_memory=0;cuda_check(lm::gpu_api().cuMemGetInfo(&free_memory,&total_memory));
        // Local triangulations have independent ordered workspaces. A useful
        // device-sized launch preserves each patch's traversal and ties.
        unsigned tile=unsigned(std::min<uint64_t>(4096,std::max<uint64_t>(1,free_memory/4/stride)));tile=std::min(tile,std::max(c.patches,1u));
        require_gpu_memory(lm::size_mul(tile,stride));workspace.reserve(size_t(lm::size_mul(tile,stride)));
        auto build_locals=[&](unsigned phase){
            for(unsigned first=0;first<c.patches;) {
                unsigned count=std::min(tile,c.patches-first);
                void *args[]={&faces.ptr,&patches.ptr,&indices.ptr,&vertices.ptr,&face_results.ptr,&neighbors.ptr,&walls.ptr,&surfaces.ptr,&smooth_edges.ptr,
                              &c,&capacity,&first,&count,&stride,&workspace.ptr,&locals.ptr,&wedges.ptr,&hulls.ptr,&phase,&errors.ptr};
                launch(vhlt_trian_locals_kernel,count,args);first+=count;
            }
        };
        build_locals(0);void *local_prefix_args[]={&locals.ptr,&c.patches,&totals.ptr,&errors.ptr};launch(vhlt_trian_local_prefix_kernel,1,local_prefix_args);
        check();totals.download(&batch.totals,sizeof batch.totals,stream);
        uint64_t wedge_bytes=lm::size_mul(batch.totals.wedges,sizeof(LMNativeInterpWedge)),hull_bytes=lm::size_mul(batch.totals.hulls,sizeof(LMNativeInterpHull));
        require_gpu_memory(lm::size_add(wedge_bytes,hull_bytes));wedges.reserve(size_t(wedge_bytes));hulls.reserve(size_t(hull_bytes));build_locals(1);
        void *used_args[]={&faces.ptr,&indices.ptr,&locals.ptr,&wedges.ptr,&c,&face_results.ptr,&used.ptr,&errors.ptr};launch(vhlt_trian_used_kernel,c.faces,used_args);check();
        batch.neighbors.resize(size_t(neighbor_capacity));batch.walls.resize(batch.totals.walls);batch.locals.resize(c.patches);
        batch.wedges.resize(batch.totals.wedges);batch.hulls.resize(batch.totals.hulls);batch.used.resize(batch.totals.used_capacity);
        auto download=[&](DeviceBuffer &buffer,auto &values){buffer.download(values.data(),values.size()*sizeof(values[0]),stream);};
        download(face_results,batch.face_results);download(neighbors,batch.neighbors);download(walls,batch.walls);download(locals,batch.locals);
        download(wedges,batch.wedges);download(hulls,batch.hulls);download(used,batch.used);
        GpuReply reply;reply.seconds=std::chrono::duration<double>(Clock::now()-start).count();
        write_all(fd,&reply,sizeof reply);write_all(fd,&batch.totals,sizeof batch.totals);
        auto send=[&](const auto &values){write_all(fd,values.data(),values.size()*sizeof(values[0]));};
        send(batch.face_results);send(batch.neighbors);send(batch.walls);send(batch.locals);send(batch.wedges);send(batch.hulls);send(batch.used);
    }
    void vhlt_pvs_setup_session(int fd, const GpuHeader &frame) {
        vhlt_pvs_config = {};
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "pvssetup"))
            throw std::runtime_error("Injected VHLT CUDA visibility preparation failure");
#endif
        LMVhltPvsBatch batch; auto &c = batch.config; read_all(fd, &c, sizeof c);
        if (!c.nodes || c.nodes > (1u << 20) || !c.leaves || c.leaves > 65536 || !c.world_leaves ||
            c.world_leaves >= c.leaves || c.bytes > (1u << 28) || frame.rows != c.leaves || frame.entries != c.bytes)
            throw std::runtime_error("Invalid VHLT CUDA visibility scene dimensions");
        uint64_t node_bytes = lm::size_mul(c.nodes, sizeof(LMTraceNode));
        uint64_t offset_bytes = lm::size_mul(c.leaves, sizeof(int));
        uint64_t output_bytes = lm::size_mul(c.leaves, (c.world_leaves + 7) / 8);
        GpuMemoryStage memory_stage("VHLT visibility preparation");
        require_gpu_memory(lm::size_add(lm::size_add(node_bytes, offset_bytes), lm::size_add(output_bytes, uint64_t(c.bytes) + sizeof(unsigned))));
        batch.nodes.resize(c.nodes); batch.offsets.resize(c.leaves); batch.compressed.resize(c.bytes);
        auto read = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
        read(batch.nodes); read(batch.offsets); read(batch.compressed);
        for (const auto &node : batch.nodes) {
            for (float value : node.normal) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA BSP plane");
            if (!std::isfinite(node.dist)) throw std::runtime_error("Invalid VHLT CUDA BSP plane distance");
            for (int child : node.children)
                if (child >= 0 ? unsigned(child) >= c.nodes : uint64_t(-int64_t(child) - 1) >= c.leaves)
                    throw std::runtime_error("Invalid VHLT CUDA BSP child");
        }
        for (int offset : batch.offsets)
            if (offset < -1 || (c.bytes && offset >= 0 && unsigned(offset) >= c.bytes))
                throw std::runtime_error("Invalid VHLT CUDA compressed visibility offset");
        auto start = Clock::now(); DeviceBuffer offsets, compressed, errors;
        auto &decoded = vhlt_pvs_decoded;
        vhlt_pvs_config = {};
        vhlt_pvs_nodes.upload(batch.nodes.data(), size_t(node_bytes), stream, device);
        offsets.upload(batch.offsets.data(), size_t(offset_bytes), stream, device);
        compressed.upload(batch.compressed.data(), batch.compressed.size(), stream, device);
        decoded.reserve(size_t(output_bytes)); errors.initialize(sizeof(unsigned), stream, 0);
        void *args[] = {&offsets.ptr, &compressed.ptr, &c, &decoded.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_pvs_kernel, (c.leaves + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("VHLT CUDA compressed visibility is malformed");
        batch.decoded.resize(size_t(output_bytes)); decoded.download(batch.decoded.data(), batch.decoded.size(), stream);
        vhlt_pvs_config = c;
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, batch.decoded.data(), batch.decoded.size());
    }
    void vhlt_leaf_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "leaf"))
            throw std::runtime_error("Injected VHLT CUDA BSP leaf classification failure");
#endif
        if (!frame.rows || frame.rows > 4096 || frame.entries)
            throw std::runtime_error("Invalid VHLT CUDA leaf query count");
        std::vector<float> positions(size_t(frame.rows) * 3); std::vector<unsigned> result(frame.rows);
        read_all(fd, positions.data(), positions.size() * sizeof(float));
        if (!vhlt_pvs_config.nodes) throw std::runtime_error("VHLT CUDA BSP leaf scene is not prepared");
        for (float value : positions) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA leaf query");
        GpuMemoryStage memory_stage("VHLT BSP leaf classification");
        require_gpu_memory(uint64_t(frame.rows) * (3 * sizeof(float) + sizeof(unsigned)) + sizeof(unsigned));
        const auto start = Clock::now();
        auto &points = vhlt_aux_input[0], &leaves = vhlt_aux_output[0], &errors = vhlt_aux_output[2];
        points.upload(positions.data(), positions.size() * sizeof(float), stream, device);
        leaves.reserve(result.size() * sizeof(unsigned)); errors.initialize(sizeof(unsigned), stream, 0);
        unsigned count = frame.rows;
        void *args[] = {&vhlt_pvs_nodes.ptr, &vhlt_pvs_config, &points.ptr, &count, &leaves.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_leaf_kernel, (frame.rows + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("VHLT CUDA BSP leaf traversal failed");
        leaves.download(result.data(), result.size() * sizeof(unsigned), stream);
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, result.data(), result.size() * sizeof(unsigned));
    }
    void vhlt_layout_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "layout"))
            throw std::runtime_error("Injected VHLT CUDA lightmap layout failure");
#endif
        LMVhltLayoutBatch batch; auto &c = batch.config; read_all(fd, &c, sizeof c);
        if (!c.faces || c.faces > 65536 || c.patches > 65535u * 4 || c.indices > (1u << 26) ||
            c.samples > (1u << 27) || !c.limit || c.limit > (1u << 30) || frame.rows != c.faces ||
            frame.entries != c.samples || !std::isfinite(c.epsilon) || c.epsilon < 0 || !std::isfinite(c.discarded))
            throw std::runtime_error("Invalid VHLT CUDA lightmap layout dimensions");
        for (float value : c.coring) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA layout coring");
        for (float value : c.discard_position) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA discarded-light position");
        GpuMemoryStage memory_stage("VHLT final lightmap styles and offsets");
        uint64_t face_bytes = lm::size_mul(c.faces, sizeof(LMVhltLayoutFace));
        uint64_t patch_bytes = lm::size_mul(c.patches, sizeof(LMVhltLayoutPatch));
        uint64_t index_bytes = lm::size_mul(c.indices, sizeof(unsigned));
        uint64_t light_bytes = lm::size_mul(c.samples, 12 * sizeof(float));
        uint64_t maximum_bytes = lm::size_mul(c.faces, 64 * sizeof(float));
        uint64_t result_bytes = lm::size_mul(c.faces, sizeof(LMVhltLayoutResult));
        uint64_t required = sizeof(LMVhltLayoutTotals) + sizeof(unsigned);
        for (uint64_t bytes : {face_bytes, patch_bytes, index_bytes, light_bytes, maximum_bytes, result_bytes})
            required = lm::size_add(required, bytes);
        require_gpu_memory(required);
        batch.faces.resize(c.faces); batch.patches.resize(c.patches); batch.indices.resize(c.indices);
        batch.light.resize(size_t(c.samples) * 12); batch.results.resize(c.faces);
        auto read = [&](auto &values) { read_all(fd, values.data(), values.size() * sizeof(values[0])); };
        read(batch.faces); read(batch.patches); read(batch.indices); read(batch.light);
        auto check_styles = [](const unsigned char *styles) {
            bool ended = false; std::array<bool, 64> seen{};
            for (unsigned i = 0; i < 4; ++i) {
                unsigned style = styles[i]; if (style == 255) { ended = true; continue; }
                if (ended || style >= 64 || seen[style]) throw std::runtime_error("Invalid VHLT CUDA layout style list");
                seen[style] = true;
            }
        };
        for (const auto &face : batch.faces) {
            if (face.special > 1 || uint64_t(face.first) + face.samples > c.samples ||
                uint64_t(face.patch_first) + face.patch_count > c.indices)
                throw std::runtime_error("Invalid VHLT CUDA lightmap face range");
            for (float value : face.center) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA layout centroid");
            if (!face.special) {
                check_styles(face.styles);
                if (face.styles[0] != 0) throw std::runtime_error("VHLT CUDA lightmap is missing style-zero geometry");
            }
        }
        for (const auto &patch : batch.patches) {
            check_styles(patch.styles);
            for (unsigned i = 0; i < 4 && patch.styles[i] != 255; ++i)
                for (float value : patch.light[i]) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA patch light");
        }
        for (unsigned index : batch.indices) if (index >= c.patches) throw std::runtime_error("Invalid VHLT CUDA layout patch index");
        for (float value : batch.light) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA direct sample light");
        const auto start = Clock::now(); DeviceBuffer faces, patches, indices, light, maxima, results, totals, errors;
        faces.upload(batch.faces.data(), size_t(face_bytes), stream, device);
        patches.upload(batch.patches.data(), size_t(patch_bytes), stream, device);
        indices.upload(batch.indices.data(), size_t(index_bytes), stream, device);
        light.upload(batch.light.data(), size_t(light_bytes), stream, device);
        maxima.reserve(size_t(maximum_bytes)); results.reserve(size_t(result_bytes));
        totals.reserve(sizeof(LMVhltLayoutTotals)); errors.initialize(sizeof(unsigned), stream, 0);
        void *maximum_args[] = {&faces.ptr, &patches.ptr, &indices.ptr, &light.ptr, &c, &maxima.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_layout_maximum_kernel, (c.faces * 64 + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, maximum_args, nullptr));
        // Retain the ordered prefix and diagnostic state on the device while
        // bounding each serial launch independently of the map's face count.
        for (unsigned first = 0; first < c.faces;) {
            unsigned count = std::min(256u, c.faces - first);
            void *select_args[] = {&faces.ptr, &maxima.ptr, &c, &results.ptr, &totals.ptr, &errors.ptr, &first, &count};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_layout_select_kernel, 1, 1, 1, 1, 1, 1, 0, stream, select_args, nullptr));
            first += count;
        }
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("VHLT CUDA lightmap layout exceeds the lighting-data limit on face " + std::to_string(error - 1));
        totals.download(&batch.totals, sizeof batch.totals, stream);
        results.download(batch.results.data(), size_t(result_bytes), stream);
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, &batch.totals, sizeof batch.totals);
        write_all(fd, batch.results.data(), size_t(result_bytes));
    }
    void vhlt_normal_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "normals"))
            throw std::runtime_error("Injected VHLT CUDA lighting normal failure");
#endif
        if (!vhlt_normal_face_count || !frame.rows || frame.rows > 4096 || frame.entries)
            throw std::runtime_error("Invalid VHLT CUDA normal scene or batch");
        std::vector<LMVhltNormalQuery> queries(frame.rows); std::vector<float> result(size_t(frame.rows)*6);
        read_all(fd, queries.data(), queries.size()*sizeof(queries[0]));
        for (const auto &query : queries) {
            if (query.face >= vhlt_normal_face_count || query.reverse>1) throw std::runtime_error("Invalid VHLT CUDA normal face/mode");
            for (float value : query.position) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA normal position");
        }
        GpuMemoryStage memory_stage("VHLT lighting normals");
        require_gpu_memory(uint64_t(frame.rows)*(sizeof(LMVhltNormalQuery)+6*sizeof(float)));
        const auto start=Clock::now(); auto &input = vhlt_aux_input[0], &output = vhlt_aux_output[0];
        input.upload(queries.data(),queries.size()*sizeof(queries[0]),stream,device);output.reserve(result.size()*sizeof(float));
        unsigned count=frame.rows;
        void *args[]={&vhlt_normal_faces.ptr,&vhlt_normal_edges.ptr,&input.ptr,&count,&output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_normal_kernel,(frame.rows+127)/128,1,1,128,1,1,0,stream,args,nullptr));
        output.download(result.data(),result.size()*sizeof(float),stream);
        GpuReply reply;reply.seconds=std::chrono::duration<double>(Clock::now()-start).count();
        write_all(fd,&reply,sizeof reply);write_all(fd,result.data(),result.size()*sizeof(float));
    }
    void vhlt_smoothing_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "smoothing"))
            throw std::runtime_error("Injected VHLT CUDA smoothing failure");
#endif
        LMVhltSmoothBatch batch; auto &c = batch.config; read_all(fd, &c, sizeof c);
        if (!c.faces || c.faces > 65536 || !c.edges || c.edges > (1u<<20) || !c.vertices || c.vertices > (1u<<20) ||
            c.occurrences > (1u<<26) || c.visits > c.occurrences || c.capacity < 4 || c.capacity > (1u<<20) ||
            frame.rows != c.edges || frame.entries != c.occurrences || c.acos_mode>2 || !std::isfinite(c.secondary_threshold))
            throw std::runtime_error("Invalid VHLT CUDA smoothing dimensions");
        batch.faces.resize(c.faces); batch.edges.resize(c.edges); batch.vertices.resize(size_t(c.vertices)*3);
        batch.occurrences.resize(c.occurrences);
        batch.edge_offsets.resize(size_t(c.edges)+1); batch.visits.resize(c.visits);
        auto receive = [&](auto &values) { read_all(fd, values.data(), values.size()*sizeof(values[0])); };
        receive(batch.faces); receive(batch.edges); receive(batch.vertices); receive(batch.occurrences);
        receive(batch.edge_offsets); receive(batch.visits);
        if (batch.edge_offsets.front() || batch.edge_offsets.back()!=c.visits) throw std::runtime_error("Invalid VHLT smoothing edge visit coverage");
        for (unsigned i=0;i<c.edges;++i) if (batch.edge_offsets[i]>batch.edge_offsets[i+1] || batch.edge_offsets[i+1]>c.visits)
            throw std::runtime_error("Invalid VHLT smoothing edge visit range");
        for (unsigned visit:batch.visits) if ((visit>>1)>=c.faces) throw std::runtime_error("Invalid VHLT smoothing visited face");
        for (const auto &face : batch.faces) {
            if (uint64_t(face.first)+face.count > c.occurrences || uint64_t(face.count)*5 > c.capacity || face.special > 1 ||
                !std::isfinite(face.distance) || !std::isfinite(face.smooth)) throw std::runtime_error("Invalid VHLT smoothing face");
            for (unsigned k=0;k<3;++k)
                if (!std::isfinite(face.normal[k]) || !std::isfinite(face.offset[k]) || !std::isfinite(face.center[k]) || !std::isfinite(face.translucent[k]))
                    throw std::runtime_error("Invalid VHLT smoothing normal/offset/material");
            for (float v : face.cone) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT smoothing lighting cone");
            for (const auto &axis : face.texture) for (float v : axis)
                if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT smoothing texture matrix");
        }
        for (const auto &edge : batch.edges) {
            for (unsigned id : edge.vertices) if (id >= c.vertices) throw std::runtime_error("Invalid VHLT smoothing vertex index");
            for (int face : edge.faces) if (face < -1 || face >= int(c.faces)) throw std::runtime_error("Invalid VHLT smoothing adjacency");
        }
        for (int e : batch.occurrences) if ((e<0?uint64_t(-int64_t(e)):uint64_t(e)) >= c.edges)
            throw std::runtime_error("Invalid VHLT smoothing occurrence");
        for (float v : batch.vertices) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT smoothing vertex");
        uint64_t face_bytes=lm::size_mul(c.faces,sizeof(LMVhltSmoothFace));
        uint64_t edge_bytes=lm::size_mul(c.edges,sizeof(LMVhltSmoothEdge));
        uint64_t vertex_bytes=lm::size_mul(c.vertices,3*sizeof(float));
        uint64_t occurrence_bytes=lm::size_mul(c.occurrences,sizeof(int));
        uint64_t winding_bytes=lm::size_mul(c.occurrences,3*sizeof(float));
        uint64_t plane_bytes=lm::size_mul(c.occurrences,4*sizeof(float));
        uint64_t neighbor_bytes=lm::size_mul(c.edges,2*198*sizeof(int));
        uint64_t offset_bytes=lm::size_mul(uint64_t(c.edges)+1,sizeof(unsigned));
        uint64_t visit_bytes=lm::size_mul(c.visits,sizeof(unsigned));
        uint64_t normal_face_bytes=lm::size_mul(c.faces,sizeof(LMNativeSmoothFace));
        uint64_t normal_edge_bytes=lm::size_mul(c.occurrences,sizeof(LMNativeSmoothEdge));
        unsigned tile=std::min(64u,c.edges);
        uint64_t workspace_bytes=lm::size_mul(lm::size_mul(tile,c.capacity),12*sizeof(float));
        uint64_t required=0;
        for (uint64_t bytes : {face_bytes,edge_bytes,vertex_bytes,occurrence_bytes,winding_bytes,plane_bytes,neighbor_bytes,
                               workspace_bytes,offset_bytes,visit_bytes,normal_face_bytes,normal_edge_bytes,
                               uint64_t(c.faces)*sizeof(unsigned),uint64_t(sizeof(unsigned))})
            required=lm::size_add(required,bytes);
        GpuMemoryStage memory_stage("VHLT edge and corner smoothing"); require_gpu_memory(required);
        vhlt_normal_face_count=0;
        const auto start=Clock::now();
        DeviceBuffer faces,edges,vertices,occurrences,windings,counts,planes,neighbors,workspace,errors,offsets,visits;
        faces.upload(batch.faces.data(),size_t(face_bytes),stream,device); edges.upload(batch.edges.data(),size_t(edge_bytes),stream,device);
        vertices.upload(batch.vertices.data(),size_t(vertex_bytes),stream,device);
        occurrences.upload(batch.occurrences.data(),size_t(occurrence_bytes),stream,device);
        offsets.upload(batch.edge_offsets.data(),size_t(offset_bytes),stream,device);
        visits.upload(batch.visits.data(),size_t(visit_bytes),stream,device);
        windings.reserve(size_t(winding_bytes)); counts.reserve(size_t(c.faces)*sizeof(unsigned)); planes.reserve(size_t(plane_bytes));
        neighbors.initialize(size_t(neighbor_bytes),stream); workspace.reserve(size_t(workspace_bytes)); errors.initialize(sizeof(unsigned),stream,0);
        void *face_args[]={&faces.ptr,&edges.ptr,&occurrences.ptr,&vertices.ptr,&c,&windings.ptr,&counts.ptr,&planes.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_smooth_face_kernel,(c.faces+63)/64,1,1,64,1,1,0,stream,face_args,nullptr));
        void *edge_args[]={&faces.ptr,&edges.ptr,&vertices.ptr,&offsets.ptr,&visits.ptr,&c};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_smooth_edge_kernel,(c.edges+63)/64,1,1,64,1,1,0,stream,edge_args,nullptr));
        for (unsigned first=0;first<c.edges;) {
            unsigned count=std::min(tile,c.edges-first);
            void *vertex_args[]={&faces.ptr,&edges.ptr,&occurrences.ptr,&vertices.ptr,&windings.ptr,&counts.ptr,&planes.ptr,
                                 &c,&first,&count,&workspace.ptr,&neighbors.ptr,&errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_vertex_normal_kernel,(count*2+63)/64,1,1,64,1,1,0,stream,vertex_args,nullptr));
            first+=count;
        }
        void *final_args[]={&edges.ptr,&c.edges};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_smooth_final_kernel,(c.edges+63)/64,1,1,64,1,1,0,stream,final_args,nullptr));
        vhlt_normal_faces.reserve(size_t(normal_face_bytes));vhlt_normal_edges.reserve(size_t(normal_edge_bytes));
        void *normal_scene_args[]={&faces.ptr,&edges.ptr,&occurrences.ptr,&vertices.ptr,&c.faces,&vhlt_normal_faces.ptr,&vhlt_normal_edges.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_normal_scene_kernel,(c.faces+63)/64,1,1,64,1,1,0,stream,normal_scene_args,nullptr));
        unsigned error=0; errors.download(&error,sizeof error,stream);
        if (error) throw std::runtime_error("VHLT CUDA smoothing winding/neighbor workspace failed ("+std::to_string(error)+")");
        edges.download(batch.edges.data(),size_t(edge_bytes),stream);
        vhlt_normal_face_count=c.faces;
        batch.neighbors.resize(size_t(c.edges)*2*198); neighbors.download(batch.neighbors.data(),size_t(neighbor_bytes),stream);
        GpuReply reply; reply.seconds=std::chrono::duration<double>(Clock::now()-start).count();
        write_all(fd,&reply,sizeof reply); write_all(fd,batch.edges.data(),size_t(edge_bytes));
        for (unsigned i=0;i<c.edges;++i) for (unsigned side=0;side<2;++side)
            write_all(fd,batch.neighbors.data()+(size_t(i)*2+side)*198,batch.edges[i].neighbor_count[side]*sizeof(int));
    }
    void vhlt_sample_mapping_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "samplemap"))
            throw std::runtime_error("Injected VHLT CUDA sample mapping failure");
#endif
        LMVhltSampleBatch batch; auto &c = batch.config; read_all(fd, &c, sizeof c);
        if (!c.faces || c.faces > 65536 || c.vertices > (1u << 26) || c.faces != frame.rows || c.vertices != frame.entries ||
            c.extra > 1 || c.fastmode > 1 || !c.max_extent || c.max_extent > 4096 || !std::isfinite(c.blur) || c.blur < 1)
            throw std::runtime_error("Invalid VHLT CUDA sample mapping input");
        batch.faces.resize(c.faces); batch.vertices.resize(size_t(c.vertices) * 3); batch.mappings.resize(c.faces);
        read_all(fd, batch.faces.data(), batch.faces.size() * sizeof(batch.faces[0]));
        read_all(fd, batch.vertices.data(), batch.vertices.size() * sizeof(float));
        for (const auto &face : batch.faces) {
            if (uint64_t(face.first) + face.count > c.vertices || face.special > 1 || face.original_grid > 1)
                throw std::runtime_error("Invalid VHLT CUDA sample mapping face");
            if (!std::isfinite(face.distance)) throw std::runtime_error("Invalid VHLT CUDA face plane distance");
            for (float value : face.normal) if (!std::isfinite(value)) throw std::runtime_error("Invalid VHLT CUDA face normal");
            for (unsigned axis = 0; axis < 2; ++axis) {
                for (unsigned k = 0; k < 4; ++k)
                    if (!std::isfinite(face.texture[axis][k]) || !std::isfinite(face.canonical_texture[axis][k]))
                        throw std::runtime_error("Invalid VHLT CUDA texture coordinate vector");
                if (face.original_grid && (face.size[axis] < 0 || unsigned(face.size[axis]) > c.max_extent))
                    throw std::runtime_error("Invalid VHLT original lightmap grid");
            }
        }
        for (float v : batch.vertices) if (!std::isfinite(v)) throw std::runtime_error("Invalid VHLT CUDA sample mapping vertex");
        GpuMemoryStage memory_stage("VHLT texture bases and sample mappings");
        require_gpu_memory(lm::size_add(lm::size_mul(c.faces, sizeof(LMVhltSampleFace) + sizeof(LMVhltSampleMapping)),
                                      lm::size_mul(c.vertices, 3 * sizeof(float))));
        const auto start = Clock::now(); DeviceBuffer faces, vertices, mappings;
        faces.upload(batch.faces.data(), batch.faces.size() * sizeof(batch.faces[0]), stream, device);
        vertices.upload(batch.vertices.data(), batch.vertices.size() * sizeof(float), stream, device);
        mappings.reserve(batch.mappings.size() * sizeof(batch.mappings[0]));
        void *args[] = {&faces.ptr, &vertices.ptr, &c, &mappings.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_sample_mapping_kernel, (c.faces + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
        mappings.download(batch.mappings.data(), batch.mappings.size() * sizeof(batch.mappings[0]), stream);
        for (unsigned i = 0; i < c.faces; ++i) if (batch.mappings[i].error)
            throw std::runtime_error("VHLT CUDA malformed texture/extents on face " + std::to_string(i) +
                                     " (" + std::to_string(batch.mappings[i].error) + ")");
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, batch.mappings.data(), batch.mappings.size() * sizeof(batch.mappings[0]));
    }
    void vhlt_coordinate_batch_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "cachecoords"))
            throw std::runtime_error("Injected VHLT CUDA cache coordinate failure");
#endif
        if (!frame.rows || frame.rows > 4096 || !frame.entries || frame.entries > (1u << 28))
            throw std::runtime_error("Invalid VHLT coordinate batch dimensions");
        std::vector<LMVhltCoordinateJob> jobs(frame.rows); read_all(fd, jobs.data(), jobs.size() * sizeof(jobs[0]));
        uint64_t expected = 0;
        for (const auto &job : jobs) {
            const auto &m = job.mapping; uint64_t points = uint64_t(m.width) * m.height;
            if (job.first != expected || !points || points > (1u << 26) || m.error || (m.density != 1 && m.density != 3) ||
                m.side > 65536 || m.offset != m.side) throw std::runtime_error("Invalid VHLT coordinate batch mapping");
            for (unsigned axis = 0; axis < 2; ++axis)
                if (m.size[axis] < 0 || m.size[axis] > 4096 || m.mins[axis] < -134217728 || m.mins[axis] > 134217727 ||
                    uint64_t(m.size[axis]) * m.density + 1 + 2ull * m.side != (axis ? m.height : m.width))
                    throw std::runtime_error("Invalid VHLT coordinate batch extent");
            expected = lm::size_add(expected, points);
        }
        if (expected != frame.entries) throw std::runtime_error("Incomplete VHLT coordinate batch");
        GpuMemoryStage memory_stage("VHLT batched coordinates"); require_gpu_memory(lm::size_mul(expected, sizeof(LMVhltCacheCoordinate)));
        const auto start = Clock::now();
        vhlt_coordinate_jobs.upload(jobs.data(), jobs.size() * sizeof(jobs[0]), stream, device);
        vhlt_coordinate_output.reserve(size_t(expected) * sizeof(LMVhltCacheCoordinate)); unsigned count = frame.rows;
        void *args[] = {&vhlt_coordinate_jobs.ptr, &count, &expected, &vhlt_coordinate_output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_coordinate_batch_kernel, unsigned((expected + 127) / 128),
            1, 1, 128, 1, 1, 0, stream, args, nullptr));
        std::vector<LMVhltCacheCoordinate> output(size_t(expected), LMVhltCacheCoordinate{});
        vhlt_coordinate_output.download(output.data(), output.size() * sizeof(output[0]), stream);
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, output.data(), output.size() * sizeof(output[0]));
    }
    void vhlt_cache_coordinate_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "cachecoords"))
            throw std::runtime_error("Injected VHLT CUDA cache coordinate failure");
#endif
        LMVhltSampleMapping mapping{}; read_all(fd, &mapping, sizeof mapping);
        uint64_t points = uint64_t(mapping.width) * mapping.height;
        if (!points || points > (1u << 26) || frame.rows != points || frame.entries || mapping.error ||
            (mapping.density != 1 && mapping.density != 3) || mapping.side > 65536 || mapping.offset != mapping.side)
            throw std::runtime_error("Invalid VHLT CUDA cache coordinate mapping");
        for (unsigned axis = 0; axis < 2; ++axis)
            if (mapping.size[axis] < 0 || mapping.size[axis] > 4096 || mapping.mins[axis] < -134217728 || mapping.mins[axis] > 134217727 ||
                uint64_t(mapping.size[axis]) * mapping.density + 1 + 2ull * mapping.side != (axis ? mapping.height : mapping.width))
                throw std::runtime_error("Invalid VHLT CUDA cache dimensions");
        GpuMemoryStage memory_stage("VHLT cache coordinate construction");
        unsigned tile = std::min(65536u, unsigned(points));
        require_gpu_memory(uint64_t(tile) * sizeof(LMVhltCacheCoordinate));
        auto &output = vhlt_aux_output[0]; output.reserve(size_t(tile) * sizeof(LMVhltCacheCoordinate));
        std::vector<LMVhltCacheCoordinate> values(tile);
        for (unsigned first = 0; first < points;) {
            const auto start = Clock::now(); unsigned count = std::min(tile, unsigned(points) - first);
            void *args[] = {&mapping, &first, &count, &output.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_cache_coordinate_kernel, (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
            output.download(values.data(), size_t(count) * sizeof(values[0]), stream);
            GpuReply reply; reply.reserved = count; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            write_all(fd, &reply, sizeof reply); write_all(fd, values.data(), size_t(count) * sizeof(values[0])); first += count;
        }
    }
    void native_compose_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "compose"))
            throw std::runtime_error("Injected VHLT CUDA sample composition failure");
#endif
        if (!frame.rows || frame.rows > 4096 || frame.entries > uint64_t(frame.rows) * 64 * 3)
            throw std::runtime_error("Invalid native CUDA composition dimensions");
        LMNativeComposeBatch batch;
        batch.jobs.resize(frame.rows); batch.front.resize(size_t(frame.entries));
        batch.back.resize(batch.front.size()); batch.initial.resize(batch.front.size()); batch.result.resize(batch.front.size());
        read_all(fd, batch.jobs.data(), batch.jobs.size() * sizeof(batch.jobs[0]));
        unsigned components = 0;
        for (const auto &job : batch.jobs) {
            if (job.first != components || !job.styles || job.styles > 64 || job.has_back > 1 || job.additive > 1 ||
                job.drawnudge > 1 || job.wallflags > 7 || (job.zero_slot != ~0u && job.zero_slot >= job.styles))
                throw std::runtime_error("Invalid native CUDA composition job");
            for (float value : job.translucent) if (!std::isfinite(value))
                throw std::runtime_error("Invalid native CUDA translucent coefficient");
            components += job.styles * 3;
        }
        if (components != frame.entries) throw std::runtime_error("Invalid native CUDA composition coverage");
        uint64_t value_bytes = lm::size_mul(frame.entries, sizeof(float));
        uint64_t job_bytes = lm::size_mul(frame.rows, sizeof(LMNativeComposeJob));
        GpuMemoryStage memory_stage("VHLT translucent sample composition");
        require_gpu_memory(lm::size_add(job_bytes, lm::size_mul(value_bytes, 4)));
        read_all(fd, batch.front.data(), size_t(value_bytes)); read_all(fd, batch.back.data(), size_t(value_bytes));
        read_all(fd, batch.initial.data(), size_t(value_bytes));
        const auto start = Clock::now();
        auto &jobs = vhlt_aux_input[0], &front = vhlt_aux_input[1], &back = vhlt_aux_input[2], &initial = vhlt_aux_input[3];
        auto &result = vhlt_aux_output[0];
        jobs.upload(batch.jobs.data(), size_t(job_bytes), stream, device);
        front.upload(batch.front.data(), size_t(value_bytes), stream, device);
        back.upload(batch.back.data(), size_t(value_bytes), stream, device);
        initial.upload(batch.initial.data(), size_t(value_bytes), stream, device);
        result.reserve(size_t(value_bytes));
        void *args[] = {&jobs.ptr, &front.ptr, &back.ptr, &initial.ptr, &result.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_compose_kernel, frame.rows, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
        result.download(batch.result.data(), size_t(value_bytes), stream);
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, batch.result.data(), size_t(value_bytes));
    }
    void native_finish_session(int fd, const GpuHeader &frame) {
#ifdef RB_GPU_TESTS
        if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "finish"))
            throw std::runtime_error("Injected VHLT CUDA face finishing failure");
#endif
        LMNativeFinishBatch batch;
        auto &c = batch.config;
        read_all(fd, &c, sizeof c);
        uint64_t components = uint64_t(c.samples) * c.capacity * 3;
        if (frame.rows != c.samples || frame.entries != components || !c.samples || c.samples > (1u << 20) ||
            !c.styles || c.styles > 64 || c.capacity < c.styles || c.capacity > 64 ||
            c.capacity != std::min(64u, c.styles + c.has_emission) || c.patches > (1u << 20) ||
            c.has_emission > 1 || c.circus > 1 || (c.has_emission && c.emitstyle >= 64) ||
            !std::isfinite(c.epsilon) || c.epsilon <= 0 || !std::isfinite(c.discarded))
            throw std::runtime_error("Invalid native CUDA face finishing input");
        for (unsigned channel = 0; channel < 3; ++channel)
            if (!std::isfinite(c.ambient[channel]) || !std::isfinite(c.emission[channel]) ||
                !std::isfinite(c.face_center[channel]) || !std::isfinite(c.discard_position[channel]))
                throw std::runtime_error("Invalid native CUDA face finishing color or position");
        for (float coring : c.coring) if (!std::isfinite(coring))
            throw std::runtime_error("Invalid native CUDA face coring");
        uint64_t light_bytes = lm::size_mul(components, sizeof(float));
        uint64_t patch_bytes = lm::size_mul(c.patches, sizeof(LMNativeFinishPatch));
        GpuMemoryStage memory_stage("VHLT face additions and style selection");
        require_gpu_memory(lm::size_add(lm::size_add(light_bytes, patch_bytes),
            sizeof(LMNativeFinishResult) + 64 + c.capacity * sizeof(float)));
        batch.light.resize(size_t(components)); batch.patches.resize(c.patches);
        read_all(fd, batch.styles.data(), batch.styles.size());
        read_all(fd, batch.light.data(), size_t(light_bytes));
        read_all(fd, batch.patches.data(), size_t(patch_bytes));
        auto check_styles = [](const unsigned char *styles, unsigned count) {
            std::array<bool, 64> seen{};
            for (unsigned s = 0; s < 64; ++s) {
                if (s >= count) {
                    if (styles[s] != 255) throw std::runtime_error("Invalid native CUDA face style tail");
                } else {
                    if (styles[s] >= 64 || seen[styles[s]]) throw std::runtime_error("Invalid native CUDA face style order");
                    seen[styles[s]] = true;
                }
            }
        };
        check_styles(batch.styles.data(), c.styles);
        for (const auto &patch : batch.patches) {
            unsigned count = 0; while (count < 64 && patch.styles[count] != 255) ++count;
            if (!count) throw std::runtime_error("Missing native CUDA patch base style");
            check_styles(patch.styles, count);
        }
        auto start = Clock::now();
        auto &styles = vhlt_aux_input[0], &light = vhlt_aux_input[1], &patches = vhlt_aux_input[2];
        auto &maxima = vhlt_finish_maxima, &metadata = vhlt_aux_output[0];
        styles.upload(batch.styles.data(), batch.styles.size(), stream, device);
        light.upload(batch.light.data(), size_t(light_bytes), stream, device);
        patches.upload(batch.patches.data(), size_t(patch_bytes), stream, device);
        maxima.reserve(c.capacity * sizeof(float)); metadata.reserve(sizeof(LMNativeFinishResult));
        void *prepare[] = {&styles.ptr, &c, &metadata.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_finish_prepare_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prepare, nullptr));
        void *add[] = {&light.ptr, &c, &metadata.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_finish_add_kernel, (c.samples + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, add, nullptr));
        void *maximum[] = {&light.ptr, &c, &metadata.ptr, &maxima.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_finish_maximum_kernel, 1, 1, 1, 64, 1, 1, 0, stream, maximum, nullptr));
        if (c.patches) {
            void *patch[] = {&patches.ptr, &c};
            cuda_check(lm::gpu_api().cuLaunchKernel(native_finish_patch_kernel, (c.patches + 63) / 64,
                1, 1, 64, 1, 1, 0, stream, patch, nullptr));
        }
        void *face[] = {&c, &maxima.ptr, &patches.ptr, &metadata.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_finish_face_kernel, 1, 1, 1, 1, 1, 1, 0, stream, face, nullptr));
        metadata.stage(sizeof batch.result, stream); light.stage(size_t(light_bytes), stream); patches.stage(size_t(patch_bytes), stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
        metadata.read(&batch.result, sizeof batch.result); light.read(batch.light.data(), size_t(light_bytes)); patches.read(batch.patches.data(), size_t(patch_bytes));
        GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply); write_all(fd, &batch.result, sizeof batch.result);
        write_all(fd, batch.light.data(), size_t(light_bytes)); write_all(fd, batch.patches.data(), size_t(patch_bytes));
    }
    void native_reflectivity(LMNativeReflectBatch &batch) {
        DeviceBuffer textures, pixels, palettes, reflectivity;
        textures.upload(batch.textures.data(), batch.textures.size() * sizeof(batch.textures[0]), stream, device);
        pixels.upload(batch.pixels.data(), batch.pixels.size(), stream, device);
        palettes.reserve(size_t(batch.config.textures) * 768 * sizeof(float));
        reflectivity.reserve(batch.reflectivity.size() * sizeof(float));
        void *prepare[] = {&textures.ptr, &batch.config, &palettes.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_reflect_palette_kernel, batch.config.textures, 1, 1,
            256, 1, 1, 0, stream, prepare, nullptr));
        void *sum[] = {&textures.ptr, &pixels.ptr, &palettes.ptr, &batch.config, &reflectivity.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_reflect_sum_kernel, (batch.config.textures * 3 + 63) / 64, 1, 1,
            64, 1, 1, 0, stream, sum, nullptr));
        reflectivity.download(batch.reflectivity.data(), batch.reflectivity.size() * sizeof(float), stream);
    }
    void convert_zhlt_texlights(const std::vector<LMZhltTexlightInput> &input, std::vector<float> &result) {
        GpuMemoryStage memory_stage("ZHLT RAD and info_texlights conversion");
        auto input_bytes = lm::size_mul(input.size(), sizeof(input[0]));
        auto output_bytes = lm::size_mul(input.size(), 3 * sizeof(float));
        require_gpu_memory(lm::size_add(input_bytes, output_bytes));
        DeviceBuffer recipes, converted;
        recipes.upload(input.data(), size_t(input_bytes), stream, device); converted.reserve(size_t(output_bytes));
        unsigned count = unsigned(input.size());
        void *args[] = {&recipes.ptr, &count, &converted.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_texlights_kernel, (count + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, args, nullptr));
        result.resize(input.size() * 3); converted.download(result.data(), size_t(output_bytes), stream);
    }
    void native_create_lights(LMNativeLightBatch &batch) {
        std::array<DeviceBuffer, 11> local;
        auto &buffers = batch.config.family ? local : zhlt_light_buffers;
        auto &nodes = buffers[0], &patches = buffers[1], &entities = buffers[2], &sky_normals = buffers[3];
        auto &sky_weights = buffers[4], &lights = buffers[5], &normals = buffers[6], &weights = buffers[7];
        auto &coring = buffers[8], &total = buffers[9], &errors = buffers[10];
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        auto &config = batch.config;
        unsigned records = config.patches * 2 + config.entities;
        batch.lights.resize(records);
        if (!records) { memcpy(batch.coring.data(), config.coring, sizeof config.coring); return; }
        upload(nodes, batch.nodes); upload(patches, batch.patches); upload(entities, batch.entities);
        upload(sky_normals, batch.sky_normals); upload(sky_weights, batch.sky_weights);
        lights.reserve(size_t(records) * sizeof(LMNativeLightResult)); coring.reserve(sizeof config.coring);
        total.reserve(sizeof(unsigned)); errors.initialize(4, stream, 0);
        auto launch = [&](CUfunction kernel, unsigned count, void **args) {
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
        };
        void *create[] = {&nodes.ptr, &patches.ptr, &entities.ptr, &sky_normals.ptr, &sky_weights.ptr, &config, &lights.ptr, &errors.ptr};
        launch(native_create_lights_kernel, config.patches + config.entities, create);
        void *prefix[] = {&lights.ptr, &entities.ptr, &config, &coring.ptr, &total.ptr, &errors.ptr};
        launch(native_light_prefix_kernel, 1, prefix);
        unsigned error = 0, suns = 0;
        errors.download(&error, 4, stream); total.download(&suns, 4, stream);
        if (error) throw std::runtime_error("Native CUDA light construction failed (" + std::to_string(error) + ")");
        batch.sun_normals.resize(size_t(suns) * 3); batch.sun_weights.resize(suns);
        if (suns) {
            normals.reserve(size_t(suns) * 3 * sizeof(float)); weights.reserve(size_t(suns) * sizeof(float));
            void *finish[] = {&lights.ptr, &sky_normals.ptr, &sky_weights.ptr, &config, &normals.ptr, &weights.ptr, &errors.ptr};
            launch(native_sun_kernel, config.entities, finish);
            errors.download(&error, 4, stream);
            if (error) throw std::runtime_error("Native CUDA sun direction construction failed");
            normals.download(batch.sun_normals.data(), batch.sun_normals.size() * sizeof(float), stream);
            weights.download(batch.sun_weights.data(), batch.sun_weights.size() * sizeof(float), stream);
        }
        lights.download(batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]), stream);
        coring.download(batch.coring.data(), sizeof batch.coring, stream);
    }
    void native_copy(LMNativeCopyBatch &batch) {
        DeviceBuffer nodes, faces, vertices, queries, light, extents, stacks, samples, counts, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(nodes, batch.nodes); upload(faces, batch.faces); upload(vertices, batch.vertices);
        upload(queries, batch.queries); upload(light, batch.light);
        auto &config = batch.config;
        extents.reserve(size_t(config.faces) * sizeof(LMNativeCopyExtent));
        samples.reserve(size_t(config.queries) * 2 * sizeof(LMNativeCopySample));
        counts.reserve(size_t(config.queries) * sizeof(int)); errors.initialize(4, stream, 0);
        constexpr unsigned capacity = 32;
        stacks.reserve(size_t(std::min(capacity, config.queries * 2)) * config.nodes * sizeof(LMNativeCopyStack));
        auto launch = [&](CUfunction kernel, unsigned count, void **args) {
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (count + 31) / 32, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
        };
        void *prepare[] = {&faces.ptr, &vertices.ptr, &config, &extents.ptr, &errors.ptr};
        launch(copy_extent_kernel, config.faces, prepare);
        for (unsigned first = 0; first < config.queries * 2; first += capacity) {
            unsigned count = std::min(capacity, config.queries * 2 - first);
            void *find[] = {&nodes.ptr, &faces.ptr, &extents.ptr, &queries.ptr, &config,
                &first, &count, &stacks.ptr, &samples.ptr, &errors.ptr};
            launch(copy_sample_kernel, count, find);
        }
        unsigned error = 0; errors.download(&error, 4, stream);
        if (error) throw std::runtime_error("Native CUDA model-light sample selection failed (" + std::to_string(error) + ")");
        void *apply[] = {&faces.ptr, &samples.ptr, &config, &light.ptr, &counts.ptr, &errors.ptr};
        launch(copy_apply_kernel, 1, apply);
        errors.download(&error, 4, stream);
        if (error) throw std::runtime_error("Native CUDA model-light copy exceeds lightmap storage");
        light.download(batch.light.data(), batch.light.size(), stream);
        counts.download(batch.counts.data(), batch.counts.size() * sizeof(int), stream);
    }
    void native_sky(int fd) {
        const auto start = Clock::now();
        if (native_sky_weights.empty()) {
            constexpr unsigned total_points = 87396, maximum_points = 65538, maximum_edges = 262140, maximum_triangles = 131072;
            DeviceBuffer points, edges, triangles, areas, corners, counts, offsets, incidence, total, normals, weights, errors;
            points.reserve(size_t(maximum_points) * 3 * sizeof(double)); edges.reserve(size_t(maximum_edges) * sizeof(LMNativeSkyEdge));
            triangles.reserve(size_t(maximum_triangles) * sizeof(LMNativeSkyTriangle)); areas.reserve(size_t(maximum_triangles) * sizeof(double));
            corners.reserve(size_t(maximum_triangles) * 3 * 4); offsets.reserve(size_t(maximum_points + 1) * 4);
            incidence.reserve(size_t(maximum_triangles) * 3 * 4); total.reserve(sizeof(double));
            normals.reserve(size_t(total_points) * 3 * 4); weights.reserve(size_t(total_points) * 4); errors.initialize(4, stream, 0);
            auto launch = [&](CUfunction kernel, unsigned size, void **args) {
                cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (size + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
            };
            void *initialize[] = {&points.ptr, &edges.ptr, &triangles.ptr};
            launch(sky_initialize_kernel, 12, initialize);
            unsigned first = 0;
            for (unsigned level = 1; level <= 8; ++level) {
                unsigned power = 1u << (2 * level), point_count = power + 2, triangle_count = power * 2;
                if (level > 1) {
                    unsigned old_power = power / 4, old_points = old_power + 2, old_edges = old_power * 4 - 4, old_triangles = old_power * 2;
                    unsigned inner_edges = old_edges + old_power * 6;
                    void *prefix[] = {&edges.ptr, &old_edges}; launch(sky_edge_prefix_kernel, 1, prefix);
                    void *split[] = {&points.ptr, &edges.ptr, &old_points, &old_edges}; launch(sky_split_edges_kernel, old_edges, split);
                    void *subdivide[] = {&edges.ptr, &triangles.ptr, &old_triangles, &inner_edges}; launch(sky_split_triangles_kernel, old_triangles, subdivide);
                }
                counts.initialize(size_t(point_count) * 4, stream, 0);
                void *measure[] = {&points.ptr, &edges.ptr, &triangles.ptr, &triangle_count, &areas.ptr, &corners.ptr, &counts.ptr};
                launch(sky_measure_kernel, triangle_count, measure);
                void *prefix[] = {&counts.ptr, &point_count, &areas.ptr, &triangle_count, &offsets.ptr, &total.ptr};
                launch(sky_weight_prefix_kernel, 1, prefix);
                counts.initialize(size_t(point_count) * 4, stream, 0);
                void *scatter[] = {&corners.ptr, &triangle_count, &offsets.ptr, &counts.ptr, &incidence.ptr};
                launch(sky_scatter_kernel, triangle_count, scatter);
                void *finish[] = {&points.ptr, &point_count, &areas.ptr, &offsets.ptr, &incidence.ptr, &total.ptr,
                    &first, &normals.ptr, &weights.ptr, &errors.ptr};
                launch(sky_finish_kernel, point_count, finish); first += point_count;
            }
            unsigned error = 0; errors.download(&error, 4, stream);
            if (error || first != total_points) throw std::runtime_error("CUDA sky geometry construction failed");
            native_sky_normals.resize(size_t(total_points) * 3); native_sky_weights.resize(total_points);
            normals.download(native_sky_normals.data(), native_sky_normals.size() * 4, stream);
            weights.download(native_sky_weights.data(), native_sky_weights.size() * 4, stream);
        }
        GpuReply reply;
        reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        write_all(fd, &reply, sizeof reply);
        write_all(fd, native_sky_normals.data(), native_sky_normals.size() * 4);
        write_all(fd, native_sky_weights.data(), native_sky_weights.size() * 4);
    }
    void qrad_plans(QradPlanBatch &batch) {
        DeviceBuffer faces, face_edges, shared, roots, next, origins, offsets, positions, plans, errors;
        DeviceBuffer scratch_points{false}, scratch_edges{false}, scratch_triangles{false}, scratch_stacks{false}, scratch_lookups{false};
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(faces, batch.faces); upload(face_edges, batch.edges); upload(shared, batch.shared); upload(roots, batch.roots);
        upload(next, batch.next); upload(origins, batch.origins); upload(offsets, batch.offsets); upload(positions, batch.positions);
        auto config = batch.config;
        batch.plans.resize(config.samples); plans.initialize(batch.plans.size() * sizeof(LMIndirectSample), stream, 0);
        errors.initialize(size_t(config.faces) * sizeof(unsigned), stream, 0);
        auto launch = [&](unsigned first, unsigned count, unsigned capacity) {
            scratch_points.reserve(size_t(count) * capacity * sizeof(unsigned));
            scratch_edges.reserve(size_t(count) * capacity * 6 * sizeof(LMQradTriEdge));
            scratch_triangles.reserve(size_t(count) * capacity * 2 * sizeof(LMQradTriTriangle));
            scratch_stacks.reserve(size_t(count) * capacity * 4 * sizeof(unsigned));
            scratch_lookups.reserve(size_t(count) * capacity * 16 * sizeof(unsigned));
            void *args[] = {&faces.ptr, &face_edges.ptr, &shared.ptr, &roots.ptr, &next.ptr, &origins.ptr,
                &offsets.ptr, &positions.ptr, &config, &first, &count, &capacity, &scratch_points.ptr, &scratch_edges.ptr,
                &scratch_triangles.ptr, &scratch_stacks.ptr, &scratch_lookups.ptr, &plans.ptr, &errors.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(qrad_plan_kernel, (count + 3) / 4, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
        };
        size_t available = 0, total = 0;
        cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
        const uint64_t scratch_per_face = 2048ull * (21 * sizeof(unsigned) +
            6 * sizeof(LMQradTriEdge) + 2 * sizeof(LMQradTriTriangle));
        const auto budget = std::min<uint64_t>(512u << 20, available ? available / 8 : 64u << 20);
        const auto batch_faces = unsigned(std::clamp<uint64_t>(budget / scratch_per_face, 1, 1024));
        for (unsigned first = 0; first < config.faces; first += batch_faces)
            launch(first, std::min(batch_faces, config.faces - first), 2048);
        std::vector<unsigned> face_errors(config.faces);
        errors.download(face_errors.data(), face_errors.size() * sizeof(unsigned), stream);
        for (unsigned face = 0; face < config.faces; ++face) {
            unsigned error = face_errors[face];
            // Retry only faces that outgrow their workspace. Preserve every
            // patch and the original traversal order; never reduce lighting
            // detail or send the triangulation back to the CPU.
            unsigned capacity = 2048;
            while (error && !(error & ~(1u | 4u | 128u)) && capacity < (1u << 20)) {
                capacity *= 2;
                launch(face, 1, capacity);
                errors.download(face_errors.data(), face_errors.size() * sizeof(unsigned), stream);
                error = face_errors[face];
            }
            if (!error) continue;
            const char *reason = error == 16 ? "invalid smoothing neighbor" :
                error == 32 ? "invalid patch link" : error == 64 ? "cyclic patch list" :
                error == 128 ? "interpolation workspace limit exceeded" : "triangle construction failed";
            throw std::runtime_error("QRAD CUDA triangulation failed at face " + std::to_string(face) +
                ": " + reason + " (" + std::to_string(error) + ")");
        }
        plans.download(batch.plans.data(), batch.plans.size() * sizeof(LMIndirectSample), stream);
    }
    void qrad_create_lights(QradLightBatch &batch) {
        DeviceBuffer nodes, patches, entities, lights, active, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        auto config = batch.config;
        unsigned count = config.patches + config.entities;
        batch.lights.resize(count); batch.active.resize(count);
        if (!count) return;
        upload(nodes, batch.nodes); upload(patches, batch.patches); upload(entities, batch.entities);
        lights.reserve(size_t(count) * sizeof(LMQradDirectLight)); active.reserve(count); errors.initialize(4, stream, 0);
        void *args[] = {&nodes.ptr, &patches.ptr, &entities.ptr, &config, &lights.ptr, &active.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_create_lights_kernel, (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0; errors.download(&error, 4, stream);
        if (error) throw std::runtime_error("QRAD CUDA light construction failed (" + std::to_string(error) + ")");
        lights.download(batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]), stream);
        active.download(batch.active.data(), batch.active.size(), stream);
    }
    void qrad_samples(QradSampleBatch &batch) {
        DeviceBuffer faces, edges, geometry, shared, grids, nodes, leaves, mappings, groups, queries, totals, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(faces, batch.faces); upload(edges, batch.edges); upload(geometry, batch.geometry);
        upload(shared, batch.shared); upload(grids, batch.grids); upload(nodes, batch.nodes); upload(leaves, batch.leaf_offsets);
        auto config = batch.config;
        mappings.reserve(size_t(config.faces) * sizeof(LMQradSampleMapping)); totals.initialize(8, stream, 0); errors.initialize(4, stream, 0);
        void *prepare[] = {&faces.ptr, &edges.ptr, &geometry.ptr, &grids.ptr, &config, &mappings.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_sample_mapping_kernel, (config.faces + 127) / 128, 1, 1, 128, 1, 1, 0, stream, prepare, nullptr));
        auto check = [&] {
            unsigned error = 0; errors.download(&error, 4, stream);
            if (error) throw std::runtime_error("QRAD CUDA sample geometry failed (" + std::to_string(error) + ")");
        };
        check();
        void *prefix[] = {&mappings.ptr, &config.faces, &totals.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_sample_prefix_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prefix, nullptr));
        check();
        unsigned counts[2]; totals.download(counts, sizeof counts, stream);
        batch.groups.resize(counts[0]); batch.queries.resize(counts[1]); batch.mappings.resize(config.faces);
        groups.reserve(batch.groups.size() * sizeof(batch.groups[0])); queries.reserve(batch.queries.size() * sizeof(batch.queries[0]));
        void *place[] = {&faces.ptr, &mappings.ptr, &nodes.ptr, &leaves.ptr, &config, &groups.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_sample_points_kernel, config.faces, 1, 1, 64, 1, 1, 0, stream, place, nullptr));
        check();
        void *sample[] = {&faces.ptr, &edges.ptr, &geometry.ptr, &shared.ptr, &grids.ptr, &mappings.ptr, &config, &groups.ptr, &queries.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_sample_queries_kernel, config.faces, 1, 1, 64, 1, 1, 0, stream, sample, nullptr));
        mappings.download(batch.mappings.data(), batch.mappings.size() * sizeof(batch.mappings[0]), stream);
        groups.download(batch.groups.data(), batch.groups.size() * sizeof(batch.groups[0]), stream);
        queries.download(batch.queries.data(), batch.queries.size() * sizeof(batch.queries[0]), stream);
    }
    bool qrad_geometry(QradGeometryBatch &batch, bool cache = false) {
        std::string key;
        if (cache) {
            Hash hash; hash.add(batch.config);
            for (auto face : batch.faces) {
                // Emission affects subdivision only through this exact predicate.
                // Fresh colors are applied by the worker after restoring geometry.
                const bool emitting = face.emission[0] != 0 || face.emission[1] != 0 || face.emission[2] != 0;
                face.emission[0] = emitting ? 1.0f : 0.0f;
                face.emission[1] = face.emission[2] = 0.0f;
                hash.add(face);
            }
            auto add = [&](const auto &values) { hash.add(values.data(), values.size() * sizeof(values[0])); };
            add(batch.edges); add(batch.edge_offsets); add(batch.occurrences); add(batch.order);
            key = hash.finish();
            for (auto &entry : qrad_geometry_cache) if (entry.key == key) {
                entry.used = ++qrad_geometry_cache_clock;
                batch.totals = entry.output.totals;
                batch.face_results = entry.output.face_results;
                batch.edge_results = entry.output.edge_results;
                batch.patches = entry.output.patches;
                batch.vertices = entry.output.vertices;
                return true;
            }
        }
        build_qrad_geometry(batch);
        const uint64_t bytes = uint64_t(batch.face_results.size()) * sizeof(batch.face_results[0]) +
            uint64_t(batch.edge_results.size()) * sizeof(batch.edge_results[0]) +
            uint64_t(batch.patches.size()) * sizeof(batch.patches[0]) + uint64_t(batch.vertices.size()) * sizeof(float);
        constexpr uint64_t budget = 128u << 20;
        if (cache && bytes <= budget) {
            while (!qrad_geometry_cache.empty() &&
                   (qrad_geometry_cache.size() >= 4 || bytes > budget - qrad_geometry_cache_bytes)) {
                auto oldest = std::min_element(qrad_geometry_cache.begin(), qrad_geometry_cache.end(),
                    [](const auto &a, const auto &b) { return a.used < b.used; });
                qrad_geometry_cache_bytes -= oldest->bytes;
                qrad_geometry_cache.erase(oldest);
            }
            QradGeometryCache entry;
            entry.key = std::move(key); entry.bytes = bytes; entry.used = ++qrad_geometry_cache_clock;
            entry.output.totals = batch.totals;
            entry.output.face_results = batch.face_results;
            entry.output.edge_results = batch.edge_results;
            entry.output.patches = batch.patches;
            entry.output.vertices = batch.vertices;
            qrad_geometry_cache.push_back(std::move(entry));
            qrad_geometry_cache_bytes += bytes;
        }
        return false;
    }
    void build_qrad_geometry(QradGeometryBatch &batch) {
        DeviceBuffer faces, edges, offsets, occurrences, order, metadata, edge_results, patches, vertices, totals, errors;
        // A private 64-winding stack per CUDA thread reserves local backing
        // across the whole GPU. Only the active face batch needs this storage.
        DeviceBuffer stacks{false};
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(faces, batch.faces); upload(edges, batch.edges); upload(offsets, batch.edge_offsets);
        upload(occurrences, batch.occurrences); upload(order, batch.order);
        auto config = batch.config;
        stacks.reserve(size_t(std::min(256u, config.faces)) * 64 * sizeof(LMQradSubdivision));
        metadata.initialize(size_t(config.faces) * sizeof(LMQradGeometryFaceResult), stream, 0);
        totals.initialize(sizeof(LMQradGeometryTotals), stream, 0);
        LMQradGeometryError initial_error{0, ~0u, 0, 0};
        errors.upload(&initial_error, sizeof initial_error, stream, device);
        auto calculate = [&](unsigned generate) {
            for (unsigned first = 0; first < config.faces; first += 256) {
                unsigned count = std::min(256u, config.faces - first);
                void *args[] = {&faces.ptr, &edges.ptr, &config, &first, &count, &generate, &metadata.ptr,
                    &patches.ptr, &vertices.ptr, &stacks.ptr, &errors.ptr};
                cuda_check(lm::gpu_api().cuLaunchKernel(qrad_geometry_kernel, (count + 31) / 32, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
            }
        };
        auto check = [&](const char *stage) {
            LMQradGeometryError error{}; errors.download(&error, sizeof error, stream);
            if (!error.flags) return;
            const char *reason = "unknown geometry failure";
            switch (error.code) {
            case 1: reason = "input winding must have 3 to 128 points"; break;
            case 2: reason = "per-face subdivision capacity exceeded"; break;
            case 4: reason = "winding split failed"; break;
            case 8: reason = "generated geometry differs from the counting pass"; break;
            case 16: reason = "QRAD's 65,536-patch limit exceeded; -vhlt or -sdhlt supports larger patch counts"; break;
            case 32: reason = "winding cleanup left fewer than two points"; break;
            case 64: reason = "geometry vertex limit exceeded"; break;
            }
            const char *quantity = error.code == 16 ? "patches" : error.code == 64 ? "vertices" : "winding points";
            throw std::runtime_error("QRAD CUDA geometry failed during " + std::string(stage) +
                " at face " + std::to_string(error.face) + ": " + reason +
                " (" + std::to_string(error.points) + " " + quantity + "; flags " + std::to_string(error.flags) + ")");
        };
        calculate(0); check("patch counting");
        void *prefix[] = {&order.ptr, &config, &metadata.ptr, &totals.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_geometry_prefix_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prefix, nullptr));
        check("patch indexing"); totals.download(&batch.totals, sizeof batch.totals, stream);
        batch.patches.resize(batch.totals.patches); batch.vertices.resize(size_t(batch.totals.vertices) * 3);
        patches.reserve(batch.patches.size() * sizeof(batch.patches[0])); vertices.reserve(batch.vertices.size() * 4);
        calculate(1); check("patch generation");
        edge_results.reserve(size_t(config.edge_ids) * sizeof(LMQradGeometryEdgeResult));
        if (config.edge_ids) {
            void *pair[] = {&faces.ptr, &metadata.ptr, &offsets.ptr, &occurrences.ptr, &config, &edge_results.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(qrad_geometry_edges_kernel, (config.edge_ids + 127) / 128, 1, 1,
                128, 1, 1, 0, stream, pair, nullptr));
        }
        batch.face_results.resize(config.faces); batch.edge_results.resize(config.edge_ids);
        metadata.download(batch.face_results.data(), batch.face_results.size() * sizeof(batch.face_results[0]), stream);
        edge_results.download(batch.edge_results.data(), batch.edge_results.size() * sizeof(batch.edge_results[0]), stream);
        patches.download(batch.patches.data(), batch.patches.size() * sizeof(batch.patches[0]), stream);
        vertices.download(batch.vertices.data(), batch.vertices.size() * 4, stream);
    }
    void complete_zhlt_facelights(LMZhltFaceLightingBatch &batch) {
        GpuMemoryStage memory_stage("ZHLT face accumulation and patch feedback");
        auto &faces = zhlt_face_buffers[0], &patches = zhlt_face_buffers[1], &points = zhlt_face_buffers[2];
        auto &vertices = zhlt_face_buffers[3], &indices = zhlt_face_buffers[4], &weights = zhlt_face_buffers[5];
        auto &offsets = zhlt_face_buffers[6], &styles = zhlt_face_buffers[7], &light = zhlt_face_buffers[8];
        auto &output = zhlt_face_buffers[9], &results = zhlt_face_buffers[10], &bounds = zhlt_face_buffers[11];
        auto &errors = zhlt_face_buffers[12];
        uint64_t required = 0;
        auto account = [&](const DeviceBuffer &buffer, size_t bytes) {
            if (bytes > buffer.capacity) required = lm::size_add(required, bytes - buffer.capacity);
        };
        unsigned index = 0;
        lm_zhlt_face_lighting_inputs(batch, [&](const auto &values) {
            account(zhlt_face_buffers[index++], lm::size_mul(values.size(), sizeof(values[0])));
        });
        account(output, lm::size_mul(batch.config.points, sizeof(LMZhltFaceLightValue)));
        account(results, lm::size_mul(batch.config.faces, sizeof(LMZhltFaceLightResult)));
        account(bounds, lm::size_mul(batch.config.patches, 6 * sizeof(float)));
        account(errors, sizeof(unsigned));
        require_gpu_memory(required);
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(faces, batch.faces); upload(patches, batch.patches); upload(points, batch.points); upload(vertices, batch.vertices);
        upload(indices, batch.indices); upload(weights, batch.weights); upload(offsets, batch.offsets);
        upload(styles, batch.styles); upload(light, batch.light);
        auto config = batch.config;
        batch.samples.resize(config.points); batch.results.resize(config.faces);
        output.initialize(batch.samples.size() * sizeof(batch.samples[0]), stream, 0);
        results.reserve(batch.results.size() * sizeof(batch.results[0]));
        bounds.reserve(size_t(config.patches) * 6 * sizeof(float)); errors.initialize(4, stream, 0);
        if (config.patches) {
            void *args[] = {&patches.ptr, &vertices.ptr, &config.patches, &bounds.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_face_bounds_kernel, (config.patches + 127) / 128,
                1, 1, 128, 1, 1, 0, stream, args, nullptr));
        }
        void *args[] = {&config, &faces.ptr, &patches.ptr, &points.ptr, &bounds.ptr, &indices.ptr,
            &weights.ptr, &offsets.ptr, &styles.ptr, &light.ptr, &output.ptr, &results.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_face_light_kernel, (config.faces + 63) / 64,
            1, 1, 64, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("ZHLT CUDA face processing failed (" + std::to_string(error) + ")");
        output.download(batch.samples.data(), batch.samples.size() * sizeof(batch.samples[0]), stream);
        results.download(batch.results.data(), batch.results.size() * sizeof(batch.results[0]), stream);
        patches.download(batch.patches.data(), batch.patches.size() * sizeof(batch.patches[0]), stream);
    }
    unsigned zhlt_layout(std::vector<LMZhltLightmapLayout> &faces) {
        GpuMemoryStage memory_stage("ZHLT lightmap layout");
        require_gpu_memory(lm::size_add(lm::size_mul(faces.size(), sizeof(faces[0])), 2 * sizeof(unsigned)));
        DeviceBuffer values, total, errors;
        values.upload(faces.data(), faces.size() * sizeof(faces[0]), stream, device);
        total.initialize(sizeof(unsigned), stream, 0); errors.initialize(sizeof(unsigned), stream, 0);
        unsigned count = unsigned(faces.size()), limit = lm::zhlt_limits.lighting;
        void *merge_args[] = {&values.ptr, &count};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_layout_styles_kernel, (count + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, merge_args, nullptr));
        void *prefix_args[] = {&values.ptr, &count, &limit, &total.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_layout_prefix_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prefix_args, nullptr));
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("ZHLT CUDA lightmap layout exceeds the compiler lighting-data limit");
        unsigned size = 0; total.download(&size, sizeof size, stream);
        values.download(faces.data(), faces.size() * sizeof(faces[0]), stream);
        return size;
    }
    bool zhlt_interpolation(LMZhltInterpolationBatch &batch, std::vector<LMZhltInterpResult> &result, bool cache = false) {
        GpuMemoryStage memory_stage("ZHLT interpolation structures and samples");
        const size_t plan_bytes = lm::size_mul(batch.samples.size(), sizeof(LMZhltInterpPlan));
        const std::string key = cache && !batch.config.audit && plan_bytes <= (64ull << 20) ?
            lm::zhlt_interpolation_plan_key(batch) : std::string{};
        const bool reused = !key.empty() && key == zhlt_interpolation_plan_key;
        // Independent validation owns fresh geometry/scratch and never reads
        // the retained plans. It also never overwrites their allocation.
        if (!reused && !key.empty()) zhlt_interpolation_plan_key.clear();
        auto &faces = zhlt_interpolation_faces, &patches = zhlt_interpolation_patches;
        auto &samples = zhlt_interpolation_samples, &output = zhlt_interpolation_output;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        auto config = batch.config;
        auto replay = [&] {
            unsigned count = unsigned(batch.samples.size());
            result.resize(count); output.reserve(size_t(count) * sizeof(result[0]));
            void *args[] = {&faces.ptr, &patches.ptr, &config, &samples.ptr, &count, &zhlt_interpolation_plans.ptr, &output.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_interpolation_plan_replay_kernel,
                (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
            output.download(result.data(), result.size() * sizeof(result[0]), stream);
        };
        if (reused) {
            upload(faces, batch.faces); upload(patches, batch.patches); upload(samples, batch.samples);
            replay(); return true;
        }
        uint64_t required = sizeof(LMZhltInterpConfig) + sizeof(unsigned);
        lm_zhlt_interpolation_inputs(batch, [&](const auto &values) {
            required = lm::size_add(required, lm::size_mul(values.size(), sizeof(values[0])));
        });
        // Existing input capacities already occupy VRAM; only growth needs
        // fresh headroom. Geometry/scratch buffers remain independent of plans.
        const uint64_t retained = std::min(faces.capacity, batch.faces.size() * sizeof(batch.faces[0])) +
            std::min(patches.capacity, batch.patches.size() * sizeof(batch.patches[0])) +
            std::min(samples.capacity, batch.samples.size() * sizeof(batch.samples[0]));
        require_gpu_memory(required - retained);
        DeviceBuffer walls, points, surfaces, edges, indices, configuration, errors;
        DeviceBuffer scratch{false};
        upload(faces, batch.faces); upload(patches, batch.patches); upload(samples, batch.samples);
        upload(surfaces, batch.surfaces); upload(edges, batch.edges); upload(indices, batch.indices);
        configuration.upload(&config, sizeof config, stream, device); errors.initialize(sizeof(unsigned), stream, 0);
        void *count_args[] = {&config, &faces.ptr, &surfaces.ptr, &edges.ptr, &patches.ptr, &indices.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_triangulation_count_kernel, (config.faces + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, count_args, nullptr));
        void *prefix_args[] = {&configuration.ptr, &faces.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_triangulation_prefix_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prefix_args, nullptr));
        unsigned error = 0; errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("ZHLT CUDA triangulation counting failed (" + std::to_string(error) + ")");
        configuration.download(&config, sizeof config, stream); batch.config = config;
        size_t scratch_per_sample = size_t(config.max_points) * 2 * sizeof(LMZhltDistance);
        size_t available = 0, total = 0; cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
        uint64_t scratch_budget = std::min<uint64_t>(1ull << 30, available ? available / 8 : 64u << 20);
        unsigned capacity = scratch_per_sample ? unsigned(std::max<uint64_t>(1, std::min<uint64_t>(available ? 65536 : 4096, scratch_budget / scratch_per_sample))) : 65536;
        capacity = unsigned(std::min<size_t>(capacity, batch.samples.size()));
        required = lm::size_add(lm::size_mul(config.points, sizeof(unsigned)), lm::size_mul(config.walls, sizeof(LMZhltInterpWall)));
        required = lm::size_add(required, lm::size_mul(capacity, scratch_per_sample));
        const size_t output_bytes = lm::size_mul(batch.samples.size(), sizeof(LMZhltInterpResult));
        required = lm::size_add(required, output_bytes > output.capacity ? output_bytes - output.capacity : 0);
        require_gpu_memory(required);
        points.reserve(size_t(config.points) * sizeof(unsigned)); walls.reserve(size_t(config.walls) * sizeof(LMZhltInterpWall));
        void *build_args[] = {&config, &faces.ptr, &surfaces.ptr, &edges.ptr, &patches.ptr,
            &indices.ptr, &points.ptr, &walls.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(zhlt_triangulation_build_kernel, (config.faces + 127) / 128,
            1, 1, 128, 1, 1, 0, stream, build_args, nullptr));
        errors.download(&error, sizeof error, stream);
        if (error) throw std::runtime_error("ZHLT CUDA triangulation construction failed (" + std::to_string(error) + ")");
        result.resize(batch.samples.size()); output.reserve(result.size() * sizeof(result[0]));
        scratch.reserve(size_t(capacity) * scratch_per_sample);
        cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
        const size_t plan_growth = plan_bytes > zhlt_interpolation_plans.capacity ? plan_bytes - zhlt_interpolation_plans.capacity : 0;
        const bool build_plan = !key.empty() && (!plan_growth || available >= plan_growth + (64ull << 20));
        if (build_plan) zhlt_interpolation_plans.reserve(plan_bytes);
        for (size_t first = 0; first < batch.samples.size(); first += capacity) {
            unsigned count = unsigned(std::min<size_t>(capacity, batch.samples.size() - first));
            CUdeviceptr input = samples.ptr + first * sizeof(LMNativeLightmapSample);
            CUdeviceptr destination = build_plan ? zhlt_interpolation_plans.ptr + first * sizeof(LMZhltInterpPlan) :
                output.ptr + first * sizeof(LMZhltInterpResult);
            void *args[] = {&faces.ptr, &patches.ptr, &walls.ptr, &points.ptr, &config, &input, &count, &scratch.ptr, &destination};
            cuda_check(lm::gpu_api().cuLaunchKernel(build_plan ? zhlt_interpolation_plan_build_kernel : zhlt_interpolation_kernel,
                (count + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
        }
        if (build_plan) { replay(); zhlt_interpolation_plan_key = key; }
        else output.download(result.data(), result.size() * sizeof(result[0]), stream);
        if (config.audit) {
            batch.walls.resize(config.walls); batch.points.resize(config.points);
            faces.download(batch.faces.data(), batch.faces.size() * sizeof(batch.faces[0]), stream);
            walls.download(batch.walls.data(), batch.walls.size() * sizeof(batch.walls[0]), stream);
            points.download(batch.points.data(), batch.points.size() * sizeof(batch.points[0]), stream);
        }
        return false;
    }
    void native_interpolation(const LMNativeInterpolationBatch &batch, std::vector<float> &result) {
        DeviceBuffer surfaces, edges, faces, locals, wedges, hulls, patches, neighbors, vertices, samples, output, errors;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(surfaces, batch.surfaces); upload(edges, batch.edges); upload(faces, batch.faces);
        upload(locals, batch.locals); upload(wedges, batch.wedges); upload(hulls, batch.hulls);
        upload(patches, batch.patches); upload(neighbors, batch.neighbors); upload(vertices, batch.vertices);
        upload(samples, batch.samples);
        LMNativeInterpDeviceScene scene{};
        scene.config = batch.config;
        scene.surfaces = reinterpret_cast<decltype(scene.surfaces)>(surfaces.ptr);
        scene.edges = reinterpret_cast<decltype(scene.edges)>(edges.ptr); scene.faces = reinterpret_cast<decltype(scene.faces)>(faces.ptr);
        scene.locals = reinterpret_cast<decltype(scene.locals)>(locals.ptr); scene.wedges = reinterpret_cast<decltype(scene.wedges)>(wedges.ptr);
        scene.hulls = reinterpret_cast<decltype(scene.hulls)>(hulls.ptr); scene.patches = reinterpret_cast<decltype(scene.patches)>(patches.ptr);
        scene.neighbors = reinterpret_cast<decltype(scene.neighbors)>(neighbors.ptr); scene.vertices = reinterpret_cast<decltype(scene.vertices)>(vertices.ptr);
        unsigned count = lm::checked_cast<unsigned>(batch.samples.size());
        result.resize(size_t(count) * 3); output.reserve(result.size() * 4); errors.initialize(4, stream, 0);
        void *args[] = {&scene, &samples.ptr, &count, &output.ptr, &errors.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_interpolation_kernel, (count + 63) / 64, 1, 1,
                                               64, 1, 1, 0, stream, args, nullptr));
        unsigned error = 0;
        errors.download(&error, 4, stream);
        if (error) throw std::runtime_error("Native CUDA interpolation failed (" + std::to_string(error) + ")");
        output.download(result.data(), result.size() * 4, stream);
    }
    void native_direct_session(int fd, const LMNativeDirectBatch &batch, LMNativeDirectOutput *retained = nullptr) {
        const auto setup_start = Clock::now();
        bool cache_enabled = batch.config.cache && !batch.config.family && batch.config.face_batch == 1;
        const auto key = cache_enabled ? lm::zhlt_direct_key(batch) : std::string{};
        bool new_scene = key != zhlt_direct_cache_key || !cache_enabled;
        if (new_scene) {
            zhlt_direct_frames.clear(); zhlt_direct_cache_bytes = 0; zhlt_direct_cache_budget = 0;
            zhlt_direct_cache_saturated = false;
            zhlt_direct_cache_key = key;
        }
        NativeDirectBuffers local_buffers;
        if (!batch.config.family && !zhlt_direct_workspace) zhlt_direct_workspace = std::make_unique<NativeDirectBuffers>();
        auto &buffers = batch.config.family ? local_buffers : *zhlt_direct_workspace;
        auto &geometry = buffers.geometry;
        auto &lights = buffers.lights, &faces = buffers.faces, &cones = buffers.cones;
        auto &sun_normals = buffers.sun_normals, &sun_weights = buffers.sun_weights;
        auto &legacy_faces = buffers.legacy_faces, &legacy_vertices = buffers.legacy_vertices, &legacy_sky = buffers.legacy_sky;
        auto &pvs_table = buffers.pvs_table;
        LMNativeDirectDeviceScene scene{};
        scene.config = batch.config;
        const bool static_reuse = cache_enabled && buffers.scene_key == key;
        if (!static_reuse) { buffers.scene_key.clear(); buffers.geometry_scene = geometry.upload(batch.geometry, stream, device); }
        scene.geometry = buffers.geometry_scene;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(lights, batch.lights);
        if (!static_reuse) {
            upload(faces, batch.faces); upload(cones, batch.cones);
            upload(sun_normals, batch.sun_normals); upload(sun_weights, batch.sun_weights);
            upload(legacy_faces, batch.legacy_faces); upload(legacy_vertices, batch.legacy_vertices); upload(legacy_sky, batch.legacy_sky);
            upload(pvs_table, batch.pvs);
            buffers.scene_key = key;
        }
        scene.lights = reinterpret_cast<decltype(scene.lights)>(lights.ptr); scene.faces = reinterpret_cast<decltype(scene.faces)>(faces.ptr);
        scene.cones = reinterpret_cast<decltype(scene.cones)>(cones.ptr); scene.sun_normals = reinterpret_cast<decltype(scene.sun_normals)>(sun_normals.ptr);
        scene.sun_weights = reinterpret_cast<decltype(scene.sun_weights)>(sun_weights.ptr);
        scene.legacy_faces = reinterpret_cast<decltype(scene.legacy_faces)>(legacy_faces.ptr);
        scene.legacy_vertices = reinterpret_cast<decltype(scene.legacy_vertices)>(legacy_vertices.ptr);
        scene.legacy_sky = reinterpret_cast<decltype(scene.legacy_sky)>(legacy_sky.ptr);
        scene.pvs_table = reinterpret_cast<decltype(scene.pvs_table)>(pvs_table.ptr);
        std::vector<unsigned> sky_indices;
        for (unsigned i = 0; i < batch.lights.size(); ++i)
            if (batch.lights[i].type == 3) sky_indices.push_back(i);
        auto &sky_lights = buffers.sky_lights;
        upload(sky_lights, sky_indices);
        unsigned sky_count = unsigned(sky_indices.size()), light_count = unsigned(batch.lights.size());
        bool used_styles[256]{}; unsigned style_capacity = 0;
        for (const auto &light : batch.lights) if (light.style < 255 && !used_styles[light.style]) {
            used_styles[light.style] = true; ++style_capacity;
        }
        style_capacity = std::max(1u, style_capacity);
        // Shadow models can route an ordinary style-zero light to their own
        // style. This bounds transport storage only; device math keeps all 64.
        std::array<bool, 64> vhlt_scene_styles{};
        for (const auto &light : batch.lights) if (light.style < 64) vhlt_scene_styles[light.style] = true;
        for (const auto &model : batch.geometry.shadow.models)
            if (model.style >= 0 && model.style < 64) vhlt_scene_styles[model.style] = true;
        // A negative coring threshold admits an untouched zero accumulator.
        for (unsigned s = 0; s < 64; ++s)
            if (!(batch.config.coring[s] >= 0)) vhlt_scene_styles[s] = true;
        bool small_streaming = !batch.config.family && batch.config.face_batch == 1 && style_capacity <= 4;
        // Build this optional visibility cache only after observing the same
        // scene again. First-use probes retain the existing streaming path.
        bool repeated_scene = cache_enabled && !new_scene;
        if (repeated_scene && zhlt_direct_frames.empty()) {
            size_t available = 0, total = 0; cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
            zhlt_direct_cache_budget = std::min<uint64_t>({2ull << 30, available / 4, lm::available_resources().second / 8});
#ifdef RB_GPU_TESTS
            if (const char *value = getenv("RB_TEST_DIRECT_CACHE_BYTES")) {
                size_t consumed = 0; auto limit = std::stoull(value, &consumed);
                if (consumed != strlen(value)) throw std::invalid_argument("Invalid test direct-cache budget");
                zhlt_direct_cache_budget = std::min<uint64_t>(zhlt_direct_cache_budget, limit);
            }
#endif
        }
        GpuReply ready;
        ready.seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
        write_all(fd, &ready, sizeof ready);
        auto &queries = buffers.queries, &masks = buffers.masks, &initial = buffers.initial;
        auto &counts = buffers.counts, &offsets = buffers.offsets, &out_styles = buffers.out_styles, &out_light = buffers.out_light;
        auto &errors = buffers.errors, &values = buffers.values, &pairs = buffers.pairs, &sums = buffers.sums;
        auto &sky_choice = buffers.sky_choice, &modern_sky_pairs = buffers.modern_sky_pairs;
        auto &modern_step_indices = buffers.modern_step_indices;
        auto &replay_styles = buffers.replay_styles, &replay_light = buffers.replay_light;
        auto &wide_ranges = buffers.wide_ranges, &wide_styles = buffers.wide_styles;
        if (batch.config.face_batch == 2) wide_styles.initialize(size_t(batch.config.faces) * 4, stream);
        auto launch = [&](CUfunction kernel, unsigned work, void **args) {
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (work + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
        };
        GpuKernelProfile kernel_profile;
        size_t frame_index = 0;
        std::vector<LMNativeDirectQuery> cache_input; size_t cache_cursor = 0;
        for (;;) {
            GpuHeader frame;
            bool cache_frame = cache_cursor < cache_input.size();
            if (cache_frame) {
                frame.magic = native_direct_gpu_magic; frame.rows = unsigned(std::min<size_t>(vhlt_cache_direct_query_limit, cache_input.size() - cache_cursor));
            } else read_all(fd, &frame, sizeof frame);
            if (frame.magic == vhlt_finish_batch_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT finish batch");
                kernel_profile.service("finish", [&] { vhlt_finish_batch_session(fd, frame); }); continue;
            }
            if (frame.magic == vhlt_filter_feedback_batch_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT filter batch");
                kernel_profile.service("filter_feedback", [&] { vhlt_filter_feedback_batch_session(fd, frame); }); continue;
            }
            if (frame.magic == native_filter_gpu_magic || frame.magic == vhlt_filter_feedback_gpu_magic) {
                if (!batch.config.family) throw std::runtime_error("Legacy direct session cannot filter VHLT samples");
                native_filter_session(fd, frame);
                continue;
            }
            if (frame.magic == native_feedback_gpu_magic) {
                if (!batch.config.family) throw std::runtime_error("Legacy direct session cannot collect VHLT patch feedback");
                native_feedback_session(fd, frame);
                continue;
            }
            if (frame.magic == native_finish_gpu_magic) {
                if (!batch.config.family) throw std::runtime_error("Legacy direct session cannot finish VHLT faces");
                native_finish_session(fd, frame);
                continue;
            }
            if (frame.magic == native_compose_gpu_magic) {
                if (!batch.config.family) throw std::runtime_error("Legacy direct session cannot compose VHLT samples");
                native_compose_session(fd, frame);
                continue;
            }
            if (frame.magic == vhlt_coordinate_batch_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT coordinate batch");
                kernel_profile.service("coordinates", [&] { vhlt_coordinate_batch_session(fd, frame); }); continue;
            }
            if (frame.magic == vhlt_cache_coordinates_gpu_magic) {
                if (!batch.config.family) throw std::runtime_error("Legacy direct session cannot build VHLT cache coordinates");
                kernel_profile.service("coordinates", [&] { vhlt_cache_coordinate_session(fd, frame); });
                continue;
            }
            if (frame.magic == vhlt_normals_gpu_magic) {
                if (!batch.config.family) throw std::runtime_error("Legacy direct session cannot evaluate VHLT normals");
                vhlt_normal_session(fd, frame);
                continue;
            }
            if (frame.magic == vhlt_leaf_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT direct session cannot classify VHLT BSP leaves");
                vhlt_leaf_session(fd, frame);
                continue;
            }
            if (frame.magic == vhlt_fragment_query_gpu_magic || frame.magic == vhlt_fragment_evaluation_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT direct session cannot place VHLT fragments");
                kernel_profile.service("surface_positions", [&] { vhlt_fragment_query_session(fd, frame); });
                continue;
            }
            if (frame.magic == vhlt_cache_geometry_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT cache geometry frame");
                vhlt_cache_geometry_session(fd, frame); continue;
            }
            if (frame.magic == vhlt_cache_lighting_gpu_magic || frame.magic == vhlt_cache_batch_gpu_magic) {
                if (batch.config.family != 1 || batch.config.pvs_rows || batch.config.query_cache)
                    throw std::runtime_error("Invalid VHLT combined cache lighting scene");
                unsigned texture = 0; std::vector<LMVhltCacheLightingJob> jobs;
                std::vector<LMVhltCacheGeometrySample> samples;
                kernel_profile.service("cache_geometry", [&] {
                    samples = frame.magic == vhlt_cache_batch_gpu_magic ? vhlt_cache_geometry_session(fd, frame, nullptr, &jobs) :
                        vhlt_cache_geometry_session(fd, frame, &texture);
                });
                unsigned stride = (vhlt_pvs_config.world_leaves + 7) / 8;
                if (texture >= batch.config.textures || stride != batch.config.pvs_stride ||
                    !vhlt_pvs_decoded.ptr || vhlt_pvs_decoded.capacity < size_t(vhlt_pvs_config.leaves) * stride)
                    throw std::runtime_error("Invalid VHLT combined cache lighting texture/visibility");
                cache_input.clear(); cache_cursor = 0;
                size_t job_index = 0;
                for (unsigned sample_index = 0; sample_index < samples.size(); ++sample_index) {
                    const auto &sample = samples[sample_index];
                    if (!jobs.empty()) {
                        while (sample_index >= jobs[job_index].first + jobs[job_index].count) ++job_index;
                        texture = jobs[job_index].texture;
                        if (texture >= batch.config.textures) throw std::runtime_error("Invalid batched VHLT cache texture");
                    }
                    if (sample.surface >= batch.config.faces || sample.leaf >= vhlt_pvs_config.leaves || sample.wallflags > 3)
                        throw std::runtime_error("Invalid VHLT combined cache geometry result");
                    if (sample.wallflags & 2) continue;
                    LMNativeDirectQuery query{}; query.face = sample.surface; query.texture = texture; query.pvs_row = sample.leaf;
                    memcpy(query.position, sample.position, sizeof query.position); memcpy(query.normal, sample.normal, sizeof query.normal);
                    memset(query.styles, 255, sizeof query.styles); cache_input.push_back(query);
                }
                continue;
            }
            if (frame.magic == vhlt_back_position_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT direct session cannot place translucent back samples");
                vhlt_back_position_session(fd, frame);
                continue;
            }
            if (frame.magic == vhlt_sample_propagation_gpu_magic) {
                if (batch.config.family != 1) throw std::runtime_error("Non-VHLT direct session cannot propagate VHLT samples");
                vhlt_sample_propagation_session(fd, frame); continue;
            }
            unsigned query_limit = cache_frame ? vhlt_cache_direct_query_limit : batch.config.face_batch ? native_direct_face_query_limit : 4096;
            if (frame.magic != native_direct_gpu_magic || frame.rows > query_limit || frame.entries > uint64_t(frame.rows) * 64 * 3)
                throw std::runtime_error("Invalid native CUDA direct batch");
            if (!frame.rows) {
                if (frame_index < zhlt_direct_frames.size()) {
                    for (size_t i = frame_index; i < zhlt_direct_frames.size(); ++i)
                        zhlt_direct_cache_bytes -= zhlt_direct_frames[i]->bytes;
                    zhlt_direct_frames.resize(frame_index);
                    zhlt_direct_cache_saturated = false;
                }
                kernel_profile.save(light_count, sky_count, batch.config.softsky);
                GpuReply done; write_all(fd, &done, sizeof done); return;
            }
            std::string input_key;
            bool input_reused = false;
            if (batch.config.query_cache) {
                if (frame.entries) throw std::runtime_error("ZHLT cached queries cannot contain initial lighting");
                input_key.resize(64); read_all(fd, input_key.data(), input_key.size());
                if (input_key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid ZHLT query cache key");
                input_reused = repeated_scene && frame_index < zhlt_direct_frames.size() &&
                    zhlt_direct_frames[frame_index]->ready && zhlt_direct_frames[frame_index]->key == input_key;
                GpuReply ready; ready.status = input_reused ? 0 : 1; write_all(fd, &ready, sizeof ready);
            }
            std::vector<LMNativeDirectQuery> input(input_reused ? 0 : frame.rows);
            Bytes pvs(cache_frame || batch.config.pvs_rows ? 0 : size_t(frame.rows) * batch.config.pvs_stride);
            std::vector<float> seed(frame.entries);
            if (cache_frame) {
                memcpy(input.data(), cache_input.data() + cache_cursor, input.size() * sizeof(input[0]));
                cache_cursor += frame.rows;
            } else {
                read_all(fd, input.data(), input.size() * sizeof(input[0]));
                read_all(fd, pvs.data(), pvs.size()); read_all(fd, seed.data(), seed.size() * 4);
            }
            // Mode one keys raw query bytes. Mode two uses the worker's
            // complete sampling-input key plus ordered sample/face indices.
            if (batch.config.query_cache == 1 && !input_reused) {
                Hash hash; hash.add(uint64_t(input.size())); hash.add(input.data(), input.size() * sizeof(input[0]));
                if (hash.finish() != input_key) throw std::runtime_error("ZHLT query payload does not match its key");
            }
            unsigned slots = batch.config.family || batch.config.face_batch ? 64 : 4;
            for (const auto &query : input) {
                if (query.face >= batch.config.faces || query.texture >= batch.config.textures || query.step > 1 ||
                    query.initial_styles > slots || uint64_t(query.initial) + query.initial_styles * 3 > seed.size() ||
                    (batch.config.pvs_rows && query.pvs_row >= batch.config.pvs_rows) ||
                    (batch.config.face_batch && (query.initial_styles || query.initial)))
                    throw std::runtime_error("Invalid native CUDA light sample");
                for (unsigned s = 0; s < 64; ++s)
                    if (s < query.initial_styles ? query.styles[s] >= (batch.config.family ? 64 : 255) : query.styles[s] != 255)
                        throw std::runtime_error("Invalid native CUDA direct styles");
            }
            const auto start = Clock::now();
            // Cache placement already classified each query's leaf. Reuse the
            // decoded resident visibility row instead of transporting copies.
            scene.config.pvs_rows = cache_frame ? vhlt_pvs_config.leaves : batch.config.pvs_rows;
            scene.pvs_table = reinterpret_cast<decltype(scene.pvs_table)>(cache_frame ? vhlt_pvs_decoded.ptr : pvs_table.ptr);
            upload(queries, input); upload(masks, pvs); upload(initial, seed);
            counts.reserve(size_t(frame.rows) * 4);
            offsets.reserve(size_t(frame.rows + 1) * 4); errors.initialize(4, stream, 0);
            ZhltDirectFrame *cached = nullptr;
            bool cache_hit = false;
            if (repeated_scene && frame_index < 4096) {
                auto frame_key = input_key;
                if (frame_key.empty()) {
                    Hash hash; hash.add(uint64_t(input.size())); hash.add(input.data(), input.size() * sizeof(input[0]));
                    frame_key = hash.finish();
                }
                if (frame_index < zhlt_direct_frames.size() && zhlt_direct_frames[frame_index]->key != frame_key) {
                    for (size_t i = frame_index; i < zhlt_direct_frames.size(); ++i)
                        zhlt_direct_cache_bytes -= zhlt_direct_frames[i]->bytes;
                    zhlt_direct_frames.resize(frame_index);
                    zhlt_direct_cache_saturated = false;
                }
                if (frame_index == zhlt_direct_frames.size()) {
                    auto fresh = std::make_unique<ZhltDirectFrame>(); fresh->key = frame_key;
                    const uint64_t overhead = uint64_t(frame.rows + 1) * 4 + uint64_t(frame.rows) * sizeof(LMNativeDirectPair);
                    if (!zhlt_direct_cache_saturated && overhead <= zhlt_direct_cache_budget - zhlt_direct_cache_bytes) {
                        unsigned generate = 0;
                        void *build[] = {&scene, &queries.ptr, &frame.rows, &generate, &counts.ptr,
                            &offsets.ptr, &fresh->weights.ptr, &fresh->sun.ptr, &errors.ptr};
                        launch(zhlt_direct_weights_kernel, frame.rows, build);
                        void *prefix[] = {&counts.ptr, &frame.rows, &offsets.ptr, &errors.ptr};
                        launch(transfer_prefix_kernel, 1, prefix);
                        unsigned error = 0; errors.download(&error, 4, stream);
                        // The optional cache can be too large while the bounded
                        // streaming CUDA path still fits. Never truncate its rows.
                        if (error && error != 8) throw std::runtime_error("ZHLT CUDA direct cache count failed (" + std::to_string(error) + ")");
                        std::vector<unsigned> ends(size_t(frame.rows) + 1);
                        if (!error) {
                            offsets.download(ends.data(), ends.size() * 4, stream);
                            uint64_t bytes = lm::size_add(overhead, lm::size_mul(ends.back(), sizeof(LMZhltDirectWeight)));
                            if (bytes <= zhlt_direct_cache_budget - zhlt_direct_cache_bytes) {
                                GpuMemoryStage memory_stage("ZHLT direct visibility cache"); require_gpu_memory(bytes);
                                fresh->offsets.reserve(ends.size() * 4);
                                copy_gpu_buffer(offsets.ptr, fresh->offsets.ptr, ends.size() * 4, stream);
                                fresh->weights.reserve(size_t(ends.back()) * sizeof(LMZhltDirectWeight));
                                fresh->sun.reserve(size_t(frame.rows) * sizeof(LMNativeDirectPair));
                                generate = 1;
                                void *write[] = {&scene, &queries.ptr, &frame.rows, &generate, &counts.ptr,
                                    &fresh->offsets.ptr, &fresh->weights.ptr, &fresh->sun.ptr, &errors.ptr};
                                launch(zhlt_direct_weights_kernel, frame.rows, write);
                                errors.download(&error, 4, stream);
                                if (error) throw std::runtime_error("ZHLT CUDA direct cache construction failed (" + std::to_string(error) + ")");
                                fresh->ready = true; fresh->bytes = bytes; zhlt_direct_cache_bytes += bytes;
                            }
                        }
                        errors.initialize(4, stream, 0);
                    }
                    if (!fresh->ready) zhlt_direct_cache_saturated = true;
                    zhlt_direct_frames.push_back(std::move(fresh));
                } else cache_hit = zhlt_direct_frames[frame_index]->ready;
                cached = zhlt_direct_frames[frame_index].get();
            }
            ++frame_index;
            bool compact_replay = cached && cached->ready;
            bool compact_result = compact_replay || small_streaming;
            if (compact_result) {
                size_t slots = size_t(frame.rows) * style_capacity;
                replay_styles.reserve(slots); replay_light.reserve(slots * 3 * sizeof(float));
            }
            if (!compact_replay) values.reserve(size_t(frame.rows) * (small_streaming ? sizeof(LMZhltDirectSmallValue) : sizeof(LMNativeDirectValue)));
            if (compact_replay) {
                void *args[] = {&scene, &frame.rows, &style_capacity, &cached->offsets.ptr, &cached->weights.ptr, &cached->sun.ptr,
                    &counts.ptr, &replay_styles.ptr, &replay_light.ptr, &errors.ptr};
                launch(style_capacity <= 4 ? zhlt_direct_replay_kernel : zhlt_direct_replay_wide_kernel, frame.rows, args);
            } else if (batch.config.face_batch == 2) {
                std::vector<LMNativeDirectFaceRange> ranges;
                for (unsigned q = 0; q < frame.rows; ++q) {
                    unsigned face = input[q].face;
                    if (ranges.empty() || ranges.back().face != face) {
                        if (!ranges.empty() && ranges.back().face > face)
                            throw std::runtime_error("Unordered ZHLT CUDA face queries");
                        ranges.push_back({q, 0, face});
                    }
                    ++ranges.back().count;
                }
                upload(wide_ranges, ranges);
                unsigned count = unsigned(ranges.size());
                void *args[] = {&scene, &queries.ptr, &wide_ranges.ptr, &count, &wide_styles.ptr, &values.ptr, &errors.ptr};
                launch(zhlt_wide_faces_kernel, count, args);
            } else {
            if (!small_streaming) sums.reserve(size_t(frame.rows) * 64 * 3 * sizeof(float));
            std::array<std::vector<unsigned>, 2> step_queries;
            if (batch.config.family == 1) {
                for (unsigned q = 0; q < frame.rows; ++q) step_queries[input[q].step].push_back(q);
                for (unsigned step = 0; step < 2; ++step) upload(modern_step_indices[step], step_queries[step]);
                void *initialize[] = {&queries.ptr, &frame.rows, &initial.ptr, &sums.ptr, &values.ptr};
                launch(modern_direct_initialize_kernel, frame.rows, initialize);
            }
            sky_choice.initialize(size_t(frame.rows) * 4, stream); // all bits set: no sky chosen yet
            // One (sample, light) pair per thread fills the device; the light range is chunked to bound the pair buffer.
            unsigned chunk_lights = std::max(1u, unsigned(std::min<uint64_t>(light_count ? light_count : 1,
                                                                              (4u << 20) / frame.rows)));
            pairs.reserve(size_t(chunk_lights) * frame.rows * sizeof(LMNativeDirectPair));
            unsigned first = 0;
            do {
                unsigned span = std::min(chunk_lights, light_count - first);
                if (span) {
                    kernel_profile.begin("pairs", stream);
                    void *evaluate[] = {&scene, &queries.ptr, &frame.rows, &masks.ptr, &first, &span,
                                        &sky_lights.ptr, &sky_count, &pairs.ptr, &sky_choice.ptr, &errors.ptr};
                    uint64_t work = uint64_t(frame.rows) * span;
                    cuda_check(lm::gpu_api().cuLaunchKernel(native_direct_pairs_kernel, unsigned((work + 127) / 128), 1, 1,
                                                           128, 1, 1, 0, stream, evaluate, nullptr));
                    kernel_profile.end(stream);
                }
                if (small_streaming) {
                    kernel_profile.begin("accumulation", stream);
                    void *accumulate[] = {&pairs.ptr, &frame.rows, &first, &span, &values.ptr};
                    launch(zhlt_direct_small_accumulate, frame.rows, accumulate);
                    kernel_profile.end(stream);
                } else if (batch.config.family == 1) {
                    auto add_pairs = [&](DeviceBuffer &source, unsigned rows, unsigned begin, unsigned length, CUdeviceptr indices) {
                        if (!rows || !length) return;
                        kernel_profile.begin("accumulation", stream);
                        void *args[] = {&source.ptr, &rows, &begin, &length, &sums.ptr, &indices};
                        launch(modern_direct_accumulate_kernel, rows, args);
                        kernel_profile.end(stream);
                    };
                    unsigned begin = 0;
                    for (unsigned index : sky_indices) {
                        if (index < first || index >= first + span) continue;
                        unsigned relative = index - first;
                        add_pairs(pairs, frame.rows, begin, relative - begin, 0);
                        const auto &light = batch.lights[index];
                        for (unsigned diffuse = 0; diffuse < 2; ++diffuse) {
                            unsigned step = diffuse ? unsigned(batch.config.softsky || batch.config.fastmode) : light.topatch;
                            if (step > 1) continue;
                            unsigned rows = unsigned(step_queries[step].size()); if (!rows) continue;
                            unsigned level = batch.config.softsky ? 7u : 4u;
                            unsigned ray_count = diffuse ? batch.geometry.sky_offsets[level + 1] - batch.geometry.sky_offsets[level] : light.sun_count;
                            unsigned ray_capacity = std::min(ray_count, (4u << 20) / rows);
                            modern_sky_pairs.reserve(size_t(rows) * ray_capacity * sizeof(LMNativeDirectPair));
                            for (unsigned ray_first = 0; ray_first < ray_count;) {
                                unsigned rays = std::min(ray_capacity, ray_count - ray_first);
                                kernel_profile.begin("sky rays", stream);
                                void *args[] = {&scene, &queries.ptr, &modern_step_indices[step].ptr, &rows, &masks.ptr,
                                    &index, &sky_lights.ptr, &sky_count, &diffuse, &ray_first, &rays, &modern_sky_pairs.ptr, &errors.ptr};
                                uint64_t work = uint64_t(rows) * rays;
                                cuda_check(lm::gpu_api().cuLaunchKernel(modern_sky_rays_kernel, unsigned((work + 127) / 128),
                                    1, 1, 128, 1, 1, 0, stream, args, nullptr));
                                kernel_profile.end(stream);
                                kernel_profile.begin("accumulation", stream);
                                void *add[] = {&modern_sky_pairs.ptr, &modern_step_indices[step].ptr, &rows, &rays, &sums.ptr};
                                cuda_check(lm::gpu_api().cuLaunchKernel(vhlt_sky_accumulate_kernel, (rows + 3) / 4,
                                    1, 1, 128, 1, 1, 0, stream, add, nullptr));
                                kernel_profile.end(stream);
                                ray_first += rays;
                            }
                        }
                        begin = relative + 1;
                    }
                    add_pairs(pairs, frame.rows, begin, span - begin, 0);
                } else {
                    kernel_profile.begin("accumulation", stream);
                    void *accumulate[] = {&scene, &queries.ptr, &frame.rows, &masks.ptr, &initial.ptr, &first, &span,
                                         &pairs.ptr, &sums.ptr, &sky_choice.ptr, &values.ptr, &errors.ptr};
                    launch(native_direct_accumulate_kernel, frame.rows, accumulate);
                    kernel_profile.end(stream);
                }
                first += span;
            } while (first < light_count);
            kernel_profile.begin("finish", stream);
            if (small_streaming) {
                void *finish[] = {&scene, &queries.ptr, &frame.rows, &style_capacity, &sky_choice.ptr, &values.ptr,
                    &counts.ptr, &replay_styles.ptr, &replay_light.ptr, &errors.ptr};
                launch(zhlt_direct_small_finish, frame.rows, finish);
            } else {
                void *finish[] = {&scene, &queries.ptr, &frame.rows, &sums.ptr, &sky_choice.ptr, &values.ptr, &errors.ptr};
                launch(native_direct_finish_kernel, frame.rows, finish);
            }
            kernel_profile.end(stream);
            }
            LMNativeDirectOutput result;
            result.counts.resize(frame.rows);
            if (batch.config.family == 1) {
                unsigned initial_slots = 0;
                for (const auto &query : input) initial_slots = std::max(initial_slots, query.initial_styles);
                unsigned capacity = std::max(1u, std::min(64u,
                    initial_slots + unsigned(std::count(vhlt_scene_styles.begin(), vhlt_scene_styles.end(), true))));
                size_t slots = size_t(frame.rows) * capacity;
                out_styles.reserve(slots); out_light.reserve(slots * 3 * sizeof(float));
                void *pack[] = {&values.ptr, &frame.rows, &capacity, &counts.ptr, &out_styles.ptr, &out_light.ptr, &errors.ptr};
                launch(vhlt_direct_pack_kernel, frame.rows, pack);
                errors.stage(4, stream); counts.stage(result.counts.size() * 4, stream);
                out_styles.stage(slots, stream); out_light.stage(slots * 3 * sizeof(float), stream);
                cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); unsigned error = 0;
                errors.read(&error, 4); counts.read(result.counts.data(), result.counts.size() * 4);
                if (error) throw std::runtime_error("Native CUDA direct lighting failed (" + std::to_string(error) + ")");
                size_t total = 0;
                for (unsigned count : result.counts) {
                    if (count > capacity) throw std::runtime_error("Invalid VHLT CUDA direct style count"); total += count;
                }
                result.styles.resize(total); result.light.resize(total * 3);
                const auto *styles = static_cast<const unsigned char *>(out_styles.host);
                const auto *colors = static_cast<const float *>(out_light.host); size_t first = 0;
                for (unsigned q = 0; q < frame.rows; ++q) {
                    unsigned count = result.counts[q];
                    if (count) {
                        memcpy(result.styles.data() + first, styles + size_t(q) * capacity, count);
                        memcpy(result.light.data() + first * 3, colors + size_t(q) * capacity * 3, size_t(count) * 3 * sizeof(float));
                    }
                    first += count;
                }
            } else if (compact_result) {
                size_t slots = size_t(frame.rows) * style_capacity;
                errors.stage(4, stream); counts.stage(result.counts.size() * 4, stream);
                replay_styles.stage(slots, stream); replay_light.stage(slots * 3 * sizeof(float), stream);
                cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
                unsigned error = 0; errors.read(&error, 4);
                if (error) throw std::runtime_error("ZHLT CUDA compact direct lighting failed (" + std::to_string(error) + ")");
                counts.read(result.counts.data(), result.counts.size() * 4);
                size_t total = 0;
                for (unsigned count : result.counts) {
                    if (count > style_capacity) throw std::runtime_error("Invalid cached ZHLT style count");
                    total += count;
                }
                result.styles.resize(total); result.light.resize(total * 3);
                const auto *styles = static_cast<const unsigned char *>(replay_styles.host);
                const auto *colors = static_cast<const float *>(replay_light.host);
                size_t first = 0;
                // Only pack already computed bytes for transport. All color
                // arithmetic and ordered style admission ran on the GPU.
                for (unsigned q = 0; q < frame.rows; ++q) {
                    unsigned count = result.counts[q];
                    if (count) {
                        memcpy(result.styles.data() + first, styles + size_t(q) * style_capacity, count);
                        memcpy(result.light.data() + first * 3, colors + size_t(q) * style_capacity * 3, size_t(count) * 3 * sizeof(float));
                    }
                    first += count;
                }
            } else {
            void *measure[] = {&values.ptr, &frame.rows, &counts.ptr};
            launch(native_direct_count_kernel, frame.rows, measure);
            void *prefix[] = {&counts.ptr, &frame.rows, &offsets.ptr, &errors.ptr};
            launch(transfer_prefix_kernel, 1, prefix);
            unsigned error = 0;
            std::vector<unsigned> ends(size_t(frame.rows) + 1);
            errors.stage(4, stream); counts.stage(result.counts.size() * 4, stream); offsets.stage(ends.size() * 4, stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            errors.read(&error, 4); counts.read(result.counts.data(), result.counts.size() * 4); offsets.read(ends.data(), ends.size() * 4);
            if (error) throw std::runtime_error("Native CUDA direct lighting failed (" + std::to_string(error) + ")");
            result.styles.resize(ends.back()); result.light.resize(size_t(ends.back()) * 3);
            out_styles.reserve(result.styles.size()); out_light.reserve(result.light.size() * 4);
            void *compact[] = {&values.ptr, &frame.rows, &offsets.ptr, &out_styles.ptr, &out_light.ptr};
            launch(native_direct_compact_kernel, frame.rows, compact);
            out_styles.stage(result.styles.size(), stream); out_light.stage(result.light.size() * 4, stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            out_styles.read(result.styles.data(), result.styles.size()); out_light.read(result.light.data(), result.light.size() * 4);
            }
            kernel_profile.collect(frame.rows);
            if (kernel_profile.path && !(kernel_profile.frames % 512))
                kernel_profile.save(light_count, sky_count, batch.config.softsky);
            GpuReply reply;
            const auto contributions = lm::checked_cast<uint32_t>(result.styles.size());
            if (retained) {
                if (uint64_t(retained->counts.size()) + result.counts.size() > (1u << 28) ||
                    uint64_t(retained->styles.size()) + contributions > (1u << 28))
                    throw std::runtime_error("Retained ZHLT direct lighting exceeds its transport limits");
                if (retained->counts.empty()) *retained = std::move(result);
                else {
                    retained->counts.insert(retained->counts.end(), result.counts.begin(), result.counts.end());
                    retained->styles.insert(retained->styles.end(), result.styles.begin(), result.styles.end());
                    retained->light.insert(retained->light.end(), result.light.begin(), result.light.end());
                }
            }
            reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            reply.reserved = cache_hit ? 1u : 0u;
            write_all(fd, &reply, sizeof reply);
            if (retained) write_all(fd, &contributions, sizeof contributions);
            else {
                write_all(fd, result.counts.data(), result.counts.size() * 4);
                write_all(fd, result.styles.data(), result.styles.size()); write_all(fd, result.light.data(), result.light.size() * 4);
            }
        }
    }
    void build_native_transfers(LMNativeTransferBatch &batch, const std::string &handoff_key = {}) {
        GpuMemoryStage memory_stage("native transfer scene and workspace");
        const bool handoff = !handoff_key.empty(), omit_raw = batch.config.reserved != 0;
        if (omit_raw && (!handoff || std::any_of(batch.geometry.shadow.models.begin(), batch.geometry.shadow.models.end(),
            [](const auto &model) { return model.style != -1; })))
            throw std::runtime_error("Invalid native CUDA unstyled transfer handoff");
        if (handoff) {
            native_key.clear(); native_rows = 0; native_entries = 0; native_transfer_style_zero = false;
            DeviceBuffer previous; native_transfers.swap(previous);
        }
        DeviceBuffer resident{false}; size_t resident_entries = 0;
        uint64_t bytes = 0;
        auto add = [&](const auto &values) { bytes = lm::size_add(bytes, lm::size_mul(values.size(), sizeof(values[0]))); };
        lm_geometry_arrays(batch.geometry, add); add(batch.leaf_offsets); add(batch.vis);
        uint64_t n = batch.config.geometry.patches, leaves_count = batch.config.geometry.leaves;
        if (!n) { batch.offsets = {0}; return; }
        std::string transfer_profile_path;
        GpuKernelProfile transfer_profile;
        if (transfer_profile.path) {
            transfer_profile_path = std::string(transfer_profile.path) + ".transfers";
            transfer_profile.path = transfer_profile_path.c_str();
        }
        uint64_t tile = std::max<uint64_t>(1, std::min<uint64_t>(512, (1u << 23) / n));
        bytes = lm::size_add(bytes, lm::size_mul(leaves_count, (leaves_count + 7) / 8));
        bytes = lm::size_add(bytes, lm::size_mul(lm::size_mul(tile, n), sizeof(LMNativeTransfer)));
        bytes = lm::size_add(bytes, (2 * tile + 1) * 4 + 4 + sizeof batch.counts);
        require_gpu_memory(bytes);
        DeviceBuffer bsp, nodes, contents, leaf_offsets, models, opaque_nodes, faces, edges, canvas, patches;
        DeviceBuffer vertices, sky_offsets, sky_normals, sky_weights, compressed, pvs, counts, offsets;
        DeviceBuffer dense{false};
        DeviceBuffer compact{!omit_raw}, encoded, indices, errors, statistics;
        const auto &g = batch.geometry;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        upload(bsp, g.bsp); upload(nodes, g.shadow.nodes); upload(contents, g.contents);
        upload(leaf_offsets, batch.leaf_offsets); upload(models, g.shadow.models); upload(opaque_nodes, g.shadow.opaque_nodes);
        upload(faces, g.shadow.faces); upload(edges, g.shadow.edges); upload(canvas, g.shadow.canvas);
        upload(patches, g.patches); upload(vertices, g.vertices); upload(sky_offsets, g.sky_offsets);
        upload(sky_normals, g.sky_normals); upload(sky_weights, g.sky_weights); upload(compressed, batch.vis);
        LMNativeTransferDeviceScene scene{};
        scene.config = batch.config;
        StudioBuffers studio_buffers;
        scene.studio = studio_buffers.upload(g.shadow, stream, device, canvas.ptr);
        scene.bsp = reinterpret_cast<decltype(scene.bsp)>(bsp.ptr);
        scene.nodes = reinterpret_cast<decltype(scene.nodes)>(nodes.ptr);
        scene.contents = reinterpret_cast<decltype(scene.contents)>(contents.ptr);
        scene.leaf_offsets = reinterpret_cast<decltype(scene.leaf_offsets)>(leaf_offsets.ptr);
        scene.models = reinterpret_cast<decltype(scene.models)>(models.ptr);
        scene.opaque_nodes = reinterpret_cast<decltype(scene.opaque_nodes)>(opaque_nodes.ptr);
        scene.faces = reinterpret_cast<decltype(scene.faces)>(faces.ptr);
        scene.edges = reinterpret_cast<decltype(scene.edges)>(edges.ptr);
        scene.canvas = reinterpret_cast<decltype(scene.canvas)>(canvas.ptr);
        scene.patches = reinterpret_cast<decltype(scene.patches)>(patches.ptr);
        scene.vertices = reinterpret_cast<decltype(scene.vertices)>(vertices.ptr);
        scene.sky_offsets = reinterpret_cast<decltype(scene.sky_offsets)>(sky_offsets.ptr);
        scene.sky_normals = reinterpret_cast<decltype(scene.sky_normals)>(sky_normals.ptr);
        scene.sky_weights = reinterpret_cast<decltype(scene.sky_weights)>(sky_weights.ptr);
        unsigned leaves = batch.config.geometry.leaves, rows = batch.config.geometry.patches;
        unsigned stride = batch.config.rgb ? (batch.config.codec == 0 ? 12 : batch.config.codec == 1 ? 6 : batch.config.codec == 2 ? 4 : 3) :
            (batch.config.codec == 0 ? 4 : batch.config.codec == 1 ? 2 : 1);
        pvs.reserve(size_t(leaves) * ((leaves + 7) / 8));
        scene.pvs = reinterpret_cast<decltype(scene.pvs)>(pvs.ptr);
        errors.initialize(4, stream, 0); statistics.initialize(sizeof batch.counts, stream, 0);
        auto launch = [&](CUfunction kernel, unsigned work, void **args) {
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel, (work + 63) / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
        };
        void *decompress[] = {&leaf_offsets.ptr, &compressed.ptr, &leaves, &batch.config.world_leaves,
            &batch.config.visbytes, &pvs.ptr, &errors.ptr};
        launch(direct_pvs_kernel, leaves, decompress);
        unsigned tile_rows = std::max(1u, std::min(512u, (1u << 23) / rows));
        dense.reserve(size_t(tile_rows) * rows * sizeof(LMNativeTransfer));
        counts.reserve(size_t(tile_rows) * 4); offsets.reserve(size_t(tile_rows + 1) * 4);
        batch.offsets.resize(size_t(rows) + 1); batch.index_counts.resize(rows);
        for (unsigned first = 0; first < rows; first += tile_rows) {
            unsigned size = std::min(tile_rows, rows - first);
            void *build[] = {&scene, &first, &size, &dense.ptr, &errors.ptr, &statistics.ptr};
            transfer_profile.begin("pairs", stream);
            launch(native_tile_kernel, size * rows, build);
            transfer_profile.end(stream);
            void *count[] = {&dense.ptr, &rows, &size, &counts.ptr};
            transfer_profile.begin("count", stream);
            launch(native_tile_count_kernel, size * 32, count);
            transfer_profile.end(stream);
            void *prefix[] = {&counts.ptr, &size, &offsets.ptr, &errors.ptr};
            launch(transfer_prefix_kernel, 1, prefix);
            unsigned error = 0;
            std::vector<unsigned> local_offsets(size + 1);
            errors.stage(4, stream); offsets.stage(local_offsets.size() * 4, stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); errors.read(&error, 4); offsets.read(local_offsets.data(), local_offsets.size() * 4);
            if (error) throw std::runtime_error("Native CUDA transfer construction failed (" + std::to_string(error) + ")");
            size_t base = resident_entries;
            unsigned entries = local_offsets.back();
            if (base + entries > (1u << 28)) throw std::runtime_error("Native CUDA transfer table exceeds its storage limit");
            for (unsigned i = 0; i <= size; ++i) batch.offsets[first + i] = unsigned(base) + local_offsets[i];
            if (!entries) { transfer_profile.collect(size); continue; }
            GpuMemoryStage compact_stage("native transfer compact and encode");
            uint64_t compact_bytes = lm::size_mul(entries, sizeof(LMNativeTransfer));
            uint64_t encoded_bytes = lm::size_mul(entries, stride), index_bytes = lm::size_mul(entries, 4);
            require_gpu_memory(lm::size_add(lm::size_add(compact_bytes > compact.capacity ? compact_bytes - compact.capacity : 0,
                encoded_bytes > encoded.capacity ? encoded_bytes - encoded.capacity : 0),
                index_bytes > indices.capacity ? index_bytes - indices.capacity : 0));
            compact.reserve(size_t(compact_bytes)); encoded.reserve(size_t(encoded_bytes));
            indices.initialize(size_t(entries) * 4, stream, 0);
            void *gather[] = {&dense.ptr, &rows, &size, &offsets.ptr, &compact.ptr};
            transfer_profile.begin("compact", stream);
            launch(native_tile_compact_kernel, size * 32, gather);
            transfer_profile.end(stream);
            void *encode[] = {&compact.ptr, &entries, &batch.config.rgb, &batch.config.codec, &stride, &encoded.ptr};
            launch(native_transfer_encode_kernel, entries, encode);
            void *compress_indices[] = {&offsets.ptr, &size, &compact.ptr, &counts.ptr, &indices.ptr};
            launch(zhlt_compress_kernel, size, compress_indices);
            if (handoff) {
                size_t required = size_t(lm::size_mul(base + entries, sizeof(LMNativeTransfer)));
                if (required > resident.capacity) {
                    DeviceBuffer grown{false}; grown.reserve(std::max(required, resident.capacity * 2));
                    copy_gpu_buffer(resident.ptr, grown.ptr, size_t(lm::size_mul(base, sizeof(LMNativeTransfer))), stream);
                    cuda_check(lm::gpu_api().cuStreamSynchronize(stream)); resident.swap(grown);
                }
                copy_gpu_buffer(compact.ptr, resident.ptr + base * sizeof(LMNativeTransfer), size_t(compact_bytes), stream);
            }
            resident_entries = base + entries;
            if (!omit_raw) batch.transfers.resize(base + entries);
            batch.encoded.resize((base + entries) * stride);
            batch.indices.resize(base + entries);
            if (!omit_raw) compact.stage(size_t(entries) * sizeof(LMNativeTransfer), stream);
            encoded.stage(size_t(entries) * stride, stream);
            indices.stage(size_t(entries) * 4, stream); counts.stage(size_t(size) * 4, stream);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            transfer_profile.collect(size);
            if (!omit_raw) compact.read(batch.transfers.data() + base, size_t(entries) * sizeof(LMNativeTransfer));
            encoded.read(batch.encoded.data() + base * stride, size_t(entries) * stride);
            indices.read(batch.indices.data() + base, size_t(entries) * 4); counts.read(batch.index_counts.data() + first, size_t(size) * 4);
        }
        statistics.download(batch.counts.data(), sizeof batch.counts, stream);
        if (handoff) {
            native_offsets.upload(batch.offsets.data(), batch.offsets.size() * sizeof(batch.offsets[0]), stream, device);
            cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
            native_transfers.swap(resident); native_rows = rows; native_entries = resident_entries;
            native_transfer_style_zero = omit_raw || std::all_of(batch.transfers.begin(), batch.transfers.end(),
                [](const auto &transfer) { return transfer.style == -1 || transfer.style == 0; });
            native_key = handoff_key;
        }
        transfer_profile.save(0, 0, 0);
    }
    void build_transfers(TransferGpuBatch &batch, const std::string &handoff_key = {}, bool resident_only = false) {
        if (resident_only && (!batch.zhlt || handoff_key.empty()))
            throw std::runtime_error("Resident transfer construction requires an admitted ZHLT handoff");
        GpuMemoryStage memory_stage("transfer scene and visibility matrix");
        if (!handoff_key.empty()) {
            // Release the table being replaced before preflighting construction.
            DeviceBuffer old_offsets, old_transfers;
            if (batch.zhlt) {
                native_key.clear(); native_rows = 0; native_entries = 0; native_transfer_style_zero = false;
                native_offsets.swap(old_offsets); native_transfers.swap(old_transfers);
            } else {
                resident_transfer_key.clear(); resident_rows = 0; resident_entries = 0;
                offsets.swap(old_offsets); transfers.swap(old_transfers);
            }
        }
        auto config = batch.config;
        if (!config.patches) { batch.offsets = {0}; return; }
        DeviceBuffer bsp, trace, patch, leaf_offsets, face_offsets, face_leaves, compressed, pvs;
        DeviceBuffer mapping, previous, rows, counts, totals, out_offsets;
        DeviceBuffer errors, counters, opaque, vertices;
        DeviceBuffer matrix{!batch.zhlt}, incoming{!batch.zhlt}, out_transfers{false};
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        uint64_t needed = 0;
        auto account = [&](const auto &values) { needed = lm::size_add(needed, lm::size_mul(values.size(), sizeof(values[0]))); };
        account(batch.bsp); account(batch.nodes); account(batch.patches); account(batch.leaf_offsets);
        account(batch.face_offsets); account(batch.face_leaves); account(batch.vis); account(batch.mapping);
        account(batch.previous); account(batch.opaque); account(batch.vertices);
        uint64_t matrix_size = lm::size_mul(uint64_t(config.patches) + 1, (uint64_t(config.patches) + 16) / 16);
        needed = lm::size_add(needed, (lm::size_add(matrix_size, 3) & ~uint64_t(3)));
        needed = lm::size_add(needed, lm::size_mul(config.leaves, (uint64_t(config.leaves) + 7) / 8));
        needed = lm::size_add(needed, lm::size_mul(config.patches, sizeof(LMQradTransferRow) + 12));
        require_gpu_memory(lm::size_add(needed, 8 + sizeof batch.counts));
        upload(bsp, batch.bsp); upload(trace, batch.nodes); upload(patch, batch.patches);
        upload(leaf_offsets, batch.leaf_offsets); upload(face_offsets, batch.face_offsets);
        upload(face_leaves, batch.face_leaves); upload(compressed, batch.vis);
        upload(mapping, batch.mapping); upload(previous, batch.previous);
        upload(opaque, batch.opaque); upload(vertices, batch.vertices);
        size_t matrix_bytes = size_t(config.patches + 1) * ((config.patches + 16) / 16);
        if (!batch.zhlt) batch.matrix.resize(matrix_bytes);
        matrix.initialize((matrix_bytes + 3) & ~size_t(3), stream, 0);
        pvs.reserve(size_t(config.leaves) * ((config.leaves + 7) / 8));
        rows.reserve(size_t(config.patches) * sizeof(LMQradTransferRow));
        counts.reserve(size_t(config.patches) * 4);
        totals.reserve(size_t(config.patches) * 4);
        out_offsets.initialize(size_t(config.patches + 1) * 4, stream, 0);
        errors.initialize(4, stream, 0);
        counters.initialize(sizeof batch.counts, stream, 0);
        auto launch = [&](CUfunction kernel, unsigned blocks, void **args) {
            cuda_check(lm::gpu_api().cuLaunchKernel(kernel, blocks, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
        };
        auto check = [&](const char *stage) {
            unsigned error = 0;
            errors.download(&error, 4, stream);
            if (error) throw std::runtime_error(std::string("CUDA transfer ") + stage + " failed (" + std::to_string(error) + ")");
        };
        void *decompress[] = {&leaf_offsets.ptr, &compressed.ptr, &config.leaves, &config.world_leaves, &config.visbytes,
                              &pvs.ptr, &errors.ptr};
        launch(direct_pvs_kernel, (config.leaves + 127) / 128, decompress);
        check("PVS decoding");
        unsigned native_mode = batch.zhlt ? 1 : 0;
        void *prepare[] = {&bsp.ptr, &patch.ptr, &face_offsets.ptr, &face_leaves.ptr, &config, &native_mode,
                            &rows.ptr, &errors.ptr};
        launch(transfer_prepare_kernel, (config.patches + 127) / 128, prepare);
        check("patch preparation");
        void *visibility[] = {&trace.ptr, &patch.ptr, &rows.ptr, &face_offsets.ptr, &face_leaves.ptr,
                               &pvs.ptr, &mapping.ptr, &previous.ptr, &config, &matrix.ptr,
                               &errors.ptr, &counters.ptr};
        void *native_visibility[] = {&trace.ptr, &patch.ptr, &rows.ptr, &face_offsets.ptr, &face_leaves.ptr,
            &pvs.ptr, &config, &batch.native, &opaque.ptr, &vertices.ptr, &matrix.ptr, &errors.ptr, &counters.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(batch.zhlt ? zhlt_visibility_kernel : transfer_visibility_kernel,
            (config.patches + 15) / 16, (config.patches + 7) / 8, 1, 16, 8, 1, 0, stream,
            batch.zhlt ? native_visibility : visibility, nullptr));
        void *count[] = {&patch.ptr, &matrix.ptr, &config.patches, &counts.ptr, &totals.ptr, &errors.ptr};
        void *native_count[] = {&matrix.ptr, &config.patches, &counts.ptr};
        const unsigned row_blocks = batch.zhlt ? (config.patches + 3) / 4 : (config.patches + 127) / 128;
        launch(batch.zhlt ? zhlt_count_kernel : transfer_count_kernel, row_blocks,
               batch.zhlt ? native_count : count);
        void *prefix[] = {&counts.ptr, &config.patches, &out_offsets.ptr, &errors.ptr};
        launch(transfer_prefix_kernel, 1, prefix);
        check("visibility and row construction");
        batch.offsets.resize(size_t(config.patches) + 1);
        out_offsets.download(batch.offsets.data(), batch.offsets.size() * 4, stream);
        GpuMemoryStage weights_stage("transfer weights and transpose");
        size_t transfer_bytes = size_t(lm::size_mul(batch.offsets.back(), batch.zhlt ? sizeof(LMNativeTransfer) : 4));
        uint64_t construction_bytes = lm::size_mul(transfer_bytes, 2), packing_bytes = 0;
        if (batch.zhlt) packing_bytes = lm::size_add(transfer_bytes,
            lm::size_add(lm::size_mul(batch.offsets.back(), (batch.native.rgb ? 6u : 4u) + 8),
                lm::size_mul(uint64_t(config.patches) + 1, 4)));
        require_gpu_memory(std::max(construction_bytes, packing_bytes));
        out_transfers.reserve(transfer_bytes);
        incoming.reserve(transfer_bytes);
        void *write[] = {&patch.ptr, &matrix.ptr, &config.patches, &out_offsets.ptr,
                          &totals.ptr, &out_transfers.ptr, &errors.ptr};
        void *native_write[] = {&patch.ptr, &matrix.ptr, &config.patches, &out_offsets.ptr,
            &batch.native, &opaque.ptr, &vertices.ptr, &out_transfers.ptr, &errors.ptr};
        launch(batch.zhlt ? zhlt_write_kernel : transfer_write_kernel, row_blocks,
               batch.zhlt ? native_write : write);
        void *swap[] = {&out_offsets.ptr, &config.patches, &out_transfers.ptr, &incoming.ptr, &errors.ptr};
        launch(batch.zhlt ? zhlt_swap_kernel : transfer_swap_kernel, row_blocks, swap);
        check("weight construction and transpose");
        { DeviceBuffer finished{false}; out_transfers.swap(finished); }
        if (batch.zhlt && resident_only) {
            // Incoming already contains the original quantized native weights.
            // Keep the packing validation, while its bytes stay on the device.
            DeviceBuffer packed_weights{false};
            unsigned entries = batch.offsets.back();
            packed_weights.reserve(lm::size_mul(entries, batch.native.rgb ? 6u : 4u));
            if (entries) {
                void *pack[] = {&incoming.ptr, &entries, &config.patches, &batch.native.rgb, &packed_weights.ptr, &errors.ptr};
                launch(zhlt_pack_weights_kernel, (entries + 127) / 128, pack);
            }
            check("resident transfer packing");
        } else if (batch.zhlt) {
            DeviceBuffer packed_weights, packed_indices, packed_offsets, compressed{false};
            unsigned entries = batch.offsets.back();
            size_t stride = batch.native.rgb ? 6 : 4;
            batch.native_weights.resize(lm::size_mul(entries, stride));
            packed_weights.reserve(batch.native_weights.size());
            if (entries) {
                void *pack[] = {&incoming.ptr, &entries, &config.patches, &batch.native.rgb, &packed_weights.ptr, &errors.ptr};
                launch(zhlt_pack_weights_kernel, (entries + 127) / 128, pack);
            }
            compressed.initialize(size_t(batch.offsets.back()) * 4, stream, 0);
            void *compress[] = {&out_offsets.ptr, &config.patches, &incoming.ptr, &counts.ptr, &compressed.ptr};
            launch(zhlt_compress_kernel, (config.patches + 127) / 128, compress);
            batch.native_index_counts.resize(config.patches);
            counts.download(batch.native_index_counts.data(), batch.native_index_counts.size() * 4, stream);
            uint64_t index_count = 0;
            for (unsigned count : batch.native_index_counts) index_count = lm::size_add(index_count, count);
            if (index_count > entries) throw std::runtime_error("Invalid ZHLT compressed transfer count");
            batch.native_indices.resize(size_t(index_count));
            packed_offsets.reserve(size_t(config.patches + 1) * 4);
            void *prefix[] = {&counts.ptr, &config.patches, &packed_offsets.ptr, &errors.ptr};
            launch(transfer_prefix_kernel, 1, prefix);
            packed_indices.reserve(batch.native_indices.size() * 4);
            void *pack[] = {&out_offsets.ptr, &packed_offsets.ptr, &counts.ptr, &config.patches, &compressed.ptr, &packed_indices.ptr};
            launch(zhlt_pack_indices_kernel, (config.patches + 127) / 128, pack);
            check("transfer packing");
            packed_weights.download(batch.native_weights.data(), batch.native_weights.size(), stream);
            packed_indices.download(batch.native_indices.data(), batch.native_indices.size() * 4, stream);
            batch.matrix.clear();
        } else {
            batch.transfers.resize(batch.offsets.back());
            incoming.download(batch.transfers.data(), transfer_bytes, stream);
            matrix.download(batch.matrix.data(), batch.matrix.size(), stream);
        }
        counters.download(batch.counts.data(), sizeof batch.counts, stream);
        if (!handoff_key.empty()) {
            if (batch.zhlt) {
                // The native rows already contain the writer's quantized weights.
                native_offsets.swap(out_offsets); native_transfers.swap(incoming);
                native_rows = config.patches; native_entries = batch.offsets.back(); native_key = handoff_key;
            } else {
                offsets.swap(out_offsets); transfers.swap(incoming);
                resident_rows = config.patches; resident_entries = batch.offsets.back(); resident_transfer_key = handoff_key;
            }
        }
    }
    template<class Result> uint64_t direct(DirectGpuBatch &batch, std::vector<Result> &result,
                                          Bytes &styles, Bytes &membership) {
        static_assert(std::is_same_v<Result, LMQradDirectResult> || std::is_same_v<Result, LMQradDirectBaseResult>);
        constexpr bool base_only = std::is_same_v<Result, LMQradDirectBaseResult>;
        auto config = batch.config;
        auto upload = [&](DeviceBuffer &buffer, const auto &values) {
            buffer.upload(values.data(), values.size() * sizeof(values[0]), stream, device);
        };
        unsigned points = lm::checked_cast<unsigned>(batch.queries.size());
        unsigned groups = lm::checked_cast<unsigned>(batch.groups.size());
        unsigned lights = lm::checked_cast<unsigned>(batch.lights.size());
        unsigned patches = lm::checked_cast<unsigned>(batch.patches.size());
        result.resize(groups);
        membership.resize(groups);
        styles.resize(size_t(config.faces) * 4);
        if (!groups) return 0;
        std::string key;
        if (config.cache && config.fixed_styles) {
            if (batch.sampling_hash.empty()) {
                Hash samples;
                auto add = [&](const auto &v) { samples.add(v.data(), v.size() * sizeof(v[0])); };
                add(batch.nodes); add(batch.leaf_offsets); add(batch.vis); add(batch.queries);
                batch.sampling_hash = samples.finish();
            }
            Hash hash; hash.add(config);
            hash.add(points);
            hash.add(batch.sampling_hash.data(), batch.sampling_hash.size());
            hash.add(batch.sky.data(), batch.sky.size() * sizeof(batch.sky[0]));
            hash.add(lights);
            for (auto light : batch.lights) {
                // Sky's ordered diffuse sum is cached exactly. Other colors
                // are multiplied by the original geometric weights on replay.
                if (light.type != 3) std::fill(std::begin(light.intensity), std::end(light.intensity), 0.0f);
                hash.add(light);
            }
            key = hash.finish();
        }
        const bool repeated_scene = !key.empty() && key == qrad_direct_cache_key;
        std::string light_key;
        if (!key.empty()) {
            Hash hash; hash.add(key.data(), key.size());
            hash.add(batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]));
            hash.add(batch.target_styles.data(), batch.target_styles.size());
            light_key = hash.finish();
        }
        // Weak texlights can change self-emission without changing any direct
        // lights. Query results precede face emission and patch membership, so
        // those results remain exact while the later stages still run afresh.
        const bool reuse_light = !light_key.empty() && light_key == qrad_direct_light_key;
        qrad_direct_light_key.clear();
        if (!repeated_scene) {
            DeviceBuffer rows, weights{false};
            qrad_direct_cache_rows.swap(rows); qrad_direct_cache_weights.swap(weights);
            DeviceBuffer visible_offsets, visible_lights{false};
            qrad_visible_offsets.swap(visible_offsets); qrad_visible_lights.swap(visible_lights);
            qrad_visible_ready = false;
            qrad_direct_partial_count = 0;
            qrad_direct_cache_slots = 0; qrad_direct_cache_ready = qrad_direct_cache_planned = false;
            qrad_direct_cache_key = key;
        }
        unsigned cache_mode = qrad_direct_cache_ready ? 2 : qrad_direct_cache_planned ? 1 : 0;
        uint64_t weight_budget = 0;
        if (!key.empty() && !qrad_direct_cache_ready && !qrad_direct_cache_planned) {
            size_t available = 0, total = 0;
            cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
            uint64_t budget = std::min<uint64_t>(1ull << 30, available / 8);
#ifdef RB_GPU_TESTS
            if (const char *value = getenv("RB_TEST_QRAD_CACHE_BYTES")) budget = std::min<uint64_t>(budget, std::stoull(value));
#endif
            const uint64_t rows_size = uint64_t(points) * sizeof(LMQradDirectCacheRow);
            if (budget > rows_size) {
                qrad_direct_cache_slots = 256;
                weight_budget = (budget - rows_size) / sizeof(LMQradDirectWeight);
            }
#ifdef RB_GPU_TESTS
            if (const char *value = getenv("RB_TEST_QRAD_CACHE_SLOTS"))
                qrad_direct_cache_slots = std::min(qrad_direct_cache_slots, unsigned(std::stoul(value)));
#endif
            if (qrad_direct_cache_slots) {
                qrad_direct_cache_rows.reserve(size_t(rows_size));
                cache_mode = 3;
            }
        }
        qrad_kernel_profile.begin("direct uploads", stream);
        qrad_direct_cached_pairs.initialize(sizeof(uint64_t), stream, 0);
        if (!batch.samples_reused) upload(direct_nodes, batch.nodes);
        upload(direct_lights, batch.lights);
        if (!batch.samples_reused) upload(direct_queries, batch.queries);
        upload(direct_groups, batch.groups);
        upload(direct_patches, batch.patches);
        if (!batch.samples_reused) upload(direct_leaf_offsets, batch.leaf_offsets);
        if (!batch.samples_reused) upload(direct_vis, batch.vis);
        upload(direct_sky, batch.sky);
        if (!batch.samples_reused) upload(direct_face_offsets, batch.face_offsets);
        upload(direct_baselight, batch.baselight);
        unsigned errors = 0;
        direct_errors.upload(&errors, sizeof errors, stream, device);
        if (!batch.samples_reused) direct_pvs.initialize(size_t(config.leaves) * ((config.leaves + 7) / 8), stream);
        if (!config.fixed_styles && config.styled)
            direct_votes.initialize(size_t(config.faces) * 256 * sizeof(uint64_t), stream);
        if (config.fixed_styles) upload(direct_styles, batch.target_styles);
        else direct_styles.reserve(styles.size());
        // These kernels write every active element, including empty/black rows.
        // Only vote tables use atomic accumulation and require an initial fill.
        direct_query_light.reserve(size_t(points) * sizeof(LMQradDirectResult));
        direct_raw.reserve(size_t(groups) * sizeof(LMQradDirectResult));
        direct_membership.reserve(groups);
        qrad_kernel_profile.end(stream);
        void *pvs[] = {&direct_leaf_offsets.ptr, &direct_vis.ptr, &config.leaves, &config.world_leaves, &config.visbytes,
                        &direct_pvs.ptr, &direct_errors.ptr};
        if (!batch.samples_reused)
            cuda_check(lm::gpu_api().cuLaunchKernel(direct_pvs_kernel, (config.leaves + 127) / 128, 1, 1,
                                                   128, 1, 1, 0, stream, pvs, nullptr));
        if (!repeated_scene && !key.empty() && lights) {
            size_t available = 0, total = 0;
            cuda_check(lm::gpu_api().cuMemGetInfo(&available, &total));
            uint64_t budget = std::min<uint64_t>(32u << 20, available / 64);
#ifdef RB_GPU_TESTS
            if (const char *value = getenv("RB_TEST_QRAD_PVS_LIST_BYTES"))
                budget = std::min<uint64_t>(budget, std::stoull(value));
#endif
            const size_t offsets_bytes = (size_t(config.leaves) + 1) * sizeof(unsigned);
            if (offsets_bytes <= budget) {
                qrad_visible_offsets.reserve(offsets_bytes);
                unsigned writing = 0;
                void *args[] = {&direct_lights.ptr, &lights, &direct_pvs.ptr, &config.leaves,
                                &qrad_visible_offsets.ptr, &qrad_visible_lights.ptr, &writing};
                auto build_lists = [&] {
                    cuda_check(lm::gpu_api().cuLaunchKernel(direct_light_lists_kernel, (config.leaves + 127) / 128,
                                                           1, 1, 128, 1, 1, 0, stream, args, nullptr));
                };
                build_lists();
                std::vector<unsigned> offsets(size_t(config.leaves) + 1);
                qrad_visible_offsets.download(offsets.data(), size_t(config.leaves) * sizeof(unsigned), stream);
                uint64_t entries = 0;
                for (unsigned count : offsets) entries += count;
                if (entries <= (budget - offsets_bytes) / sizeof(unsigned)) {
                    unsigned prefix = 0;
                    for (auto &count : offsets) { unsigned next = prefix + count; count = prefix; prefix = next; }
                    qrad_visible_offsets.upload(offsets.data(), offsets_bytes, stream, device);
                    qrad_visible_lights.reserve(size_t(entries) * sizeof(unsigned));
                    writing = 1; build_lists(); qrad_visible_ready = true;
                }
            }
        }
        CUdeviceptr visible_offsets = qrad_visible_ready ? qrad_visible_offsets.ptr : 0;
        auto evaluate = [&](unsigned voting) {
            const bool replay = cache_mode == 2 && !voting;
            if (replay) {
                qrad_kernel_profile.begin("direct replay", stream);
                void *args[] = {&direct_lights.ptr, &lights, &direct_queries.ptr, &points, &config,
                    &direct_styles.ptr, &qrad_direct_cache_rows.ptr, &qrad_direct_cache_weights.ptr,
                    &direct_query_light.ptr, &qrad_direct_cached_pairs.ptr};
                cuda_check(lm::gpu_api().cuLaunchKernel(direct_replay_kernel, (points + 127) / 128, 1, 1,
                                                       128, 1, 1, 0, stream, args, nullptr));
                qrad_kernel_profile.end(stream);
                if (qrad_kernel_profile.path) {
                    qrad_kernel_profile.counters["complete cached queries"] += points - qrad_direct_partial_count;
                    qrad_kernel_profile.counters["partial cached queries"] += qrad_direct_partial_count;
                }
            }
            qrad_kernel_profile.begin("direct evaluate", stream);
            unsigned tracing = replay ? qrad_direct_partial_count : points;
            CUdeviceptr sample_indices = replay ? qrad_direct_partial_indices.ptr : 0;
            void *args[] = {&direct_nodes.ptr, &direct_lights.ptr, &lights, &direct_queries.ptr, &tracing,
                            &direct_pvs.ptr, &direct_sky.ptr, &config, &voting, &direct_votes.ptr,
                            &direct_styles.ptr, &direct_query_light.ptr, &direct_errors.ptr,
                            &qrad_direct_cache_rows.ptr, &qrad_direct_cache_weights.ptr,
                            &qrad_direct_cache_slots, &cache_mode, &qrad_direct_cached_pairs.ptr,
                            &visible_offsets, &qrad_visible_lights.ptr, &sample_indices};
            if (tracing) cuda_check(lm::gpu_api().cuLaunchKernel(direct_light_kernel, (tracing + 63) / 64, 1, 1,
                                                              64, 1, 1, 0, stream, args, nullptr));
            qrad_kernel_profile.end(stream);
        };
        if (!config.fixed_styles) {
            if (config.styled) evaluate(1);
            void *select[] = {&direct_votes.ptr, &config.faces, &config.styled, &direct_styles.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(direct_styles_kernel, (config.faces + 127) / 128, 1, 1,
                                                   128, 1, 1, 0, stream, select, nullptr));
        }
        if (!reuse_light) evaluate(0);
        qrad_kernel_profile.begin("direct combine finish", stream);
        void *combine[] = {&direct_queries.ptr, &direct_query_light.ptr, &direct_groups.ptr, &groups,
                            &direct_raw.ptr, &direct_membership.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(direct_combine_kernel, (groups + 127) / 128, 1, 1,
                                               128, 1, 1, 0, stream, combine, nullptr));
        if (config.bounces && patches) {
            void *collect[] = {&direct_patches.ptr, &patches, &direct_face_offsets.ptr,
                                &direct_groups.ptr, &direct_raw.ptr, &direct_membership.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(direct_patches_kernel, (patches + 127) / 128, 1, 1,
                                                   128, 1, 1, 0, stream, collect, nullptr));
        }
        CUdeviceptr base_output = 0;
        if (base_only) {
            direct_base.reserve(result.size() * sizeof(Result));
            base_output = direct_base.ptr;
        }
        auto &returned = base_only ? direct_base : direct_raw;
        void *finish[] = {&direct_groups.ptr, &groups, &direct_baselight.ptr, &config, &direct_raw.ptr, &base_output};
        cuda_check(lm::gpu_api().cuLaunchKernel(direct_finish_kernel, (groups + 127) / 128, 1, 1,
                                               128, 1, 1, 0, stream, finish, nullptr));
        qrad_kernel_profile.end(stream);
        qrad_kernel_profile.begin("direct downloads", stream);
        uint64_t cached_pairs = 0;
        direct_errors.stage(sizeof errors, stream);
        returned.stage(result.size() * sizeof(Result), stream);
        direct_membership.stage(membership.size(), stream);
        direct_styles.stage(styles.size(), stream);
        qrad_direct_cached_pairs.stage(sizeof cached_pairs, stream);
        if (cache_mode == 3 || (cache_mode == 1 && !reuse_light))
            qrad_direct_cache_rows.stage(size_t(points) * sizeof(LMQradDirectCacheRow), stream);
        if (config.bounces && patches) direct_patches.stage(batch.patches.size() * sizeof(LMQradDirectPatch), stream);
        qrad_kernel_profile.end(stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
        qrad_kernel_profile.collect(groups);
        qrad_kernel_profile.save(lights, 0, 0);
        direct_errors.read(&errors, sizeof errors);
        if (errors) throw std::runtime_error("CUDA direct lighting could not resolve its PVS or trace data");
        returned.read(result.data(), result.size() * sizeof(Result));
        direct_membership.read(membership.data(), membership.size());
        direct_styles.read(styles.data(), styles.size());
        qrad_direct_cached_pairs.read(&cached_pairs, sizeof cached_pairs);
        if (reuse_light) cached_pairs = uint64_t(points) * lights;
        if (config.bounces && patches)
            direct_patches.read(batch.patches.data(), batch.patches.size() * sizeof(LMQradDirectPatch));
        if (cache_mode == 3) {
            // Allocate only the entries each row can use. A shared cap keeps
            // dense rows bounded without reserving empty slots for sparse rows.
            std::vector<LMQradDirectCacheRow> rows(points);
            qrad_direct_cache_rows.read(rows.data(), rows.size() * sizeof(rows[0]));
            std::vector<uint64_t> histogram(size_t(qrad_direct_cache_slots) + 1);
            for (const auto &row : rows) ++histogram[std::min(row.count, qrad_direct_cache_slots)];
            uint64_t entries = 0;
            for (;;) {
                entries = 0;
                for (unsigned i = 0; i < histogram.size(); ++i)
                    entries += histogram[i] * std::min(i, qrad_direct_cache_slots);
                if (entries <= weight_budget) break;
                --qrad_direct_cache_slots;
            }
            unsigned offset = 0;
            for (auto &row : rows) {
                row.capacity = std::min(row.count, qrad_direct_cache_slots);
                row.offset = offset; offset += row.capacity;
                row.count = 0; row.tail = 0; row.sky = -1;
            }
            if (offset != entries) throw std::logic_error("Invalid packed QRAD direct-cache allocation");
            qrad_direct_cache_weights.reserve(size_t(entries) * sizeof(LMQradDirectWeight));
            if (qrad_kernel_profile.path) {
                qrad_kernel_profile.counters["selected cache slots"] = qrad_direct_cache_slots;
                qrad_kernel_profile.counters["weight cache bytes"] = entries * sizeof(LMQradDirectWeight);
            }
            qrad_direct_cache_rows.upload(rows.data(), rows.size() * sizeof(rows[0]), stream, device);
            qrad_direct_cache_planned = true;
        }
        if (cache_mode == 1 && !reuse_light) {
            std::vector<LMQradDirectCacheRow> rows(points);
            qrad_direct_cache_rows.read(rows.data(), rows.size() * sizeof(rows[0]));
            std::vector<unsigned> partial;
            for (unsigned i = 0; i < points; ++i) {
                const auto &row = rows[i];
                if (row.tail > lights || row.count > row.capacity)
                    throw std::runtime_error("Invalid completed QRAD direct cache row");
                if (row.tail != lights) partial.push_back(i);
            }
            qrad_direct_partial_count = lm::checked_cast<unsigned>(partial.size());
            qrad_direct_partial_indices.upload(partial.data(), partial.size() * sizeof(unsigned), stream, device);
            qrad_direct_cache_ready = true;
        }
        qrad_direct_light_key = std::move(light_key);
        return cached_pairs;
    }
    template<class Sample, class Result> void encode(const std::vector<Sample> &samples, LMEncodeConfig config,
                                                     std::vector<Result> &result, const std::vector<LMEncodeJitterGroup> &groups = {}) {
        constexpr bool base = std::is_same_v<Sample, LMQradEncodeBaseSample>;
        static_assert(base ? std::is_same_v<Result, LMQradEncodeBaseBytes> :
            (std::is_same_v<Sample, LMEncodeSample> &&
             (std::is_same_v<Result, LMEncodeResult> || std::is_same_v<Result, LMEncodeBytes>)));
        unsigned compact = base ? 2 : unsigned(std::is_same_v<Result, LMEncodeBytes>);
        unsigned count = lm::checked_cast<unsigned>(samples.size());
        result.resize(count);
        if (!count)
            return;
        qrad_kernel_profile.begin("encoding uploads", stream);
        encode_input.upload(samples.data(), samples.size() * sizeof(Sample), stream, device);
        encode_output.reserve(result.size() * sizeof(Result));
        DeviceBuffer jitter_groups, jitter_ordinals;
        if (!groups.empty()) {
            jitter_groups.upload(groups.data(), groups.size() * sizeof(groups[0]), stream, device);
            jitter_ordinals.reserve(size_t(count) * 4 * sizeof(unsigned));
            void *prepare[] = {&encode_input.ptr, &jitter_groups.ptr, &config, &jitter_ordinals.ptr};
            cuda_check(lm::gpu_api().cuLaunchKernel(encoding_jitter_kernel, 1, 1, 1, 1, 1, 1, 0, stream, prepare, nullptr));
        }
        void *args[] = {&encode_input.ptr, &count, &config, &encode_output.ptr, &compact, &jitter_ordinals.ptr};
        qrad_kernel_profile.end(stream);
        qrad_kernel_profile.begin("encoding", stream);
        cuda_check(lm::gpu_api().cuLaunchKernel(encode_kernel, (count + 255) / 256, 1, 1,
                                               256, 1, 1, 0, stream, args, nullptr));
        qrad_kernel_profile.end(stream);
        qrad_kernel_profile.begin("encoding downloads", stream);
        encode_output.stage(result.size() * sizeof(Result), stream);
        qrad_kernel_profile.end(stream);
        cuda_check(lm::gpu_api().cuStreamSynchronize(stream));
        encode_output.read(result.data(), result.size() * sizeof(Result));
        qrad_kernel_profile.collect(count); qrad_kernel_profile.save(0, 0, 0);
    }
    bool has_plans(const std::string &key, unsigned rows, unsigned patches) const {
        return !key.empty() && key == resident_plan_key && rows == resident_plan_rows && patches == resident_plan_patches;
    }
    void interpolate(const std::vector<LMIndirectSample> &samples, const std::vector<float> &light,
                     std::vector<LMIndirectResult> &result, const std::string &key = {}, bool reused = false) {
        unsigned count = reused ? resident_plan_rows : lm::checked_cast<unsigned>(samples.size());
        if (reused && !has_plans(key, count, unsigned(light.size() / 3)))
            throw std::runtime_error("Incompatible resident QRAD interpolation plan");
        result.resize(count);
        if (!count)
            return;
        if (!reused) {
            resident_plan_key.clear();
            plans.upload(samples.data(), samples.size() * sizeof(LMIndirectSample), stream, device);
        }
        interpolation_light.upload(light.data(), light.size() * sizeof(float), stream, device);
        interpolation_output.reserve(result.size() * sizeof(LMIndirectResult));
        void *args[] = {&plans.ptr, &count, &interpolation_light.ptr, &interpolation_output.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(interpolate_kernel, (count + 255) / 256, 1, 1, 256, 1, 1, 0, stream,
                                  args, nullptr));
        interpolation_output.download(result.data(), result.size() * sizeof(LMIndirectResult), stream);
        resident_plan_key = key; resident_plan_rows = count; resident_plan_patches = unsigned(light.size() / 3);
    }
    void trace(const std::vector<LMTraceNode> &scene, const std::vector<LMTraceRay> &rays, Bytes &result) {
        unsigned node_count = lm::checked_cast<unsigned>(scene.size()), count = lm::checked_cast<unsigned>(rays.size());
        result.resize(count);
        if (!count)
            return;
        nodes.upload(scene.data(), scene.size() * sizeof(LMTraceNode), stream, device);
        ray_input.upload(rays.data(), rays.size() * sizeof(LMTraceRay), stream, device);
        ray_output.reserve(result.size());
        void *args[] = {&nodes.ptr, &node_count, &ray_input.ptr, &count, &ray_output.ptr};
        cuda_check(
            lm::gpu_api().cuLaunchKernel(trace_kernel, (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
        ray_output.download(result.data(), result.size(), stream);
        auto invalid = std::find_if(result.begin(), result.end(), [](auto value) { return value > 2; });
        if (invalid != result.end())
            throw std::runtime_error("CUDA produced invalid visibility " + std::to_string(*invalid) +
                                     " at ray " + std::to_string(invalid - result.begin()) + " of " +
                                     std::to_string(count));
    }
    bool has_transfers(const std::string &key, uint32_t rows, size_t entries) const {
        return !key.empty() && key == resident_transfer_key && rows == resident_rows &&
               entries == resident_entries;
    }
    bool has_transfer_rows(const std::string &key, uint32_t rows) const {
        return !key.empty() && key == resident_transfer_key && rows == resident_rows;
    }
    bool has_native_transfers(const std::string &key, uint32_t rows, size_t entries) const {
        return !key.empty() && key == native_key && rows == native_rows && entries == native_entries;
    }
    uint64_t resident_native_entries(const std::string &key, uint32_t rows, bool &found) const {
        found = !key.empty() && key == native_key && rows == native_rows;
        return found ? native_entries : 0;
    }
#ifdef RB_GPU_TESTS
    void invalidate_native_transfer_test_key() { native_key.clear(); }
#endif
    void preflight_native_memory(size_t offsets_count, size_t weights_count, size_t rows, NativeGpuConfig config, bool reuse) {
        uint64_t needed = 0;
        auto account = [&](uint64_t bytes, const DeviceBuffer &buffer) {
            if (bytes > buffer.capacity) needed = lm::size_add(needed, bytes - buffer.capacity);
        };
        if (!reuse) {
            account(lm::size_mul(offsets_count, sizeof(uint32_t)), native_offsets);
            account(lm::size_mul(weights_count, sizeof(LMNativeTransfer)), native_transfers);
        }
        account(lm::size_mul(rows, sizeof(LMNativePatch)), native_patches);
        account(lm::size_mul(lm::size_mul(rows, config.mode ? 64 : 4), 3 * sizeof(float)), native_output);
        require_gpu_memory(needed);
    }
    void calculate_native_bounces(const std::vector<uint32_t> &row_offsets,
                                  const std::vector<LMNativeTransfer> &weights,
                                  std::vector<LMNativePatch> &patches, NativeGpuConfig config,
                                  NativeGpuRun run, const std::string &key, bool reuse) {
        GpuMemoryStage memory_stage("native bounce transfers and light buffers");
        preflight_native_memory(row_offsets.size(), weights.size(), patches.size(), config, reuse);
        uint32_t rows = lm::checked_cast<uint32_t>(patches.size());
        // Style IDs establish whether every pass can only write style zero.
        // Reused tables keep the general kernel unless their metadata is here.
        unsigned single_style = config.mode && (!reuse || native_transfer_style_zero) && run.epsilon >= 0;
        if (single_style) for (const auto &patch : patches) {
            if (patch.bouncestyle != -1 && patch.bouncestyle != 0) { single_style = 0; break; }
            for (const auto *styles : {patch.totalstyle, patch.directstyle})
                for (unsigned s = 0; s < 4 && styles[s] != 255; ++s)
                    if (styles[s]) single_style = 0;
            if (!single_style) break;
        }
        if (single_style) for (const auto &transfer : weights)
            if (transfer.style != -1 && transfer.style != 0) { single_style = 0; break; }
        std::string bounce_profile_path;
        GpuKernelProfile bounce_profile;
        if (bounce_profile.path) {
            bounce_profile_path = std::string(bounce_profile.path) + ".bounces";
            bounce_profile.path = bounce_profile_path.c_str();
        }
        if (!reuse) {
            native_key.clear(); native_transfer_style_zero = false;
            if (!native_transfers.host_staging) { DeviceBuffer staging; native_transfers.swap(staging); }
            native_offsets.upload(row_offsets.data(), row_offsets.size() * sizeof(uint32_t), stream, device);
            native_transfers.upload(weights.data(), weights.size() * sizeof(LMNativeTransfer), stream, device);
            native_rows = rows;
            native_entries = weights.size();
            native_key = key;
        } else if (!has_native_transfers(key, rows, native_entries)) {
            throw std::runtime_error("Invalid resident native bounce request");
        }
        native_patches.upload(patches.data(), patches.size() * sizeof(LMNativePatch), stream, device);
        native_output.initialize(size_t(rows) * (config.mode ? 64 : 4) * 3 * sizeof(float), stream);
        const uint32_t zero = 0;
        native_style_changed.upload(&zero, sizeof zero, stream, device);
        void *initialize[] = {&native_patches.ptr, &rows, &config.mode, &run.transfer_scale,
                               &native_style_changed.ptr};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_initialize, (rows + 127) / 128, 1, 1,
                                               128, 1, 1, 0, stream, initialize, nullptr));
        for (unsigned bounce = 0; bounce < run.bounces; ++bounce) {
            if (!config.mode) {
                void *reset[] = {&native_style_changed.ptr};
                cuda_check(lm::gpu_api().cuLaunchKernel(native_style_reset, 1, 1, 1,
                                                       1, 1, 1, 0, stream, reset, nullptr));
                void *styles[] = {&native_offsets.ptr, &native_transfers.ptr, &native_patches.ptr,
                                  &rows, &config.bounce_dynamic, &native_style_changed.ptr};
                cuda_check(lm::gpu_api().cuLaunchKernel(native_style_detect, (rows + 127) / 128, 1, 1,
                                                       128, 1, 1, 0, stream, styles, nullptr));
                cuda_check(lm::gpu_api().cuLaunchKernel(native_style_resolve, 1, 1, 1,
                                                       32, 1, 1, 0, stream, styles, nullptr));
            }
            void *gather_args[] = {&native_offsets.ptr, &native_transfers.ptr, &native_patches.ptr,
                                   &native_output.ptr, &rows, &config.mode, &config.bounce_dynamic};
            if (config.mode) {
                void *channels[] = {&native_offsets.ptr, &native_transfers.ptr, &native_patches.ptr, &native_output.ptr, &rows, &single_style};
                bounce_profile.begin(single_style ? "single style gather" : "gather", stream);
                cuda_check(lm::gpu_api().cuLaunchKernel(modern_native_gather, (rows * 3 + 127) / 128,
                    1, 1, 128, 1, 1, 0, stream, channels, nullptr));
                bounce_profile.end(stream);
            } else cuda_check(lm::gpu_api().cuLaunchKernel(native_gather, (rows + 63) / 64, 1, 1,
                                                   64, 1, 1, 0, stream, gather_args, nullptr));
            unsigned last = bounce + 1 == run.bounces;
            void *collect[] = {&native_patches.ptr, &native_output.ptr, &rows, &config.mode,
                               &run.epsilon, &run.transfer_scale, &last};
            cuda_check(lm::gpu_api().cuLaunchKernel(native_collect, (rows + 127) / 128, 1, 1,
                                                   128, 1, 1, 0, stream, collect, nullptr));
        }
        native_patches.download(patches.data(), patches.size() * sizeof(LMNativePatch), stream);
        bounce_profile.collect(rows);
        bounce_profile.save(0, 0, 0);
        for (const auto &patch : patches)
            for (unsigned s = 0; s < 4 && patch.totalstyle[s] != 255; ++s)
                for (float value : patch.total[s])
                    if (!std::isfinite(value))
                        throw std::runtime_error("CUDA native bounce pipeline produced non-finite light");
    }
    void calculate_native(const std::vector<uint32_t> &row_offsets,
                          const std::vector<LMNativeTransfer> &weights,
                          const std::vector<LMNativePatch> &patches, NativeGpuConfig config,
                          std::vector<float> &result, const std::string &key, bool reuse) {
        GpuMemoryStage memory_stage("native gather transfers and light buffers");
        preflight_native_memory(row_offsets.size(), weights.size(), patches.size(), config, reuse);
        uint32_t rows = lm::checked_cast<uint32_t>(patches.size());
        if (!reuse) {
            // Publish the signature only after successful uploads.
            native_key.clear(); native_transfer_style_zero = false;
            if (!native_transfers.host_staging) { DeviceBuffer staging; native_transfers.swap(staging); }
            native_offsets.upload(row_offsets.data(), row_offsets.size() * sizeof(uint32_t), stream, device);
            native_transfers.upload(weights.data(), weights.size() * sizeof(LMNativeTransfer), stream,
                                    device);
            native_rows = rows;
            native_entries = weights.size();
            native_key = key;
        } else if (!has_native_transfers(key, rows, native_entries)) {
            throw std::runtime_error("Invalid resident native transfer request");
        }
        native_patches.upload(patches.data(), patches.size() * sizeof(LMNativePatch), stream, device);
        result.resize(size_t(rows) * (config.mode ? 64 : 4) * 3);
        native_output.initialize(result.size() * sizeof(float), stream);
        void *args[] = {
            &native_offsets.ptr, &native_transfers.ptr, &native_patches.ptr, &native_output.ptr, &rows,
            &config.mode,        &config.bounce_dynamic};
        cuda_check(lm::gpu_api().cuLaunchKernel(native_gather, (rows + 63) / 64, 1, 1, 64, 1, 1, 0, stream,
                                                args, nullptr));
        native_output.download(result.data(), result.size() * sizeof(float), stream);
        if (std::any_of(result.begin(), result.end(), [](float value) { return !std::isfinite(value); }))
            throw std::runtime_error("CUDA native gather produced non-finite output");
    }
    void calculate_bounces(std::span<const uint32_t> row_offsets, std::span<const uint32_t> weights,
                           std::vector<LMQradBouncePatch> &patches, NativeGpuRun run,
                           const std::string &key, bool reuse) {
        GpuMemoryStage memory_stage("QRAD bounce transfers and light buffers");
        uint32_t rows = lm::checked_cast<uint32_t>(patches.size());
        if (reuse) {
            if (key.empty() || key != resident_transfer_key || rows != resident_rows)
                throw std::runtime_error("Invalid resident QRAD bounce request");
        } else {
            offsets.upload(row_offsets.data(), row_offsets.size() * 4, stream, device);
            transfers.upload(weights.data(), weights.size() * 4, stream, device);
            resident_transfer_key = key;
            resident_rows = rows;
            resident_entries = weights.size();
        }
        qrad_bounce_patches.upload(patches.data(), patches.size() * sizeof(LMQradBouncePatch), stream, device);
        emission.reserve(size_t(rows) * 3 * sizeof(float));
        output.reserve(size_t(rows) * 3 * sizeof(float));
        void *initialize[] = {&qrad_bounce_patches.ptr, &emission.ptr, &rows, &run.transfer_scale};
        cuda_check(lm::gpu_api().cuLaunchKernel(qrad_initialize, (rows * 3 + 255) / 256, 1, 1,
                                               256, 1, 1, 0, stream, initialize, nullptr));
        for (unsigned bounce = 0; bounce < run.bounces; ++bounce) {
            void *gather_args[] = {&offsets.ptr, &transfers.ptr, &emission.ptr, &output.ptr, &rows};
            cuda_check(lm::gpu_api().cuLaunchKernel(gather, (rows * 3 + 255) / 256, 1, 1,
                                                   256, 1, 1, 0, stream, gather_args, nullptr));
            unsigned last = bounce + 1 == run.bounces;
            void *collect[] = {&qrad_bounce_patches.ptr, &output.ptr, &emission.ptr, &rows,
                               &run.transfer_scale, &last};
            cuda_check(lm::gpu_api().cuLaunchKernel(qrad_collect, (rows + 127) / 128, 1, 1,
                                                   128, 1, 1, 0, stream, collect, nullptr));
        }
        qrad_bounce_patches.download(patches.data(), patches.size() * sizeof(LMQradBouncePatch), stream);
        for (const auto &patch : patches)
            for (float value : patch.total)
                if (!std::isfinite(value))
                    throw std::runtime_error("CUDA QRAD bounce pipeline produced non-finite light");
    }
    void calculate(std::span<const uint32_t> row_offsets, std::span<const uint32_t> weights,
                   const std::vector<float> &light, std::vector<float> &result, const std::string &key = {},
                   bool reuse = false) {
        if (light.size() % 3) throw std::runtime_error("Invalid QRAD gather channel count");
        uint32_t rows = lm::checked_cast<uint32_t>(light.size() / 3);
        result.resize(light.size());
        if (!rows)
            return;
        if (reuse) {
            if (key.empty() || key != resident_transfer_key || rows != resident_rows)
                throw std::runtime_error("Invalid resident transfer request");
        } else {
            offsets.upload(row_offsets.data(), row_offsets.size() * 4, stream, device);
            transfers.upload(weights.data(), weights.size() * 4, stream, device);
            resident_transfer_key = key;
            resident_rows = rows;
            resident_entries = weights.size();
        }
        emission.upload(light.data(), light.size() * 4, stream, device);
        output.reserve(light.size() * 4);
        void *arguments[] = {&offsets.ptr, &transfers.ptr, &emission.ptr, &output.ptr, &rows};
        cuda_check(
            lm::gpu_api().cuLaunchKernel(gather, (rows * 3 + 255) / 256, 1, 1, 256, 1, 1, 0, stream, arguments, nullptr));
        output.download(result.data(), result.size() * 4, stream);
        if (std::any_of(result.begin(), result.end(), [](float value) { return !std::isfinite(value); }))
            throw std::runtime_error("CUDA gather produced non-finite output");
    }
};
} // namespace

std::string lm::sha256(const void *data, size_t size) {
    Hash hash;
    hash.add(data, size);
    return hash.finish();
}
extern "C" int lm_original_grid(int face, int *mins, int *size) {
    try { return lm::original_grid(face, numfaces, mins, size); }
    catch (const std::exception &e) { Error("%s", e.what()); }
    return 0;
}
extern "C" int lm_qrad_original_styles(int face, unsigned char *styles) {
    if (original_qrad_styles.empty()) return 0;
    if (face < 0 || face >= numfaces) Error("Invalid original light-style face");
    memcpy(styles, original_qrad_styles.data() + size_t(face) * 4, 4);
    return 1;
}
extern "C" int lm_qrad_style_allowed(int face, int style) {
    if (original_qrad_styles.empty()) return 1;
    if (face < 0 || face >= numfaces) Error("Invalid original light-style face");
    const auto *first = original_qrad_styles.data() + size_t(face) * 4;
    return std::find(first, first + 4, style) != first + 4;
}
extern "C" int lm_thread_count(int requested) {
    if (getenv("LM_REFERENCE")) return 1;
    if (const char *value = getenv("LM_FACE_THREADS"))
        return std::clamp(atoi(value), 1, 64);
    return std::clamp(requested, 1, 64);
}
extern "C" void lm_thread_lock() {
    qrad_thread_mutex.lock();
}
extern "C" void lm_thread_unlock() {
    qrad_thread_mutex.unlock();
}
extern "C" int lm_thread_work() {
    int index = qrad_next.fetch_add(1, std::memory_order_relaxed);
    if (index >= qrad_work_count)
        return -1;
    if (qrad_show_progress) {
        int step = 10 * index / qrad_work_count;
        if (step > qrad_progress.load(std::memory_order_relaxed)) {
            std::lock_guard lock(qrad_thread_mutex);
            if (step > qrad_progress.load(std::memory_order_relaxed)) {
                qrad_progress.store(step, std::memory_order_relaxed);
                printf("%i...", step);
            }
        }
    }
    return index;
}
extern "C" void lm_run_threads(int count, int show, int individual, void (*function)(int)) {
    try {
        if (count <= 0)
            return;
        qrad_next = 0;
        qrad_work_count = count;
        qrad_progress = -1;
        qrad_show_progress = show != 0;
        // FinalLightFace writes a shared record stream. Keep it and all other
        // unaudited legacy phases serial; only transfer preparation is parallel.
        int threads = phase == LM_TRANSFERS && !lm_reference_mode && !getenv("LM_DISABLE_PREP_PARALLEL")
                          ? std::min(count, lm_thread_count(numthreads))
                          : 1;
        if (threads > 1) {
            ++stats.prep_parallel_passes;
            stats.prep_max_threads = std::max(stats.prep_max_threads, uint64_t(threads));
        }
        std::exception_ptr failure;
        std::mutex failure_mutex;
        auto run = [&](int thread) {
            try {
                if (individual) {
                    for (int index; (index = lm_thread_work()) >= 0;)
                        function(index);
                } else
                    function(thread);
            } catch (...) {
                std::lock_guard lock(failure_mutex);
                if (!failure)
                    failure = std::current_exception();
                qrad_next.store(count, std::memory_order_relaxed);
            }
        };
        auto start = Clock::now();
        {
            std::vector<std::jthread> workers;
            for (int t = 1; t < threads; ++t)
                workers.emplace_back(run, t);
            run(0);
        }
        if (failure)
            std::rethrow_exception(failure);
        if (show)
            printf(" (%.2f)\n", std::chrono::duration<double>(Clock::now() - start).count());
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" void lm_set_visbit(unsigned bit) {
    std::atomic_ref<byte>(vismatrix[bit >> 3]).fetch_or(byte(1u << (bit & 7)), std::memory_order_relaxed);
}
namespace {
constexpr uint32_t visibility_format = 0x56533031;
uint64_t visibility_size(uint32_t rows) {
    return uint64_t(rows + 1) * ((rows + 16) / 16);
}
bool snapshot_name(const std::string &name) {
    return name.size() == 64 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
}
std::vector<fs::directory_entry> visibility_files(const fs::path &directory) {
    std::vector<std::pair<fs::file_time_type, fs::directory_entry>> ordered;
    std::vector<fs::directory_entry> files;
    std::error_code ec;
    for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec) && snapshot_name(it->path().filename().string())) {
            std::error_code time_error;
            auto time = it->last_write_time(time_error);
            if (!time_error)
                ordered.emplace_back(time, *it);
        }
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
        if (a.first == b.first)
            return a.second.path().filename() > b.second.path().filename();
        return a.first > b.first;
    });
    for (const auto &entry : ordered)
        files.push_back(entry.second);
    return files;
}
} // namespace
extern "C" void lm_visibility_begin(size_t bytes) {
    previous_visibility.reset();
    previous_visibility_bits = nullptr;
    previous_visibility_rows = 0;
    visibility_mapping.clear();
    visibility_identities.clear();
    reused_visibility_rays = new_visibility_rays = 0;
    if (lm_reference_mode || cache_dir.empty() || !num_patches || bytes != visibility_size(num_patches))
        return;
    try {
        Hash scene;
        scene.add(visibility_format);
        scene.add(transfer_scene_key.data(), transfer_scene_key.size());
        // TestPatchToFace uses the first patch's face plane for its coarse
        // rejection. Include those planes even if a future build enables Phong patches.
        for (int face = 0; face < numfaces; ++face) {
            bool present = face_patches[face] != nullptr;
            scene.add(present);
            if (present) {
                scene.add(face_patches[face]->normal);
                scene.add(face_patches[face]->plane->dist);
                scene.add(face_offset[face]);
            }
        }
        visibility_scene = scene.finish();
        visibility_directory = cache_dir / "visibility";
        fs::create_directories(visibility_directory);
        visibility_identities.resize(num_patches);
        Hash layout;
        layout.add(visibility_scene.data(), visibility_scene.size());
        for (unsigned i = 0; i < num_patches; ++i) {
            Hash patch;
            hash_patch_geometry(patch, patches[i]);
            auto id = patch.finish();
            memcpy(visibility_identities[i].data(), id.data(), 64);
            layout.add(visibility_identities[i]);
        }
        visibility_snapshot = layout.finish();
        audit_visibility = getenv("LM_AUDIT_VISIBILITY_CACHE") != nullptr;
        size_t best = 1, tried = 0;
        for (const auto &entry : visibility_files(visibility_directory)) {
            if (tried++ == 2)
                break;
            auto candidate = std::make_unique<CachedBytes>();
            if (!load_cache(entry.path(), *candidate))
                continue;
            try {
                Cursor cursor{*candidate};
                if (cursor.get<uint32_t>() != visibility_format)
                    continue;
                auto rows = cursor.get<uint32_t>();
                auto length = cursor.get<uint64_t>();
                if (!rows || rows > MAX_PATCHES || length != visibility_size(rows))
                    continue;
                const auto *key = cursor.take(64);
                if (memcmp(key, visibility_scene.data(), 64))
                    continue;
                std::unordered_map<std::string, int32_t> indices;
                indices.reserve(rows);
                for (uint32_t i = 0; i < rows; ++i) {
                    const auto *id = cursor.take(64);
                    auto [found, inserted] =
                        indices.emplace(std::string(static_cast<const char *>(id), 64), i);
                    if (!inserted)
                        found->second = -1; // Ambiguous identities cannot be reused.
                }
                const auto *bits = static_cast<const byte *>(cursor.take(size_t(length)));
                if (cursor.pos != candidate->size())
                    continue;
                std::vector<int32_t> mapping(num_patches, -1);
                size_t matches = 0;
                for (unsigned i = 0; i < num_patches; ++i) {
                    auto found = indices.find(std::string(visibility_identities[i].data(), 64));
                    if (found != indices.end() && found->second >= 0) {
                        mapping[i] = found->second;
                        ++matches;
                    }
                }
                if (matches <= best)
                    continue;
                best = matches;
                visibility_mapping = std::move(mapping);
                previous_visibility_rows = rows;
                previous_visibility_bits = bits;
                previous_visibility = std::move(candidate);
            } catch (const std::exception &) {
                // An invalid snapshot is a cache miss, never an input to tracing.
            }
        }
        if (previous_visibility)
            ++stats.visibility_cache_hits;
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" int lm_visibility_cached(unsigned from, unsigned to) {
    if (previous_visibility_bits && from < to && from < visibility_mapping.size() &&
        to < visibility_mapping.size()) {
        int32_t a = visibility_mapping[from], b = visibility_mapping[to];
        // BSP clipping is directional at rounding boundaries. A pair whose
        // order changed must be retraced, even when its endpoints are unchanged.
        if (a >= 0 && b > a) {
            uint64_t bit = uint64_t(a) * previous_visibility_rows - uint64_t(a) * (a + 1) / 2 + b;
            int visible = (previous_visibility_bits[bit >> 3] >> (bit & 7)) & 1;
            if (audit_visibility &&
                visible != (TestLine_r(0, patches[from].origin, patches[to].origin) == CONTENTS_EMPTY))
                Error("Reused visibility differs from CPU tracing at patches %u, %u", from, to);
            ++reused_visibility_rays;
            return visible;
        }
    }
    ++new_visibility_rays;
    return -1;
}
extern "C" void lm_visibility_thread_done() {
    std::lock_guard lock(gpu_stats_mutex);
    stats.visibility_reused_rays += reused_visibility_rays;
    stats.visibility_new_rays += new_visibility_rays;
    reused_visibility_rays = new_visibility_rays = 0;
}
extern "C" void lm_visibility_finish(size_t bytes) {
    previous_visibility_bits = nullptr;
    previous_visibility.reset();
    visibility_mapping.clear();
    if (visibility_identities.empty())
        return;
    try {
        auto writer = lock_cache(visibility_directory / "publish");
        if (writer) {
            auto destination = visibility_directory / visibility_snapshot;
            CachedBytes existing;
            if (!load_cache(destination, existing)) {
                Bytes payload;
                payload.reserve(80 + visibility_identities.size() * 64 + bytes);
                append(payload, visibility_format);
                append(payload, uint32_t(num_patches));
                append(payload, uint64_t(bytes));
                append(payload, visibility_scene.data(), 64);
                append(payload, visibility_identities.data(), visibility_identities.size() * 64);
                append(payload, vismatrix, bytes);
                save_cache(destination, payload);
            }
            existing.reset();
            // Retain two recent immutable layouts. Readers with mapped sections
            // may temporarily pin an older file; retry its removal next time.
            auto files = visibility_files(visibility_directory);
            for (size_t i = 2; i < files.size(); ++i) {
                std::error_code ec;
                fs::remove(files[i].path(), ec);
            }
        }
        visibility_identities.clear();
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" void lm_mark(int next) {
    lm::worker_status().phase(next);
    auto now = Clock::now();
    double cpu = lm::cpu_seconds();
    if (phase >= 0) {
        stats.seconds[phase] += std::chrono::duration<double>(now - previous).count();
        stats.cpu_seconds[phase] += cpu - previous_cpu;
    }
    previous = now;
    previous_cpu = cpu;
    phase = next;
}
extern "C" void lm_initialize() {
    try {
        if (getenv("LM_PRESERVE_STYLES")) {
            original_qrad_styles.resize(size_t(numfaces) * 4);
            for (int face = 0; face < numfaces; ++face) {
                auto *styles = original_qrad_styles.data() + size_t(face) * 4;
                memcpy(styles, dfaces[face].styles, 4);
                if (styles[0] == 255) styles[0] = 0;
                if (styles[0] != 0) Error("QRAD recovery requires base style 0 at face %d", face);
            }
        }
        lm_reference_mode = getenv("LM_REFERENCE") != nullptr;
        lm_audit_gpu_direct = getenv("LM_AUDIT_GPU_DIRECT") != nullptr;
        const char *gpu_path = getenv("LM_GPU_SOCKET");
        gpu_worker_enabled = !lm_reference_mode && gpu_path && *gpu_path;
        encode_prepared = encode_base_only = false;
        encode_faces.clear(); encode_samples.clear(); encode_base_samples.clear(); encode_dump.clear();
        sample_membership.resize(numfaces);
        source_structure_key = nonlighting_key();
        Hash geo;
        geo.add(numnodes);
        geo.add(dnodes, size_t(numnodes) * sizeof *dnodes);
        geo.add(numplanes);
        geo.add(dplanes, size_t(numplanes) * sizeof *dplanes);
        geo.add(numleafs);
        geo.add(dleafs, size_t(numleafs) * sizeof *dleafs);
        geometry_key = geo.finish();
        // Transfer visibility depends on BSP geometry/PVS and the resulting
        // patches, not entity-light colors or the original baked lightmaps.
        Hash transport;
        transport.add(geometry_key.data(), geometry_key.size());
        transport.add(dvertexes, size_t(numvertexes) * sizeof *dvertexes);
        transport.add(dmodels, size_t(nummodels) * sizeof *dmodels);
        transport.add(dedges, size_t(numedges) * sizeof *dedges);
        transport.add(dsurfedges, size_t(numsurfedges) * sizeof *dsurfedges);
        transport.add(dmarksurfaces, size_t(nummarksurfaces) * sizeof *dmarksurfaces);
        transport.add(texinfo, size_t(numtexinfo) * sizeof *texinfo);
        transport.add(dvisdata, visdatasize);
        transport.add(numfaces);
        for (int i = 0; i < numfaces; ++i)
            transport.add(&dfaces[i], offsetof(dface_t, styles));
        transfer_scene_key = transport.finish();
        Hash world;
        world.add(!original_qrad_styles.empty());
        world.add(geometry_key.data(), geometry_key.size());
        world.add(dvertexes, size_t(numvertexes) * sizeof *dvertexes);
        world.add(dfaces, size_t(numfaces) * sizeof *dfaces);
        world.add(dmodels, size_t(nummodels) * sizeof *dmodels);
        world.add(dedges, size_t(numedges) * sizeof *dedges);
        world.add(dsurfedges, size_t(numsurfedges) * sizeof *dsurfedges);
        world.add(dmarksurfaces, size_t(nummarksurfaces) * sizeof *dmarksurfaces);
        world.add(texinfo, size_t(numtexinfo) * sizeof *texinfo);
        world.add(dvisdata, visdatasize);
        world.add(dtexdata, texdatasize);
        world.add(dentdata, entdatasize);
        world_key = world.finish();
        if (const char *dir = getenv("LM_CACHE_DIR")) {
            cache_dir = dir;
            fs::create_directories(cache_dir);
        }
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" int lm_direct_recording() {
    return direct_collecting && !gpu_prepass;
}
extern "C" int lm_direct_lookup(int face, int point, const lm_direct_hit **hits, uint32_t *count) {
    if (gpu_prepass)
        return 0;
    try {
        if (direct_loaded) {
            const auto &data = direct_faces.at(face);
            if (point < 0 || size_t(point + 1) >= data.loaded_offsets.size())
                throw std::runtime_error("Direct sample layout changed");
            *count = data.loaded_offsets[point + 1] - data.loaded_offsets[point];
            *hits = *count ? data.loaded_hits.data() + data.loaded_offsets[point] : nullptr;
            return 1;
        }
        if (direct_collecting) {
            auto &data = direct_faces.at(face);
            if (size_t(point) != data.offsets.size())
                throw std::runtime_error("Unexpected direct sample order");
            data.offsets.push_back(lm::checked_cast<uint32_t>(data.hits.size()));
            if (direct_bytes.fetch_add(4) + 4 > direct_budget)
                abandon_direct_cache();
        }
        return 0;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
extern "C" void lm_direct_record(int face, uint32_t light, float ratio) {
    try {
        if (direct_collecting) {
            direct_faces.at(face).hits.push_back({light, ratio});
            if (direct_bytes.fetch_add(sizeof(lm_direct_hit)) + sizeof(lm_direct_hit) > direct_budget)
                abandon_direct_cache();
        }
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" int lm_sample_membership(int face, int sample, int included) {
    if (!frozen_membership.empty()) {
        const auto &base = frozen_membership.at(face);
        if (sample < 0 || size_t(sample) >= base.size())
            Error("Frozen derivative sample layout changed");
        included = base[sample];
    }
    auto &mask = sample_membership.at(face);
    mask.resize(sample + 1);
    mask[sample] = included;
    return included;
}
extern "C" void lm_direct_record_sky(int face, uint32_t light, const float *value, int diffuse) {
    try {
        if (!direct_collecting) return;
        auto &data = direct_faces.at(face);
        lm_direct_hit hit{};
        hit.light = light | (diffuse ? LM_SKY_DIFFUSE : LM_SKY_DIRECT);
        hit.sky = lm::checked_cast<uint32_t>(data.sky.size());
        data.sky.push_back({value[0], value[1], value[2]});
        data.hits.push_back(hit);
        constexpr size_t bytes = sizeof(lm_direct_hit) + 12;
        if (direct_bytes.fetch_add(bytes) + bytes > direct_budget) abandon_direct_cache();
    } catch (const std::exception &e) { Error("%s", e.what()); }
}
extern "C" const float *lm_direct_sky(int face, uint32_t index) {
    return direct_faces.at(face).loaded_sky[index].data();
}
extern "C" void IndexDirectLights(void);
extern "C" int lm_direct_prepass() {
    return gpu_prepass;
}
namespace {
thread_local std::vector<LMTraceRay> patch_rays;
}
extern "C" int lm_enqueue_patch_ray(int node, const float *start, const float *stop, unsigned bit) {
    if (!gpu_worker_enabled)
        return 0;
    LMTraceRay ray{};
    memcpy(ray.start, start, sizeof ray.start);
    memcpy(ray.stop, stop, sizeof ray.stop);
    ray.node = node;
    ray.bit = bit;
    patch_rays.push_back(ray);
    if (patch_rays.size() >= 65536)
        lm_flush_patch_rays();
    return 1;
}
namespace {
struct TraceResult {
    Bytes flags;
    double seconds;
};
TraceResult trace_gpu_rays(const LMTraceRay *rays, size_t count) {
    const char *path = getenv("LM_GPU_SOCKET");
    if (!path) throw std::runtime_error("Missing CUDA service path");
    FD fd(lm::connect_stream(path));
    GpuHeader header;
    header.magic = 0x4c4d5432;
    header.rows = lm::checked_cast<uint32_t>(count);
    header.entries = numnodes;
    write_all(fd.value, &header, sizeof header);
    GpuReply reply;
    read_all(fd.value, &reply, sizeof reply);
    if (reply.status != 1)
        throw std::runtime_error("CUDA trace scene rejected");
    uint64_t bytes = count * (sizeof(LMTraceRay) + 1) + numnodes * sizeof(LMTraceNode);
    write_all(fd.value, tnodes, numnodes * sizeof(LMTraceNode));
    write_all(fd.value, rays, count * sizeof(LMTraceRay));
    read_all(fd.value, &reply, sizeof reply);
    if (reply.status)
        throw std::runtime_error("CUDA visibility tracing failed");
    Bytes results(count);
    read_all(fd.value, results.data(), results.size());
    for (auto value : results)
        if (value > 2)
            throw std::runtime_error("Invalid CUDA trace result");
    {
        std::lock_guard lock(gpu_stats_mutex);
        stats.gpu_bytes += bytes;
        ++stats.gpu_scene_uploads;
    }
    return {std::move(results), reply.seconds};
}
} // namespace
extern "C" void lm_flush_patch_rays() {
    if (patch_rays.empty())
        return;
    try {
        auto traced = trace_gpu_rays(patch_rays.data(), patch_rays.size());
        auto &results = traced.flags;
        uint64_t uncertain = 0;
        bool audit = getenv("LM_AUDIT_GPU_TRACE") != nullptr;
        for (size_t i = 0; i < patch_rays.size(); ++i) {
            auto &ray = patch_rays[i];
            bool visible = results[i] == 1;
            if (audit && results[i] != 2 &&
                visible != (TestLine_r(ray.node, ray.start, ray.stop) == CONTENTS_EMPTY)) {
                Error("CUDA trace mismatch: node %d, (%a %a %a) -> (%a %a %a), result %d", ray.node,
                      ray.start[0], ray.start[1], ray.start[2], ray.stop[0], ray.stop[1], ray.stop[2],
                      int(results[i]));
            }
            if (results[i] == 2) {
                ++uncertain;
                visible = TestLine_r(ray.node, ray.start, ray.stop) == CONTENTS_EMPTY;
            }
            if (visible)
                std::atomic_ref<byte>(vismatrix[ray.bit >> 3]).fetch_or(
                    byte(1u << (ray.bit & 7)), std::memory_order_relaxed);
        }
        {
            std::lock_guard lock(gpu_stats_mutex);
            ++stats.gpu_trace_calls;
            stats.gpu_trace_rays += patch_rays.size();
            stats.gpu_trace_uncertain += uncertain;
            stats.gpu_seconds += traced.seconds;
        }
        patch_rays.clear();
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" void lm_collect_direct(int face, int point, const float *position, const float *normal) {
    if (!gpu_prepass)
        return;
    auto &row = direct_visibility_faces.at(face);
    if (size_t(point) != row.offsets.size())
        Error("CUDA direct sample order changed");
    row.offsets.push_back(lm::checked_cast<uint32_t>(row.rays.size()));
    if (lm_audit_gpu_direct) {
        DirectSample sample{};
        memcpy(sample.position, position, sizeof sample.position);
        memcpy(sample.normal, normal, sizeof sample.normal);
        row.samples.push_back(sample);
    }
}
extern "C" void lm_add_direct_ray(int face, unsigned light, const float *position, const float *origin) {
    LMTraceRay ray{};
    memcpy(ray.start, position, sizeof ray.start);
    memcpy(ray.stop, origin, sizeof ray.stop);
    ray.bit = light;
    direct_visibility_faces.at(face).rays.push_back(ray);
}
extern "C" int lm_direct_visibility(int face, int point, unsigned light, const float *position,
                                    const float *normal) {
    if (!gpu_visibility_ready)
        return -1;
    auto &row = direct_visibility_faces.at(face);
    if (point < 0 || size_t(point + 1) >= row.offsets.size())
        Error("CUDA direct lookup out of bounds");
    if (lm_audit_gpu_direct &&
        (memcmp(row.samples[point].position, position, 12) || memcmp(row.samples[point].normal, normal, 12)))
        Error("CUDA prepass changed sample face %d point %d", face, point);
    if (row.lookup_point != point) {
        row.lookup_point = point;
        row.cursor = row.offsets[point];
    }
    size_t end = row.offsets[point + 1];
    while (row.cursor < end && row.rays[row.cursor].bit < light)
        ++row.cursor;
    if (row.cursor == end || row.rays[row.cursor].bit != light)
        return 0;
    return row.visibility[row.cursor];
}
extern "C" void lm_gpu_direct_group(int face, int sample, const float *position) {
    if (!gpu_direct_collecting) return;
    try {
        auto &record = gpu_direct_faces.at(face);
        if (size_t(sample) != record.groups.size())
            throw std::runtime_error("CUDA direct luxel order changed");
        LMQradDirectGroup group{};
        memcpy(group.position, position, sizeof group.position);
        group.face = face;
        group.first = lm::checked_cast<uint32_t>(record.queries.size());
        group.membership = -1;
        record.groups.push_back(group);
    } catch (const std::exception &e) { Error("%s", e.what()); }
}
extern "C" int lm_gpu_direct_query(int face, int point, const float *position, const float *normal,
                                    int leaf, int weight) {
    if (!gpu_direct_collecting) return 0;
    try {
        auto &record = gpu_direct_faces.at(face);
        if (size_t(point) != record.queries.size() || record.groups.empty() || weight <= 0)
            throw std::runtime_error("CUDA direct query order changed");
        LMQradDirectSample query{};
        memcpy(query.position, position, sizeof query.position);
        memcpy(query.normal, normal, sizeof query.normal);
        query.leaf = leaf;
        query.face = face;
        query.weight = weight;
        record.queries.push_back(query);
        ++record.groups.back().count;
        return 1;
    } catch (const std::exception &e) { Error("%s", e.what()); return 0; }
}
namespace {
void prepare_qrad_gpu_samples() {
    if (!current_qrad_geometry) throw std::runtime_error("Missing CUDA QRAD geometry");
    const auto &geometry = *current_qrad_geometry;
    LMQradSampleConfig config{unsigned(numfaces), unsigned(numnodes), unsigned(numleafs), unsigned(visdatasize), unsigned(extra != 0), smoothing_threshold};
    std::vector<LMTraceNode> nodes(numnodes); std::vector<int> leaf_offsets(numleafs);
    std::vector<LMQradSampleGrid> grids(numfaces);
    for (int i = 0; i < numnodes; ++i) {
        const auto &node = dnodes[i]; const auto &plane = dplanes[node.planenum]; auto &out = nodes[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = node.children[0]; out.children[1] = node.children[1];
    }
    for (int i = 0; i < numleafs; ++i) leaf_offsets[i] = dleafs[i].visofs;
    for (int i = 0; i < numfaces; ++i) {
        const auto &face = dfaces[i]; auto &grid = grids[i];
        grid.valid = lm_original_grid(i, grid.mins, grid.size) != 0;
        grid.special = (texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        grid.previous_edge = face.firstedge > 0 ? dsurfedges[face.firstedge - 1] : 0;
    }
    FD connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header;
    header.magic = qrad_samples_gpu_magic; header.rows = numfaces; header.entries = geometry.edges.size();
    unsigned edge_ids = unsigned(geometry.edge_results.size());
    write_all(connection.value, &header, sizeof header); write_all(connection.value, &config, sizeof config);
    write_all(connection.value, &edge_ids, sizeof edge_ids);
    uint64_t bytes = sizeof header + sizeof config + sizeof edge_ids;
    auto send = [&](const auto &values) {
        size_t size = values.size() * sizeof(values[0]); write_all(connection.value, values.data(), size); bytes += size;
    };
    send(geometry.faces); send(geometry.edges); send(geometry.face_results); send(geometry.edge_results);
    send(grids); send(nodes); send(leaf_offsets);
    GpuReply reply;
    read_all(connection.value, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("QRAD CUDA sample preparation failed");
    unsigned counts[2]; read_all(connection.value, counts, sizeof counts);
    if (counts[0] > (1u << 20) || counts[1] > (1u << 24)) throw std::runtime_error("Invalid QRAD CUDA sample count");
    std::vector<LMQradSampleMapping> mappings(numfaces);
    std::vector<LMQradDirectGroup> groups(counts[0]); std::vector<LMQradDirectSample> queries(counts[1]);
    auto receive = [&](auto &values) {
        size_t size = values.size() * sizeof(values[0]); read_all(connection.value, values.data(), size); bytes += size;
    };
    receive(mappings); receive(groups); receive(queries);
    for (int face = 0; face < numfaces; ++face) {
        const auto &mapping = mappings[face]; auto &out = gpu_direct_faces[face];
        if (uint64_t(mapping.first) + mapping.count > groups.size() || uint64_t(mapping.query_first) + mapping.queries > queries.size())
            throw std::runtime_error("Invalid QRAD CUDA sample mapping");
        out.groups.assign(groups.begin() + mapping.first, groups.begin() + mapping.first + mapping.count);
        out.queries.assign(queries.begin() + mapping.query_first, queries.begin() + mapping.query_first + mapping.queries);
        for (auto &group : out.groups) group.first -= mapping.query_first;
    }
    ++stats.gpu_scene_uploads; stats.gpu_bytes += bytes; stats.gpu_seconds += reply.seconds;
}
void audit_qrad_gpu_samples() {
    auto expected = std::move(gpu_direct_faces);
    gpu_direct_faces.resize(numfaces);
    gpu_direct_collecting = true; gpu_prepass = true;
    struct Reset { ~Reset() { gpu_direct_collecting = false; gpu_prepass = false; } } reset;
    for (int face = 0; face < numfaces; ++face) BuildFacelights(face);
    for (int face = 0; face < numfaces; ++face) {
        const auto &actual = expected[face]; const auto &reference = gpu_direct_faces[face];
        if (actual.groups.size() != reference.groups.size() || actual.queries.size() != reference.queries.size() ||
            (actual.groups.size() && memcmp(actual.groups.data(), reference.groups.data(), actual.groups.size() * sizeof(LMQradDirectGroup))) ||
            (actual.queries.size() && memcmp(actual.queries.data(), reference.queries.data(), actual.queries.size() * sizeof(LMQradDirectSample))))
            throw std::runtime_error("QRAD CUDA sample geometry differs from CPU on face " + std::to_string(face));
    }
    gpu_direct_faces = std::move(expected);
}
void build_qrad_direct_gpu() {
    gpu_direct_faces.clear();
    gpu_direct_faces.resize(numfaces);
    Hash hash;
    hash.add(uint32_t(2));
    hash.add(source_structure_key.data(), source_structure_key.size());
    hash.add(extra);
    hash.add(smoothing_threshold);
    for (int face = 0; face < numfaces; ++face) {
        int mins[2]{}, size[2]{};
        hash.add(lm_original_grid(face, mins, size));
        hash.add(mins);
        hash.add(size);
    }
    const auto sample_key = hash.finish();
    auto file = cache_dir / ("gpu-direct-samples-" + sample_key);
    CachedBytes cached;
    std::vector<std::span<const LMQradDirectSample>> cached_queries(numfaces);
    bool loaded = false;
    if (!cache_dir.empty() && load_cache(file, cached)) {
        try {
            Cursor input(cached);
            if (input.get<uint32_t>() != uint32_t(numfaces))
                throw std::runtime_error("CUDA direct face count changed");
            for (unsigned face = 0; face < gpu_direct_faces.size(); ++face) {
                auto &record = gpu_direct_faces[face];
                auto queries = input.get<uint32_t>(), groups = input.get<uint32_t>();
                if (groups > 65536 || queries > uint64_t(groups) * 9)
                    throw std::runtime_error("Invalid CUDA direct sample cache");
                record.groups.resize(groups);
                cached_queries[face] = {static_cast<const LMQradDirectSample *>(
                    input.take(size_t(queries) * sizeof(LMQradDirectSample))), queries};
                memcpy(record.groups.data(), input.take(size_t(groups) * sizeof(LMQradDirectGroup)),
                       size_t(groups) * sizeof(LMQradDirectGroup));
                for (const auto &query : cached_queries[face])
                    if (query.face != face || query.leaf < -1 || query.leaf >= numleafs ||
                        !query.weight || query.weight > 16)
                        throw std::runtime_error("Invalid CUDA direct cached query");
                for (const auto &group : record.groups)
                    if (group.face != face || !group.count || uint64_t(group.first) + group.count > queries)
                        throw std::runtime_error("Invalid CUDA direct cached luxel");
            }
            if (input.pos != cached.size()) throw std::runtime_error("Trailing CUDA direct sample cache data");
            loaded = true;
            ++stats.direct_hits;
        } catch (const std::runtime_error &) {
            gpu_direct_faces.clear();
            gpu_direct_faces.resize(numfaces);
        }
    }
    if (!loaded) {
        cached.reset();
        ++stats.direct_misses;
        prepare_qrad_gpu_samples();
        if (!cache_dir.empty()) {
            auto lock = lock_cache(file);
            if (lock) {
                Bytes payload;
                append(payload, uint32_t(numfaces));
                for (const auto &record : gpu_direct_faces) {
                    append(payload, lm::checked_cast<uint32_t>(record.queries.size()));
                    append(payload, lm::checked_cast<uint32_t>(record.groups.size()));
                    append(payload, record.queries.data(), record.queries.size() * sizeof(LMQradDirectSample));
                    append(payload, record.groups.data(), record.groups.size() * sizeof(LMQradDirectGroup));
                }
                save_cache(file, payload);
            }
        }
    }
    if (getenv("LM_AUDIT_QRAD_SAMPLES")) {
        if (loaded) for (unsigned face = 0; face < gpu_direct_faces.size(); ++face)
            gpu_direct_faces[face].queries.assign(cached_queries[face].begin(), cached_queries[face].end());
        audit_qrad_gpu_samples();
    }
    auto face_queries = [&](unsigned face) -> std::span<const LMQradDirectSample> {
        return loaded ? cached_queries[face] : std::span<const LMQradDirectSample>(gpu_direct_faces[face].queries);
    };
    DirectGpuBatch batch;
    batch.config.nodes = numnodes;
    batch.config.leaves = numleafs;
    batch.config.world_leaves = dmodels[0].visleafs;
    batch.config.faces = numfaces;
    batch.config.visbytes = visdatasize;
    batch.config.coring = coring;
    batch.config.indirect_sun = indirect_sun;
    batch.config.bounces = numbounce;
    batch.config.fixed_styles = !original_qrad_styles.empty();
    batch.config.cache = !cache_dir.empty();
    batch.target_styles = original_qrad_styles;
    batch.target_styles.resize(size_t(numfaces) * 4, 255);
    memcpy(batch.config.ambient, ambient, sizeof ambient);
    batch.nodes.assign(tnodes, tnodes + numnodes);
    batch.vis.assign(dvisdata, dvisdata + visdatasize);
    for (int leaf = 0; leaf < numleafs; ++leaf) batch.leaf_offsets.push_back(dleafs[leaf].visofs);
    for (int leaf = 1; leaf < numleafs; ++leaf)
        for (auto light = directlights[leaf]; light; light = light->next) {
            LMQradDirectLight value{};
            memcpy(value.origin, light->origin, sizeof value.origin);
            memcpy(value.normal, light->normal, sizeof value.normal);
            memcpy(value.intensity, light->intensity, sizeof value.intensity);
            value.stopdot = light->stopdot;
            value.stopdot2 = light->stopdot2;
            value.type = light->type;
            value.style = light->style;
            value.leaf = leaf;
            batch.lights.push_back(value);
            batch.config.styled |= light->style != 0;
        }
    memcpy(batch.sky.data(), r_avertexnormals, sizeof r_avertexnormals);
    batch.face_offsets.push_back(0);
    batch.baselight.resize(size_t(numfaces) * 3);
    uint32_t query_count = 0;
    for (unsigned face = 0; face < gpu_direct_faces.size(); ++face) {
        auto &record = gpu_direct_faces[face];
        auto first = query_count;
        query_count = lm::checked_cast<uint32_t>(uint64_t(query_count) + face_queries(face).size());
        for (size_t sample = 0; sample < record.groups.size(); ++sample) {
            auto group = record.groups[sample];
            group.first += first;
            if (!frozen_membership.empty()) {
                if (frozen_membership[face].size() != record.groups.size())
                    throw std::runtime_error("Frozen CUDA direct sampling layout changed");
                group.membership = frozen_membership[face][sample];
            }
            batch.groups.push_back(group);
        }
        batch.face_offsets.push_back(lm::checked_cast<uint32_t>(batch.groups.size()));
        if (face_patches[face])
            memcpy(batch.baselight.data() + face * 3, face_patches[face]->baselight, sizeof(vec3_t));
    }
    batch.patches.resize(num_patches);
    for (unsigned i = 0; i < num_patches; ++i) {
        auto &value = batch.patches[i];
        const auto &patch = patches[i];
        memcpy(value.mins, patch.mins, sizeof value.mins);
        memcpy(value.maxs, patch.maxs, sizeof value.maxs);
        memcpy(value.total, patch.totallight, sizeof value.total);
        memcpy(value.direct, patch.directlight, sizeof value.direct);
        memcpy(value.samplelight, patch.samplelight, sizeof value.samplelight);
        value.face = patch.faceNumber;
        value.samples = patch.samples;
    }
    if (batch.groups.empty()) return;
    FD connection(lm::connect_stream(getenv("LM_GPU_SOCKET")));
    GpuHeader header;
    header.magic = qrad_direct_gpu_magic;
    header.rows = query_count;
    header.entries = batch.lights.size();
    write_all(connection.value, &header, sizeof header);
    write_all(connection.value, &batch.config, sizeof batch.config);
    uint32_t counts[] = {lm::checked_cast<uint32_t>(batch.groups.size()), num_patches};
    write_all(connection.value, counts, sizeof counts);
    write_all(connection.value, sample_key.data(), sample_key.size());
    GpuReply ready;
    read_all(connection.value, &ready, sizeof ready);
    if (ready.status > 1) throw std::runtime_error("Invalid QRAD resident sample response");
    const bool reused_samples = ready.status == 0;
    uint64_t transferred = 0;
    auto send = [&](const auto &values) {
        size_t bytes = values.size() * sizeof(values[0]);
        write_all(connection.value, values.data(), bytes);
        transferred += bytes;
    };
    if (!reused_samples) { send(batch.nodes); send(batch.leaf_offsets); send(batch.vis); }
    send(batch.lights);
    if (!reused_samples) {
        // Cache hits need only the fresh membership mask. On a miss, stream
        // validated query spans in face order without duplicating the mapped
        // sampling file into per-face and flattened heap buffers.
        batch.queries.reserve(query_count);
        for (unsigned face = 0; face < gpu_direct_faces.size(); ++face) {
            const auto queries = face_queries(face);
            batch.queries.insert(batch.queries.end(), queries.begin(), queries.end());
        }
        send(batch.queries);
        send(batch.groups);
    }
    else {
        Bytes masks(batch.groups.size());
        for (size_t i = 0; i < masks.size(); ++i) masks[i] = static_cast<unsigned char>(batch.groups[i].membership);
        send(masks);
    }
    send(batch.patches);
    if (!reused_samples) send(batch.face_offsets);
    send(batch.baselight); send(batch.sky); send(batch.target_styles);
    GpuReply reply;
    read_all(connection.value, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("CUDA direct-light calculation failed");
    uint64_t cached_pairs = 0;
    read_all(connection.value, &cached_pairs, sizeof cached_pairs);
    if (cached_pairs > uint64_t(query_count) * batch.lights.size())
        throw std::runtime_error("Invalid QRAD direct replay count");
    if (reply.reserved > 1) throw std::runtime_error("Invalid QRAD direct result format");
    const bool base_only = reply.reserved != 0;
    std::vector<LMQradDirectResult> result;
    std::vector<LMQradDirectBaseResult> base_result;
    Bytes styles(size_t(numfaces) * 4), membership(batch.groups.size());
    auto receive = [&](auto &values) {
        size_t bytes = values.size() * sizeof(values[0]);
        read_all(connection.value, values.data(), bytes);
        transferred += bytes;
    };
    if (base_only) { base_result.resize(batch.groups.size()); receive(base_result); }
    else { result.resize(batch.groups.size()); receive(result); }
    receive(styles); receive(membership); receive(batch.patches);
    for (unsigned face = 0; face < unsigned(numfaces); ++face) {
        auto first = batch.face_offsets[face], end = batch.face_offsets[face + 1];
        const void *values = base_only ? static_cast<const void *>(base_result.data() + first)
                                      : static_cast<const void *>(result.data() + first);
        lm_accept_direct_face(face, end - first, batch.groups.data() + first,
                              values, base_only ? 1u : 4u, styles.data() + face * 4);
        sample_membership[face].assign(membership.begin() + first, membership.begin() + end);
    }
    for (unsigned i = 0; i < num_patches; ++i) {
        const auto &value = batch.patches[i];
        memcpy(patches[i].totallight, value.total, sizeof value.total);
        memcpy(patches[i].directlight, value.direct, sizeof value.direct);
        memcpy(patches[i].samplelight, value.samplelight, sizeof value.samplelight);
        patches[i].samples = value.samples;
    }
    ++stats.gpu_direct_calls;
    if (cached_pairs) ++stats.gpu_direct_cache_hits;
    stats.gpu_direct_cached_pairs += cached_pairs;
    stats.gpu_direct_pairs += uint64_t(query_count) * batch.lights.size();
    ++stats.gpu_scene_uploads;
    stats.gpu_bytes += transferred;
    stats.gpu_seconds += reply.seconds;
    gpu_direct_faces.clear();
}
} // namespace
extern "C" void lm_build_facelights() {
    try {
        if (!lm_reference_mode) {
            if (const char *value = getenv("LM_MEMBERSHIP_FD")) {
                int fd = atoi(value);
                lm::FileInfo info{};
                if (lm::file_info(fd, info) || info.st_size < 68 || info.st_size > (64 << 20))
                    throw std::runtime_error("Invalid derivative sampling descriptor");
                Bytes encoded(info.st_size);
                if (lm::seek(fd, 0, SEEK_SET) < 0) throw std::runtime_error("Cannot read derivative samples");
                read_all(fd, encoded.data(), encoded.size());
                Cursor cursor{encoded};
                std::string key(static_cast<const char *>(cursor.take(64)), 64);
                if (cursor.get<uint32_t>() != uint32_t(numfaces))
                    throw std::runtime_error("Derivative face count changed");
                std::vector<Bytes> masks(numfaces);
                for (auto &mask : masks) {
                    auto size = cursor.get<uint32_t>();
                    if (size > 65536) throw std::runtime_error("Invalid derivative sample count");
                    const auto *data = static_cast<const unsigned char *>(cursor.take(size));
                    mask.assign(data, data + size);
                    if (std::any_of(mask.begin(), mask.end(), [](auto v) { return v > 1; }))
                        throw std::runtime_error("Invalid derivative membership");
                }
                if (cursor.pos != encoded.size()) throw std::runtime_error("Trailing derivative samples");
                // Geometry/casting changes still use ordinary samples and must
                // pass the solver's structural and channel-independence checks.
                if (key == sampling_key()) frozen_membership = std::move(masks);
            }
        }
        IndexDirectLights();
        // QRAD's mutable surface lights use style zero. With fixed slots and
        // nonnegative inputs, raw components are independent when derivative
        // probes freeze sample membership. The parent still checks structure.
        bool separable = !original_qrad_styles.empty() && numbounce <= 1;
        for (unsigned i = 0; separable && i < num_patches; ++i)
            for (float value : patches[i].baselight)
                separable = separable && std::isfinite(value) && value >= 0;
        for (int leaf = 1; separable && leaf < numleafs; ++leaf)
            for (auto light = directlights[leaf]; light; light = light->next)
                for (float value : light->intensity)
                    separable = separable && std::isfinite(value) && value >= 0;
        stats.native_channel_separable = separable;
        if (gpu_worker_enabled) {
            build_qrad_direct_gpu();
            return;
        }
        prepare_direct_cache();
        bool use_gpu = gpu_worker_enabled && !direct_loaded;
        if (use_gpu)
            direct_visibility_faces.resize(numfaces);
        unsigned count = 1;
        if (!lm_reference_mode)
            if (const char *value = getenv("LM_FACE_THREADS"))
                count = std::clamp(atoi(value), 1, 64);
        std::atomic<int> next{0};
        std::exception_ptr failure;
        std::mutex failure_mutex;
        auto work = [&] {
            try {
                for (;;) {
                    int face = next++;
                    if (face >= numfaces)
                        break;
                    if (use_gpu) {
                        gpu_prepass = true;
                        BuildFacelights(face);
                        gpu_prepass = false;
                        build_gpu_visibility(face);
                        gpu_visibility_ready = true;
                    }
                    BuildFacelights(face);
                    gpu_visibility_ready = false;
                    if (use_gpu)
                        direct_visibility_faces[face] = {};
                }
            } catch (...) {
                std::lock_guard lock(failure_mutex);
                if (!failure)
                    failure = std::current_exception();
                next = numfaces;
            }
        };
        std::vector<std::thread> threads;
        for (unsigned i = 1; i < count; ++i)
            threads.emplace_back(work);
        work();
        for (auto &thread : threads)
            thread.join();
        if (failure)
            std::rethrow_exception(failure);
        direct_visibility_faces.clear();
        finish_direct_cache();
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
namespace {
#include "qrad_texlight_reader.h"
}
extern "C" int lm_qrad_texlight_begin(void *file) {
    qrad_texlight_reader.reset();
    const char *socket = getenv("LM_GPU_SOCKET");
    // QRAD reads its RAD file before lm_begin loads the BSP and enables the
    // ordinary worker stages. Backend selection is already present in its env.
    if (!socket || !*socket || getenv("LM_REFERENCE") || lm_reference_mode) return 0;
    try { qrad_texlight_reader = std::make_unique<QradTexlightReader>(static_cast<FILE *>(file)); return 1; }
    catch (const std::exception &error) { Error("%s", error.what()); return 0; }
}
extern "C" int lm_qrad_texlight_read(char *scan, unsigned size) {
    try { return qrad_texlight_reader->read(scan, size); }
    catch (const std::exception &error) { Error("%s", error.what()); return 0; }
}
extern "C" int lm_qrad_texlight_next(unsigned arguments, float *r, float *g, float *b, float brightness) {
    try { return qrad_texlight_reader->next(arguments, r, g, b, brightness); }
    catch (const std::exception &error) { Error("%s", error.what()); return 0; }
}
extern "C" void lm_qrad_texlight_end() {
    try { qrad_texlight_reader->finish(); qrad_texlight_reader.reset(); }
    catch (const std::exception &error) { Error("%s", error.what()); }
}
extern "C" int lm_gpu_create_lights() {
    if (!gpu_worker_enabled || lm_reference_mode) return 0;
    try {
        QradLightBatch batch;
        auto &config = batch.config;
        config.nodes = numnodes; config.leaves = numleafs; config.patches = num_patches; config.threshold = dlight_threshold;
        batch.nodes.resize(numnodes); batch.patches.resize(num_patches);
        for (int i = 0; i < numnodes; ++i) {
            const auto &node = dnodes[i]; const auto &plane = dplanes[node.planenum]; auto &out = batch.nodes[i];
            memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
            out.children[0] = node.children[0]; out.children[1] = node.children[1];
        }
        for (unsigned i = 0; i < num_patches; ++i) {
            const auto &patch = patches[i]; auto &out = batch.patches[i];
            memcpy(out.origin, patch.origin, sizeof out.origin); memcpy(out.normal, patch.normal, sizeof out.normal);
            memcpy(out.light, patch.totallight, sizeof out.light); out.area = patch.area;
        }
        auto key = [](entity_t *entity, const char *name) { return ValueForKey(entity, const_cast<char *>(name)); };
        auto scalar = [](entity_t *entity, const char *name) { return FloatForKey(entity, const_cast<char *>(name)); };
        for (int i = 0; i < num_entities; ++i) {
            auto *entity = &entities[i]; const char *name = key(entity, "classname");
            if (strncmp(name, "light", 5)) continue;
            LMQradLightEntity out{};
            GetVectorForKey(entity, const_cast<char *>("origin"), out.origin);
            GetVectorForKey(entity, const_cast<char *>("angles"), out.angles);
            double values[4]{};
            out.arguments = sscanf(key(entity, "_light"), "%lf %lf %lf %lf", &values[0], &values[1], &values[2], &values[3]);
            for (unsigned c = 0; c < 4; ++c) out.light[c] = float(values[c]);
            out.style = int(scalar(entity, "style")); out.cone = scalar(entity, "_cone"); out.cone2 = scalar(entity, "_cone2");
            out.angle = scalar(entity, "angle"); out.pitch = scalar(entity, "pitch"); out.sky_key = scalar(entity, "_sky");
            char *target = key(entity, "target");
            out.spot = !strcmp(name, "light_spot") || !strcmp(name, "light_environment") || *target;
            out.sky = out.sky_key != 0 || !strcmp(name, "light_environment");
            if (*target) {
                out.target_mode = 1;
                if (auto *destination = FindTargetEntity(target)) {
                    out.target_mode = 2; GetVectorForKey(destination, const_cast<char *>("origin"), out.target);
                }
            }
            batch.entities.push_back(out);
        }
        config.entities = lm::checked_cast<unsigned>(batch.entities.size());
        FD connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        GpuHeader header;
        header.magic = qrad_lights_gpu_magic; header.rows = config.patches + config.entities;
        write_all(connection.value, &header, sizeof header); write_all(connection.value, &config, sizeof config);
        uint64_t bytes = sizeof header + sizeof config;
        auto send = [&](const auto &values) {
            size_t size = values.size() * sizeof(values[0]); write_all(connection.value, values.data(), size); bytes += size;
        };
        send(batch.nodes); send(batch.patches); send(batch.entities);
        GpuReply reply; read_all(connection.value, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("QRAD CUDA light construction failed");
        batch.lights.resize(header.rows); batch.active.resize(header.rows);
        read_all(connection.value, batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]));
        read_all(connection.value, batch.active.data(), batch.active.size());
        for (unsigned i = 0; i < header.rows; ++i)
            if (batch.active[i] > 1 || (batch.active[i] && (batch.lights[i].leaf < 0 || batch.lights[i].leaf >= numleafs)))
                throw std::runtime_error("Invalid QRAD CUDA light result");
        if (getenv("LM_AUDIT_QRAD_LIGHTS")) {
            lm_reference_mode = 1;
            struct Reset { ~Reset() { lm_reference_mode = 0; } } reset;
            CreateDirectLights();
            for (int leaf = 0; leaf < numleafs; ++leaf) {
                auto *expected = directlights[leaf];
                for (size_t i = batch.lights.size(); i-- > 0;) {
                    const auto &actual = batch.lights[i];
                    if (!batch.active[i] || actual.leaf != leaf) continue;
                    if (!expected || memcmp(expected->origin, actual.origin, sizeof(vec3_t)) ||
                        memcmp(expected->normal, actual.normal, sizeof(vec3_t)) || memcmp(expected->intensity, actual.intensity, sizeof(vec3_t)) ||
                        memcmp(&expected->stopdot, &actual.stopdot, 4) || memcmp(&expected->stopdot2, &actual.stopdot2, 4) ||
                        expected->type != actual.type || expected->style != actual.style)
                        throw std::runtime_error("QRAD CUDA light construction differs from CPU");
                    expected = expected->next;
                }
                if (expected) throw std::runtime_error("QRAD CUDA light list length differs from CPU");
            }
            DeleteDirectLights();
        }
        lm_accept_qrad_lights(batch.lights.data(), batch.active.data(), header.rows);
        ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds;
        stats.gpu_bytes += bytes + batch.lights.size() * sizeof(batch.lights[0]) + batch.active.size();
        return 1;
    } catch (const std::exception &e) { Error("%s", e.what()); return 0; }
}
extern "C" int lm_gpu_geometry() {
    if (!gpu_worker_enabled || lm_reference_mode) return 0;
    try {
        ParseEntities();
        QradGeometryBatch batch;
        auto &config = batch.config;
        config.faces = numfaces; config.edge_ids = numedges; config.texscale = texscale != 0; config.extra = extra != 0;
        config.maxchop = maxchop; config.minchop = minchop; config.smoothing = smoothing_threshold;
        batch.faces.resize(numfaces);
        for (int model = 0; model < nummodels; ++model) {
            auto *entity = EntityForModel(model);
            float origin[3]{}; double x, y, z;
            char origin_key[] = "origin";
            if (sscanf(ValueForKey(entity, origin_key), "%lf %lf %lf", &x, &y, &z) == 3) {
                origin[0] = float(x); origin[1] = float(y); origin[2] = float(z);
            }
            const auto &source = dmodels[model];
            for (int i = 0; i < source.numfaces; ++i) {
                unsigned face = source.firstface + i;
                if (face >= unsigned(numfaces) || batch.faces[face].active)
                    throw std::runtime_error("Invalid or overlapping BSP model face ranges");
                face_entity[face] = entity; memcpy(face_offset[face], origin, sizeof origin);
                batch.faces[face].active = 1; batch.order.push_back(face);
            }
        }
        std::vector<std::vector<unsigned>> edge_occurrences(numedges);
        for (int i = 0; i < numfaces; ++i) {
            const auto &face = dfaces[i]; const auto &plane = dplanes[face.planenum];
            auto &out = batch.faces[i];
            memcpy(out.normal, plane.normal, sizeof out.normal); out.distance = plane.dist;
            memcpy(out.texture, texinfo[face.texinfo].vecs, sizeof out.texture);
            memcpy(out.offset, face_offset[i], sizeof out.offset);
            float reflectivity[3]{}; BaseLightForFace(&dfaces[i], out.emission, reflectivity);
            out.plane = face.planenum; out.side = face.side != 0; out.sky = IsSky(&dfaces[i]) != 0;
            out.first = lm::checked_cast<unsigned>(batch.edges.size()); out.count = face.numedges;
            for (unsigned j = 0; j < unsigned(face.numedges); ++j) {
                int index = dsurfedges[face.firstedge + j]; unsigned edge = index < 0 ? unsigned(-int64_t(index)) : unsigned(index);
                if (edge >= unsigned(numedges)) throw std::runtime_error("Invalid BSP surface edge");
                LMQradGeometryEdge value{};
                value.index = index;
                memcpy(value.vertex[0], dvertexes[dedges[edge].v[0]].point, sizeof value.vertex[0]);
                memcpy(value.vertex[1], dvertexes[dedges[edge].v[1]].point, sizeof value.vertex[1]);
                batch.edges.push_back(value); edge_occurrences[edge].push_back((unsigned(i) << 1) | (index < 0 ? 1u : 0u));
            }
        }
        batch.edge_offsets.push_back(0);
        for (const auto &occurrences : edge_occurrences) {
            batch.occurrences.insert(batch.occurrences.end(), occurrences.begin(), occurrences.end());
            batch.edge_offsets.push_back(lm::checked_cast<unsigned>(batch.occurrences.size()));
        }
        config.edges = lm::checked_cast<unsigned>(batch.edges.size()); config.occurrences = lm::checked_cast<unsigned>(batch.occurrences.size());
        config.order = lm::checked_cast<unsigned>(batch.order.size());
        FD connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        GpuHeader header;
        header.magic = cache_dir.empty() ? qrad_geometry_gpu_magic : qrad_cached_geometry_gpu_magic;
        header.rows = numfaces;
        write_all(connection.value, &header, sizeof header); write_all(connection.value, &config, sizeof config);
        uint64_t bytes = sizeof header + sizeof config;
        auto send = [&](const auto &values) {
            size_t size = values.size() * sizeof(values[0]); write_all(connection.value, values.data(), size); bytes += size;
        };
        send(batch.faces); send(batch.edges); send(batch.edge_offsets); send(batch.occurrences); send(batch.order);
        GpuReply reply;
        read_all(connection.value, &reply, sizeof reply);
        if (reply.status || reply.reserved > 1) throw std::runtime_error("QRAD CUDA geometry construction failed");
        read_all(connection.value, &batch.totals, sizeof batch.totals);
        if (batch.totals.patches > MAX_PATCHES || batch.totals.vertices > (1u << 24))
            throw std::runtime_error("Invalid QRAD CUDA geometry size");
        batch.face_results.resize(numfaces); batch.edge_results.resize(numedges);
        batch.patches.resize(batch.totals.patches); batch.vertices.resize(size_t(batch.totals.vertices) * 3);
        auto receive = [&](auto &values) {
            size_t size = values.size() * sizeof(values[0]); read_all(connection.value, values.data(), size); bytes += size;
        };
        receive(batch.face_results); receive(batch.edge_results); receive(batch.patches); receive(batch.vertices);
        if (getenv("LM_AUDIT_QRAD_GEOMETRY")) {
            int reference = lm_reference_mode;
            lm_reference_mode = 1;
            struct ResetReference { int value; ~ResetReference() { lm_reference_mode = value; } } reset{reference};
            MakeBackplanes(); MakePatches(); PairEdges(); SubdividePatches();
            if (num_patches != batch.totals.patches || memcmp(&totalarea, &batch.totals.area, sizeof totalarea) ||
                !lm_qrad_edges_equal(batch.edge_results.data(), numedges))
                throw std::runtime_error("QRAD CUDA geometry totals or smoothing edges differ from CPU");
            for (int face = 0; face < numfaces; ++face) {
                const auto &record = batch.face_results[face];
                unsigned root = face_patches[face] ? unsigned(face_patches[face] - patches) : ~0u;
                if (root != (record.patches ? record.root : ~0u) || memcmp(face_centroids[face], record.center, sizeof(vec3_t)))
                    throw std::runtime_error("QRAD CUDA face geometry differs from CPU");
            }
            for (unsigned i = 0; i < num_patches; ++i) {
                const auto &expected = patches[i]; const auto &actual = batch.patches[i];
                unsigned next = expected.next ? unsigned(expected.next - patches) : ~0u;
                if (next != actual.next || expected.faceNumber != int(actual.face) ||
                    expected.winding->numpoints != int(actual.count) ||
                    memcmp(expected.mins, actual.mins, sizeof(vec3_t)) || memcmp(expected.maxs, actual.maxs, sizeof(vec3_t)) ||
                    memcmp(expected.face_mins, actual.face_mins, sizeof(vec3_t)) || memcmp(expected.face_maxs, actual.face_maxs, sizeof(vec3_t)) ||
                    memcmp(expected.origin, actual.origin, sizeof(vec3_t)) || memcmp(expected.normal, actual.normal, sizeof(vec3_t)) ||
                    memcmp(expected.scale, actual.scale, sizeof actual.scale) || memcmp(&expected.chop, &actual.chop, 4) ||
                    memcmp(&expected.area, &actual.area, 4) ||
                    memcmp(expected.winding->p, batch.vertices.data() + size_t(actual.first) * 3, size_t(actual.count) * sizeof(vec3_t)))
                    throw std::runtime_error("QRAD CUDA patch geometry differs from CPU at patch " + std::to_string(i));
            }
            for (unsigned i = 0; i < num_patches; ++i) FreeWinding(patches[i].winding);
        }
        memset(face_patches, 0, sizeof face_patches); memset(patches, 0, batch.patches.size() * sizeof(patch_t));
        num_patches = batch.totals.patches; totalarea = batch.totals.area;
        for (int i = 0; i < numfaces; ++i) {
            const auto &value = batch.face_results[i];
            memcpy(face_centroids[i], value.center, sizeof value.center);
            if (dfaces[i].side) {
                memcpy(backplanes[dfaces[i].planenum].normal, value.normal, sizeof value.normal);
                backplanes[dfaces[i].planenum].dist = value.distance;
            }
            if (value.patches) {
                if (value.root >= num_patches) throw std::runtime_error("Invalid QRAD CUDA face patch index");
                face_patches[i] = patches + value.root;
            }
        }
        for (unsigned i = 0; i < num_patches; ++i) {
            const auto &source = batch.patches[i]; auto &out = patches[i];
            if (source.face >= unsigned(numfaces) || source.count < 2 || source.count > 128 ||
                uint64_t(source.first) + source.count > batch.totals.vertices || (source.next != ~0u && source.next >= num_patches))
                throw std::runtime_error("Invalid QRAD CUDA patch");
            out.faceNumber = source.face; out.next = source.next == ~0u ? nullptr : patches + source.next;
            const auto &face = dfaces[source.face]; out.plane = face.side ? backplanes + face.planenum : dplanes + face.planenum;
            out.winding = AllocWinding(source.count); out.winding->numpoints = source.count;
            memcpy(out.winding->p, batch.vertices.data() + size_t(source.first) * 3, size_t(source.count) * sizeof(vec3_t));
            memcpy(out.mins, source.mins, sizeof source.mins); memcpy(out.maxs, source.maxs, sizeof source.maxs);
            memcpy(out.face_mins, source.face_mins, sizeof source.face_mins); memcpy(out.face_maxs, source.face_maxs, sizeof source.face_maxs);
            memcpy(out.origin, source.origin, sizeof source.origin); memcpy(out.normal, source.normal, sizeof source.normal);
            memcpy(out.scale, source.scale, sizeof source.scale); out.chop = source.chop; out.area = source.area;
            memcpy(out.baselight, batch.faces[source.face].emission, sizeof out.baselight);
            memcpy(out.totallight, out.baselight, sizeof out.totallight);
        }
        lm_accept_qrad_edges(batch.edge_results.data(), numedges);
        ++stats.gpu_scene_uploads; stats.gpu_seconds += reply.seconds; stats.gpu_bytes += bytes;
        batch.patches = {}; batch.vertices = {}; batch.edge_offsets = {}; batch.occurrences = {}; batch.order = {};
        current_qrad_geometry = std::make_unique<QradGeometryBatch>(std::move(batch));
        return 1;
    } catch (const std::exception &e) {
        Error("%s", e.what()); return 0;
    }
}
extern "C" int lm_geometry_load(void *data, size_t size) {
    try {
        if (cache_dir.empty())
            return 0;
        auto file = cache_dir / ("geometry-" + geometry_key);
        CachedBytes payload;
        if (load_cache(file, payload) && payload.size() == size) {
            memcpy(data, payload.data(), size);
            ++stats.geometry_hits;
            geometry_lock.reset();
            return 1;
        }
        geometry_lock = lock_cache(file);
        return 0;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
extern "C" void lm_geometry_save(const void *data, size_t size) {
    try {
        if (!geometry_lock)
            return;
        Bytes payload;
        append(payload, data, size);
        save_cache(cache_dir / ("geometry-" + geometry_key), payload);
        geometry_lock.reset();
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" int lm_gpu_transfers() {
    if (!gpu_worker_enabled || lm_reference_mode) return 0;
    if (!num_patches) return 1;
    try {
        TransferGpuBatch batch;
        auto &config = batch.config;
        config.patches = num_patches;
        config.nodes = numnodes;
        config.leaves = numleafs;
        config.world_leaves = dmodels[0].visleafs;
        config.faces = numfaces;
        config.visbytes = visdatasize;
        config.first_brush_face = nummodels >= 2 ? dmodels[1].firstface : numfaces;
        batch.bsp.resize(numnodes);
        batch.nodes.assign(tnodes, tnodes + numnodes);
        for (int i = 0; i < numnodes; ++i) {
            auto &out = batch.bsp[i];
            const auto &node = dnodes[i];
            const auto &plane = dplanes[node.planenum];
            memcpy(out.normal, plane.normal, sizeof out.normal);
            out.dist = plane.dist;
            out.type = plane.type;
            out.children[0] = node.children[0]; out.children[1] = node.children[1];
        }
        batch.leaf_offsets.resize(numleafs);
        std::vector<std::vector<uint32_t>> face_leaves(numfaces);
        for (int i = 0; i < numleafs; ++i) {
            const auto &leaf = dleafs[i];
            batch.leaf_offsets[i] = leaf.visofs;
            for (unsigned j = 0; j < leaf.nummarksurfaces; ++j)
                face_leaves.at(dmarksurfaces[leaf.firstmarksurface + j]).push_back(i);
        }
        batch.face_offsets.push_back(0);
        for (const auto &leaves : face_leaves) {
            batch.face_leaves.insert(batch.face_leaves.end(), leaves.begin(), leaves.end());
            batch.face_offsets.push_back(lm::checked_cast<uint32_t>(batch.face_leaves.size()));
        }
        config.marks = lm::checked_cast<uint32_t>(batch.face_leaves.size());
        batch.vis.assign(dvisdata, dvisdata + visdatasize);
        batch.patches.resize(num_patches);
        for (unsigned i = 0; i < num_patches; ++i) {
            const auto &p = patches[i];
            auto &out = batch.patches[i];
            memcpy(out.origin, p.origin, sizeof out.origin);
            memcpy(out.normal, p.normal, sizeof out.normal);
            memcpy(out.offset, face_offset[p.faceNumber], sizeof out.offset);
            out.distance = p.plane->dist; out.area = p.area;
            out.face = p.faceNumber; out.sky = p.sky != 0;
        }
        batch.matrix.resize(visibility_size(num_patches));
        lm_visibility_begin(batch.matrix.size());
        config.previous_rows = previous_visibility_rows;
        batch.mapping = visibility_mapping;
        if (config.previous_rows)
            batch.previous.assign(previous_visibility_bits,
                                  previous_visibility_bits + visibility_size(config.previous_rows));
        FD connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
        GpuHeader header;
        header.magic = qrad_transfers_gpu_magic;
        header.rows = num_patches;
        write_all(connection.value, &header, sizeof header);
        write_all(connection.value, &config, sizeof config);
        uint64_t bytes = sizeof header + sizeof config;
        auto send = [&](const auto &values) {
            size_t size = values.size() * sizeof(values[0]);
            write_all(connection.value, values.data(), size); bytes += size;
        };
        send(batch.bsp); send(batch.nodes); send(batch.leaf_offsets); send(batch.face_offsets);
        send(batch.face_leaves); send(batch.patches); send(batch.vis);
        if (config.previous_rows) { send(batch.mapping); send(batch.previous); }
        const auto handoff = cache_dir.empty() ? std::string(64, '0') : transfer_key;
        write_all(connection.value, handoff.data(), handoff.size()); bytes += handoff.size();
        GpuReply reply;
        read_all(connection.value, &reply, sizeof reply);
        if (reply.status) throw std::runtime_error("CUDA visibility/transfer construction failed");
        if (reply.reserved > 1) throw std::runtime_error("Invalid QRAD transfer handoff response");
        stats.gpu_transfer_handoffs += reply.reserved;
        auto receive = [&](auto &values) {
            size_t size = values.size() * sizeof(values[0]);
            read_all(connection.value, values.data(), size); bytes += size;
        };
        gpu_built_transfer_offsets.resize(size_t(num_patches) + 1);
        receive(gpu_built_transfer_offsets);
        if (gpu_built_transfer_offsets.front() || gpu_built_transfer_offsets.back() > (1u << 28) ||
            !std::is_sorted(gpu_built_transfer_offsets.begin(), gpu_built_transfer_offsets.end()))
            throw std::runtime_error("Invalid CUDA transfer offsets");
        gpu_built_transfers.resize(gpu_built_transfer_offsets.back());
        receive(gpu_built_transfers); receive(batch.matrix); receive(batch.counts);
        for (unsigned i = 0; i < num_patches; ++i) {
            patches[i].numtransfers = gpu_built_transfer_offsets[i + 1] - gpu_built_transfer_offsets[i];
            patches[i].transfers = reinterpret_cast<transfer_t *>(gpu_built_transfers.data() + gpu_built_transfer_offsets[i]);
        }
        transfer_offsets = gpu_built_transfer_offsets;
        transfer_table = gpu_built_transfers;
        vismatrix = batch.matrix.data();
        lm_visibility_finish(batch.matrix.size());
        vismatrix = nullptr;
        stats.visibility_reused_rays += batch.counts[0];
        stats.visibility_new_rays += batch.counts[1];
        stats.gpu_trace_rays += batch.counts[1];
        ++stats.gpu_trace_calls;
        ++stats.gpu_transfer_builds;
        stats.gpu_bytes += bytes;
        stats.gpu_seconds += reply.seconds;
        return 1;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
extern "C" int lm_transfers_load() {
    try {
        resident_qrad_bounce.reset();
        transfer_offsets = {};
        transfer_table = {};
        transfer_payload.reset();
        transfer_key = patch_key(false, true);
        if (cache_dir.empty()) {
            ++stats.transfer_misses;
            return 0;
        }
        if (gpu_worker_enabled && !lm_reference_mode && num_patches && numbounce > 0 &&
            !getenv("LM_AUDIT_GPU_GATHER")) {
            auto connection = std::make_unique<FD>(lm::connect_stream(getenv("LM_GPU_SOCKET")));
            GpuHeader header; header.magic = qrad_resident_bounces_gpu_magic; header.rows = num_patches;
            NativeGpuRun run; run.bounces = numbounce; run.transfer_scale = TRANSFER_SCALE;
            write_all(connection->value, &header, sizeof header); write_all(connection->value, &run, sizeof run);
            write_all(connection->value, transfer_key.data(), transfer_key.size());
            GpuReply reply; read_all(connection->value, &reply, sizeof reply);
            if (reply.status != 0 && reply.status != 3) throw std::runtime_error("Invalid resident QRAD transfer response");
            if (reply.status == 3) {
                // Keep this request open until the immediately following bounce
                // stage sends fresh light. Other workers cannot evict the table
                // between its lookup and use. No CPU transfer rows are needed.
                resident_qrad_bounce = std::move(connection);
                ++stats.transfer_hits;
                transfer_lock.reset();
                return 1;
            }
        }
        auto file = cache_dir / ("transfers-" + transfer_key);
        if (load_cache(file, transfer_payload)) {
            try {
                Cursor cursor{transfer_payload};
                if (cursor.get<uint32_t>() != num_patches)
                    throw std::runtime_error("Patch count changed");
                auto count = cursor.get<uint32_t>();
                if (count > (1u << 28)) throw std::runtime_error("Invalid transfer count");
                std::span<const uint32_t> offsets{
                    static_cast<const uint32_t *>(cursor.take(size_t(num_patches + 1) * 4)), num_patches + 1};
                std::span<const uint32_t> table{
                    static_cast<const uint32_t *>(cursor.take(size_t(count) * 4)), count};
                if (offsets.front() != 0 || offsets.back() != count ||
                    !std::is_sorted(offsets.begin(), offsets.end()))
                    throw std::runtime_error("Invalid transfer offsets");
                for (auto t : table)
                    if ((t & 65535u) >= num_patches)
                        throw std::runtime_error("Invalid transfer index");
                if (cursor.pos != transfer_payload.size())
                    throw std::runtime_error("Trailing cache bytes");
                for (unsigned i = 0; i < num_patches; ++i) {
                    patches[i].numtransfers = offsets[i + 1] - offsets[i];
                    // QRAD only reads transfer rows after construction. Keep the
                    // mapping alive through its CPU/GPU gather and process exit.
                    patches[i].transfers = const_cast<transfer_t *>(
                        reinterpret_cast<const transfer_t *>(table.data() + offsets[i]));
                }
                transfer_offsets = offsets;
                transfer_table = table;
                ++stats.transfer_hits;
                transfer_lock.reset();
                return 1;
            } catch (const std::runtime_error &) { /* Rebuild a corrupt/incompatible cache. */
            }
        }
        transfer_lock = lock_cache(file);
        ++stats.transfer_misses;
        return 0;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
extern "C" void lm_transfers_save() {
    try {
        if (!transfer_lock)
            return;
        Bytes payload;
        append(payload, uint32_t(num_patches));
        std::vector<uint32_t> offsets(num_patches + 1);
        for (unsigned i = 0; i < num_patches; ++i)
            offsets[i + 1] = offsets[i] + patches[i].numtransfers;
        append(payload, offsets.back());
        append(payload, offsets.data(), offsets.size() * 4);
        for (unsigned i = 0; i < num_patches; ++i) {
            append(payload, patches[i].transfers, size_t(patches[i].numtransfers) * sizeof(transfer_t));
        }
        save_cache(cache_dir / ("transfers-" + transfer_key), payload);
        transfer_lock.reset();
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
extern "C" int lm_cpu_gather() {
    if (lm_reference_mode || !num_patches || !lm::cpu_avx2_enabled()) return 0;
    try {
        static std::vector<uint32_t> owned_offsets, owned_table;
        auto offsets = transfer_offsets, table = transfer_table;
        if (offsets.empty()) {
            if (owned_offsets.empty()) {
                owned_offsets.resize(size_t(num_patches) + 1);
                for (unsigned i = 0; i < num_patches; ++i) {
                    owned_offsets[i] = lm::checked_cast<uint32_t>(owned_table.size());
                    for (int j = 0; j < patches[i].numtransfers; ++j) {
                        auto t = patches[i].transfers[j];
                        owned_table.push_back(uint32_t(t.patch) | uint32_t(t.transfer) << 16);
                    }
                }
                owned_offsets.back() = lm::checked_cast<uint32_t>(owned_table.size());
            }
            offsets = owned_offsets;
            table = owned_table;
        }
        const char *configured = getenv("LM_FACE_THREADS");
        unsigned threads = configured ? unsigned(std::clamp(atoi(configured), 1, 64)) : 1;
        if (!lm::cpu_gather_qrad(offsets.data(), table.data(), &emitlight[0][0], &addlight[0][0],
                                 num_patches, threads)) return 0;
        if (getenv("LM_AUDIT_CPU_GATHER")) {
            std::vector<float> actual(num_patches * 3);
            memcpy(actual.data(), addlight, actual.size() * sizeof(float));
            RunThreadsOn(num_patches, false, GatherLight);
            if (memcmp(actual.data(), addlight, actual.size() * sizeof(float)))
                throw std::runtime_error("AVX2 radiosity differs from QRAD gather");
        }
        ++stats.cpu_avx2_calls;
        stats.cpu_avx2_patches += num_patches;
        return 1;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
int complete_qrad_bounces(int fd) {
    std::vector<LMQradBouncePatch> input(num_patches);
    for (unsigned i = 0; i < num_patches; ++i) {
        memcpy(input[i].total, patches[i].totallight, sizeof input[i].total);
        memcpy(input[i].direct, patches[i].directlight, sizeof input[i].direct);
        input[i].sky = patches[i].sky != 0;
    }
    write_all(fd, input.data(), input.size() * sizeof(LMQradBouncePatch));
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("QRAD CUDA bounce pipeline failed");
    read_all(fd, input.data(), input.size() * sizeof(LMQradBouncePatch));
    for (unsigned i = 0; i < num_patches; ++i)
        memcpy(patches[i].totallight, input[i].total, sizeof input[i].total);
    stats.gpu_calls += numbounce;
    stats.gpu_transfer_reuses += numbounce - 1;
    ++stats.gpu_bounce_runs;
    stats.gpu_bytes += input.size() * sizeof(LMQradBouncePatch) * 2;
    stats.gpu_seconds += reply.seconds;
    gpu_bounce_complete = true;
    return 1;
}
int gpu_gather_impl(bool entire_run) {
    const char *path = getenv("LM_GPU_SOCKET");
    if (!path || !*path || !num_patches)
        return 0;
    try {
        if (entire_run && resident_qrad_bounce) {
            auto connection = std::move(resident_qrad_bounce);
            ++stats.gpu_transfer_reuses;
            return complete_qrad_bounces(connection->value);
        }
        std::vector<uint32_t> owned_offsets, owned_table;
        auto offsets = transfer_offsets, table = transfer_table;
        if (offsets.empty()) {
            owned_offsets.resize(num_patches + 1);
            size_t entries = 0;
            for (unsigned i = 0; i < num_patches; ++i) entries += patches[i].numtransfers;
            owned_table.reserve(entries);
            for (unsigned i = 0; i < num_patches; ++i) {
                owned_offsets[i] = lm::checked_cast<uint32_t>(owned_table.size());
                for (int j = 0; j < patches[i].numtransfers; ++j) {
                    auto t = patches[i].transfers[j];
                    owned_table.push_back(uint32_t(t.patch) | uint32_t(t.transfer) << 16);
                }
            }
            owned_offsets.back() = lm::checked_cast<uint32_t>(owned_table.size());
            offsets = owned_offsets;
            table = owned_table;
        }
        if (!path) throw std::runtime_error("Missing CUDA service path");
        FD fd(lm::connect_stream(path));
        GpuHeader header;
        bool reusable = !cache_dir.empty();
        if (reusable) header.magic = 0x4c4d4733;
        if (entire_run) header.magic = qrad_bounces_gpu_magic;
        header.rows = num_patches;
        header.entries = table.size();
        write_all(fd.value, &header, sizeof header);
        if (entire_run) {
            NativeGpuRun run;
            run.bounces = numbounce;
            run.transfer_scale = TRANSFER_SCALE;
            write_all(fd.value, &run, sizeof run);
            const auto key = reusable ? transfer_key : std::string(64, '0');
            write_all(fd.value, key.data(), 64);
        } else if (reusable) write_all(fd.value, transfer_key.data(), 64);
        GpuReply reply;
        read_all(fd.value, &reply, sizeof reply);
        if (reply.status != 1 && !(reusable && reply.status == 3))
            throw std::runtime_error("CUDA worker rejected transfers");
        if (reply.status == 1) {
            write_all(fd.value, offsets.data(), offsets.size() * 4);
            write_all(fd.value, table.data(), table.size() * 4);
            stats.gpu_bytes += (offsets.size() + table.size()) * 4;
            ++stats.gpu_transfer_uploads;
        } else ++stats.gpu_transfer_reuses;
        if (entire_run) return complete_qrad_bounces(fd.value);
        write_all(fd.value, emitlight, num_patches * sizeof(vec3_t));
        read_all(fd.value, &reply, sizeof reply);
        if (reply.status)
            throw std::runtime_error("CUDA radiosity calculation failed");
        read_all(fd.value, addlight, num_patches * sizeof(vec3_t));
        if (getenv("LM_AUDIT_GPU_GATHER")) {
            std::vector<float> actual(num_patches * 3);
            memcpy(actual.data(), addlight, actual.size() * sizeof(float));
            RunThreadsOn(num_patches, false, GatherLight);
            if (memcmp(actual.data(), addlight, actual.size() * sizeof(float)))
                throw std::runtime_error("CUDA radiosity differs from QRAD gather");
        }
        ++stats.gpu_calls;
        stats.gpu_bytes += num_patches * sizeof(vec3_t) * 2;
        stats.gpu_seconds += reply.seconds;
        return 1;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
extern "C" int lm_gpu_gather() {
    return gpu_gather_impl(false);
}
extern "C" int lm_gpu_bounces() {
    if (!gpu_worker_enabled || getenv("LM_AUDIT_GPU_GATHER"))
        return 0;
    if (!num_patches || !numbounce) {
        gpu_bounce_complete = true;
        return 1;
    }
    if (!gpu_gather_impl(true))
        Error("QRAD CUDA bounce pipeline did not complete");
    return 1;
}
extern "C" int lm_gpu_bounced() {
    return gpu_bounce_complete;
}

extern "C" int lm_indirect_ready() {
    return !indirect_results.empty();
}
extern "C" int lm_indirect_sample(int face, int sample, float *result) {
    if (indirect_results.empty())
        return 0;
    if (face < 0 || size_t(face + 1) >= indirect_offsets.size() || sample < 0 ||
        uint32_t(sample) >= indirect_offsets[face + 1] - indirect_offsets[face])
        Error("Indirect sample lookup out of bounds");
    memcpy(result, indirect_results[indirect_offsets[face] + sample].light, sizeof(float) * 3);
    return 1;
}
void build_qrad_gpu_plans(std::vector<LMIndirectSample> &plans) {
    if (!current_qrad_geometry) throw std::runtime_error("Missing QRAD CUDA interpolation geometry");
    const auto &geometry = *current_qrad_geometry;
    LMQradPlanConfig config{unsigned(numfaces), unsigned(geometry.edges.size()), unsigned(geometry.edge_results.size()), num_patches, unsigned(plans.size())};
    std::vector<unsigned> roots(numfaces), next(num_patches);
    std::vector<float> origins(size_t(num_patches) * 3), positions(plans.size() * 3);
    for (int face = 0; face < numfaces; ++face) {
        roots[face] = face_patches[face] ? unsigned(face_patches[face] - patches) : ~0u;
        for (unsigned i = indirect_offsets[face]; i < indirect_offsets[face + 1]; ++i)
            memcpy(positions.data() + size_t(i) * 3, lm_face_sample_position(face, i - indirect_offsets[face]), sizeof(vec3_t));
    }
    for (unsigned i = 0; i < num_patches; ++i) {
        next[i] = patches[i].next ? unsigned(patches[i].next - patches) : ~0u;
        memcpy(origins.data() + size_t(i) * 3, patches[i].origin, sizeof(vec3_t));
    }
    FD connection{lm::connect_stream(getenv("LM_GPU_SOCKET"))};
    GpuHeader header;
    header.magic = qrad_plans_gpu_magic; header.rows = config.samples; header.entries = config.patches;
    write_all(connection.value, &header, sizeof header); write_all(connection.value, &config, sizeof config);
    uint64_t bytes = sizeof header + sizeof config;
    auto send = [&](const auto &values) {
        size_t size = values.size() * sizeof(values[0]); write_all(connection.value, values.data(), size); bytes += size;
    };
    send(geometry.faces); send(geometry.edges); send(geometry.edge_results); send(roots); send(next);
    send(origins); send(indirect_offsets); send(positions);
    GpuReply reply;
    read_all(connection.value, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("QRAD CUDA interpolation planning failed");
    read_all(connection.value, plans.data(), plans.size() * sizeof(LMIndirectSample));
    if (getenv("LM_AUDIT_QRAD_PLANS")) {
        std::vector<LMIndirectSample> expected(plans.size());
        lm_prepare_indirect_plan(expected.data(), indirect_offsets.data());
        for (size_t i = 0; i < plans.size(); ++i)
            if (memcmp(&plans[i], &expected[i], sizeof(LMIndirectSample)))
                throw std::runtime_error("QRAD CUDA interpolation geometry differs from CPU at sample " + std::to_string(i));
    }
    ++stats.gpu_scene_uploads; stats.gpu_bytes += bytes + plans.size() * sizeof(LMIndirectSample);
    stats.gpu_seconds += reply.seconds;
}
void complete_qrad_indirect(int fd, size_t count, const std::vector<LMIndirectSample> *plans = nullptr) {
    std::vector<float> light(num_patches * 3);
    for (unsigned i = 0; i < num_patches; ++i)
        memcpy(light.data() + i * 3, patches[i].totallight, sizeof(vec3_t));
    write_all(fd, light.data(), light.size() * sizeof(float));
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("CUDA interpolation failed");
    indirect_results.resize(count);
    read_all(fd, indirect_results.data(), indirect_results.size() * sizeof(LMIndirectResult));
    bool audit = getenv("LM_AUDIT_GPU_INDIRECT") != nullptr;
    if (audit && !plans) throw std::logic_error("Interpolation audit requires its CPU plans");
    for (size_t i = 0; i < count; ++i) {
        auto &result = indirect_results[i];
        if (result.uncertain > 1) throw std::runtime_error("Invalid CUDA interpolation result");
        if (result.uncertain)
            throw std::runtime_error("CUDA interpolation could not certify the compiler's floating-point result");
        if (audit) {
            float expected[3]; lm_evaluate_indirect(&(*plans)[i], expected);
            if (memcmp(expected, result.light, sizeof expected))
                throw std::runtime_error("CUDA interpolation differs from QRAD at sample " + std::to_string(i));
        }
    }
    ++stats.gpu_indirect_calls; stats.gpu_indirect_samples += count;
    stats.gpu_seconds += reply.seconds;
    stats.gpu_bytes += light.size() * sizeof(float) + indirect_results.size() * sizeof(LMIndirectResult);
}
extern "C" void lm_build_indirect() {
    indirect_results.clear();
    indirect_offsets.clear();
    const char *path = getenv("LM_GPU_SOCKET");
    if (lm_reference_mode || !numbounce || !num_patches)
        return;
    try {
        indirect_offsets.resize(numfaces + 1);
        // Interpolation recipes depend on transport geometry, patches and sample
        // positions only; entity lighting must not fork the cache.
        Hash geometry;
        geometry.add(uint32_t(3));
        // Bounce evaluation changes light only. This exact geometry key was
        // computed immediately before it by lm_transfers_load.
        auto patches_key = transfer_key.empty() ? patch_key(false, true) : transfer_key;
        geometry.add(patches_key.data(), patches_key.size());
        geometry.add(smoothing_threshold);
        std::vector<float> positions;
        for (int face = 0; face < numfaces; ++face) {
            int count = lm_face_sample_count(face);
            if (count < 0 || uint64_t(indirect_offsets[face]) + count > (1u << 20))
                throw std::runtime_error("Invalid indirect sample count");
            indirect_offsets[face + 1] = indirect_offsets[face] + count;
            geometry.add(count);
            positions.resize(size_t(count) * 3);
            for (int sample = 0; sample < count; ++sample)
                memcpy(positions.data() + size_t(sample) * 3, lm_face_sample_position(face, sample), sizeof(float) * 3);
            geometry.add(positions.data(), positions.size() * sizeof(float));
        }
        if (!indirect_offsets.back())
            return;
        auto cache_key = geometry.finish();
        if (path && !cache_dir.empty() && !getenv("LM_AUDIT_GPU_INDIRECT") && !getenv("LM_AUDIT_QRAD_PLANS")) {
            FD connection(lm::connect_stream(path));
            GpuHeader header; header.magic = qrad_resident_interpolation_gpu_magic;
            header.rows = indirect_offsets.back(); header.entries = num_patches;
            write_all(connection.value, &header, sizeof header);
            write_all(connection.value, cache_key.data(), cache_key.size());
            GpuReply reply; read_all(connection.value, &reply, sizeof reply);
            if (reply.status > 1) throw std::runtime_error("Invalid resident QRAD interpolation response");
            if (!reply.status) {
                ++stats.indirect_hits;
                complete_qrad_indirect(connection.value, indirect_offsets.back());
                return;
            }
        }
        std::vector<LMIndirectSample> plans(indirect_offsets.back());
        auto file = cache_dir / ("interpolation-" + cache_key);
        CachedBytes payload;
        bool loaded = !cache_dir.empty() && load_cache(file, payload) &&
                      payload.size() == plans.size() * sizeof(LMIndirectSample);
        if (loaded) {
            memcpy(plans.data(), payload.data(), payload.size());
            loaded = std::all_of(plans.begin(), plans.end(),
                                 [](const auto &p) { return valid_indirect_plan(p, num_patches); });
        }
        if (loaded)
            ++stats.indirect_hits;
        else {
            ++stats.indirect_misses;
            auto lock = cache_dir.empty() ? nullptr : lock_cache(file);
            std::fill(plans.begin(), plans.end(), LMIndirectSample{});
            if (gpu_worker_enabled) build_qrad_gpu_plans(plans);
            else lm_prepare_indirect_plan(plans.data(), indirect_offsets.data());
            if (lock) {
                Bytes encoded;
                append(encoded, plans.data(), plans.size() * sizeof(LMIndirectSample));
                save_cache(file, encoded);
            }
        }
        if (!path) {
            // The recipe was constructed by the original C triangulator. Its
            // evaluator preserves that engine's arithmetic, including x87.
            indirect_results.resize(plans.size());
            for (size_t i = 0; i < plans.size(); ++i)
                lm_evaluate_indirect(&plans[i], indirect_results[i].light);
            return;
        }
        FD fd(lm::connect_stream(path));
        GpuHeader header;
        header.magic = qrad_interpolation_gpu_magic;
        header.rows = lm::checked_cast<uint32_t>(plans.size());
        header.entries = num_patches;
        write_all(fd.value, &header, sizeof header);
        std::array<char, 64> resident_key{};
        if (!cache_dir.empty()) memcpy(resident_key.data(), cache_key.data(), resident_key.size());
        write_all(fd.value, resident_key.data(), resident_key.size());
        GpuReply reply;
        read_all(fd.value, &reply, sizeof reply);
        if (reply.status > 1)
            throw std::runtime_error("CUDA interpolation plan rejected");
        if (reply.status == 1) {
            write_all(fd.value, plans.data(), plans.size() * sizeof(LMIndirectSample));
            stats.gpu_bytes += plans.size() * sizeof(LMIndirectSample);
            ++stats.gpu_plan_uploads;
        }
        complete_qrad_indirect(fd.value, plans.size(), &plans);
    } catch (const std::exception &e) {
        Error("%s", e.what());
    }
}
namespace {
void build_gpu_visibility(int index) {
    auto &face = direct_visibility_faces[index];
    face.offsets.push_back(lm::checked_cast<uint32_t>(face.rays.size()));
    face.visibility.reserve(face.rays.size());
    for (size_t first = 0; first < face.rays.size();) {
        size_t count = std::min(size_t(65536), face.rays.size() - first);
        auto result = trace_gpu_rays(face.rays.data() + first, count);
        if (lm_audit_gpu_direct)
            for (size_t i = 0; i < count; ++i) {
                auto &ray = face.rays[first + i];
                if (result.flags[i] != 2 &&
                    (result.flags[i] == 1) != (TestLine_r(0, ray.start, ray.stop) == CONTENTS_EMPTY))
                    Error("CUDA direct ray mismatch face %d ray %zu", index, first + i);
            }
        uint64_t uncertain = std::count(result.flags.begin(), result.flags.end(), 2);
        face.visibility.insert(face.visibility.end(), result.flags.begin(), result.flags.end());
        {
            std::lock_guard lock(gpu_stats_mutex);
            ++stats.gpu_direct_calls;
            stats.gpu_direct_pairs += count;
            stats.gpu_direct_uncertain += uncertain;
            stats.gpu_seconds += result.seconds;
        }
        first += count;
    }
}
} // namespace
extern "C" int lm_cuda_encoding_enabled() {
    return gpu_worker_enabled;
}
namespace {
void prepare_qrad_encoding() {
    if (encode_prepared) return;
    encode_faces.assign(numfaces, EncodeFace{});
    encode_base_only = true;
    size_t total = 0;
    for (int face = 0; face < numfaces; ++face) {
        auto &out = encode_faces[face]; out.first = total;
        if (texinfo[dfaces[face].texinfo].flags & TEX_SPECIAL) continue;
        while (out.styles < MAXLIGHTMAPS && dfaces[face].styles[out.styles] != 255) ++out.styles;
        if (!out.styles) continue;
        if (out.styles > 1) encode_base_only = false;
        int count = lm_face_sample_count(face);
        if (count < 0) throw std::runtime_error("Invalid QRAD encoding sample count");
        out.count = size_t(count); total = lm::size_add(total, out.count);
        if (total > (1u << 20)) throw std::runtime_error("QRAD encoding sample limit exceeded");
    }
    if (encode_base_only) encode_base_samples.resize(total);
    else encode_samples.resize(total);
    encode_prepared = true;
}
}
extern "C" int lm_defer_face_encoding(int face, int count, int styles, const float *const *direct,
                                       size_t stride, float floor) {
    if (!gpu_worker_enabled || (numbounce && indirect_results.empty())) return 0;
    try {
        prepare_qrad_encoding();
        const auto &range = encode_faces.at(face);
        if (count < 0 || size_t(count) != range.count || styles <= 0 || unsigned(styles) != range.styles ||
            stride < sizeof(vec3_t)) throw std::runtime_error("QRAD face encoding layout changed");
        if (numbounce && (size_t(face + 1) >= indirect_offsets.size() ||
            indirect_offsets[face + 1] - indirect_offsets[face] != unsigned(count) ||
            indirect_offsets[face + 1] > indirect_results.size()))
            throw std::runtime_error("QRAD face interpolation layout changed");
        if (lm_float_dump) encode_dump.resize(count);
        auto capture = [&](auto &samples) {
            for (int slot = 0; slot < styles; ++slot) {
                if (count && !direct[slot]) throw std::runtime_error("Missing QRAD face light samples");
                for (int sample = 0; sample < count; ++sample) {
                    auto &out = samples[range.first + size_t(sample)];
                    const auto *light = reinterpret_cast<const unsigned char *>(direct[slot]) + size_t(sample) * stride;
                    memcpy(out.light[slot], light, sizeof(vec3_t));
                    if (!slot) {
                        out.floor = floor; out.styles = styles;
                        if (numbounce) memcpy(out.indirect, indirect_results[indirect_offsets[face] + sample].light, sizeof(vec3_t));
                    }
                    if (lm_float_dump) {
                        auto &raw = encode_dump[sample];
                        memcpy(raw.data(), out.light[slot], sizeof(vec3_t));
                        if (!slot) memcpy(raw.data() + 3, out.indirect, sizeof(vec3_t));
                        else memset(raw.data() + 3, 0, sizeof(vec3_t));
                    }
                }
                if (lm_float_dump) {
                    const int header[]{face, dfaces[face].styles[slot], count};
                    if (fwrite(header, sizeof(int), 3, lm_float_dump) != 3 ||
                        (count && fwrite(encode_dump.data(), sizeof(encode_dump[0]), count, lm_float_dump) != size_t(count)))
                        throw std::runtime_error("Cannot write raw lightmap output");
                }
            }
        };
        if (encode_base_only) capture(encode_base_samples);
        else capture(encode_samples);
        return 1;
    } catch (const std::exception &e) { Error("%s", e.what()); return 0; }
}
extern "C" int lm_defer_encoding(int face, int slot, int sample, int styles, int count,
                                  const float *direct, const float *indirect, float floor) {
    if (!gpu_worker_enabled)
        return 0;
    try {
        prepare_qrad_encoding();
        const auto &range = encode_faces.at(face);
        if (count < 0 || size_t(count) != range.count || styles <= 0 || unsigned(styles) != range.styles ||
            slot < 0 || slot >= styles || sample < 0 || sample >= count)
            throw std::runtime_error("QRAD sample encoding layout changed");
        auto capture = [&](auto &samples) {
            auto &out = samples.at(range.first + size_t(sample));
            out.floor = floor; out.styles = styles;
            memcpy(out.light[slot], direct, sizeof out.light[slot]);
            if (!slot) memcpy(out.indirect, indirect, sizeof out.indirect);
        };
        if (encode_base_only) capture(encode_base_samples);
        else capture(encode_samples);
        return 1;
    } catch (const std::exception &e) {
        Error("%s", e.what());
        return 0;
    }
}
namespace {
void encode_qrad_lightmaps() {
    if (!gpu_worker_enabled)
        return;
    if (encode_samples.empty() && encode_base_samples.empty())
        return;
    LMEncodeConfig config{};
    for (unsigned c = 0; c < 3; ++c) {
        config.scale[c] = lightscale;
        config.gamma[c] = light_gamma;
    }
    config.preclip = maxlight;
    config.postclip = -1;
    config.qrad = 1;
    auto finish = [&](const auto &samples, auto &result, uint32_t magic) {
        const size_t sample_bytes = samples.size() * sizeof(samples[0]);
        FD connection(lm::connect_stream(getenv("LM_GPU_SOCKET")));
        GpuHeader header;
        header.magic = magic;
        header.rows = lm::checked_cast<uint32_t>(samples.size());
        write_all(connection.value, &header, sizeof header);
        write_all(connection.value, &config, sizeof config);
        write_all(connection.value, samples.data(), sample_bytes);
        GpuReply reply;
        read_all(connection.value, &reply, sizeof reply);
        if (reply.status)
            throw std::runtime_error("QRAD CUDA lightmap encoding failed");
        result.resize(samples.size());
        read_all(connection.value, result.data(), result.size() * sizeof(result[0]));
        for (size_t face = 0; face < encode_faces.size(); ++face) {
            const auto &range = encode_faces[face];
            if (!range.count) continue;
            if constexpr (sizeof(result[0].bytes) == 3) {
                const int offset = dfaces[face].lightofs;
                if (offset < 0 || size_t(offset) + range.count * 3 > size_t(lightdatasize))
                    throw std::runtime_error("QRAD CUDA encoding output lies outside the lightmap");
                memcpy(dlightdata + offset, result.data() + range.first, range.count * 3);
                continue;
            }
            for (size_t sample = 0; sample < range.count; ++sample)
                for (unsigned s = 0; s < range.styles; ++s) {
                    size_t offset = dfaces[face].lightofs + (s * range.count + sample) * 3;
                    if (dfaces[face].lightofs < 0 || offset + 3 > size_t(lightdatasize))
                        throw std::runtime_error("QRAD CUDA encoding output lies outside the lightmap");
                    memcpy(dlightdata + offset, result[range.first + sample].bytes[s], 3);
                }
        }
        ++stats.gpu_encode_calls;
        stats.gpu_encode_samples += samples.size();
        stats.gpu_bytes += sample_bytes + result.size() * sizeof(result[0]);
        stats.gpu_seconds += reply.seconds;
    };
    if (encode_base_only) {
        std::vector<LMQradEncodeBaseBytes> result;
        finish(encode_base_samples, result, qrad_encode_base_gpu_magic);
    } else {
        std::vector<LMEncodeBytes> result;
        finish(encode_samples, result, qrad_encode_bytes_gpu_magic);
    }
}
} // namespace
extern "C" void lm_finish() {
    if (const char *path = getenv("LM_RESULT_FD")) {
        try {
            encode_qrad_lightmaps();
            lm_mark(-1);
            if (nonlighting_key() != source_structure_key)
                throw std::runtime_error("Compiler changed non-lighting BSP data");
            static_assert(MAX_MAP_LIGHTING == lm::qrad_limits.lighting && MAX_PATCHES == lm::qrad_limits.patches);
            lm::validate_result_counts(lm::qrad_limits, numfaces, numfaces, lightdatasize, num_patches, UINT64_MAX);
            stats.gpu_connection_wait_ns = lm::worker_status().connection_wait();
            int fd = atoi(path);
            const uint32_t magic = LM_QRAD_RESULT_MAGIC;
            write_all(fd, &magic, sizeof magic);
            write_all(fd, &stats, sizeof stats);
            auto structure = patch_key(true);
            write_all(fd, structure.data(), 64);
            uint32_t counts[3] = {uint32_t(numfaces), uint32_t(lightdatasize), num_patches};
            write_all(fd, counts, sizeof counts);
            write_all(fd, dfaces, numfaces * sizeof(dface_t));
            write_all(fd, dlightdata, lightdatasize);
            for (unsigned i = 0; i < num_patches; ++i) {
                int values[2] = {patches[i].faceNumber, patches[i].samples};
                write_all(fd, values, sizeof values);
            }
            auto sample_key = sampling_key();
            write_all(fd, sample_key.data(), 64);
            auto face_count = uint32_t(numfaces);
            write_all(fd, &face_count, 4);
            for (const auto &mask : sample_membership) {
                auto count = uint32_t(mask.size());
                write_all(fd, &count, 4);
                write_all(fd, mask.data(), mask.size());
            }
        } catch (const std::exception &e) {
            Error("%s", e.what());
        }
    }
}

std::vector<LMEncodeResult> lm::gpu_encode(const fs::path &socket, const LMEncodeConfig &config,
    const std::vector<LMEncodeSample> &samples, double &seconds, const std::vector<LMEncodeJitterGroup> &groups) {
    if (config.jitter_groups != groups.size()) throw std::invalid_argument("CUDA jitter group count differs");
    if (samples.empty()) { seconds = 0; return {}; }
    FD connection(lm::connect_stream(socket));
    GpuHeader header; header.magic = encode_gpu_magic; header.rows = lm::checked_cast<uint32_t>(samples.size());
    write_all(connection.value, &header, sizeof header); write_all(connection.value, &config, sizeof config);
    write_all(connection.value, samples.data(), samples.size() * sizeof(LMEncodeSample));
    write_all(connection.value, groups.data(), groups.size() * sizeof(groups[0]));
    GpuReply reply; read_all(connection.value, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("CUDA lightmap encoding failed");
    std::vector<LMEncodeResult> result(samples.size());
    read_all(connection.value, result.data(), result.size() * sizeof(LMEncodeResult));
    seconds = reply.seconds;
    return result;
}
#include "recovery_math_client.h"

struct lm::GpuFitter::Impl {
    FD connection;
    unsigned parameters;
    bool active = false;
    Impl(const fs::path &path, unsigned parameters) : connection(lm::connect_stream(path)), parameters(parameters) {}
};
lm::GpuFitter::GpuFitter(const fs::path &socket, uint64_t id, LMFitConfig config,
    const double *base, const double *target, const double *floor, const double *const *matrices)
    : impl(std::make_unique<Impl>(socket, config.parameters)) {
    GpuHeader header; header.magic = fitting_gpu_magic; header.rows = config.rows; header.entries = config.parameters;
    int fd = impl->connection.value;
    write_all(fd, &header, sizeof header); write_all(fd, &id, sizeof id); write_all(fd, &config, sizeof config);
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status > 1) throw std::runtime_error("CUDA fitting model rejected");
    if (reply.status) {
        auto send = [&](const double *data, size_t count) { write_all(fd, data, count * 8); uploaded_bytes += count * 8; };
        send(base, size_t(config.rows) * 3); send(target, size_t(config.rows) * 3); send(floor, config.rows);
        for (unsigned c = 0; c < 3; ++c) send(matrices[c], size_t(config.rows) * config.parameters);
    }
    impl->active = true;
}
lm::GpuFitter::~GpuFitter() {
    if (impl && impl->active) try {
        unsigned done = 0; write_all(impl->connection.value, &done, sizeof done);
        GpuReply reply; read_all(impl->connection.value, &reply, sizeof reply);
    } catch (...) {}
}
double lm::GpuFitter::evaluate(const double *x, double *gradient) {
    unsigned command = 1; int fd = impl->connection.value;
    write_all(fd, &command, sizeof command); write_all(fd, x, size_t(impl->parameters) * 3 * 8);
    GpuReply reply; read_all(fd, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("CUDA fitting evaluation failed");
    double loss; read_all(fd, &loss, sizeof loss); read_all(fd, gradient, size_t(impl->parameters) * 3 * 8);
    ++evaluations; device_seconds += reply.seconds;
    return loss;
}
LMFitSolveState lm::GpuFitter::minimize(LMFitSolveConfig config, double *x, const double *lo, const double *hi,
                                      const std::function<void()> &progress, bool single_step_reference) {
    if (config.dimensions != impl->parameters * 3) throw std::invalid_argument("CUDA solver/model dimensions differ");
    const size_t bytes = size_t(config.dimensions) * sizeof(double);
    const unsigned command = single_step_reference ? 3 : 2; const int fd = impl->connection.value;
    write_all(fd, &command, sizeof command); write_all(fd, &config, sizeof config);
    write_all(fd, x, bytes); write_all(fd, lo, bytes); write_all(fd, hi, bytes);
    LMFitSolveState state{};
    for (;;) {
        if (progress) progress();
        GpuReply reply; read_all(fd, &reply, sizeof reply);
        if (reply.status != 0 && reply.status != 2) throw std::runtime_error("CUDA solver request failed");
        read_all(fd, &state, sizeof state);
        ++solver_checkpoints;
        device_seconds += reply.seconds;
        if (!reply.status) { read_all(fd, x, bytes); evaluations += state.evaluations; return state; }
    }
}

std::vector<double> lm::gpu_nnls(const fs::path &socket, LMFitNnlsConfig config,
                                const double *matrix, const double *target, double &seconds, const LMFitNnlsRow *rows) {
    if (!config.rows || config.rows > (1u << 24) || !config.columns || config.columns > 1024 ||
        !config.passes || config.passes > 4 || config.reserved > 1 || !matrix || (config.prepare ? !rows : !target))
        throw std::invalid_argument("Invalid CUDA NNLS input");
    FD connection{lm::connect_stream(socket)};
    GpuHeader header; header.magic = fitting_nnls_gpu_magic; header.rows = config.rows; header.entries = config.columns;
    write_all(connection.value, &header, sizeof header); write_all(connection.value, &config, sizeof config);
    write_all(connection.value, matrix, lm::size_mul(uint64_t(config.rows) * config.columns, sizeof(double)));
    if (config.prepare) write_all(connection.value, rows, size_t(config.rows) * sizeof(rows[0]));
    else write_all(connection.value, target, size_t(config.rows) * 8);
    GpuReply reply; read_all(connection.value, &reply, sizeof reply);
    if (reply.status) throw std::runtime_error("CUDA NNLS request failed");
    std::vector<double> result(config.columns); read_all(connection.value, result.data(), result.size() * 8);
    seconds = reply.seconds; return result;
}
int lm::gpu_service(const fs::path &path) {
    GPU gpu;
    lm::StreamServer server(path);
    DirectGpuBatch qrad_sample_scene;
    std::string qrad_sample_key;
    LMNativeDirectOutput zhlt_direct_handoff;
    uint64_t next_direct_handoff = 0, direct_handoff_token = 0;
    unsigned direct_handoff_faces = 0;
    for (;;) {
        FD client(server.accept());
        if (client.value < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("CUDA socket accept failed");
        }
        try {
            GpuHeader header;
            read_all(client.value, &header, sizeof header);
            struct RequestProfile {
                GpuKernelProfile &profile;
                uint32_t magic;
                Clock::time_point start = Clock::now();
                ~RequestProfile() {
                    if (!profile.path) return;
                    profile.service_seconds["request " + std::to_string(magic)] +=
                        std::chrono::duration<double>(Clock::now() - start).count();
                    profile.save(0, 0, 0);
                }
            } request_profile{gpu.qrad_profile(), header.magic};
            if (header.magic == qrad_texlights_gpu_magic) {
                if (!header.rows || header.rows > (1u << 24) || header.entries)
                    throw std::runtime_error("Invalid QRAD CUDA texlight request");
                std::vector<LMZhltTexlightInput> input(header.rows);
                read_all(client.value, input.data(), input.size() * sizeof(input[0]));
                for (const auto &recipe : input) {
                    if (recipe.arguments != 1 && recipe.arguments != 3 && recipe.arguments != 4)
                        throw std::runtime_error("Invalid QRAD CUDA texlight argument count");
                    for (unsigned i = 0; i < recipe.arguments; ++i)
                        if (!std::isfinite(recipe.value[i])) throw std::runtime_error("Non-finite QRAD CUDA texlight input");
                }
                const auto start = Clock::now(); std::vector<float> result;
                gpu.convert_qrad_texlights(input, result);
                if (!std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); }))
                    throw std::runtime_error("Non-finite QRAD CUDA texlight output");
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, result.data(), result.size() * sizeof(float));
                continue;
            }
            if (header.magic == recovery_math_gpu_magic) {
                gpu.recovery_math_request(client.value, header); continue;
            }
            if (header.magic == fitting_nnls_gpu_magic) {
                LMFitNnlsConfig config{}; read_all(client.value, &config, sizeof config);
                if (config.rows != header.rows || config.columns != header.entries)
                    throw std::runtime_error("CUDA NNLS header/configuration mismatch");
                gpu.fitting_nnls_request(client.value, config); continue;
            }
            if (header.magic == fitting_gpu_magic) {
                uint64_t id = 0; LMFitConfig config{};
                read_all(client.value, &id, sizeof id); read_all(client.value, &config, sizeof config);
                if (header.rows != config.rows || header.entries != config.parameters)
                    throw std::runtime_error("Invalid CUDA fitting model header");
                gpu.fitting_session(client.value, id, config);
                continue;
            }
            if (header.magic == qrad_resident_bounces_gpu_magic) {
                if (!header.rows || header.rows > MAX_PATCHES || header.entries)
                    throw std::runtime_error("Invalid resident QRAD bounce request");
                NativeGpuRun run; read_all(client.value, &run, sizeof run);
                std::string key(64, '\0'); read_all(client.value, key.data(), key.size());
                if (!run.bounces || run.bounces > 100 || run.reserved ||
                    !std::isfinite(run.transfer_scale) || run.transfer_scale <= 0 ||
                    key == std::string(64, '0') || key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid resident QRAD bounce settings");
                const bool found = gpu.has_transfer_rows(key, header.rows);
                GpuReply reply; reply.status = found ? 3 : 0;
                write_all(client.value, &reply, sizeof reply);
                if (!found) continue;
                std::vector<LMQradBouncePatch> patches(header.rows);
                read_all(client.value, patches.data(), patches.size() * sizeof(LMQradBouncePatch));
                const auto start = Clock::now();
                gpu.calculate_bounces({}, {}, patches, run, key, true);
                reply.status = 0; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, patches.data(), patches.size() * sizeof(LMQradBouncePatch));
                continue;
            }
            if (header.magic == zhlt_samples_gpu_magic) {
                LMZhltSampleBatch batch;
                auto &c = batch.config; read_all(client.value, &c, sizeof c);
                if (header.rows != c.faces || header.entries != c.edges || !c.faces || c.faces > MAX_MAP_FACES ||
                    c.edges > (1u << 23) || c.edge_ids > MAX_MAP_EDGES || !c.nodes || c.nodes > MAX_MAP_NODES ||
                    !c.leaves || c.leaves > MAX_MAP_LEAFS || c.world_leaves >= c.leaves || c.visbytes > MAX_MAP_VISIBILITY || c.opaque_faces > MAX_MAP_FACES ||
                    c.opaque_vertices > (1u << 24) || c.extra > 1 || c.cache > 1 || !std::isfinite(c.smoothing))
                    throw std::runtime_error("Invalid ZHLT CUDA sample geometry input");
                batch.faces.resize(c.faces); batch.edges.resize(c.edges); batch.shared.resize(c.edge_ids);
                batch.bsp.resize(c.nodes); batch.trace.resize(c.nodes); batch.contents.resize(c.leaves);
                batch.leaf_offsets.resize(c.leaves); batch.vis.resize(c.visbytes);
                batch.opaque.resize(c.opaque_faces); batch.opaque_vertices.resize(size_t(c.opaque_vertices) * 3);
                lm_zhlt_sample_inputs(batch, [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                for (const auto &face : batch.faces)
                    if (uint64_t(face.first) + face.count > c.edges || !face.count || face.special > 1 || face.original_grid > 1)
                        throw std::runtime_error("Invalid ZHLT CUDA sampling face");
                for (const auto &edge : batch.edges)
                    if (uint64_t(edge.index < 0 ? -int64_t(edge.index) : edge.index) >= c.edge_ids)
                        throw std::runtime_error("Invalid ZHLT CUDA sampling edge");
                for (const auto &node : batch.bsp)
                    for (int child : node.children)
                        if (child >= int(c.nodes) || (child < 0 && -int64_t(child) > c.leaves))
                            throw std::runtime_error("Invalid ZHLT CUDA sampling BSP node");
                for (const auto &face : batch.opaque)
                    if (uint64_t(face.first) + face.count > c.opaque_vertices || face.face < 0 || face.face >= int(c.faces))
                        throw std::runtime_error("Invalid ZHLT CUDA sampling opaque face");
                const auto start = Clock::now();
                bool cached = gpu.zhlt_samples(batch);
                GpuReply reply; reply.reserved = cached; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                unsigned counts[2]{unsigned(batch.owners.size()), unsigned(batch.queries.size())};
                write_all(client.value, &reply, sizeof reply); write_all(client.value, counts, sizeof counts);
                lm_zhlt_sample_outputs(batch, [&](const auto &values) { write_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                continue;
            }
            if (header.magic == zhlt_geometry_gpu_magic) {
                LMZhltGeometryBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.faces || header.entries != c.edges || !c.models || c.models > MAX_MAP_MODELS ||
                    !c.faces || c.faces > MAX_MAP_FACES || c.edges > (1u << 23) || c.edge_ids > MAX_MAP_EDGES ||
                    c.occurrences != c.edges || !c.nodes || c.nodes > MAX_MAP_NODES ||
                    !c.leaves || c.leaves > MAX_MAP_LEAFS || c.order > c.faces || c.texscale > 1 || c.extra > 1 ||
                    c.subdivide > 1 || c.allow_opaques > 1 || c.cache > 1 || !std::isfinite(c.chop) || !std::isfinite(c.texchop) || !std::isfinite(c.smoothing))
                    throw std::runtime_error("Invalid ZHLT CUDA patch geometry input");
                batch.models.resize(c.models); batch.faces.resize(c.faces); batch.edges.resize(c.edges);
                batch.nodes.resize(c.nodes); batch.contents.resize(c.leaves); batch.face_order.resize(c.order);
                batch.edge_offsets.resize(size_t(c.edge_ids) + 1); batch.occurrences.resize(c.occurrences);
                lm_zhlt_geometry_inputs(batch, [&](auto &values) {
                    read_all(client.value, values.data(), values.size() * sizeof(values[0]));
                });
                if (batch.edge_offsets.front() || batch.edge_offsets.back() != c.occurrences ||
                    !std::is_sorted(batch.edge_offsets.begin(), batch.edge_offsets.end()))
                    throw std::runtime_error("Invalid ZHLT CUDA smoothing adjacency offsets");
                for (unsigned value : batch.occurrences)
                    if ((value >> 1) >= c.faces) throw std::runtime_error("Invalid ZHLT CUDA smoothing face index");
                for (const auto &face : batch.faces)
                    if (face.model >= c.models || uint64_t(face.first) + face.count > c.edges || face.active > 1)
                        throw std::runtime_error("Invalid ZHLT CUDA face range");
                for (const auto &node : batch.nodes)
                    for (int child : node.children)
                        if (child >= int(c.nodes) || (child < 0 && -int64_t(child) > c.leaves))
                            throw std::runtime_error("Invalid ZHLT CUDA geometry BSP node");
                Bytes seen(c.faces);
                for (unsigned face : batch.face_order) {
                    if (face >= c.faces || seen[face]++) throw std::runtime_error("Invalid ZHLT CUDA model face order");
                }
                for (unsigned face = 0; face < c.faces; ++face)
                    if (bool(seen[face]) != bool(batch.faces[face].active))
                        throw std::runtime_error("Invalid ZHLT CUDA active face set");
                const auto start = Clock::now();
                bool cached = gpu.zhlt_geometry(batch);
                GpuReply reply; reply.reserved = cached; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, &batch.totals, sizeof batch.totals);
                lm_zhlt_geometry_outputs(batch, [&](const auto &values) {
                    write_all(client.value, values.data(), values.size() * sizeof(values[0]));
                });
                continue;
            }
            if (header.magic == vhlt_triangulations_gpu_magic) {
                gpu.vhlt_triangulations_session(client.value,header);
                continue;
            }
            if (header.magic == vhlt_patch_scene_gpu_magic) {
                gpu.vhlt_patch_geometry_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_position_scene_gpu_magic) {
                gpu.vhlt_position_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_fragment_scene_gpu_magic) {
                gpu.vhlt_fragment_setup_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_parameter_gpu_magic) {
                gpu.vhlt_parameter_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_texlight_select_gpu_magic) {
                gpu.vhlt_texlight_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_opaque_scene_gpu_magic) {
                gpu.vhlt_opaque_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_fragment_query_gpu_magic || header.magic == vhlt_fragment_evaluation_gpu_magic) {
                gpu.vhlt_fragment_query_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_back_position_gpu_magic) {
                gpu.vhlt_back_position_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_sample_propagation_gpu_magic) {
                gpu.vhlt_sample_propagation_session(client.value, header); continue;
            }
            if (header.magic == vhlt_pvs_setup_gpu_magic) {
                gpu.vhlt_pvs_setup_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_leaf_gpu_magic) {
                gpu.vhlt_leaf_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_layout_gpu_magic) {
                gpu.vhlt_layout_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_normals_gpu_magic) {
                gpu.vhlt_normal_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_smoothing_gpu_magic) {
                gpu.vhlt_smoothing_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_sample_mapping_gpu_magic) {
                gpu.vhlt_sample_mapping_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_cache_coordinates_gpu_magic) {
                gpu.vhlt_cache_coordinate_session(client.value, header);
                continue;
            }
            if (header.magic == native_compose_gpu_magic) {
                gpu.native_compose_session(client.value, header);
                continue;
            }
            if (header.magic == native_finish_gpu_magic) {
                gpu.native_finish_session(client.value, header);
                continue;
            }
            if (header.magic == vhlt_finish_batch_gpu_magic) {
                gpu.vhlt_finish_batch_session(client.value, header); continue;
            }
            if (header.magic == native_reflect_gpu_magic) {
                LMNativeReflectBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.textures || header.entries != c.pixels || !c.textures || c.textures > 65536 ||
                    c.pixels > (1u << 30) || !std::isfinite(c.gamma) || !std::isfinite(c.scale))
                    throw std::runtime_error("Invalid CUDA texture reflectivity input");
                batch.textures.resize(c.textures); batch.pixels.resize(c.pixels); batch.reflectivity.resize(size_t(c.textures) * 3);
                read_all(client.value, batch.textures.data(), batch.textures.size() * sizeof(batch.textures[0]));
                read_all(client.value, batch.pixels.data(), batch.pixels.size());
                for (const auto &texture : batch.textures)
                    if (!texture.count || uint64_t(texture.first) + texture.count > c.pixels)
                        throw std::runtime_error("Invalid CUDA texture pixel span");
                const auto start = Clock::now();
                gpu.native_reflectivity(batch);
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, batch.reflectivity.data(), batch.reflectivity.size() * sizeof(float));
                continue;
            }
            if (header.magic == zhlt_texlights_gpu_magic) {
                if (!header.rows || header.rows > (1u << 24) || header.entries)
                    throw std::runtime_error("Invalid ZHLT CUDA texlight conversion request");
                std::vector<LMZhltTexlightInput> input(header.rows);
                read_all(client.value, input.data(), input.size() * sizeof(input[0]));
                for (const auto &recipe : input) {
                    if (recipe.arguments != 1 && recipe.arguments != 3 && recipe.arguments != 4)
                        throw std::runtime_error("Invalid ZHLT CUDA texlight recipe");
                    for (unsigned i = 0; i < recipe.arguments; ++i)
                        if (!std::isfinite(recipe.value[i])) throw std::runtime_error("Non-finite ZHLT texlight input");
                }
                const auto start = Clock::now(); std::vector<float> result;
                gpu.convert_zhlt_texlights(input, result);
                for (float value : result)
                    if (!std::isfinite(value)) throw std::runtime_error("Non-finite ZHLT CUDA texlight result");
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, result.data(), result.size() * sizeof(result[0]));
                continue;
            }
            if (header.magic == native_lights_gpu_magic) {
                LMNativeLightBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.entities || header.entries != c.patches || c.family > 2 || !c.nodes || c.nodes > 65536 ||
                    !c.leaves || c.leaves > 65536 || c.patches > (1u << 20) || c.entities > 65536 ||
                    c.sky_count != (c.family ? 16386u : 0u)) throw std::runtime_error("Invalid native CUDA light inputs");
                batch.nodes.resize(c.nodes); batch.patches.resize(c.patches); batch.entities.resize(c.entities);
                batch.sky_normals.resize(size_t(c.sky_count) * 3); batch.sky_weights.resize(c.sky_count);
                lm_light_arrays(batch, [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                for (const auto &node : batch.nodes)
                    for (int child : node.children)
                        if (child >= int(c.nodes) || (child < 0 && -int64_t(child) > c.leaves))
                            throw std::runtime_error("Invalid native CUDA light BSP node");
                const auto start = Clock::now();
                gpu.native_create_lights(batch);
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                unsigned suns = unsigned(batch.sun_weights.size());
                write_all(client.value, &reply, sizeof reply); write_all(client.value, &suns, sizeof suns);
                write_all(client.value, batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]));
                write_all(client.value, batch.sun_normals.data(), batch.sun_normals.size() * sizeof(float));
                write_all(client.value, batch.sun_weights.data(), batch.sun_weights.size() * sizeof(float));
                write_all(client.value, batch.coring.data(), sizeof batch.coring);
                continue;
            }
            if (header.magic == native_copy_gpu_magic) {
                LMNativeCopyBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.queries || header.entries != c.bytes || !c.queries || c.queries > 65536 ||
                    !c.nodes || c.nodes > 65536 || !c.faces || c.faces > 65535 || c.vertices > (1u << 24) ||
                    c.bytes > (1u << 30)) throw std::runtime_error("Invalid native CUDA model-light scene");
                batch.nodes.resize(c.nodes); batch.faces.resize(c.faces); batch.vertices.resize(size_t(c.vertices) * 3);
                batch.queries.resize(c.queries); batch.light.resize(c.bytes); batch.counts.resize(c.queries);
                lm_copy_arrays(batch, [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                for (const auto &node : batch.nodes) {
                    if (uint64_t(node.first) + node.count > c.faces || node.plane.children[0] >= int(c.nodes) ||
                        node.plane.children[1] >= int(c.nodes)) throw std::runtime_error("Invalid native CUDA model-light node");
                }
                for (const auto &face : batch.faces)
                    if (uint64_t(face.first) + face.count > c.vertices || face.light_offset < -1 ||
                        (face.light_offset >= 0 && unsigned(face.light_offset) >= c.bytes))
                        throw std::runtime_error("Invalid native CUDA model-light face");
                const auto start = Clock::now();
                gpu.native_copy(batch);
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, batch.light.data(), batch.light.size());
                write_all(client.value, batch.counts.data(), batch.counts.size() * sizeof(int));
                continue;
            }
            if (header.magic == native_sky_gpu_magic) {
                if (header.rows != 8 || header.entries) throw std::runtime_error("Invalid CUDA sky level count");
                gpu.native_sky(client.value);
                continue;
            }
            if (header.magic == qrad_plans_gpu_magic) {
                QradPlanBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.samples || header.entries != c.patches || !c.faces || c.faces > MAX_MAP_FACES ||
                    c.edges > MAX_MAP_SURFEDGES || c.edge_ids > MAX_MAP_EDGES || !c.patches || c.patches > MAX_PATCHES ||
                    !c.samples || c.samples > (1u << 20)) throw std::runtime_error("Invalid QRAD CUDA triangulation scene");
                batch.faces.resize(c.faces); batch.edges.resize(c.edges); batch.shared.resize(c.edge_ids);
                batch.roots.resize(c.faces); batch.next.resize(c.patches); batch.origins.resize(size_t(c.patches) * 3);
                batch.offsets.resize(size_t(c.faces) + 1); batch.positions.resize(size_t(c.samples) * 3);
                auto receive = [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                receive(batch.faces); receive(batch.edges); receive(batch.shared); receive(batch.roots); receive(batch.next);
                receive(batch.origins); receive(batch.offsets); receive(batch.positions);
                if (batch.offsets.front() || batch.offsets.back() != c.samples || !std::is_sorted(batch.offsets.begin(), batch.offsets.end()))
                    throw std::runtime_error("Invalid QRAD CUDA interpolation offsets");
                for (const auto &face : batch.faces)
                    if (uint64_t(face.first) + face.count > c.edges) throw std::runtime_error("Invalid QRAD interpolation face");
                for (const auto &edge : batch.edges)
                    if (uint64_t(edge.index < 0 ? -int64_t(edge.index) : edge.index) >= c.edge_ids)
                        throw std::runtime_error("Invalid QRAD interpolation edge");
                for (unsigned root : batch.roots)
                    if (root != ~0u && root >= c.patches) throw std::runtime_error("Invalid QRAD interpolation root");
                for (unsigned next : batch.next)
                    if (next != ~0u && next >= c.patches) throw std::runtime_error("Invalid QRAD interpolation patch link");
                const auto start = Clock::now();
                gpu.qrad_plans(batch);
                GpuReply reply;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, batch.plans.data(), batch.plans.size() * sizeof(LMIndirectSample));
                continue;
            }
            if (header.magic == qrad_lights_gpu_magic) {
                QradLightBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != uint64_t(c.patches) + c.entities || header.entries ||
                    !c.nodes || c.nodes > MAX_MAP_NODES || !c.leaves || c.leaves > MAX_MAP_LEAFS ||
                    c.patches > MAX_PATCHES || c.entities > MAX_MAP_ENTITIES || !std::isfinite(c.threshold))
                    throw std::runtime_error("Invalid QRAD CUDA light scene");
                batch.nodes.resize(c.nodes); batch.patches.resize(c.patches); batch.entities.resize(c.entities);
                auto receive = [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                receive(batch.nodes); receive(batch.patches); receive(batch.entities);
                for (const auto &entity : batch.entities)
                    if (entity.spot > 1 || entity.sky > 1 || entity.target_mode > 2)
                        throw std::runtime_error("Invalid QRAD CUDA light entity");
                const auto start = Clock::now();
                gpu.qrad_create_lights(batch);
                GpuReply reply;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, batch.lights.data(), batch.lights.size() * sizeof(batch.lights[0]));
                write_all(client.value, batch.active.data(), batch.active.size());
                continue;
            }
            if (header.magic == qrad_samples_gpu_magic) {
                QradSampleBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                unsigned edge_ids; read_all(client.value, &edge_ids, sizeof edge_ids);
                if (header.rows != c.faces || !c.faces || c.faces > MAX_MAP_FACES || header.entries > MAX_MAP_SURFEDGES ||
                    edge_ids > MAX_MAP_EDGES || !c.nodes || c.nodes > MAX_MAP_NODES || !c.leaves || c.leaves > MAX_MAP_LEAFS ||
                    c.extra > 1 || !std::isfinite(c.smoothing))
                    throw std::runtime_error("Invalid QRAD CUDA sampling scene");
                batch.faces.resize(c.faces); batch.edges.resize(header.entries); batch.geometry.resize(c.faces);
                batch.shared.resize(edge_ids); batch.grids.resize(c.faces); batch.nodes.resize(c.nodes); batch.leaf_offsets.resize(c.leaves);
                auto receive = [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                receive(batch.faces); receive(batch.edges); receive(batch.geometry); receive(batch.shared);
                receive(batch.grids); receive(batch.nodes); receive(batch.leaf_offsets);
                for (const auto &face : batch.faces)
                    if (uint64_t(face.first) + face.count > batch.edges.size())
                        throw std::runtime_error("Invalid QRAD sampling face edges");
                for (const auto &edge : batch.edges)
                    if (uint64_t(edge.index < 0 ? -int64_t(edge.index) : edge.index) >= edge_ids)
                        throw std::runtime_error("Invalid QRAD sampling edge index");
                for (const auto &grid : batch.grids)
                    if (grid.valid > 1 || grid.special > 1 || uint64_t(grid.previous_edge < 0 ? -int64_t(grid.previous_edge) : grid.previous_edge) >= edge_ids)
                        throw std::runtime_error("Invalid QRAD sampling grid");
                const auto start = Clock::now();
                gpu.qrad_samples(batch);
                GpuReply reply;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                unsigned counts[2]{unsigned(batch.groups.size()), unsigned(batch.queries.size())};
                write_all(client.value, &reply, sizeof reply); write_all(client.value, counts, sizeof counts);
                auto send = [&](const auto &values) { write_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                send(batch.mappings); send(batch.groups); send(batch.queries);
                continue;
            }
            if (header.magic == qrad_geometry_gpu_magic || header.magic == qrad_cached_geometry_gpu_magic) {
                QradGeometryBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.faces || header.entries || !c.faces || c.faces > MAX_MAP_FACES ||
                    c.edges > MAX_MAP_SURFEDGES || c.edge_ids > MAX_MAP_EDGES || c.occurrences != c.edges ||
                    c.order > c.faces || c.texscale > 1 || c.extra > 1 || c.reserved ||
                    !std::isfinite(c.maxchop) || c.maxchop < 2 || !std::isfinite(c.minchop) || c.minchop < 1 ||
                    !std::isfinite(c.smoothing))
                    throw std::runtime_error("Invalid QRAD CUDA geometry scene");
                batch.faces.resize(c.faces); batch.edges.resize(c.edges); batch.edge_offsets.resize(size_t(c.edge_ids) + 1);
                batch.occurrences.resize(c.occurrences); batch.order.resize(c.order);
                auto receive = [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                receive(batch.faces); receive(batch.edges); receive(batch.edge_offsets); receive(batch.occurrences); receive(batch.order);
                if (batch.edge_offsets.front() || batch.edge_offsets.back() != c.occurrences ||
                    !std::is_sorted(batch.edge_offsets.begin(), batch.edge_offsets.end()))
                    throw std::runtime_error("Invalid QRAD CUDA edge offsets");
                for (const auto &face : batch.faces)
                    if (uint64_t(face.first) + face.count > c.edges || face.active > 1 || face.sky > 1 || face.side > 1)
                        throw std::runtime_error("Invalid QRAD CUDA geometry face");
                for (unsigned occurrence : batch.occurrences)
                    if ((occurrence >> 1) >= c.faces) throw std::runtime_error("Invalid QRAD CUDA edge incidence");
                Bytes included(c.faces);
                for (unsigned face : batch.order) {
                    if (face >= c.faces || included[face] || !batch.faces[face].active)
                        throw std::runtime_error("Invalid QRAD CUDA face ordering");
                    included[face] = 1;
                }
                const auto start = Clock::now();
                GpuReply reply;
                reply.reserved = gpu.qrad_geometry(batch, header.magic == qrad_cached_geometry_gpu_magic);
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, &batch.totals, sizeof batch.totals);
                auto send = [&](const auto &values) { write_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                send(batch.face_results); send(batch.edge_results); send(batch.patches); send(batch.vertices);
                continue;
            }
            if (header.magic == zhlt_layout_gpu_magic) {
                if (!header.rows || header.rows > MAX_MAP_FACES || header.entries)
                    throw std::runtime_error("Invalid ZHLT CUDA lightmap layout request");
                std::vector<LMZhltLightmapLayout> faces(header.rows);
                read_all(client.value, faces.data(), faces.size() * sizeof(faces[0]));
                for (const auto &face : faces) {
                    if (face.samples > lm::zhlt_limits.lighting / 3 || face.special > 1 || face.has_patch > 1 || face.warnings)
                        throw std::runtime_error("Invalid ZHLT CUDA lightmap layout face");
                    for (int style : face.patch_styles)
                        if (style < 0 || style > 255) throw std::runtime_error("Invalid ZHLT CUDA patch style");
                }
                const auto start = Clock::now(); unsigned size = gpu.zhlt_layout(faces);
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, &size, sizeof size);
                write_all(client.value, faces.data(), faces.size() * sizeof(faces[0]));
                continue;
            }
            if (header.magic == zhlt_interpolation_gpu_magic || header.magic == zhlt_cached_interpolation_plan_gpu_magic) {
                LMZhltInterpolationBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (!header.rows || header.rows > (1u << 24) || header.entries || !c.faces || c.faces > MAX_MAP_FACES ||
                    c.patches > 65535u * 4 || c.points || c.walls || c.max_points ||
                    c.edges > (1u << 24) || c.indices != c.patches || c.audit > 1 ||
                    c.enabled > 1 || c.bounces > 1 || !std::isfinite(c.direct_scale))
                    throw std::runtime_error("Invalid ZHLT CUDA interpolation scene");
                batch.faces.resize(c.faces); batch.patches.resize(c.patches); batch.surfaces.resize(c.faces);
                batch.edges.resize(c.edges); batch.indices.resize(c.indices); batch.samples.resize(header.rows);
                auto receive = [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                lm_zhlt_interpolation_inputs(batch, receive);
                unsigned expected_patch = 0, expected_edge = 0;
                for (unsigned i = 0; i < c.faces; ++i) {
                    const auto &face = batch.faces[i]; const auto &surface = batch.surfaces[i];
                    if (surface.patch_first != expected_patch || uint64_t(surface.patch_first) + surface.patch_count > c.indices ||
                        surface.edge_first != expected_edge || uint64_t(surface.edge_first) + surface.edge_count > c.edges ||
                        surface.active > 1 || !std::isfinite(surface.distance) || !std::isfinite(face.floor))
                        throw std::runtime_error("Invalid ZHLT CUDA triangulation surface");
                    expected_patch += surface.patch_count; expected_edge += surface.edge_count;
                    for (float v : face.normal) if (!std::isfinite(v)) throw std::runtime_error("Invalid ZHLT face normal");
                    for (float v : surface.center) if (!std::isfinite(v)) throw std::runtime_error("Invalid ZHLT face center");
                    for (float v : surface.offset) if (!std::isfinite(v)) throw std::runtime_error("Invalid ZHLT face offset");
                }
                if (expected_patch != c.indices || expected_edge != c.edges) throw std::runtime_error("Incomplete ZHLT triangulation geometry");
                std::vector<unsigned char> visited(c.patches);
                for (unsigned patch : batch.indices) {
                    if (patch >= c.patches || visited[patch]++) throw std::runtime_error("Invalid ZHLT interpolation patch index");
                }
                for (const auto &edge : batch.edges) {
                    if (edge.neighbor < -1 || (edge.neighbor >= 0 && unsigned(edge.neighbor) >= c.faces) ||
                        edge.smooth > 1 || (edge.smooth && edge.neighbor < 0))
                        throw std::runtime_error("Invalid ZHLT interpolation neighbor");
                    for (const auto &vertex : edge.vertex) for (float v : vertex)
                        if (!std::isfinite(v)) throw std::runtime_error("Invalid ZHLT interpolation vertex");
                }
                for (const auto &sample : batch.samples)
                    if (sample.surface < 0 || unsigned(sample.surface) >= c.faces || sample.style < 0 || sample.style >= 255)
                        throw std::runtime_error("Invalid ZHLT interpolation sample");
                std::vector<LMZhltInterpResult> result;
                const auto start = Clock::now();
                const bool reused = gpu.zhlt_interpolation(batch, result, header.magic == zhlt_cached_interpolation_plan_gpu_magic);
                for (const auto &sample : result)
                    for (float value : sample.light)
                        if (!std::isfinite(value)) throw std::runtime_error("Non-finite ZHLT CUDA interpolation result");
                GpuReply reply;
                reply.reserved = reused ? 1u : 0u;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, result.data(), result.size() * sizeof(result[0]));
                if (c.audit) {
                    write_all(client.value, &c, sizeof c);
                    auto send = [&](const auto &values) { write_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                    send(batch.faces); send(batch.points); send(batch.walls);
                }
                continue;
            }
            if (header.magic == native_interpolation_gpu_magic) {
                LMNativeInterpolationBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (!header.rows || header.rows > (1u << 24) || header.entries || !c.faces || c.faces > MAX_MAP_FACES ||
                    c.edges > (1u << 24) || c.patches > 65535u * 16 || c.locals > (1u << 24) ||
                    c.neighbors > (1u << 26) || c.wedges > (1u << 26) || c.hulls > (1u << 26) || c.vertices > (1u << 26) ||
                    c.enabled > 1 || c.draw > 1 || !std::isfinite(c.direct_scale))
                    throw std::runtime_error("Invalid native CUDA interpolation scene");
                batch.surfaces.resize(c.faces); batch.edges.resize(c.edges); batch.faces.resize(c.faces);
                batch.locals.resize(c.locals); batch.wedges.resize(c.wedges); batch.hulls.resize(c.hulls);
                batch.patches.resize(c.patches); batch.neighbors.resize(c.neighbors); batch.vertices.resize(size_t(c.vertices) * 3);
                batch.samples.resize(header.rows);
                lm_interpolation_arrays(batch, [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                for (const auto &face : batch.surfaces)
                    if (uint64_t(face.first) + face.count > c.edges || face.special > 1)
                        throw std::runtime_error("Invalid CUDA smoothing face");
                for (const auto &face : batch.faces)
                    if (uint64_t(face.neighbors) + face.neighbor_count > c.neighbors || uint64_t(face.locals) + face.local_count > c.locals)
                        throw std::runtime_error("Invalid CUDA interpolation face");
                for (const auto &local : batch.locals)
                    if (local.patchnum < 0 || unsigned(local.patchnum) >= c.patches ||
                        uint64_t(local.neighbors) + local.neighbor_count > c.neighbors ||
                        uint64_t(local.wedges) + local.wedge_count > c.wedges ||
                        uint64_t(local.hulls) + local.hull_count > c.hulls ||
                        !local.vertex_count || uint64_t(local.vertices) + local.vertex_count > c.vertices)
                        throw std::runtime_error("Invalid CUDA local triangulation");
                for (const auto &wedge : batch.wedges)
                    if (wedge.shape < 0 || wedge.shape > 4 || wedge.leftpatchnum < 0 || unsigned(wedge.leftpatchnum) >= c.patches)
                        throw std::runtime_error("Invalid CUDA interpolation wedge");
                for (unsigned neighbor : batch.neighbors)
                    if (neighbor >= c.faces) throw std::runtime_error("Invalid CUDA interpolation neighbor");
                for (const auto &sample : batch.samples)
                    if (sample.style < 0 || sample.style >= 64) throw std::runtime_error("Invalid CUDA interpolation style");
                std::vector<float> result;
                const auto start = Clock::now();
                gpu.native_interpolation(batch, result);
                GpuReply reply;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply); write_all(client.value, result.data(), result.size() * 4);
                continue;
            }
            if (header.magic == zhlt_face_lighting_gpu_magic || header.magic == zhlt_face_handoff_gpu_magic) {
                const bool handoff = header.magic == zhlt_face_handoff_gpu_magic;
                LMZhltFaceLightingBatch batch;
                auto &c = batch.config; read_all(client.value, &c, sizeof c);
                if (!c.faces || header.rows != c.faces || header.entries != c.points || c.faces > MAX_MAP_FACES ||
                    c.points > (1u << 24) || c.queries != uint64_t(c.points) * (c.extra ? 9 : 1) ||
                    c.patches > lm::zhlt_limits.patches || c.vertices > (1u << 25) || c.indices > c.patches ||
                    c.contributions > (1u << 28) || c.extra > 1 || c.bounces > 100 || c.circus > 1)
                    throw std::runtime_error("Invalid ZHLT CUDA face processing counts");
                batch.faces.resize(c.faces); batch.patches.resize(c.patches); batch.points.resize(size_t(c.points) * 3);
                batch.vertices.resize(size_t(c.vertices) * 3); batch.indices.resize(c.indices);
                batch.weights.resize(c.queries); batch.offsets.resize(size_t(c.queries) + 1);
                LMNativeDirectOutput retained;
                if (handoff) {
                    uint64_t token = 0; read_all(client.value, &token, sizeof token);
                    if (!token || token != direct_handoff_token || c.faces != direct_handoff_faces ||
                        zhlt_direct_handoff.styles.size() != c.contributions ||
                        zhlt_direct_handoff.light.size() != size_t(c.contributions) * 3)
                        throw std::runtime_error("ZHLT direct lighting changed before face handoff");
                    direct_handoff_token = 0;
                    retained = std::move(zhlt_direct_handoff);
                    zhlt_direct_handoff = {};
                    batch.styles = std::move(retained.styles); batch.light = std::move(retained.light);
                } else {
                    batch.styles.resize(c.contributions); batch.light.resize(size_t(c.contributions) * 3);
                }
                lm_zhlt_face_lighting_inputs(batch, [&](auto &values) {
                    read_all(client.value, values.data(), values.size() * sizeof(values[0]));
                }, !handoff);
                if (handoff) {
                    size_t active = 0;
                    for (unsigned q = 0; q < c.queries; ++q) {
                        unsigned count = 0;
                        if (batch.weights[q]) {
                            if (active == retained.counts.size()) throw std::runtime_error("Missing ZHLT direct handoff query");
                            count = retained.counts[active++];
                        }
                        if (count > 64 || uint64_t(batch.offsets[q]) + count > c.contributions)
                            throw std::runtime_error("Invalid ZHLT direct handoff count");
                        batch.offsets[q + 1] = batch.offsets[q] + count;
                    }
                    if (active != retained.counts.size()) throw std::runtime_error("Extra ZHLT direct handoff queries");
                }
                if (batch.offsets.front() || batch.offsets.back() != c.contributions ||
                    !std::is_sorted(batch.offsets.begin(), batch.offsets.end()) ||
                    std::any_of(batch.styles.begin(), batch.styles.end(), [](auto style) { return style == 255; }))
                    throw std::runtime_error("Invalid ZHLT CUDA face contribution table");
                std::vector<unsigned char> seen(c.patches);
                uint64_t points = 0, queries = 0;
                for (const auto &face : batch.faces) {
                    if (uint64_t(face.first) + face.count > c.points || uint64_t(face.query_first) + face.queries > c.queries ||
                        face.queries != uint64_t(face.count) * (c.extra ? 9 : 1) ||
                        uint64_t(face.patch_first) + face.patch_count > c.indices || face.special > 1 ||
                        !std::isfinite(face.transparency) || (face.special && face.count))
                        throw std::runtime_error("Invalid ZHLT CUDA face ranges");
                    if (face.count) {
                        if (face.first != points || face.query_first != queries)
                            throw std::runtime_error("Overlapping ZHLT CUDA face samples");
                        points += face.count; queries += face.queries;
                    }
                    for (unsigned j = 0; j < face.patch_count; ++j) {
                        unsigned id = batch.indices[face.patch_first + j];
                        if (id >= c.patches || seen[id]++) throw std::runtime_error("Invalid ZHLT CUDA patch ownership");
                    }
                }
                if (points != c.points || queries != c.queries) throw std::runtime_error("Incomplete ZHLT CUDA face samples");
                for (const auto &patch : batch.patches) {
                    if (patch.count < 3 || patch.count > 128 || uint64_t(patch.first) + patch.count > c.vertices ||
                        patch.emitstyle < 0 || patch.emitstyle > 255) throw std::runtime_error("Invalid ZHLT CUDA patch input");
                    for (unsigned slot = 0; slot < 4; ++slot)
                        if (patch.styles[slot] < 0 || patch.styles[slot] > 255 || patch.samples[slot] < 0)
                            throw std::runtime_error("Invalid ZHLT CUDA patch styles/samples");
                }
                for (unsigned q = 0; q < c.queries; ++q)
                    if (batch.weights[q] > 16 || batch.offsets[q + 1] - batch.offsets[q] > 64 ||
                        (!batch.weights[q] && batch.offsets[q] != batch.offsets[q + 1]))
                        throw std::runtime_error("Invalid ZHLT CUDA sample weights");
                const auto start = Clock::now();
                gpu.complete_zhlt_facelights(batch);
                GpuReply reply; reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                auto send = [&](const auto &values) { write_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                send(batch.results); send(batch.samples); send(batch.patches);
                continue;
            }
            if (header.magic == native_direct_gpu_magic || header.magic == zhlt_direct_handoff_gpu_magic) {
                const bool handoff = header.magic == zhlt_direct_handoff_gpu_magic;
                LMNativeDirectBatch batch;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                const auto &g = c.geometry; const auto &t = g.trace;
                if (header.rows != c.faces || header.entries || c.family > 2 || !c.faces || c.faces > MAX_MAP_FACES ||
                    c.lights > (1u << 20) || !c.textures || c.textures > (1u << 20) || c.sun_normals > (1u << 24) ||
                    c.legacy_faces > MAX_MAP_FACES || c.legacy_vertices > (1u << 24) ||
                    !c.pvs_stride || c.pvs_stride > (MAX_MAP_LEAFS + 7) / 8 || c.pcf > 1024 ||
                    c.face_batch > 2 || c.cache > 1 || (c.cache && c.family) || (c.pvs_rows && c.pvs_rows != g.leaves) ||
                    c.query_cache > 2 || (c.query_cache && (!c.cache || c.family || c.face_batch != 1 || !c.pvs_rows)) ||
                    (c.face_batch && (c.family || !c.pvs_rows)) || (c.family && c.pvs_rows) ||
                    c.sky_fix > 1 || c.softsky > 1 || c.fastmode > 1 ||
                    !t.nodes || t.nodes > MAX_MAP_NODES || t.opaque_nodes > MAX_MAP_NODES || t.faces > MAX_MAP_FACES ||
                    t.models > MAX_MAP_FACES || t.edges > (1u << 24) || t.canvas > (1u << 30) ||
                    !g.leaves || g.leaves > MAX_MAP_LEAFS || g.patches > 65535u * 16 || g.vertices > (1u << 24) ||
                    g.sky_levels > 16 || g.sky_vectors > (1u << 22) || (c.family && g.sky_levels < 8))
                    throw std::runtime_error("Invalid native CUDA direct scene");
                if (handoff && (c.family || !c.face_batch)) throw std::runtime_error("Direct handoff requires ZHLT face batching");
                auto &geometry = batch.geometry;
                geometry.config = g;
                size_native_shadow(geometry.shadow, t);
                geometry.bsp.resize(t.nodes); geometry.contents.resize(g.leaves); geometry.patches.resize(g.patches);
                geometry.vertices.resize(size_t(g.vertices) * 3); geometry.sky_offsets.resize(size_t(g.sky_levels) + 1);
                geometry.sky_normals.resize(size_t(g.sky_vectors) * 3); geometry.sky_weights.resize(g.sky_vectors);
                batch.lights.resize(c.lights); batch.faces.resize(c.faces); batch.cones.resize(size_t(c.textures) * 2);
                batch.sun_normals.resize(size_t(c.sun_normals) * 3); batch.sun_weights.resize(c.sun_normals);
                batch.legacy_faces.resize(c.legacy_faces); batch.legacy_vertices.resize(size_t(c.legacy_vertices) * 3);
                batch.pvs.resize(size_t(c.pvs_rows) * c.pvs_stride);
                lm_direct_arrays(batch, [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                validate_native_studio(geometry.shadow);
                if (geometry.sky_offsets.front() || geometry.sky_offsets.back() != g.sky_vectors ||
                    !std::is_sorted(geometry.sky_offsets.begin(), geometry.sky_offsets.end()))
                    throw std::runtime_error("Invalid native direct sky directions");
                for (const auto &light : batch.lights)
                    if (light.type > 3 || light.style >= (c.family ? 64u : 256u) ||
                        light.leaf >= g.leaves || (!c.family && !light.leaf) ||
                        (light.leaf && light.leaf - 1 >= c.pvs_stride * 8) || light.topatch > 1 ||
                        uint64_t(light.sun_first) + light.sun_count > c.sun_normals ||
                        (c.family && light.type == 0 && light.patch >= g.patches))
                        throw std::runtime_error("Invalid native CUDA direct light");
                    if (c.face_batch == 1 && !lm_zhlt_batchable_styles(batch.lights))
                        throw std::runtime_error("Too many styles for ZHLT face batching");
                for (const auto &patch : geometry.patches)
                    if (patch.count < 3 || patch.count > 128 || uint64_t(patch.first) + patch.count > g.vertices || patch.skylevel >= g.sky_levels)
                        throw std::runtime_error("Invalid native direct emitter winding");
                for (const auto &node : geometry.shadow.opaque_nodes)
                    if (uint64_t(node.first) + node.count > t.faces) throw std::runtime_error("Invalid native direct opaque node");
                for (const auto &face : geometry.shadow.faces)
                    if (uint64_t(face.first) + face.count > t.edges || face.alpha > 1 ||
                        (face.alpha && (!face.width || !face.height || uint64_t(face.canvas) + uint64_t(face.width) * face.height > t.canvas)))
                        throw std::runtime_error("Invalid native direct opaque texture");
                for (const auto &model : geometry.shadow.models)
                    if (model.root < 0 || unsigned(model.root) >= t.opaque_nodes || model.solid > 1 || model.transparent > 1 || model.style < -1 || model.style >= 64)
                        throw std::runtime_error("Invalid native direct opaque model");
                for (const auto &face : batch.legacy_faces)
                    if (face.count < 3 || uint64_t(face.first) + face.count > c.legacy_vertices || face.transparent > 1)
                        throw std::runtime_error("Invalid ZHLT direct opaque face");
                // Native bake admission prevents another full bake from
                // interleaving these stages. A single-use token also rejects
                // stale handoffs after cancellation or a replacement session.
                zhlt_direct_handoff = {}; direct_handoff_token = 0;
                gpu.native_direct_session(client.value, batch, handoff ? &zhlt_direct_handoff : nullptr);
                if (handoff) {
                    if (next_direct_handoff == UINT64_MAX) throw std::runtime_error("ZHLT direct handoff token limit exceeded");
                    direct_handoff_token = ++next_direct_handoff; direct_handoff_faces = c.faces;
                    write_all(client.value, &direct_handoff_token, sizeof direct_handoff_token);
                }
                continue;
            }
            if (header.magic == native_geometry_gpu_magic || header.magic == native_transfers_gpu_magic ||
                header.magic == native_transfer_handoff_gpu_magic) {
                bool handoff = header.magic == native_transfer_handoff_gpu_magic;
                bool building = header.magic != native_geometry_gpu_magic;
                std::string handoff_key;
                LMNativeTransferBatch transfer_batch;
                auto &batch = transfer_batch.geometry;
                auto &config = batch.config;
                if (building) {
                    read_all(client.value, &transfer_batch.config, sizeof transfer_batch.config);
                    config = transfer_batch.config.geometry;
                    const auto &build = transfer_batch.config;
                    if (build.method > 2 || build.rgb > 1 || build.codec > (build.rgb ? 3u : 2u) ||
                        build.shadows > 1 || build.visbytes > MAX_MAP_VISIBILITY || build.world_leaves >= config.leaves ||
                        !std::isfinite(build.translucent_depth) || build.reserved > unsigned(handoff) || header.rows != config.patches)
                        throw std::runtime_error("Invalid native CUDA transfer configuration");
                    if (handoff) {
                        handoff_key.resize(64); read_all(client.value, handoff_key.data(), handoff_key.size());
                        if (handoff_key.find_first_not_of("0123456789abcdef") != std::string::npos || handoff_key == std::string(64, '0'))
                            throw std::runtime_error("Invalid native CUDA transfer handoff key");
                    }
                } else read_all(client.value, &config, sizeof config);
                const auto &t = config.trace;
                if (!header.rows || header.rows > (1u << 20) || header.entries ||
                    !t.nodes || t.nodes > MAX_MAP_NODES || t.opaque_nodes > MAX_MAP_NODES ||
                    t.faces > MAX_MAP_FACES || t.models > MAX_MAP_FACES || t.edges > (1u << 24) ||
                    t.canvas > (1u << 30) || !config.leaves || config.leaves > MAX_MAP_LEAFS ||
                    !config.patches || config.patches > 65535u * 16 || config.vertices > (1u << 24) ||
                    !config.sky_levels || config.sky_levels > 16 || config.sky_vectors > (1u << 22) || config.reserved)
                    throw std::runtime_error("Invalid native CUDA geometry scene");
                auto &scene = batch.shadow;
                size_native_shadow(scene, t);
                batch.bsp.resize(t.nodes); batch.contents.resize(config.leaves); batch.patches.resize(config.patches);
                batch.vertices.resize(size_t(config.vertices) * 3); batch.sky_offsets.resize(size_t(config.sky_levels) + 1);
                batch.sky_normals.resize(size_t(config.sky_vectors) * 3); batch.sky_weights.resize(config.sky_vectors);
                batch.queries.resize(building ? 0 : header.rows);
                lm_geometry_arrays(batch, [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); });
                validate_native_studio(scene);
                if (building) {
                    transfer_batch.leaf_offsets.resize(config.leaves);
                    transfer_batch.vis.resize(transfer_batch.config.visbytes);
                    read_all(client.value, transfer_batch.leaf_offsets.data(), size_t(config.leaves) * 4);
                    read_all(client.value, transfer_batch.vis.data(), transfer_batch.vis.size());
                }
                if (batch.sky_offsets.front() || batch.sky_offsets.back() != config.sky_vectors ||
                    !std::is_sorted(batch.sky_offsets.begin(), batch.sky_offsets.end()))
                    throw std::runtime_error("Invalid native CUDA sky directions");
                for (const auto &patch : batch.patches)
                    if (patch.count < 3 || patch.count > 128 || uint64_t(patch.first) + patch.count > config.vertices ||
                        patch.skylevel >= config.sky_levels || patch.leaf >= config.leaves || patch.back > 1 ||
                        !std::isfinite(patch.plane.area) || patch.plane.area <= 0)
                        throw std::runtime_error("Invalid native CUDA patch winding");
                for (const auto &node : scene.opaque_nodes)
                    if (uint64_t(node.first) + node.count > t.faces)
                        throw std::runtime_error("Invalid native CUDA opaque geometry");
                for (const auto &face : scene.faces)
                    if (uint64_t(face.first) + face.count > t.edges || face.alpha > 1 ||
                        (face.alpha && (!face.width || !face.height ||
                         uint64_t(face.canvas) + uint64_t(face.width) * face.height > t.canvas)))
                        throw std::runtime_error("Invalid native CUDA opaque texture");
                for (const auto &model : scene.models)
                    if (model.root < 0 || unsigned(model.root) >= t.opaque_nodes || model.solid > 1 ||
                        model.style < -1 || model.style >= 64 || model.transparent > 1)
                        throw std::runtime_error("Invalid native CUDA opaque hull");
                for (const auto &query : batch.queries)
                    if (query.patch >= config.patches || !std::isfinite(query.power) || !std::isfinite(query.scale))
                        throw std::runtime_error("Invalid native CUDA geometry query");
                std::vector<LMNativeGeometryResult> results;
                const auto start = Clock::now();
                if (building) gpu.build_native_transfers(transfer_batch, handoff_key);
                else gpu.native_geometry(batch, results);
                GpuReply reply;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                reply.reserved = handoff ? 1u : 0u;
                write_all(client.value, &reply, sizeof reply);
                if (building) {
                    auto send = [&](const auto &values) { write_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                    send(transfer_batch.offsets); send(transfer_batch.transfers); send(transfer_batch.index_counts);
                    send(transfer_batch.indices); send(transfer_batch.encoded); send(transfer_batch.counts);
                } else write_all(client.value, results.data(), results.size() * sizeof(results[0]));
                continue;
            }
            if (header.magic == native_trace_gpu_magic) {
                LMNativeTraceConfig config;
                read_all(client.value, &config, sizeof config);
                if (!header.rows || header.rows > (1u << 24) || header.entries ||
                    !config.nodes || config.nodes > MAX_MAP_NODES || config.opaque_nodes > MAX_MAP_NODES ||
                    config.faces > MAX_MAP_FACES || config.models > MAX_MAP_FACES ||
                    config.edges > (1u << 24) || config.canvas > (1u << 30))
                    throw std::runtime_error("Invalid native CUDA trace scene");
                LMNativeShadowScene scene;
                size_native_shadow(scene, config);
                std::vector<LMTraceRay> rays(header.rows);
                auto receive = [&](auto &values) { read_all(client.value, values.data(), values.size() * sizeof(values[0])); };
                lm_shadow_arrays(scene, receive); receive(rays);
                validate_native_studio(scene);
                for (const auto &node : scene.opaque_nodes)
                    if (uint64_t(node.first) + node.count > config.faces)
                        throw std::runtime_error("Invalid native CUDA opaque node");
                for (const auto &face : scene.faces)
                    if (uint64_t(face.first) + face.count > config.edges || face.alpha > 1 ||
                        (face.alpha && (!face.width || !face.height ||
                         uint64_t(face.canvas) + uint64_t(face.width) * face.height > config.canvas)))
                        throw std::runtime_error("Invalid native CUDA opaque face");
                for (const auto &model : scene.models)
                    if (model.root < 0 || unsigned(model.root) >= config.opaque_nodes ||
                        model.transparent > 1 || model.style < -1 || model.style >= 64)
                        throw std::runtime_error("Invalid native CUDA opaque model");
                std::vector<LMNativeTraceResult> results;
                const auto start = Clock::now();
                gpu.native_trace(scene, config, rays, results);
                GpuReply reply;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, results.data(), results.size() * sizeof(results[0]));
                continue;
            }
            if (header.magic == qrad_transfers_gpu_magic || header.magic == zhlt_transfers_gpu_magic ||
                header.magic == zhlt_resident_transfer_build_gpu_magic) {
                TransferGpuBatch batch;
                batch.zhlt = header.magic != qrad_transfers_gpu_magic;
                const bool resident_only = header.magic == zhlt_resident_transfer_build_gpu_magic;
                std::string handoff_key;
                auto &c = batch.config;
                read_all(client.value, &c, sizeof c);
                if (header.rows != c.patches || header.entries || !c.patches ||
                    c.patches > (batch.zhlt ? 65535u * 4 : MAX_PATCHES) ||
                    !c.nodes || c.nodes > MAX_MAP_NODES || !c.leaves || c.leaves > MAX_MAP_LEAFS || c.world_leaves >= c.leaves ||
                    !c.faces || c.faces > MAX_MAP_FACES || c.visbytes > MAX_MAP_VISIBILITY ||
                    c.marks > MAX_MAP_MARKSURFACES || c.first_brush_face > c.faces || c.previous_rows > MAX_PATCHES)
                    throw std::runtime_error("Invalid CUDA transfer scene");
                batch.bsp.resize(c.nodes); batch.nodes.resize(c.nodes); batch.leaf_offsets.resize(c.leaves);
                batch.face_offsets.resize(size_t(c.faces) + 1); batch.face_leaves.resize(c.marks);
                batch.patches.resize(c.patches); batch.vis.resize(c.visbytes);
                auto receive = [&](auto &values) {
                    read_all(client.value, values.data(), values.size() * sizeof(values[0]));
                };
                receive(batch.bsp); receive(batch.nodes); receive(batch.leaf_offsets); receive(batch.face_offsets);
                receive(batch.face_leaves); receive(batch.patches); receive(batch.vis);
                if (batch.zhlt) {
                    read_all(client.value, &batch.native, sizeof batch.native);
                    const auto &n = batch.native;
                    if (n.opaque_faces > MAX_MAP_FACES || n.vertices > (1u << 24) ||
                        n.rgb > 1 || n.shadows > 1 || n.method > 2 || c.previous_rows)
                        throw std::runtime_error("Invalid ZHLT CUDA shadow configuration");
                    batch.opaque.resize(n.opaque_faces); batch.vertices.resize(size_t(n.vertices) * 3);
                    receive(batch.opaque); receive(batch.vertices);
                    for (const auto &face : batch.opaque)
                        if (face.count < 3 || uint64_t(face.first) + face.count > n.vertices ||
                            face.face < 0 || face.face >= int(c.faces) || face.transparent > 1)
                            throw std::runtime_error("Invalid ZHLT CUDA opaque face");
                }
                if (c.previous_rows) {
                    batch.mapping.resize(c.patches);
                    batch.previous.resize(visibility_size(c.previous_rows));
                    receive(batch.mapping); receive(batch.previous);
                }
                handoff_key.resize(64); read_all(client.value, handoff_key.data(), handoff_key.size());
                if (handoff_key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid transfer handoff key");
                if (handoff_key == std::string(64, '0')) handoff_key.clear();
                if (batch.face_offsets.front() || batch.face_offsets.back() != c.marks ||
                    !std::is_sorted(batch.face_offsets.begin(), batch.face_offsets.end()))
                    throw std::runtime_error("Invalid CUDA face membership offsets");
                for (auto leaf : batch.face_leaves)
                    if (leaf >= c.leaves) throw std::runtime_error("Invalid CUDA face leaf");
                for (const auto &patch : batch.patches)
                    // QRAD retains zero-area patches from narrow-face cleanup, and
                    // ZHLT keeps degenerate faces' patches unsubdivided
                    // (de_survivor, dod_charlie). Their transfer weights follow
                    // the original math: a zero area sends and receives nothing,
                    // and the 0.4 cap divides only by positive areas.
                    if (patch.face >= c.faces || patch.sky > 1 || !std::isfinite(patch.area) || patch.area < 0)
                        throw std::runtime_error("Invalid CUDA transfer patch");
                for (int mapped : batch.mapping)
                    if (mapped < -1 || mapped >= int(c.previous_rows))
                        throw std::runtime_error("Invalid CUDA visibility cache mapping");
                const auto start = Clock::now();
                gpu.build_transfers(batch, handoff_key, resident_only);
                GpuReply reply;
                reply.reserved = handoff_key.empty() ? 0u : 1u;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                auto send = [&](const auto &values) {
                    write_all(client.value, values.data(), values.size() * sizeof(values[0]));
                };
                send(batch.offsets);
                if (batch.zhlt && !resident_only) {
                    send(batch.native_weights); send(batch.native_index_counts); send(batch.native_indices);
                }
                else if (!batch.zhlt) { send(batch.transfers); send(batch.matrix); }
                send(batch.counts);
                continue;
            }
            if (header.magic == qrad_direct_gpu_magic) {
                DirectGpuBatch batch;
                read_all(client.value, &batch.config, sizeof batch.config);
                auto &config = batch.config;
                uint32_t counts[2];
                read_all(client.value, counts, sizeof counts);
                if (!header.rows || header.rows > (1u << 24) || header.entries > (1u << 20) ||
                    !counts[0] || counts[0] > (1u << 20) || counts[1] > MAX_PATCHES ||
                    !config.nodes || config.nodes > MAX_MAP_NODES || !config.leaves ||
                    config.leaves > MAX_MAP_LEAFS || !config.faces || config.faces > MAX_MAP_FACES ||
                    config.visbytes > MAX_MAP_VISIBILITY || config.styled > 1 || config.fixed_styles > 1 || config.world_leaves >= config.leaves ||
                    config.bounces > 100 || config.cache > 1 || !std::isfinite(config.coring) || !std::isfinite(config.indirect_sun))
                    throw std::runtime_error("Invalid CUDA direct-light batch");
                std::string sample_key(64, '\0');
                read_all(client.value, sample_key.data(), sample_key.size());
                if (sample_key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid QRAD sample scene key");
                batch.samples_reused = config.cache && sample_key == qrad_sample_key &&
                    header.rows == qrad_sample_scene.queries.size() && counts[0] == qrad_sample_scene.groups.size() &&
                    config.nodes == qrad_sample_scene.config.nodes && config.leaves == qrad_sample_scene.config.leaves &&
                    config.faces == qrad_sample_scene.config.faces && config.visbytes == qrad_sample_scene.config.visbytes &&
                    config.world_leaves == qrad_sample_scene.config.world_leaves;
                GpuReply ready; ready.status = batch.samples_reused ? 0 : 1;
                write_all(client.value, &ready, sizeof ready);
                if (batch.samples_reused) move_qrad_direct_samples(qrad_sample_scene, batch);
                else {
                    batch.nodes.resize(config.nodes); batch.leaf_offsets.resize(config.leaves);
                    batch.vis.resize(config.visbytes); batch.queries.resize(header.rows);
                    batch.groups.resize(counts[0]); batch.face_offsets.resize(size_t(config.faces) + 1);
                }
                batch.lights.resize(header.entries);
                batch.patches.resize(counts[1]);
                batch.baselight.resize(size_t(config.faces) * 3);
                batch.target_styles.resize(size_t(config.faces) * 4);
                auto receive = [&](auto &values) {
                    gpu.qrad_profile().service("direct receive", [&] {
                        read_all(client.value, values.data(), values.size() * sizeof(values[0]));
                    });
                };
                if (!batch.samples_reused) { receive(batch.nodes); receive(batch.leaf_offsets); receive(batch.vis); }
                receive(batch.lights);
                if (!batch.samples_reused) { receive(batch.queries); receive(batch.groups); }
                else {
                    Bytes masks(batch.groups.size()); receive(masks);
                    for (size_t i = 0; i < masks.size(); ++i) {
                        if (masks[i] > 1 && masks[i] != 255) throw std::runtime_error("Invalid QRAD sampling mask");
                        batch.groups[i].membership = masks[i] == 255 ? -1 : masks[i];
                    }
                }
                receive(batch.patches);
                if (!batch.samples_reused) receive(batch.face_offsets);
                receive(batch.baselight); receive(batch.sky); receive(batch.target_styles);
                if (config.fixed_styles) for (unsigned face = 0; face < config.faces; ++face) {
                    const auto *styles = batch.target_styles.data() + size_t(face) * 4;
                    if (styles[0] != 0) throw std::runtime_error("Invalid QRAD target base style");
                    for (unsigned slot = 1; slot < 4; ++slot)
                        if (styles[slot] != 255 && (styles[slot - 1] == 255 ||
                            std::find(styles, styles + slot, styles[slot]) != styles + slot))
                            throw std::runtime_error("Invalid QRAD target style slots");
                }
                if (batch.face_offsets.front() || batch.face_offsets.back() != batch.groups.size() ||
                    !std::is_sorted(batch.face_offsets.begin(), batch.face_offsets.end()))
                    throw std::runtime_error("Invalid CUDA direct face offsets");
                for (const auto &light : batch.lights)
                    if (light.leaf <= 0 || unsigned(light.leaf) >= config.leaves ||
                        light.type < 0 || light.type > 3 || light.style < 0 || light.style > 255)
                        throw std::runtime_error("Invalid CUDA direct light");
                if (!batch.samples_reused) for (const auto &query : batch.queries)
                    if (query.face >= config.faces || query.leaf < -1 ||
                        query.leaf >= int(config.leaves) || !query.weight || query.weight > 16)
                        throw std::runtime_error("Invalid CUDA direct query");
                if (!batch.samples_reused) for (const auto &group : batch.groups)
                    if (group.face >= config.faces || !group.count || group.count > 9 ||
                        uint64_t(group.first) + group.count > batch.queries.size() ||
                        group.membership < -1 || group.membership > 1)
                        throw std::runtime_error("Invalid CUDA direct sample group");
                for (const auto &patch : batch.patches)
                    if (patch.face >= config.faces)
                        throw std::runtime_error("Invalid CUDA direct patch");
                const auto start = Clock::now();
                bool base_only = !config.styled;
                if (config.fixed_styles) {
                    base_only = true;
                    for (unsigned face = 0; face < config.faces; ++face)
                        for (unsigned slot = 1; slot < 4; ++slot)
                            base_only &= batch.target_styles[size_t(face) * 4 + slot] == 255;
                }
                auto reply_with = [&](auto &result) {
                    Bytes styles, membership;
                    uint64_t cached_pairs = 0;
                    gpu.qrad_profile().service("direct calculation", [&] {
                        cached_pairs = gpu.direct(batch, result, styles, membership);
                    });
                    for (const auto &sample : result) for (const auto &style : sample.light)
                        for (float value : style) if (!std::isfinite(value))
                            throw std::runtime_error("CUDA direct lighting produced non-finite samples");
                    GpuReply reply; reply.reserved = base_only;
                    reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                    write_all(client.value, &reply, sizeof reply);
                    write_all(client.value, &cached_pairs, sizeof cached_pairs);
                    auto send = [&](const auto &values) {
                        gpu.qrad_profile().service("direct send", [&] {
                            write_all(client.value, values.data(), values.size() * sizeof(values[0]));
                        });
                    };
                    send(result); send(styles); send(membership); send(batch.patches);
                    gpu.qrad_profile().save(0, 0, 0);
                };
                if (base_only) { std::vector<LMQradDirectBaseResult> result; reply_with(result); }
                else { std::vector<LMQradDirectResult> result; reply_with(result); }
                const uint64_t sample_bytes = uint64_t(batch.nodes.size()) * sizeof(LMTraceNode) +
                    uint64_t(batch.leaf_offsets.size() + batch.face_offsets.size()) * 4 + batch.vis.size() +
                    uint64_t(batch.queries.size()) * sizeof(LMQradDirectSample) +
                    uint64_t(batch.groups.size()) * sizeof(LMQradDirectGroup);
                qrad_sample_scene = {};
                qrad_sample_key.clear();
                if (config.cache && sample_bytes <= (256u << 20)) {
                    qrad_sample_scene.config = config;
                    move_qrad_direct_samples(batch, qrad_sample_scene);
                    qrad_sample_key = sample_key;
                }
                continue;
            }
            if (header.magic == encode_gpu_magic || header.magic == qrad_encode_bytes_gpu_magic ||
                header.magic == qrad_encode_base_gpu_magic || header.magic == zhlt_encode_bytes_gpu_magic) {
                if (!header.rows || header.rows > (1u << 24) || header.entries)
                    throw std::runtime_error("Invalid CUDA encoding batch");
                LMEncodeConfig config;
                read_all(client.value, &config, sizeof config);
                const bool base_only = header.magic == qrad_encode_base_gpu_magic;
                const bool compact = header.magic != encode_gpu_magic;
                const bool zhlt_bytes = header.magic == zhlt_encode_bytes_gpu_magic;
                if (compact && (config.qrad != unsigned(!zhlt_bytes) || config.additive_styles || config.draw_overload || config.zhlt_local))
                    throw std::runtime_error("Compact encoding requires ordinary QRAD or ZHLT lighting");
                if (config.additive_styles > 1 || config.draw_overload > 1 || config.qrad > 1 || config.zhlt_local > 1 ||
                    config.jitter_mode > 2 || (config.jitter_mode && !config.additive_styles) ||
                    config.jitter_groups > header.rows || (config.qrad && config.jitter_groups) ||
                    (config.zhlt_local && (config.qrad || config.additive_styles || config.draw_overload ||
                     !std::isfinite(config.direct_scale) || config.direct_scale < 0)) ||
                    !std::isfinite(config.preclip) || !std::isfinite(config.postclip) ||
                    !std::isfinite(config.minimum))
                    throw std::runtime_error("Invalid CUDA encoding mode");
                for (int c = 0; c < 3; ++c)
                    if (!std::isfinite(config.scale[c]) || config.scale[c] < 0 ||
                        !std::isfinite(config.gamma[c]) || config.gamma[c] <= 0 ||
                        !std::isfinite(config.colour_jitter[c]) || !std::isfinite(config.mono_jitter[c]))
                        throw std::runtime_error("Invalid CUDA encoding scale or gamma");
                const bool jitter = std::any_of(config.colour_jitter, config.colour_jitter + 3, [](float value) { return value != 0; }) ||
                    std::any_of(config.mono_jitter, config.mono_jitter + 3, [](float value) { return value != 0; });
                if (jitter != bool(config.jitter_groups)) throw std::runtime_error("CUDA jitter requires complete face ranges");
                auto encode_reply = [&](auto &samples, auto &result) {
                    samples.resize(header.rows);
                    gpu.qrad_profile().service("encoding receive", [&] {
                        read_all(client.value, samples.data(), samples.size() * sizeof(samples[0]));
                    });
                    constexpr unsigned slots = sizeof(samples[0].light) / sizeof(samples[0].light[0]);
                    for (const auto &sample : samples) {
                        if (!sample.styles || sample.styles > slots || !std::isfinite(sample.floor))
                            throw std::runtime_error("Invalid CUDA encoding sample");
                        if constexpr (slots == 4) if (config.zhlt_local) {
                            if (sample.styles != 1) throw std::runtime_error("Local ZHLT encoding requires style zero");
                            for (unsigned c = 0; c < 3; ++c)
                                if (!std::isfinite(sample.light[1][c]) || !std::isfinite(sample.indirect[c]))
                                    throw std::runtime_error("Invalid local ZHLT emission or indirect light");
                        }
                        if (config.qrad) for (float value : sample.indirect)
                            if (!std::isfinite(value)) throw std::runtime_error("Invalid QRAD indirect encoding value");
                        for (unsigned s = 0; s < sample.styles; ++s)
                            for (float value : sample.light[s])
                                if (!std::isfinite(value))
                                    throw std::runtime_error("Invalid CUDA encoding value");
                    }
                    std::vector<LMEncodeJitterGroup> groups(config.jitter_groups);
                    read_all(client.value, groups.data(), groups.size() * sizeof(groups[0]));
                    unsigned expected = 0;
                    for (const auto &group : groups) {
                        if (!group.count || group.first != expected || uint64_t(group.first) + group.count > samples.size())
                            throw std::runtime_error("Invalid CUDA jitter face range");
                        for (unsigned i = 1; i < group.count; ++i)
                            if (samples[group.first + i].styles != samples[group.first].styles)
                                throw std::runtime_error("CUDA jitter face styles differ");
                        expected += group.count;
                    }
                    if (!groups.empty() && expected != samples.size()) throw std::runtime_error("Incomplete CUDA jitter ranges");
                    const auto start = Clock::now();
                    gpu.qrad_profile().service("encoding calculation", [&] {
                        gpu.encode(samples, config, result, groups);
                    });
                    GpuReply reply;
                    reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                    write_all(client.value, &reply, sizeof reply);
                    gpu.qrad_profile().service("encoding send", [&] {
                        write_all(client.value, result.data(), result.size() * sizeof(result[0]));
                    });
                    gpu.qrad_profile().save(0, 0, 0);
                };
                if (base_only) {
                    std::vector<LMQradEncodeBaseSample> samples;
                    std::vector<LMQradEncodeBaseBytes> result; encode_reply(samples, result);
                } else {
                    std::vector<LMEncodeSample> samples;
                    if (compact) { std::vector<LMEncodeBytes> result; encode_reply(samples, result); }
                    else { std::vector<LMEncodeResult> result; encode_reply(samples, result); }
                }
                continue;
            }
            if (header.magic == native_resident_transfers_gpu_magic) {
                if (!header.rows || header.rows > lm::zhlt_limits.patches || header.entries)
                    throw std::runtime_error("Invalid resident native transfer lookup");
                NativeGpuConfig config; read_all(client.value, &config, sizeof config);
                std::string key(64, '\0'); read_all(client.value, key.data(), key.size());
                if (config.mode > 1 || config.bounce_dynamic > 1 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid resident native transfer key");
                bool found = false; auto entries = gpu.resident_native_entries(key, header.rows, found);
                GpuReply reply; reply.status = found ? 3 : 0;
                write_all(client.value, &reply, sizeof reply); write_all(client.value, &entries, sizeof entries);
                continue;
            }
            if (header.magic == native_gpu_magic || header.magic == native_bounces_gpu_magic) {
                if (!header.rows || header.rows > 65535u * 16 ||
                    header.entries > uint64_t(header.rows) * header.rows || header.entries > (1ULL << 28))
                    throw std::runtime_error("Invalid native CUDA request");
                NativeGpuConfig config;
                read_all(client.value, &config, sizeof config);
                if (config.mode > 1 || config.bounce_dynamic > 1)
                    throw std::runtime_error("Invalid native CUDA mode");
                NativeGpuRun run;
                if (header.magic == native_bounces_gpu_magic) {
                    read_all(client.value, &run, sizeof run);
                    if (!run.bounces || run.bounces > 100 || run.reserved ||
                        !std::isfinite(run.epsilon) || run.epsilon <= 0 ||
                        !std::isfinite(run.transfer_scale) || run.transfer_scale <= 0)
                        throw std::runtime_error("Invalid native CUDA bounce run");
                }
                std::string key(64, '\0');
                read_all(client.value, key.data(), key.size());
                if (key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid native transfer signature");
                if (key == std::string(64, '0')) key.clear();
#ifdef RB_GPU_TESTS
                if (config.mode) if (const char *fault = getenv("RB_TEST_GPU_FAULT"); fault && !strcmp(fault, "transferhandoff"))
                    gpu.invalidate_native_transfer_test_key();
#endif
                bool reuse = gpu.has_native_transfers(key, header.rows, header.entries);
                GpuReply reply;
                reply.status = reuse ? 3 : 1;
                write_all(client.value, &reply, sizeof reply);
                auto start = Clock::now();
                std::vector<uint32_t> offsets;
                std::vector<LMNativeTransfer> transfers;
                if (!reuse) {
                    offsets.resize(size_t(header.rows) + 1);
                    transfers.resize(header.entries);
                    read_all(client.value, offsets.data(), offsets.size() * sizeof(uint32_t));
                    read_all(client.value, transfers.data(), transfers.size() * sizeof(LMNativeTransfer));
                    if (offsets.front() || offsets.back() != transfers.size() ||
                        !std::is_sorted(offsets.begin(), offsets.end()))
                        throw std::runtime_error("Invalid native CSR offsets");
                    for (const auto &t : transfers)
                        if (t.source >= header.rows || t.style < -1 || t.style >= 64 ||
                            !std::all_of(t.weight, t.weight + 3, [](float v) { return std::isfinite(v); }))
                            throw std::runtime_error("Invalid native transfer");
                }
                std::vector<LMNativePatch> patches(header.rows);
                read_all(client.value, patches.data(), patches.size() * sizeof(LMNativePatch));
                if (config.mode)
                    for (const auto &p : patches) {
                        if (p.bouncestyle < -1 || p.bouncestyle >= 64)
                            throw std::runtime_error("Invalid native bounce style");
                        for (unsigned s = 0; s < 4; ++s)
                            if ((p.totalstyle[s] != 255 && p.totalstyle[s] >= 64) ||
                                (p.directstyle[s] != 255 && p.directstyle[s] >= 64))
                                throw std::runtime_error("Invalid native light style");
                    }
                std::vector<float> output;
                if (header.magic == native_bounces_gpu_magic) {
                    gpu.calculate_native_bounces(offsets, transfers, patches, config, run, key, reuse);
                    reply.status = 0;
                    reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                    write_all(client.value, &reply, sizeof reply);
                    write_all(client.value, patches.data(), patches.size() * sizeof(LMNativePatch));
                    continue;
                }
                gpu.calculate_native(offsets, transfers, patches, config, output, key, reuse);
                reply.status = 0;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, output.data(), output.size() * sizeof(float));
                continue;
            }
            if (header.magic == qrad_interpolation_gpu_magic || header.magic == qrad_resident_interpolation_gpu_magic) {
                if (!header.rows || header.rows > (1u << 20) || !header.entries ||
                    header.entries > MAX_PATCHES)
                    throw std::runtime_error("Invalid CUDA interpolation request");
                std::string key(64, '\0'); read_all(client.value, key.data(), key.size());
                if (key == std::string(64, '\0')) key.clear();
                else if (key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid QRAD interpolation key");
                const bool reused = gpu.has_plans(key, header.rows, unsigned(header.entries));
                GpuReply reply;
                reply.status = reused ? 0 : 1;
                write_all(client.value, &reply, sizeof reply);
                if (!reused && header.magic == qrad_resident_interpolation_gpu_magic) continue;
                auto start = Clock::now();
                std::vector<LMIndirectSample> plans;
                if (!reused) {
                    plans.resize(header.rows);
                    read_all(client.value, plans.data(), plans.size() * sizeof(LMIndirectSample));
                    for (const auto &plan : plans)
                        if (!valid_indirect_plan(plan, header.entries))
                            throw std::runtime_error("Invalid CUDA interpolation plan");
                }
                std::vector<float> light(header.entries * 3);
                read_all(client.value, light.data(), light.size() * sizeof(float));
                std::vector<LMIndirectResult> result;
                gpu.interpolate(plans, light, result, key, reused);
                reply.status = 0;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, result.data(), result.size() * sizeof(LMIndirectResult));
                continue;
            }
            if (header.magic == 0x4c4d5432) {
                if (!header.rows || header.rows > (1u << 20) || !header.entries ||
                    header.entries > MAX_MAP_NODES)
                    throw std::runtime_error("Invalid CUDA ray batch");
                GpuReply reply;
                reply.status = 1;
                write_all(client.value, &reply, sizeof reply);
                auto start = Clock::now();
                std::vector<LMTraceNode> nodes(header.entries);
                read_all(client.value, nodes.data(), nodes.size() * sizeof(LMTraceNode));
                std::vector<LMTraceRay> rays(header.rows);
                read_all(client.value, rays.data(), rays.size() * sizeof(LMTraceRay));
                Bytes result;
                gpu.trace(nodes, rays, result);
                reply.status = 0;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, result.data(), result.size());
                continue;
            }
            if ((header.magic != 0x4c4d4732 && header.magic != 0x4c4d4733 && header.magic != qrad_bounces_gpu_magic) || !header.rows || header.rows > MAX_PATCHES ||
                header.entries > uint64_t(header.rows) * header.rows || header.entries > (1ULL << 28))
                throw std::runtime_error("Invalid CUDA request");
            std::string key;
            NativeGpuRun run;
            if (header.magic == qrad_bounces_gpu_magic) {
                read_all(client.value, &run, sizeof run);
                if (!run.bounces || run.bounces > 100 || run.reserved ||
                    !std::isfinite(run.transfer_scale) || run.transfer_scale <= 0)
                    throw std::runtime_error("Invalid QRAD CUDA bounce run");
            }
            if (header.magic == 0x4c4d4733 || header.magic == qrad_bounces_gpu_magic) {
                key.resize(64);
                read_all(client.value, key.data(), key.size());
                if (key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid transfer signature");
                if (key == std::string(64, '0')) key.clear();
            }
            bool reuse = gpu.has_transfers(key, header.rows, header.entries);
            GpuReply reply;
            reply.status = reuse ? 3 : 1;
            write_all(client.value, &reply, sizeof reply);
            auto start = Clock::now();
            std::vector<uint32_t> offsets, transfers;
            if (!reuse) {
                offsets.resize(header.rows + 1);
                transfers.resize(header.entries);
                read_all(client.value, offsets.data(), offsets.size() * 4);
                read_all(client.value, transfers.data(), transfers.size() * 4);
                if (offsets.front() || offsets.back() != transfers.size() ||
                    !std::is_sorted(offsets.begin(), offsets.end()))
                    throw std::runtime_error("Invalid CSR offsets");
                for (auto t : transfers)
                    if ((t & 65535u) >= header.rows)
                        throw std::runtime_error("Invalid CSR source");
            }
            if (header.magic == qrad_bounces_gpu_magic) {
                std::vector<LMQradBouncePatch> patches(header.rows);
                read_all(client.value, patches.data(), patches.size() * sizeof(LMQradBouncePatch));
                gpu.calculate_bounces(offsets, transfers, patches, run, key, reuse);
                reply.status = 0;
                reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
                write_all(client.value, &reply, sizeof reply);
                write_all(client.value, patches.data(), patches.size() * sizeof(LMQradBouncePatch));
                continue;
            }
            std::vector<float> emission(header.rows * 3), output;
            read_all(client.value, emission.data(), emission.size() * 4);
            gpu.calculate(offsets, transfers, emission, output, key, reuse);
            reply.status = 0;
            reply.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            write_all(client.value, &reply, sizeof reply);
            write_all(client.value, output.data(), output.size() * 4);
        } catch (const std::exception &e) {
            std::cerr << e.what() << '\n';
            GpuReply reply;
            reply.status = 2;
            try {
                write_all(client.value, &reply, sizeof reply);
            } catch (...) {
            }
        }
    }
}
void lm::qrad_geometry_error_self_test() {
    GPU gpu;
    QradGeometryBatch batch;
    batch.config.faces = batch.config.order = 1;
    batch.config.edges = 129; batch.config.maxchop = 64; batch.config.minchop = 32;
    batch.faces.resize(1); batch.edges.resize(129); batch.order = {0}; batch.edge_offsets = {0};
    auto &face = batch.faces[0]; face.active = 1; face.normal[0] = 1;
    for (unsigned count : {0u, 1u, 2u, 129u}) {
        face.count = count;
        bool rejected = false;
        try { gpu.qrad_geometry(batch); }
        catch (const std::runtime_error &e) {
            const std::string message = e.what();
            rejected = message.find("during patch counting at face 0: input winding must have 3 to 128 points") != std::string::npos &&
                message.find("(" + std::to_string(count) + " winding points;") != std::string::npos;
            if (!rejected) throw;
        }
        if (!rejected) throw std::runtime_error("QRAD CUDA accepted an invalid original winding");
    }
    face.active = 0;
    gpu.qrad_geometry(batch);
    if (batch.totals.patches || batch.totals.vertices)
        throw std::runtime_error("QRAD CUDA retained geometry or an error from a previous request");
}
void lm::qrad_geometry_cache_self_test() {
    GPU gpu;
    QradGeometryBatch input;
    input.config.faces = input.config.order = 1;
    input.config.edges = input.config.occurrences = 4; input.config.edge_ids = 5;
    input.config.maxchop = 64; input.config.minchop = 32; input.config.extra = 1;
    input.faces.resize(1); input.edges.resize(4); input.order = {0};
    input.edge_offsets = {0, 0, 1, 2, 3, 4}; input.occurrences = {0, 0, 0, 0};
    auto &face = input.faces[0]; face.active = 1; face.normal[2] = 1; face.count = 4;
    face.texture[0][0] = face.texture[1][1] = 1;
    face.emission[0] = 80; face.emission[1] = 50; face.emission[2] = 20;
    const float outline[4][3]{{0, 0, 0}, {0, 128, 0}, {128, 128, 0}, {128, 0, 0}};
    for (unsigned i = 0; i < 4; ++i) {
        auto &edge = input.edges[i]; edge.index = int(i + 1);
        memcpy(edge.vertex[0], outline[i], 12); memcpy(edge.vertex[1], outline[(i + 1) % 4], 12);
    }
    unsigned checked = 0;
    auto run = [&](QradGeometryBatch source, bool cache, bool expected_hit) {
        auto actual = source, expected = source;
        if (gpu.qrad_geometry(actual, cache) != expected_hit)
            throw std::runtime_error("QRAD geometry cache admission or eviction changed");
        gpu.qrad_geometry(expected, false);
        auto equal = [](const auto &a, const auto &b) {
            return a.size() == b.size() && (!a.size() || !memcmp(a.data(), b.data(), a.size() * sizeof(a[0])));
        };
        if (memcmp(&actual.totals, &expected.totals, sizeof actual.totals) ||
            !equal(actual.face_results, expected.face_results) || !equal(actual.edge_results, expected.edge_results) ||
            !equal(actual.patches, expected.patches) || !equal(actual.vertices, expected.vertices))
            throw std::runtime_error("Replayed QRAD geometry differs from a fresh CUDA build");
        ++checked;
        return actual.totals.patches;
    };
    run(input, false, false);
    const auto lit = run(input, true, false);
    input.faces[0].emission[0] = 0; input.faces[0].emission[1] = 0; input.faces[0].emission[2] = 900;
    run(input, true, true);
    run(input, false, false);
    input.faces[0].emission[2] = -0.0f;
    const auto dark = run(input, true, false);
    if (lit <= dark) throw std::runtime_error("Emitting-face fixture did not change QRAD subdivision");
    input.faces[0].emission[0] = -0.0f; run(input, true, true);
    input.faces[0].emission[0] = -10; run(input, true, true);
    for (unsigned i = 1; i <= 5; ++i) {
        auto shifted = input; shifted.faces[0].offset[0] = float(i * 64);
        run(shifted, true, false);
    }
    run(input, true, false);
    auto changed = input; changed.config.minchop = 16; run(changed, true, false);
    changed = input; changed.config.extra = 0; run(changed, true, false);
    changed = input; changed.config.smoothing = .7f; run(changed, true, false);
    changed = input; changed.faces[0].texture[0][0] = 2; run(changed, true, false);
    changed = input; changed.edges[0].vertex[0][0] = 8; run(changed, true, false);
    std::cout << "QRAD geometry reuse: " << checked
              << " exact fresh-build comparisons; colors, signed zero, emitting status, offsets, settings, edges and eviction passed\n";
}
void lm::qrad_interpolation_self_test() {
    GPU gpu;
    QradPlanBatch batch;
    batch.config = {1, 0, 0, 2050, 3};
    batch.faces.resize(1); batch.faces[0].normal[2] = 1;
    batch.roots = {0}; batch.offsets = {0, 3};
    batch.next.resize(2050); batch.origins.resize(2050 * 3);
    for (unsigned i = 0; i < 2050; ++i) {
        batch.next[i] = i == 2049 ? ~0u : i + 1;
        batch.origins[i * 3] = float(i);
    }
    batch.positions = {-2, 0, 0, .5f, 0, 0, 2051, 0, 0};
    gpu.qrad_plans(batch);
    const auto &a = batch.plans[0], &b = batch.plans[1], &c = batch.plans[2];
    if (a.kind != 1 || a.patch[0] != 0 || b.kind != 3 || b.patch[0] != 0 ||
        b.patch[1] != 1 || b.x != .5f || c.kind != 1 || c.patch[0] != 2049)
        throw std::runtime_error("QRAD growing interpolation workspace lost or reordered patches");
    // Reusing the service must not retain the overflow/error state.
    batch.roots[0] = 2049;
    gpu.qrad_plans(batch);
    for (const auto &plan : batch.plans)
        if (plan.kind != 1 || plan.patch[0] != 2049)
            throw std::runtime_error("QRAD interpolation workspace retained stale state");
    // Adjacent faces occupy different warps, including a partial final block.
    // Regular grids have equal distances/angles; the permuted linked lists
    // ensure ties use QRAD's traversal order rather than numeric patch IDs.
    for (unsigned variant = 0; variant < 3; ++variant) {
        QradPlanBatch tied;
        const unsigned counts[]{31, 32, 33, 65, 257};
        tied.config.faces = 5;
        tied.faces.resize(5); tied.roots.resize(5); tied.offsets.push_back(0);
        std::vector<LMIndirectSample> reference;
        for (unsigned face = 0; face < 5; ++face) {
            auto &normal = tied.faces[face].normal;
            normal[variant] = variant == 1 ? -1.0f : 1.0f;
            unsigned first = unsigned(tied.next.size()), count = counts[face];
            tied.next.resize(first + count); tied.origins.resize(size_t(first + count) * 3);
            std::vector<uint32_t> order(count);
            for (unsigned i = 0; i < count; ++i) {
                // All counts are coprime with 17.
                order[i] = first + (i * 17) % count;
                float point[3]{};
                point[(variant + 1) % 3] = float(i % 17) * 2 - 16;
                point[(variant + 2) % 3] = float(i / 17) * 2 - 8;
                if (variant == 2 && i % 19 == 0) point[(variant + 1) % 3] += .0001f;
                memcpy(tied.origins.data() + size_t(first + i) * 3, point, sizeof point);
                memcpy(patches[first + i].origin, point, sizeof point);
            }
            tied.roots[face] = order.front();
            for (unsigned i = 0; i < count; ++i) tied.next[order[i]] = i + 1 == count ? ~0u : order[i + 1];
            const unsigned samples = 37, start = unsigned(tied.positions.size() / 3);
            for (unsigned i = 0; i < samples; ++i) {
                float point[3]{};
                point[(variant + 1) % 3] = float(i % 9) * 2.5f - 18;
                point[(variant + 2) % 3] = float(i / 9) * 3.5f - 10;
                tied.positions.insert(tied.positions.end(), point, point + 3);
            }
            tied.offsets.push_back(start + samples);
            reference.resize(start + samples);
            lm_reference_plan_samples(normal, order.data(), count, tied.positions.data() + size_t(start) * 3,
                                      samples, reference.data() + start);
        }
        tied.config.patches = unsigned(tied.next.size()); tied.config.samples = unsigned(reference.size());
        gpu.qrad_plans(tied);
        if (memcmp(tied.plans.data(), reference.data(), reference.size() * sizeof(LMIndirectSample)))
            throw std::runtime_error("QRAD parallel interpolation changed a tied CPU plan in variant " + std::to_string(variant));
    }
}
void lm::zhlt_texlight_self_test() {
    GPU gpu;
    std::vector<LMZhltTexlightInput> input{
        {{-0.0f, 0, 0, 0}, 1},
        {{std::numeric_limits<float>::denorm_min(), 0, 0, 0}, 1},
        {{std::numeric_limits<float>::max(), -0.0f, -17.25f, 0}, 3},
        {{255, 127.5f, 63.75f, 100}, 4},
        {{1.0e35f, -1.0e35f, 1.0e-30f, 1.0e-30f}, 4},
        {{255, -255, -0.0f, 0}, 4}
    };
    uint32_t state = 0x374bac21;
    for (unsigned i = 0; i < 1003; ++i) {
        LMZhltTexlightInput value{}; value.arguments = i % 3 == 0 ? 1 : i % 3 == 1 ? 3 : 4;
        for (float &component : value.value) {
            state = state * 1664525u + 1013904223u;
            component = float(state % 327681) / 1024.0f;
        }
        input.push_back(value);
    }
    std::vector<float> actual; gpu.convert_zhlt_texlights(input, actual);
    bool distinguishes_float_arithmetic = false;
    for (size_t i = 0; i < input.size(); ++i) for (unsigned c = 0; c < 3; ++c) {
        const auto &recipe = input[i]; float raw = recipe.value[recipe.arguments == 1 ? 0 : c];
        float expected = raw;
        if (recipe.arguments == 4) {
            expected *= recipe.value[3] / 255.0;
            float point_light_order = (raw / 255.0f) * recipe.value[3];
            distinguishes_float_arithmetic |= memcmp(&expected, &point_light_order, sizeof expected) != 0;
        }
        if (memcmp(&expected, &actual[i * 3 + c], sizeof expected))
            throw std::runtime_error("ZHLT CUDA numeric texlight conversion differs at recipe " + std::to_string(i));
    }
    if (!distinguishes_float_arithmetic) throw std::runtime_error("Texlight fixture does not distinguish float/double rounding");
    std::cout << "ZHLT CUDA texlights: 1009 recipes, exact rounding, signed zero and batch tails passed\n";
}
#include "encoding_jitter_tests.h"
#include "vhlt_propagation_tests.h"
void lm::vhlt_sample_propagation_self_test() {
    GPU gpu; check_vhlt_sample_propagation(gpu);
}
void lm::gpu_encoding_self_test() {
    static_assert(sizeof(LMEncodeBytes) == 12 && sizeof(LMEncodeResult) == 60);
    GPU gpu;
    check_glibc_encoding_jitter(gpu);
    for (unsigned mode = 0; mode < 3; ++mode) {
        LMEncodeConfig config{};
        config.qrad = mode == 0; config.additive_styles = mode == 2;
        config.preclip = mode == 2 ? -1.0f : 255.0f;
        config.postclip = mode == 2 ? 240.0f : -1.0f;
        for (unsigned c = 0; c < 3; ++c) {
            config.scale[c] = mode ? .7f + float(c) * .4f : 1.1f;
            config.gamma[c] = mode ? .5f + float(c) * .25f : .5f;
        }
        for (unsigned count : {0u, 1u, 257u, 8195u, 257u, 1u}) {
            std::vector<LMEncodeSample> input(count);
            for (unsigned i = 0; i < count; ++i) {
                auto &sample = input[i]; sample.styles = 1 + i % 4;
                sample.floor = float(i % 9) / 8;
                for (unsigned c = 0; c < 3; ++c) {
                    sample.indirect[c] = float((i * 7 + c * 31) % 80) - 20;
                    for (unsigned s = 0; s < sample.styles; ++s)
                        sample.light[s][c] = float((i * 17 + s * 73 + c * 19) % 1024) - 64;
                }
            }
            std::vector<LMEncodeResult> full;
            std::vector<LMEncodeBytes> compact;
            gpu.encode(input, config, full);
            gpu.encode(input, config, compact);
            for (unsigned i = 0; i < count; ++i) {
                if (memcmp(full[i].bytes, compact[i].bytes, sizeof compact[i].bytes))
                    throw std::runtime_error("Compact CUDA encoding changed bytes");
                for (unsigned s = input[i].styles; s < 4; ++s) for (unsigned c = 0; c < 3; ++c)
                    if (compact[i].bytes[s][c]) throw std::runtime_error("CUDA encoding retained an inactive style");
            }
            // Reuse the same allocations after brighter/multi-style output.
            // A black, one-style request must overwrite every returned byte.
            for (auto &sample : input) { sample = {}; sample.styles = 1; }
            gpu.encode(input, config, compact);
            gpu.encode(input, config, full);
            for (unsigned i = 0; i < count; ++i)
                for (unsigned s = 0; s < 4; ++s) for (unsigned c = 0; c < 3; ++c)
                    if (compact[i].bytes[s][c] || full[i].bytes[s][c] || full[i].raw[s][c] != 0)
                        throw std::runtime_error("CUDA encoding retained previous lighting");
        }
    }
    std::cout << "CUDA encoding: compact/full bytes agree across styles, gamma, floors, clipping, empty batches and shrinking reused buffers\n";
}
void lm::gpu_self_test() {
    GPU gpu;
    {
        // Hand-computed RGB transfers exercise style remapping, discarded styles,
        // fixed slots, empty rows and fresh emissions over resident transfers.
        std::vector<uint32_t> offsets{0, 1, 1};
        std::vector<LMNativeTransfer> transfers{{1, 7, {.5f, .25f, .125f}}};
        std::vector<LMNativePatch> patches(2);
        for (auto &p : patches) {
            p.totalstyle[0] = 0;
            p.totalstyle[1] = 7;
            p.totalstyle[2] = p.totalstyle[3] = 255;
            std::fill(std::begin(p.directstyle), std::end(p.directstyle), 255);
            p.bouncestyle = -1;
        }
        auto &source = patches[1];
        source.directstyle[0] = 0;
        source.directstyle[1] = 7;
        source.directstyle[2] = 9; // Rejected by bounce/opaque style 7.
        source.bouncestyle = 7;
        for (int c = 0; c < 3; ++c) {
            patches[0].total[0][c] = float(c + 1);
            source.reflectivity[c] = .5f / float(1 << c);
            source.direct[0][c] = float(8 << c);
            source.direct[1][c] = float(4 << c);
            source.direct[2][c] = 1000;
            source.emission[0][c] = float(2 << c);
            source.emission[1][c] = float(1 << c);
        }
        NativeGpuConfig config{1, 1};
        std::vector<float> actual, expected(2 * 64 * 3);
        expected[0] = 1;
        expected[1] = 2;
        expected[2] = 3;
        expected[7 * 3] = 3.75f;
        expected[7 * 3 + 1] = 1.875f;
        expected[7 * 3 + 2] = .9375f;
        gpu.calculate_native(offsets, transfers, patches, config, actual, "native-a", false);
        if (actual != expected || !gpu.has_native_transfers("native-a", 2, 1))
            throw std::runtime_error("Native CUDA RGB/style routing failed");
        source.emission[0][0] = 6;
        expected[7 * 3] += 1;
        gpu.calculate_native({}, {}, patches, config, actual, "native-a", true);
        if (actual != expected)
            throw std::runtime_error("Native CUDA retained stale emissions");
        source.emission[0][0] = 2;
        config.mode = 0;
        expected.assign(2 * 4 * 3, 0);
        expected[0] = expected[1] = expected[2] = 1;
        expected[3] = expected[4] = expected[5] = .5f;
        gpu.calculate_native(offsets, transfers, patches, config, actual, "native-b", false);
        if (actual != expected)
            throw std::runtime_error("Native CUDA fixed style slots failed");
        config.bounce_dynamic = 0;
        expected[3] = expected[4] = expected[5] = 0;
        gpu.calculate_native({}, {}, patches, config, actual, "native-b", true);
        if (actual != expected)
            throw std::runtime_error("Native CUDA dynamic-bounce switch failed");
        offsets = {0, 0, 0};
        gpu.calculate_native(offsets, {}, patches, config, actual, "native-empty", false);
        if (actual != std::vector<float>(2 * 4 * 3) || gpu.has_native_transfers("native-b", 2, 1))
            throw std::runtime_error("Native CUDA retained stale transfers for empty rows");
        std::cout << "Native CUDA: RGB, bounce/opaque styles, fixed slots and buffer freshness passed\n";
    }
    std::vector<LMTraceNode> test_nodes(3);
    test_nodes[0] = {3, {.6f, .8f, 0}, 13.f, {1, 2}, 0};
    test_nodes[1] = {1, {0, 1, 0}, 0, {-1, -2}, 0};
    test_nodes[2] = {2, {0, 0, 1}, 8, {-6, -1}, 0};
    std::vector<LMTraceRay> rays(65536);
    uint32_t random = 0x345678;
    auto *old_nodes = tnodes;
    tnodes = test_nodes.data();
    size_t fallback = 0;
    constexpr unsigned batches = 4;
    // Changed multi-megabyte inputs exercise reused device buffers and copy
    // completion before execution on the non-blocking compute stream.
    for (unsigned batch = 0; batch < batches; ++batch) {
        for (auto &ray : rays) {
            ray.node = batch == 3 ? 1 : 0;
            for (int c = 0; c < 3; ++c) {
                random = random * 1664525u + 1013904223u;
                ray.start[c] = float(int(random % 200001) - 100000) / 100.f;
                random = random * 1664525u + 1013904223u;
                ray.stop[c] = float(int(random % 200001) - 100000) / 100.f;
            }
        }
        for (int i = 0; i < 32; ++i) {
            rays[i].start[0] = rays[i].stop[0] = 100;
            rays[i].start[1] = std::nextafter(float(.01 * (i % 3 - 1)), i % 2 ? INFINITY : -INFINITY);
            rays[i].stop[1] = i % 2 ? 1.0f : -1.0f;
        }
        Bytes traced;
        gpu.trace(test_nodes, rays, traced);
        for (size_t i = 0; i < rays.size(); ++i) {
            bool reference = TestLine_r(rays[i].node, rays[i].start, rays[i].stop) == CONTENTS_EMPTY;
            if (traced[i] == 2)
                ++fallback;
            else if ((traced[i] == 1) != reference)
                throw std::runtime_error("CUDA visibility disagrees with QRAD reference at ray " +
                                         std::to_string(i));
        }
    }
    // Exercise shrinking and growing requests through the retained buffers.
    // Real direct-light batches vary by face and interleave across workers.
    for (unsigned count : {1u, 3u, 127u, 128u, 129u, 2047u, 4097u, 8192u, 7u, 65u}) {
        std::vector<LMTraceRay> changed(rays.begin(), rays.begin() + count);
        Bytes traced;
        gpu.trace(test_nodes, changed, traced);
        for (size_t i = 0; i < changed.size(); ++i)
            if (traced[i] != 2 && (traced[i] == 1) !=
                (TestLine_r(changed[i].node, changed[i].start, changed[i].stop) == CONTENTS_EMPTY))
                throw std::runtime_error("CUDA changing-size trace batch differs from QRAD");
    }
    tnodes = old_nodes;
    std::cout << "CUDA tracing: " << rays.size() * batches << " reference comparisons with reused buffers; "
              << fallback << " guarded fallbacks\n";
    constexpr unsigned rows = 513;
    std::vector<uint32_t> offsets(rows + 1), transfers;
    std::vector<float> emission(rows * 3), expected(rows * 3), actual;
    for (unsigned i = 0; i < emission.size(); ++i)
        emission[i] = float((i * 73) % 10007) / 131.0f;
    for (unsigned i = 0; i < rows; ++i) {
        offsets[i] = lm::checked_cast<uint32_t>(transfers.size());
        for (unsigned j = 0; j < i % 97; ++j) {
            auto source = (i * 13 + j * 23) % rows, weight = (i * 3 + j * 83) % 16384;
            transfers.push_back(source | weight << 16);
            for (unsigned c = 0; c < 3; ++c) {
                volatile float product = emission[source * 3 + c] * float(weight);
                expected[i * 3 + c] += product;
            }
        }
    }
    offsets.back() = lm::checked_cast<uint32_t>(transfers.size());
    num_patches = rows;
    for (unsigned i = 0; i < rows; ++i) {
        patches[i].numtransfers = offsets[i + 1] - offsets[i];
        patches[i].transfers = reinterpret_cast<transfer_t *>(transfers.data() + offsets[i]);
    }
    memcpy(emitlight, emission.data(), emission.size() * 4);
    RunThreadsOn(rows, false, GatherLight);
    memcpy(expected.data(), addlight, expected.size() * 4);
    gpu.calculate(offsets, transfers, emission, actual);
    for (size_t i = 0; i < actual.size(); ++i)
        if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error("CUDA gather differs at channel " + std::to_string(i) + ": GPU=" +
                                     std::to_string(actual[i]) + ", CPU=" + std::to_string(expected[i]) +
                                     ", bits " + std::to_string(std::bit_cast<uint32_t>(actual[i])) + " / " +
                                     std::to_string(std::bit_cast<uint32_t>(expected[i])));
    const std::string resident_key(64, 'a');
    gpu.calculate(offsets, transfers, emission, actual, resident_key);
    if (!gpu.has_transfers(resident_key, rows, transfers.size()) ||
        gpu.has_transfers(std::string(64, 'b'), rows, transfers.size()) ||
        gpu.has_transfers(resident_key, rows + 1, transfers.size()))
        throw std::runtime_error("Resident transfers accepted an incompatible key or size");
    std::fill(emission.begin(), emission.end(), 0.0f);
    gpu.calculate({}, {}, emission, actual, resident_key, true);
    if (std::any_of(actual.begin(), actual.end(), [](float x) { return x != 0; }))
        throw std::runtime_error("CUDA reused stale emission");

    std::vector<LMIndirectSample> plans(1025);
    for (size_t i = 0; i < plans.size(); ++i) {
        auto &p = plans[i];
        p.kind = i % 4;
        for (unsigned c = 0; c < 3; ++c)
            p.patch[c] = (i * 13 + c * 97) % rows;
        p.x = float(int(i % 101) - 50) / 53.f;
        p.y = float(int(i % 73) - 36) / 37.f;
        p.x2 = i % 7 == 0 ? .009f : i % 7 == 1 ? .01f : .25f;
        p.y1 = i % 11 == 0 ? 0.f : i % 11 == 1 ? -.01f : -.375f;
    }
    size_t certified = 0, guarded = 0;
    constexpr unsigned interpolation_iterations = 64;
    for (unsigned iteration = 0; iteration < interpolation_iterations; ++iteration) {
        // Same dimensions, different geometry/weights: each request must use
        // its new inputs even when the device allocation is already large enough.
        for (auto &plan : plans)
            for (auto &patch : plan.patch)
                patch = (patch + 7) % rows;
        for (auto &transfer : transfers)
            transfer = (transfer & 65535u) | (((transfer >> 16) + 13) % 16384u) << 16;
        for (unsigned i = 0; i < rows; ++i)
            for (unsigned c = 0; c < 3; ++c) {
                float value = float(int((i * 59 + c * 31 + iteration * 7) % 2003) - 1001) / 13.f;
                if (iteration == 1)
                    value *= 1e-30f;
                if (iteration == 2)
                    value *= 1e6f;
                patches[i].totallight[c] = emission[i * 3 + c] = value;
            }
        std::vector<LMIndirectResult> interpolated;
        gpu.interpolate(plans, emission, interpolated);
        for (size_t i = 0; i < plans.size(); ++i) {
            float reference[3];
            lm_evaluate_indirect(&plans[i], reference);
            if (interpolated[i].uncertain == 1)
                ++guarded;
            else if (interpolated[i].uncertain || memcmp(interpolated[i].light, reference, sizeof reference))
                throw std::runtime_error("CUDA interpolation differs at test sample " + std::to_string(i));
            else
                ++certified;
        }
        // A recovery alternates these stages while retaining CUDA buffers.
        // Check the return to gathering after the larger interpolation output.
        memcpy(emitlight, emission.data(), emission.size() * sizeof(float));
        RunThreadsOn(rows, false, GatherLight);
        gpu.calculate(offsets, transfers, emission, actual);
        if (memcmp(actual.data(), addlight, actual.size() * sizeof(float)))
            throw std::runtime_error("CUDA gather changed after interpolation buffer reuse");
        if (iteration % 16 == 0) {
            test_nodes[0].dist += 17;
            test_nodes[1].dist -= 11;
            tnodes = test_nodes.data();
            std::vector<LMTraceRay> changed(rays.begin(), rays.begin() + 1025);
            for (auto &ray : changed)
                ray.node = 0;
            Bytes traced;
            gpu.trace(test_nodes, changed, traced);
            for (size_t i = 0; i < changed.size(); ++i)
                if (traced[i] != 2 && (traced[i] == 1) !=
                    (TestLine_r(0, changed[i].start, changed[i].stop) == CONTENTS_EMPTY))
                    throw std::runtime_error("CUDA retained a previous request's scene");
            tnodes = old_nodes;
        }
    }
    if (certified * 3 < plans.size() * interpolation_iterations * 2)
        throw std::runtime_error("CUDA interpolation did not certify enough test samples");
    std::cout << "CUDA interpolation: " << certified << " exact CPU comparisons, " << guarded
              << " guarded fallbacks; empty/copy/triangle/edge, changed light and interleaved gather passed\n";
    num_patches = 0;
    std::cout << "CUDA radiosity: exact CPU/GPU agreement; fresh scenes, transfers and plans passed\n";
}
void lm::cache_self_test(const fs::path &directory) {
    cache_dir = directory;
    fs::create_directories(cache_dir);
    auto contested = cache_dir / "producer-test";
    auto owner = lock_cache(contested);
    auto start = Clock::now();
    if (!owner || lock_cache(contested) || std::chrono::duration<double>(Clock::now() - start).count() > .1)
        throw std::runtime_error("Cache contention blocked a lighting worker");
    owner.reset();
    direct_key = std::string(64, '7');
    direct_lock = lock_cache(cache_dir / ("direct-" + direct_key));
    direct_faces.resize(1);
    direct_collecting = true;
    direct_bytes = direct_budget;
    lm_direct_record(0, 0, 1.f);
    if (direct_collecting || direct_lock || !direct_overflow ||
        !fs::exists(cache_dir / ("direct-" + direct_key + ".oversize")))
        throw std::runtime_error("Direct cache overflow retained its producer lock");
    if (!lock_cache(cache_dir / ("direct-" + direct_key)))
        throw std::runtime_error("Overflow producer lock remained held");
    direct_faces.clear();
    geometry_key = std::string(64, '0');
    world_key = std::string(64, '1');
    int old_faces = numfaces, old_leafs = numleafs;
    auto *old_light = directlights[1];
    directlight_t light{};
    light.type = emit_point;
    numfaces = 1;
    numleafs = 2;
    directlights[1] = &light;
    prepare_direct_cache();
    const lm_direct_hit *hits;
    uint32_t hit_count;
    lm_direct_lookup(0, 0, &hits, &hit_count);
    const float signed_ratio = -2.5e-8f;
    lm_direct_record(0, 0, signed_ratio);
    finish_direct_cache();
    prepare_direct_cache();
    if (!lm_direct_lookup(0, 0, &hits, &hit_count) || hit_count != 1 || hits[0].ratio != signed_ratio)
        throw std::runtime_error("Valid signed QRAD ratios were rejected from the cache");
    finish_direct_cache();
    light.origin[0] = 1;
    prepare_direct_cache();
    direct_bytes = direct_budget;
    lm_direct_record(0, 0, 1.f);
    finish_direct_cache();
    prepare_direct_cache();
    if (direct_collecting || direct_lock || direct_loaded)
        throw std::runtime_error("Oversized direct cache was retried at the same budget");
    finish_direct_cache();
    numfaces = old_faces;
    numleafs = old_leafs;
    directlights[1] = old_light;
    std::array<int, 8> original{1, 2, 3, 4, 5, 6, 7, 8}, read{};
    if (lm_geometry_load(read.data(), sizeof read))
        throw std::runtime_error("Unexpected geometry cache hit");
    lm_geometry_save(original.data(), sizeof original);
    auto geometry_file = cache_dir / ("geometry-" + geometry_key);
    bool reusable_stamp = false;
    auto stamp_of = [&](bool *reusable) {
        std::array<uint64_t, 7> stamp{};
        FD file(lm::open_file(geometry_file, O_RDONLY | O_CLOEXEC));
        lm::FileInfo info{};
        if (file.value >= 0 && !lm::file_info(file.value, info)) stamp = lm::file_stamp(file.value, info, reusable);
        return stamp;
    };
    auto describe = [](const std::array<uint64_t, 7> &stamp) {
        std::string text;
        for (auto value : stamp) text += (text.empty() ? "" : ",") + std::to_string(value);
        return text;
    };
    auto before = stamp_of(nullptr);
    if (!lm_geometry_load(read.data(), sizeof read) || read != original)
        throw std::runtime_error("Geometry cache roundtrip failed");
    auto verified_bytes = stats.cache_verified_bytes;
    auto between = stamp_of(&reusable_stamp);
    if (!lm_geometry_load(read.data(), sizeof read) ||
        (reusable_stamp && stats.cache_verified_bytes != verified_bytes)) {
        auto after = stamp_of(nullptr);
        auto marker = geometry_file.parent_path() / ("verified-" + lm::sha256(between.data(), sizeof between));
        throw std::runtime_error("An unchanged cache entry was hashed again: stamps " + describe(before) + " / " +
                                 describe(between) + " / " + describe(after) + "; marker " +
                                 (fs::exists(marker) ? "present" : "missing"));
    }
    {
        auto file = cache_dir / ("geometry-" + geometry_key);
        std::fstream corrupt(file, std::ios::binary | std::ios::in | std::ios::out);
        corrupt.seekp(64);
        char changed = 9;
        corrupt.write(&changed, 1);
        corrupt.close();
        if (lm_geometry_load(read.data(), sizeof read))
            throw std::runtime_error("Changed cache data bypassed checksum validation");
        lm_geometry_save(original.data(), sizeof original);
        if (!lm_geometry_load(read.data(), sizeof read) || read != original)
            throw std::runtime_error("Atomically replaced cache entry was not revalidated");
    }
    num_patches = 1;
    patches[0] = {};
    patches[0].plane = &dplanes[0];
    patches[0].winding = AllocWinding(3);
    patches[0].winding->numpoints = 3;
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 3; ++c)
            patches[0].winding->p[i][c] = i == c;
    patches[0].area = 1;
    patches[0].baselight[0] = patches[0].baselight[1] = patches[0].baselight[2] = 30;
    if (lm_transfers_load())
        throw std::runtime_error("Unexpected transfer cache hit");
    lm_transfers_save();
    patches[0].baselight[0] = 31;
    if (!lm_transfers_load())
        throw std::runtime_error("Compatible emission did not reuse transfers");
    auto original_world = world_key;
    world_key = "entity lighting changed without changing transport geometry";
    if (!lm_transfers_load())
        throw std::runtime_error("Entity-only changes invalidated compatible transfers");
    world_key = original_world;
    auto structure = patch_key(true);
    patches[0].samples = 5;
    patches[0].baselight[0] = patches[0].baselight[1] = patches[0].baselight[2] = 24;
    if (!lm_transfers_load() || patch_key(true) == structure)
        throw std::runtime_error("Transfer reuse and fitting structure were not separated");
    patches[0].baselight[0] = patches[0].baselight[1] = patches[0].baselight[2] = 30;
    patches[0].origin[0] = 1;
    if (lm_transfers_load())
        throw std::runtime_error("Geometry change did not invalidate transfers");
    transfer_lock.reset();
    {
        auto original_cache = cache_dir;
        auto original_scene = transfer_scene_key;
        byte *old_matrix = vismatrix;
        auto original_patch = patches[0];
        cache_dir /= "visibility-test";
        transfer_scene_key = "test scene";
        num_patches = 3;
        for (unsigned i = 0; i < 3; ++i) {
            patches[i] = original_patch;
            patches[i].origin[0] = float(i);
        }
        Bytes matrix(size_t(visibility_size(num_patches)), 0);
        vismatrix = matrix.data();
        lm_visibility_begin(matrix.size());
        lm_set_visbit(1); // pair (0, 1); (0, 2) remains blocked.
        lm_visibility_finish(matrix.size());
        auto snapshot = visibility_directory / visibility_snapshot;
        lm_visibility_begin(matrix.size());
        audit_visibility = false; // Synthetic bits exercise mapping, not the BSP tracer.
        if (lm_visibility_cached(0, 1) != 1 || lm_visibility_cached(0, 2) != 0)
            throw std::runtime_error("Visibility cache lost visible or blocked pairs");
        previous_visibility.reset();
        previous_visibility_bits = nullptr;
        std::swap(patches[0], patches[1]);
        lm_visibility_begin(matrix.size());
        audit_visibility = false;
        if (lm_visibility_cached(0, 1) != -1 || lm_visibility_cached(1, 2) != 0)
            throw std::runtime_error("Visibility cache reused a reversed ray");
        previous_visibility.reset();
        previous_visibility_bits = nullptr;
        std::swap(patches[0], patches[1]);
        transfer_scene_key = "changed BSP visibility";
        lm_visibility_begin(matrix.size());
        if (previous_visibility)
            throw std::runtime_error("Visibility cache ignored a scene change");
        transfer_scene_key = "test scene";
        {
            std::fstream corrupt(snapshot, std::ios::binary | std::ios::in | std::ios::out);
            corrupt.seekp(-1, std::ios::end);
            char changed = 42;
            corrupt.write(&changed, 1);
        }
        lm_visibility_begin(matrix.size());
        if (previous_visibility)
            throw std::runtime_error("Corrupt visibility cache was accepted");
        lm_visibility_finish(matrix.size());
        lm_visibility_begin(matrix.size());
        if (!previous_visibility)
            throw std::runtime_error("Visibility cache was not repaired");
        previous_visibility_bits = nullptr;
        previous_visibility.reset();
        visibility_mapping.clear();
        visibility_identities.clear();
        vismatrix = old_matrix;
        patches[0] = original_patch;
        num_patches = 1;
        cache_dir = original_cache;
        transfer_scene_key = original_scene;
    }
    FreeWinding(patches[0].winding);
    num_patches = 0;
    std::cout << "Cache: geometry/transfer reuse and independent sampling/casting invalidation passed\n";
}
