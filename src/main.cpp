#include "eigen_strict.h"
#include "runtime.h"
#include "compiler.h"
#include "cpu.h"
#include "avx2_dispatch.h"
#include "platform.h"
#include "checked_cast.h"
#include "progress.h"
#include "pvs.h"
#include "result_protocol.h"
#include "bake_admission.h"
#include "optimizer.h"
#include "fitting_threads.h"
#include "bsp_input.h"
#include "wad_search.h"
extern "C" {
#include "cmdlib.h"
#include "mathlib.h"
#include "bspfile.h"
}
#include <Eigen/Core>
#include <Eigen/QR>
#include <LBFGSB.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<unsigned char>;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using RGB = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
const fs::path root = fs::current_path();
std::atomic<bool> cancelled{false};
static_assert(std::atomic<bool>::is_always_lock_free);
thread_local unsigned batch_thread_share = 0;
void cancel_handler(int) {
    cancelled.store(true, std::memory_order_relaxed);
}
void check_cancelled() {
    if (cancelled.load(std::memory_order_relaxed))
        throw std::runtime_error("Cancelled");
}
double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
std::string elapsed_time(double elapsed) {
    auto total = std::max(0LL, std::llround(elapsed));
    std::string text;
    auto append = [&](long long value, const char *unit) {
        if (!text.empty()) text += ' ';
        text += std::to_string(value) + ' ' + unit;
        if (value != 1) text += 's';
    };
    if (total >= 3600) append(total / 3600, "hour");
    if (total / 60 % 60) append(total / 60 % 60, "minute");
    if (total % 60 || text.empty()) append(total % 60, "second");
    return text;
}
std::string upper(std::string s) {
    for (auto &c : s)
        c = std::toupper(static_cast<unsigned char>(c));
    return s;
}
std::string lower(std::string s) {
    for (auto &c : s)
        c = std::tolower(static_cast<unsigned char>(c));
    return s;
}
std::string worker_error_summary(const std::string &log) {
    std::istringstream lines(log);
    std::string line, last;
    bool after_error = false;
    while (std::getline(lines, line)) {
        auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
        if (line.find("ERROR") != std::string::npos && line.find_first_not_of("* ERROR") == std::string::npos) {
            after_error = true;
            continue;
        }
        if (after_error || line.starts_with("Error:") || line.starts_with("Assume "))
            return line.substr(0, 400);
        last = line;
    }
    return last.empty() ? "Worker exited without an error message" : last.substr(0, 400);
}
bool inside_project(const fs::path &path) {
    auto relative = fs::weakly_canonical(path).lexically_relative(fs::canonical(root));
    return !relative.empty() && *relative.begin() != "..";
}
struct TempDir {
    fs::path path;
    TempDir() : path(lm::temporary_directory(root)) {}
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};
struct FD {
    int fd = -1;
    explicit FD(int fd = -1) : fd(fd) {}
    ~FD() {
        if (fd >= 0)
            lm::close_file(fd);
    }
    FD(const FD &) = delete;
    FD &operator=(const FD &) = delete;
};
void write_all(int fd, const void *data, size_t size) {
    auto *p = static_cast<const char *>(data);
    while (size) {
        int64_t n = lm::write(fd, p, size);
        if (n < 0 && errno == EINTR) {
            check_cancelled();
            continue;
        }
        if (n <= 0)
            throw std::runtime_error("Write failed");
        p += n;
        size -= n;
    }
}
void read_all(int fd, void *data, size_t size) {
    auto *p = static_cast<unsigned char *>(data);
    while (size) {
        auto count = lm::read(fd, p, size);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("Stream read failed");
        p += count;
        size -= count;
    }
}
Bytes read_fd(int fd) {
    lm::FileInfo st{};
    if (lm::file_info(fd, st) || st.st_size < 0 || uint64_t(st.st_size) > (4ULL << 30))
        throw std::runtime_error("Invalid worker response size");
    Bytes data(st.st_size);
    size_t pos = 0;
    while (pos < data.size()) {
        auto n = lm::read_at(fd, data.data() + pos, data.size() - pos, pos);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("Worker response read failed");
        pos += n;
    }
    return data;
}
Bytes read_file(const fs::path &file) {
    FD fd(lm::open_file(file.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.fd < 0)
        throw std::runtime_error("Cannot read " + file.string());
    return read_fd(fd.fd);
}
std::unique_ptr<FD> memory_file(const fs::path &directory, const char *name, const Bytes &data = {}) {
    auto result = std::make_unique<FD>(lm::memory_file(directory, name));
    if (result->fd < 0)
        throw std::runtime_error("Cannot allocate in-memory probe transport");
    write_all(result->fd, data.data(), data.size());
    return result;
}
void atomic_write(const fs::path &destination, const std::string &text) {
    fs::create_directories(destination.parent_path());
    std::string pattern =
        (destination.parent_path() / ("." + destination.filename().string() + ".XXXXXX")).string();
    FD fd(lm::temporary_file(pattern));
    if (fd.fd < 0)
        throw std::runtime_error("Cannot save result");
    try {
        write_all(fd.fd, text.data(), text.size());
        lm::atomic_replace(pattern, destination);
    } catch (...) {
        fs::remove(pattern);
        throw;
    }
}
using Cursor = lm::ByteCursor;
template <class T> T value_at(const Bytes &bytes, size_t offset) {
    Cursor cursor{bytes, offset};
    if (offset > bytes.size())
        throw std::runtime_error("BSP offset out of range");
    return cursor.get<T>();
}
struct RecoveryMath {
    fs::path socket;
    std::array<std::atomic<uint64_t>, LM_RECOVERY_UPDATE + 1> calls{};
    std::atomic<uint64_t> consensus_sessions = 0, consensus_upload_bytes = 0;
    void record(LMRecoveryOperation operation) { calls[operation].fetch_add(1, std::memory_order_relaxed); }
};
struct Profile {
    mutable std::mutex mutex;
    lm::Progress *progress = nullptr;
    std::map<std::string, double> stages;
    lm_stats compiler{};
    uint64_t probes = 0, probe_cache_hits = 0, disk_bytes_read = 0, disk_bytes_written = 0, ipc_bytes = 0,
             worker_peak_rss = 0;
    uint64_t derivative_probes = 0, jacobian_builds = 0, jacobian_reuses = 0, threshold_probes = 0;
    uint64_t derivative_batched_columns = 0, derivative_fallback_columns = 0, frozen_derivative_builds = 0;
    uint64_t derivative_frozen_parameters = 0;
    uint64_t derivative_certified_columns = 0;
    uint64_t derivative_forward_columns = 0, derivative_forward_fallbacks = 0;
    uint64_t local_basis_columns = 0, local_emission_replays = 0, local_emission_samples = 0;
    uint64_t packed_basis_columns = 0, packed_basis_bakes = 0, packed_basis_fallbacks = 0;
    uint64_t optimizer_stalls = 0;
    uint64_t objective_rows_reused = 0, objective_rows_evaluated = 0;
    uint64_t objective_gamma_reused = 0, objective_gamma_evaluated = 0;
    unsigned fitting_threads = 1;
    fs::path gpu_fit_socket;
    std::shared_ptr<RecoveryMath> gpu_math;
    uint64_t gpu_fit_evaluations = 0, gpu_fit_upload_bytes = 0, gpu_solver_runs = 0, gpu_initializer_runs = 0;
    uint64_t gpu_fit_checkpoints = 0;
    double gpu_fit_seconds = 0;
    std::map<std::string, uint64_t> optimizer_stall_reasons;
    bool verbose = false;
    Clock::time_point start = Clock::now();
    void status(std::string text, int remaining_phases = -1, double phase_seconds = 0) {
        if (progress) progress->set(std::move(text), remaining_phases, phase_seconds);
    }
    void note(const std::string &text) { if (progress) progress->note(text); }
    void add(const std::string &stage, double value) {
        std::lock_guard lock(mutex);
        stages[stage] += value;
    }
    void sample(const lm_stats &stats, uint64_t memory, uint64_t ipc, bool count_probe = true) {
        std::lock_guard lock(mutex);
        if (count_probe) {
            ++probes;
            if (progress) progress->baked();
        }
        ipc_bytes += ipc;
        worker_peak_rss = std::max(worker_peak_rss, memory);
        for (int i = 0; i < LM_PHASE_COUNT; ++i) {
            compiler.seconds[i] += stats.seconds[i];
            compiler.cpu_seconds[i] += stats.cpu_seconds[i];
        }
        for (int i = 0; i < LM_NATIVE_STAGE_COUNT; ++i) {
            compiler.native_seconds[i] += stats.native_seconds[i];
            compiler.native_gpu_seconds[i] += stats.native_gpu_seconds[i];
        }
        compiler.geometry_hits += stats.geometry_hits;
        compiler.transfer_hits += stats.transfer_hits;
        compiler.transfer_misses += stats.transfer_misses;
        compiler.cache_read_bytes += stats.cache_read_bytes;
        compiler.cache_write_bytes += stats.cache_write_bytes;
        compiler.gpu_calls += stats.gpu_calls;
        compiler.gpu_bytes += stats.gpu_bytes;
        compiler.gpu_seconds += stats.gpu_seconds;
        compiler.gpu_direct_calls += stats.gpu_direct_calls;
        compiler.gpu_filter_calls += stats.gpu_filter_calls;
        compiler.gpu_filter_samples += stats.gpu_filter_samples;
        compiler.gpu_feedback_calls += stats.gpu_feedback_calls;
        compiler.gpu_feedback_patches += stats.gpu_feedback_patches;
        compiler.gpu_face_finish_calls += stats.gpu_face_finish_calls;
        compiler.gpu_face_finish_patches += stats.gpu_face_finish_patches;
        compiler.gpu_compose_calls += stats.gpu_compose_calls;
        compiler.gpu_compose_rows += stats.gpu_compose_rows;
        compiler.gpu_sample_prep_calls += stats.gpu_sample_prep_calls;
        compiler.gpu_sample_prep_faces += stats.gpu_sample_prep_faces;
        compiler.gpu_cache_coordinate_calls += stats.gpu_cache_coordinate_calls;
        compiler.gpu_cache_coordinate_points += stats.gpu_cache_coordinate_points;
        compiler.gpu_smoothing_calls += stats.gpu_smoothing_calls;
        compiler.gpu_smoothing_edges += stats.gpu_smoothing_edges;
        compiler.gpu_normal_calls += stats.gpu_normal_calls;
        compiler.gpu_normal_points += stats.gpu_normal_points;
        compiler.gpu_layout_calls += stats.gpu_layout_calls;
        compiler.gpu_layout_faces += stats.gpu_layout_faces;
        compiler.gpu_pvs_setup_calls += stats.gpu_pvs_setup_calls;
        compiler.gpu_leaf_calls += stats.gpu_leaf_calls;
        compiler.gpu_leaf_points += stats.gpu_leaf_points;
        compiler.gpu_triangulation_calls += stats.gpu_triangulation_calls;
        compiler.gpu_triangulation_patches += stats.gpu_triangulation_patches;
        compiler.gpu_patch_geometry_calls += stats.gpu_patch_geometry_calls;
        compiler.gpu_patch_geometry_patches += stats.gpu_patch_geometry_patches;
        compiler.gpu_position_map_calls += stats.gpu_position_map_calls;
        compiler.gpu_position_map_points += stats.gpu_position_map_points;
        compiler.gpu_fragment_calls += stats.gpu_fragment_calls;
        compiler.gpu_fragment_samples += stats.gpu_fragment_samples;
        compiler.gpu_direct_pairs += stats.gpu_direct_pairs;
        compiler.gpu_direct_cache_hits += stats.gpu_direct_cache_hits;
        compiler.gpu_direct_cached_pairs += stats.gpu_direct_cached_pairs;
        compiler.gpu_direct_queries += stats.gpu_direct_queries;
        compiler.gpu_direct_faces += stats.gpu_direct_faces;
        compiler.gpu_batch_capacity = std::max(compiler.gpu_batch_capacity, stats.gpu_batch_capacity);
        compiler.gpu_connection_wait_ns += stats.gpu_connection_wait_ns;
        compiler.gpu_direct_uncertain += stats.gpu_direct_uncertain;
        compiler.direct_overflows += stats.direct_overflows;
        compiler.cache_lock_contentions += stats.cache_lock_contentions;
        compiler.gpu_trace_calls += stats.gpu_trace_calls;
        compiler.gpu_trace_rays += stats.gpu_trace_rays;
        compiler.gpu_trace_uncertain += stats.gpu_trace_uncertain;
        compiler.direct_hits += stats.direct_hits;
        compiler.direct_misses += stats.direct_misses;
        compiler.indirect_hits += stats.indirect_hits;
        compiler.indirect_misses += stats.indirect_misses;
        compiler.gpu_indirect_calls += stats.gpu_indirect_calls;
        compiler.gpu_indirect_samples += stats.gpu_indirect_samples;
        compiler.gpu_encode_calls += stats.gpu_encode_calls;
        compiler.gpu_encode_samples += stats.gpu_encode_samples;
        compiler.gpu_bounce_runs += stats.gpu_bounce_runs;
        compiler.gpu_transfer_builds += stats.gpu_transfer_builds;
        compiler.gpu_indirect_uncertain += stats.gpu_indirect_uncertain;
        compiler.gpu_scene_uploads += stats.gpu_scene_uploads;
        compiler.gpu_transfer_uploads += stats.gpu_transfer_uploads;
        compiler.gpu_transfer_handoffs += stats.gpu_transfer_handoffs;
        compiler.gpu_plan_uploads += stats.gpu_plan_uploads;
        compiler.gpu_transfer_reuses += stats.gpu_transfer_reuses;
        compiler.cache_verified_bytes += stats.cache_verified_bytes;
        compiler.cpu_avx2_calls += stats.cpu_avx2_calls;
        compiler.cpu_avx2_patches += stats.cpu_avx2_patches;
        compiler.prep_parallel_passes += stats.prep_parallel_passes;
        compiler.prep_max_threads = std::max(compiler.prep_max_threads, stats.prep_max_threads);
        compiler.visibility_reused_rays += stats.visibility_reused_rays;
        compiler.visibility_new_rays += stats.visibility_new_rays;
        compiler.visibility_cache_hits += stats.visibility_cache_hits;
    }
};
struct Timer {
    Profile &profile;
    std::string name;
    Clock::time_point start = Clock::now();
    Timer(Profile &profile, std::string name) : profile(profile), name(std::move(name)) {}
    ~Timer() { profile.add(name, seconds(start)); }
};
using Entity = std::map<std::string, std::string>;
struct Face {
    dface_t disk{};
    std::string texture;
    int width = 0, height = 0, u = 0, v = 0;
    double minlight = 0;
    std::map<int, std::pair<int, int>> offsets;
};
class BSP {
  public:
    // Active engine scope; immutable input data and sample-selection metadata
    // remain on the host, while numerical recovery requests use this service.
    std::shared_ptr<RecoveryMath> gpu_math;
    Bytes bytes;
    dheader_t header{};
    lm::BspLayout layout = lm::BspLayout::goldsrc;
    std::vector<Entity> entities;
    std::vector<std::string> textures;
    std::vector<Face> faces;
    RGB target;
    Vector floor;
    std::vector<int> face_ids, styles;
    std::string digest;
    CompilerEncoding encoding;
    bool native_encoding = false;
    template <class T> std::vector<T> lump(int index) const {
        const auto &l = header.lumps[index];
        if (l.filelen % sizeof(T))
            throw std::runtime_error("Invalid BSP lump stride");
        std::vector<T> result(l.filelen / sizeof(T));
        if (l.filelen)
            memcpy(result.data(), bytes.data() + l.fileofs, l.filelen);
        return result;
    }
    explicit BSP(Bytes bytes) : bytes(std::move(bytes)) {
        static_assert(sizeof(dheader_t) == 124 && sizeof(dface_t) == 20 && sizeof(dmodel_t) == 64 &&
                      sizeof(texinfo_t) == 40);
        header = value_at<dheader_t>(this->bytes, 0);
        layout = lm::normalize_bsp_header(this->bytes, header);
        const size_t limits[15] = {MAX_MAP_ENTSTRING,
                                   MAX_MAP_PLANES * sizeof(dplane_t),
                                   LM_BSP_MAX_TEXTURE_BYTES,
                                   MAX_MAP_VERTS * sizeof(dvertex_t),
                                   MAX_MAP_VISIBILITY,
                                   MAX_MAP_NODES * sizeof(dnode_t),
                                   MAX_MAP_TEXINFO * sizeof(texinfo_t),
                                   MAX_MAP_FACES * sizeof(dface_t),
                                   LM_BSP_MAX_LIGHTING_BYTES,
                                   MAX_MAP_CLIPNODES * sizeof(dclipnode_t),
                                   MAX_MAP_LEAFS * sizeof(dleaf_t),
                                   MAX_MAP_MARKSURFACES * 2,
                                   MAX_MAP_EDGES * sizeof(dedge_t),
                                   MAX_MAP_SURFEDGES * 4,
                                   MAX_MAP_MODELS * sizeof(dmodel_t)};
        for (int i = 0; i < 15; ++i)
            if (size_t(header.lumps[i].filelen) > limits[i])
                throw std::runtime_error(std::string("BSP ") + lm::bsp_lump_names[i] + " lump has " +
                    std::to_string(header.lumps[i].filelen) + " bytes; supported limit is " + std::to_string(limits[i]));
        digest = lm::sha256(this->bytes.data(), this->bytes.size());
        const auto &ent = header.lumps[0];
        std::string text(reinterpret_cast<const char *>(this->bytes.data() + ent.fileofs), ent.filelen);
        std::regex blocks(R"(\{([^}]*)\})"), pairs("\"([^\"\\n]*)\"\\s*\"([^\"\\n]*)\"");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), blocks); it != std::sregex_iterator();
             ++it) {
            std::string body = (*it)[1];
            Entity entity;
            for (auto kv = std::sregex_iterator(body.begin(), body.end(), pairs);
                 kv != std::sregex_iterator(); ++kv)
                entity[(*kv)[1]] = (*kv)[2];
            entities.push_back(std::move(entity));
        }
        auto models = lump<dmodel_t>(14);
        auto vertices = lump<dvertex_t>(3);
        auto edges = lump<dedge_t>(12);
        auto surfedges = lump<int32_t>(13);
        auto info = lump<texinfo_t>(6);
        auto disk_faces = lump<dface_t>(7);
        auto planes = lump<dplane_t>(1);
        if (models.empty() || disk_faces.empty())
            throw std::runtime_error("BSP contains no usable world geometry");
        const auto &tl = header.lumps[2];
        int count = value_at<int32_t>(this->bytes, tl.fileofs);
        if (count < 0 || count > MAX_MAP_TEXTURES || size_t(4 + count * 4) > size_t(tl.filelen))
            throw std::runtime_error("Invalid texture table");
        for (int i = 0; i < count; ++i) {
            int offset = value_at<int32_t>(this->bytes, tl.fileofs + 4 + i * 4);
            if (offset < 0) {
                textures.emplace_back("<missing>");
                continue;
            }
            if (uint64_t(offset) + sizeof(miptex_t) > uint64_t(tl.filelen))
                throw std::runtime_error("Invalid texture offset");
            auto texture = value_at<miptex_t>(this->bytes, tl.fileofs + offset);
            std::string name(texture.name, strnlen(texture.name, 16));
            if (name.empty() ||
                std::any_of(name.begin(), name.end(), [](unsigned char c) { return std::isspace(c); }))
                throw std::runtime_error("Invalid texture name");
            textures.push_back(lower(name));
        }
        std::vector<double> minlight(disk_faces.size());
        for (size_t i = 0; i < models.size(); ++i) {
            const auto &model = models[i];
            if (model.firstface < 0 || model.numfaces < 0 ||
                size_t(model.firstface) + model.numfaces > disk_faces.size())
                throw std::runtime_error("Invalid model face range");
            const Entity *owner = entities.empty() ? nullptr : &entities.front();
            for (const auto &entity : entities)
                if (entity.contains("model") && entity.at("model") == "*" + std::to_string(i)) {
                    owner = &entity;
                    break;
                }
            double value = owner && owner->contains("_minlight")
                               ? double(float(std::stod(owner->at("_minlight"))) * 128.0f)
                               : 0;
            if (!std::isfinite(value) || value < 0)
                throw std::runtime_error("Invalid model minimum light");
            std::fill(minlight.begin() + model.firstface, minlight.begin() + model.firstface + model.numfaces,
                      value);
        }
        std::vector<int> boundaries{header.lumps[8].filelen};
        for (auto f : disk_faces)
            if (f.lightofs >= 0)
                boundaries.push_back(f.lightofs);
        std::sort(boundaries.begin(), boundaries.end());
        boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
        std::vector<std::array<double, 3>> samples;
        for (size_t fid = 0; fid < disk_faces.size(); ++fid) {
            Face face;
            face.disk = disk_faces[fid];
            face.minlight = minlight[fid];
            const auto &f = face.disk;
            if (f.texinfo < 0 || size_t(f.texinfo) >= info.size() || f.planenum < 0 ||
                size_t(f.planenum) >= planes.size() || f.numedges < 3 || f.firstedge < 0 ||
                size_t(f.firstedge) + f.numedges > surfedges.size())
                throw std::runtime_error("Invalid face geometry");
            const auto &ti = info[f.texinfo];
            if (ti.miptex < 0 || size_t(ti.miptex) >= textures.size())
                throw std::runtime_error("Invalid face texture");
            face.texture = textures[ti.miptex];
            std::array<float, 2> low{INFINITY, INFINITY}, high{-INFINITY, -INFINITY};
            std::array<float, 2> low_qrad{INFINITY, INFINITY}, high_qrad{-INFINITY, -INFINITY};
            std::array<double, 2> low64{INFINITY, INFINITY}, high64{-INFINITY, -INFINITY};
            for (int k = 0; k < f.numedges; ++k) {
                int64_t index = surfedges[f.firstedge + k];
                size_t edge_index = index < 0 ? -index : index;
                if (edge_index >= edges.size())
                    throw std::runtime_error("Invalid edge reference");
                auto vertex_index = edges[edge_index].v[index < 0 ? 1 : 0];
                if (vertex_index >= vertices.size())
                    throw std::runtime_error("Invalid vertex reference");
                const auto &v = vertices[vertex_index];
                for (int c = 0; c < 2; ++c) {
                    float uv = ((v.point[0] * ti.vecs[c][0] + v.point[1] * ti.vecs[c][1]) +
                                v.point[2] * ti.vecs[c][2]) +
                               ti.vecs[c][3];
                    double uv64 = double(v.point[0]) * ti.vecs[c][0] + double(v.point[1]) * ti.vecs[c][1] +
                                  double(v.point[2]) * ti.vecs[c][2] + ti.vecs[c][3];
                    // Linux QRAD evaluates the dot product with x87 intermediates,
                    // then stores it in vec_t (float) before taking extrema.
                    // This can differ from both float-only and double extents.
                    float uv_qrad =
                        float(static_cast<long double>(v.point[0]) * ti.vecs[c][0] +
                              static_cast<long double>(v.point[1]) * ti.vecs[c][1] +
                              static_cast<long double>(v.point[2]) * ti.vecs[c][2] + ti.vecs[c][3]);
                    if (!std::isfinite(uv64) || std::abs(uv64) > 1e8)
                        throw std::runtime_error("Invalid texture coordinates");
                    low[c] = std::min(low[c], uv);
                    high[c] = std::max(high[c], uv);
                    low_qrad[c] = std::min(low_qrad[c], uv_qrad);
                    high_qrad[c] = std::max(high_qrad[c], uv_qrad);
                    low64[c] = std::min(low64[c], uv64);
                    high64[c] = std::max(high64[c], uv64);
                }
            }
            face.u = lm::checked_cast<int>(std::floor(low[0] / 16));
            face.v = lm::checked_cast<int>(std::floor(low[1] / 16));
            face.width = lm::checked_cast<int>(std::ceil(high[0] / 16)) - face.u + 1;
            face.height = lm::checked_cast<int>(std::ceil(high[1] / 16)) - face.v + 1;
            if (f.lightofs >= 0) {
                int nstyles = 0;
                while (nstyles < 4 && f.styles[nstyles] != 255)
                    ++nstyles;
                // VHLT-family ReduceLightmap leaves an allocated offset on faces
                // whose entirely black styles were removed.
                if (!nstyles) {
                    if (f.lightofs > header.lumps[8].filelen)
                        throw std::runtime_error("Invalid empty lightmap offset");
                    faces.push_back(std::move(face));
                    continue;
                }
                auto end = std::upper_bound(boundaries.begin(), boundaries.end(), f.lightofs);
                if (end == boundaries.end())
                    throw std::runtime_error("Invalid lightmap offset/style");
                size_t span = *end - f.lightofs;
                if (uint64_t(face.width) * face.height * nstyles * 3 != span) {
                    int original_u = face.u, original_v = face.v, original_width = face.width,
                        original_height = face.height;
                    face.u = lm::checked_cast<int>(std::floor(low_qrad[0] / 16));
                    face.v = lm::checked_cast<int>(std::floor(low_qrad[1] / 16));
                    face.width = lm::checked_cast<int>(std::ceil(high_qrad[0] / 16)) - face.u + 1;
                    face.height = lm::checked_cast<int>(std::ceil(high_qrad[1] / 16)) - face.v + 1;
                    if (uint64_t(face.width) * face.height * nstyles * 3 != span) {
                        face.u = lm::checked_cast<int>(std::floor(low64[0] / 16));
                        face.v = lm::checked_cast<int>(std::floor(low64[1] / 16));
                        face.width = lm::checked_cast<int>(std::ceil(high64[0] / 16)) - face.u + 1;
                        face.height = lm::checked_cast<int>(std::ceil(high64[1] / 16)) - face.v + 1;
                    }
                    if (uint64_t(face.width) * face.height * nstyles * 3 != span) {
                        face.u = original_u;
                        face.v = original_v;
                        face.width = original_width;
                        face.height = original_height;
                    }
                    if (uint64_t(f.lightofs) + uint64_t(face.width) * face.height * nstyles * 3 >
                        uint64_t(header.lumps[8].filelen))
                        throw std::runtime_error("Cannot establish original lightmap dimensions");
                }
                int size = face.width * face.height;
                for (int style = 0; style < nstyles; ++style) {
                    face.offsets[f.styles[style]] = {lm::checked_cast<int>(samples.size()), size};
                    size_t offset = size_t(header.lumps[8].fileofs) + f.lightofs + style * size * 3;
                    if (offset + size * 3 > this->bytes.size())
                        throw std::runtime_error("Truncated lightmap");
                    for (int i = 0; i < size; ++i) {
                        samples.push_back({double(this->bytes[offset + i * 3]),
                                           double(this->bytes[offset + i * 3 + 1]),
                                           double(this->bytes[offset + i * 3 + 2])});
                        face_ids.push_back(lm::checked_cast<int>(fid));
                        styles.push_back(f.styles[style]);
                    }
                }
            }
            faces.push_back(std::move(face));
        }
        if (samples.empty())
            throw std::runtime_error("BSP contains no baked lightmaps");
        // VHLT descendants can share lightmap offsets and append a safety buffer.
        // Validate each face's range above instead of requiring a gapless lighting lump.
        target = Eigen::Map<const RGB>(samples.front().data(), samples.size(), 3);
        floor.resize(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
            floor[i] = faces[face_ids[i]].minlight;
    }
    Bytes compiler_bytes() const {
        Bytes result = bytes;
        memcpy(result.data(), &header, sizeof header);
        return result;
    }
    // A brush entity's "style" key whose light style no face of the original
    // lighting uses. ZHLT's texture-light extension lights such an entity's
    // faces in that style and bounces it onwards, but dod_avalanche's
    // trigger_push and trigger_hurt carry "style" "32" for their own purposes
    // and its lighting has no style 32 at all.
    bool unused_entity_style(const Entity &entity, const std::string &key, const std::string &value) const {
        if (key != "style" || !entity.contains("model") || !entity.at("model").starts_with("*")) return false;
        const int style = std::atoi(value.c_str());
        if (style <= 0 || style >= 255) return false;
        return std::none_of(faces.begin(), faces.end(), [&](const Face &face) {
            return std::find(std::begin(face.disk.styles), std::end(face.disk.styles), style) != std::end(face.disk.styles);
        });
    }
    bool has_unused_entity_styles() const {
        return std::any_of(entities.begin(), entities.end(), [&](const Entity &entity) {
            return std::any_of(entity.begin(), entity.end(),
                               [&](const auto &pair) { return unused_entity_style(entity, pair.first, pair.second); });
        });
    }
    Bytes without_lights(bool strip_unused_styles = false) const { return compiler_entities(false, strip_unused_styles); }
    // The BSP for the compiler workers, optionally without light entities or
    // unused brush-entity styles.
    Bytes compiler_entities(bool lights, bool strip_unused_styles) const {
        std::string text;
        for (const auto &entity : entities) {
            if (!lights && entity.contains("classname") && entity.at("classname").starts_with("light"))
                continue;
            text += "{\n";
            for (const auto &[key, value] : entity)
                if (!strip_unused_styles || !unused_entity_style(entity, key, value))
                    text += "\"" + key + "\" \"" + value + "\"\n";
            text += "}\n";
        }
        text.push_back('\0');
        Bytes output(sizeof(dheader_t));
        auto copy = header;
        for (int i = 0; i < 15; ++i) {
            while (output.size() % 4)
                output.push_back(0);
            copy.lumps[i].fileofs = lm::checked_cast<int32_t>(output.size());
            if (i == 0) {
                copy.lumps[i].filelen = lm::checked_cast<int32_t>(text.size());
                output.insert(output.end(), text.begin(), text.end());
            } else
                output.insert(output.end(), bytes.begin() + header.lumps[i].fileofs,
                              bytes.begin() + header.lumps[i].fileofs + header.lumps[i].filelen);
        }
        memcpy(output.data(), &copy, sizeof copy);
        return output;
    }
};
struct Options {
    fs::path bsp, output, profile;
    // Diagnostics: bake one existing RAD and report its agreement with the BSP.
    fs::path evaluate_rad, dump_samples;
    // Diagnostics: replace the QRAD worker's lighting settings for experiments.
    std::string qrad_flags;
    // Development: extra command-line flags for the ZHLT/VHLT/SDHLT worker.
    std::string native_flags;
    // QRAD settings matching. Explicit settings, in original QRAD option syntax,
    // fix the compiler model instead.
    bool settings_search = true;
    std::string qrad_settings;
    bool explicit_qrad_settings() const { return !qrad_settings.empty() || !qrad_flags.empty(); }
    // Original hlrad options for a ZHLT map, as recovery prints them.
    std::string zhlt_settings;
    std::vector<fs::path> wad_dirs;
    std::string backend = "auto";
    std::string compiler = "qrad";
    int bounces = -1;
    int qrad_smooth = 45;
    int workers = 0, passes = 3, decimals = 0;
    bool verbose = false, cache = true, batched = true, self_test = false;
    bool frozen_derivatives = true;
    bool skip_lows = false;
    bool preserve_styles = false;
    unsigned native_batch_limit = 0; // Private test harness; never inherited from the shell.
    unsigned native_query_limit = 0;
    bool test_disable_sky_fix = false;
    std::array<float, 3> test_colour_jitter{}, test_mono_jitter{};
};
// Valve QRAD settings that change the baked lightmaps. Retail maps were not all
// compiled alike (for example c1a0e without -extra, c0a0 with -chop 256 and the
// default 1.0 light scale), so recovery matches them to the BSP's lightmaps.
struct QradSettings {
    bool extra = true;
    // The search ties -maxchop to -chop, like single-chop QRAD builds.
    int chop = 64, maxchop = 64;
    double scale = 1.1;
    int smooth = 45, bounce = 1;
    // QRAD's -gamma: lightmap bytes are 256 * (light / 256) ^ gamma.
    double gamma = .5;
    bool operator==(const QradSettings &) const = default;
    static std::string number_text(double value) {
        std::ostringstream out;
        out << std::setprecision(6) << value;
        return out.str();
    }
    std::string scale_text() const { return number_text(scale); }
    std::string gamma_text() const { return gamma == .5 ? ".5" : number_text(gamma); }
    std::vector<std::string> arguments() const {
        std::vector<std::string> result;
        if (extra) result.push_back("-extra");
        const std::pair<const char *, std::string> values[]{
            {"-bounce", std::to_string(bounce)}, {"-scale", scale_text()}, {"-gamma", gamma_text()},
            {"-smooth", std::to_string(smooth)}, {"-chop", std::to_string(chop)}, {"-maxchop", std::to_string(maxchop)}};
        for (const auto &[flag, value] : values) {
            result.push_back(flag);
            result.push_back(value);
        }
        return result;
    }
    // Options for Valve's QRAD, whose defaults are no -extra, -chop/-maxchop 64,
    // -scale 1, one bounce, -gamma .5 and a 45 degree smoothing angle.
    std::string options() const {
        std::string result;
        auto add = [&](const std::string &flag) { result += (result.empty() ? "" : " ") + flag; };
        if (extra) add("-extra");
        if (chop != 64 || maxchop != 64) add("-chop " + std::to_string(chop) + " -maxchop " + std::to_string(maxchop));
        if (scale != 1) add("-scale " + scale_text());
        if (bounce != 1) add("-bounce " + std::to_string(bounce));
        if (gamma != .5) add("-gamma " + gamma_text());
        if (smooth != 45) add("-smooth " + std::to_string(smooth));
        return result.empty() ? "defaults" : result;
    }
    // The complete worker command-line settings.
    std::string text() const {
        std::string result;
        for (const auto &argument : arguments()) result += (result.empty() ? "" : " ") + argument;
        return result;
    }
    // Original QRAD options, relative to Valve's defaults, as options() prints them.
    static QradSettings parse(const std::string &text) {
        QradSettings result;
        result.extra = false;
        result.scale = 1;
        std::istringstream input(text);
        auto number = [&](const std::string &flag, double low, double high) {
            std::string token;
            size_t end = 0;
            double value = 0;
            if (!(input >> token)) throw std::runtime_error("Missing value after QRAD option " + flag);
            try { value = std::stod(token, &end); } catch (const std::exception &) { end = 0; }
            if (end != token.size() || !std::isfinite(value) || value < low || value > high)
                throw std::runtime_error("Invalid value for QRAD option " + flag + ": " + token);
            return value;
        };
        for (std::string flag; input >> flag;) {
            if (flag == "defaults") continue;
            if (flag == "-extra") result.extra = true;
            else if (flag == "-chop") result.chop = int(number(flag, 16, 4096));
            else if (flag == "-maxchop") result.maxchop = int(number(flag, 16, 4096));
            else if (flag == "-scale") result.scale = number(flag, 1e-3, 16);
            else if (flag == "-bounce") result.bounce = int(number(flag, 0, 100));
            else if (flag == "-gamma") result.gamma = number(flag, .05, 4);
            else if (flag == "-smooth") result.smooth = int(number(flag, 0, 180));
            else throw std::runtime_error("Unsupported QRAD option for --qrad-settings: " + flag);
        }
        return result;
    }
};
// The ZHLT/VHLT/SDHLT worker's lighting options. -1 keeps the compiler's own
// default, so default settings reproduce the fixed worker command ("-extra")
// for every family. ZHLT recovery matches them to each map: cs_siege was
// compiled with many bounces and -smooth 80, de_dust2 without -extra.
struct NativeSettings {
    bool extra = true;
    int bounce = -1, smooth = -1, chop = -1;
    // -nodynbounce: switchable light styles reach only directly lit faces.
    bool dynbounce = true;
    // -sparse: hlrad's sparse visibility matrix holds 262,140 patches rather
    // than 65,535 and lights identically.
    bool sparse = false;
    // hlrad's -scale multiplies all light before clipping and gamma; -gamma
    // encodes the result as 256 * (light / 256) ^ gamma; -sky scales the
    // diffuse light of light_environment's sky.
    double scale = 1, gamma = .5, sky = 1;
    bool operator==(const NativeSettings &) const = default;
    std::string scale_text() const {
        std::ostringstream out;
        out << std::setprecision(6) << scale;
        return out.str();
    }
    std::vector<std::string> arguments() const {
        std::vector<std::string> result;
        if (extra) result.push_back("-extra");
        if (!dynbounce) result.push_back("-nodynbounce");
        if (sparse) result.push_back("-sparse");
        if (scale != 1) {
            result.push_back("-scale");
            result.push_back(scale_text());
        }
        if (gamma != .5) {
            std::ostringstream out;
            out << std::setprecision(6) << gamma;
            result.push_back("-gamma");
            result.push_back(out.str());
        }
        if (sky != 1) {
            std::ostringstream out;
            out << std::setprecision(6) << sky;
            result.push_back("-sky");
            result.push_back(out.str());
        }
        for (const auto &[flag, value] : {std::pair{"-bounce", bounce}, std::pair{"-smooth", smooth}, std::pair{"-chop", chop}})
            if (value >= 0) {
                result.push_back(flag);
                result.push_back(std::to_string(value));
            }
        return result;
    }
    std::string text() const {
        std::string result;
        for (const auto &argument : arguments()) result += (result.empty() ? "" : " ") + argument;
        return result;
    }
    // hlrad options relative to ZHLT's defaults: no -extra, one bounce,
    // -smooth 50 and -chop 64.
    std::string options() const {
        std::string result;
        auto add = [&](const std::string &flag) { result += (result.empty() ? "" : " ") + flag; };
        if (extra) add("-extra");
        if (bounce >= 0 && bounce != 1) add("-bounce " + std::to_string(bounce));
        if (smooth >= 0 && smooth != 50) add("-smooth " + std::to_string(smooth));
        if (chop >= 0 && chop != 64) add("-chop " + std::to_string(chop));
        if (sparse) add("-sparse");
        if (!dynbounce) add("-nodynbounce");
        if (scale != 1) add("-scale " + scale_text());
        if (gamma != .5) {
            std::ostringstream out;
            out << std::setprecision(6) << gamma;
            add("-gamma " + out.str());
        }
        if (sky != 1) {
            std::ostringstream out;
            out << std::setprecision(6) << sky;
            add("-sky " + out.str());
        }
        return result.empty() ? "defaults" : result;
    }
    // Original hlrad options, relative to ZHLT's defaults, as options() prints them.
    static NativeSettings parse(const std::string &text) {
        NativeSettings result;
        result.extra = false;
        std::istringstream input(text);
        auto number = [&](const std::string &flag, int low, int high) {
            std::string token;
            size_t end = 0;
            int value = 0;
            if (!(input >> token)) throw std::runtime_error("Missing value after ZHLT option " + flag);
            try { value = std::stoi(token, &end); } catch (const std::exception &) { end = 0; }
            if (end != token.size() || value < low || value > high)
                throw std::runtime_error("Invalid value for ZHLT option " + flag + ": " + token);
            return value;
        };
        for (std::string flag; input >> flag;) {
            if (flag == "defaults") continue;
            if (flag == "-extra") result.extra = true;
            else if (flag == "-nodynbounce") result.dynbounce = false;
            else if (flag == "-sparse") result.sparse = true;
            else if (flag == "-sky") {
                std::string token;
                size_t end = 0;
                if (!(input >> token)) throw std::runtime_error("Missing value after ZHLT option -sky");
                try { result.sky = std::stod(token, &end); } catch (const std::exception &) { end = 0; }
                if (end != token.size() || !std::isfinite(result.sky) || result.sky < 0 || result.sky > 16)
                    throw std::runtime_error("Invalid value for ZHLT option -sky: " + token);
            }
            else if (flag == "-scale" || flag == "-gamma") {
                std::string token;
                size_t end = 0;
                double value = 0;
                if (!(input >> token)) throw std::runtime_error("Missing value after ZHLT option " + flag);
                try { value = std::stod(token, &end); } catch (const std::exception &) { end = 0; }
                if (end != token.size() || !std::isfinite(value) || value < (flag == "-scale" ? 1e-3 : .05) || value > 16)
                    throw std::runtime_error("Invalid value for ZHLT option " + flag + ": " + token);
                (flag == "-scale" ? result.scale : result.gamma) = value;
            }
            else if (flag == "-bounce") result.bounce = number(flag, 0, 1000);
            else if (flag == "-smooth") result.smooth = number(flag, 0, 180);
            else if (flag == "-chop") result.chop = number(flag, 16, 4096);
            else throw std::runtime_error("Unsupported ZHLT option for --zhlt-settings: " + flag);
        }
        return result;
    }
};
#include "detection.h"
std::map<std::string, std::string> environment() {
    auto result = lm::process_environment();
    for (auto it = result.begin(); it != result.end();) {
        auto key = upper(it->first);
        if (key.starts_with("LM_") && key != "LM_AUDIT_GPU_DIRECT" && key != "LM_AUDIT_GPU_TRACE" &&
            key != "LM_AUDIT_GPU_INDIRECT" && key != "LM_AUDIT_GPU_GATHER" &&
            key != "LM_DISABLE_AVX2" && key != "LM_AUDIT_CPU_GATHER" && key != "LM_GPU_KERNEL_PROFILE" && key != "LM_QRAD_KERNEL_PROFILE" && key != "LM_GPU_SCHED_AUTO" &&
            key != "LM_DISABLE_PREP_PARALLEL" && key != "LM_AUDIT_VISIBILITY_CACHE" && key != "LM_AUDIT_NATIVE_TRACE" && key != "LM_AUDIT_NATIVE_DIRECT" && key != "LM_AUDIT_NATIVE_INTERPOLATION" && key != "LM_AUDIT_NATIVE_SKY" && key != "LM_AUDIT_NATIVE_COPYLIGHT" && key != "LM_AUDIT_NATIVE_LIGHTS" && key != "LM_AUDIT_NATIVE_REFLECTIVITY" && key != "LM_AUDIT_ZHLT_GEOMETRY" && key != "LM_AUDIT_ZHLT_SAMPLES" && key != "LM_AUDIT_QRAD_GEOMETRY" && key != "LM_AUDIT_QRAD_SAMPLES" && key != "LM_AUDIT_QRAD_LIGHTS" && key != "LM_AUDIT_QRAD_PLANS" &&
            key != "LM_AUDIT_NATIVE_TRANSFERS" && key != "LM_AUDIT_ZHLT_DIRECT_TRANSPORT" && key != "LM_AUDIT_ZHLT_BASIS" &&
            key != "LM_AUDIT_VHLT_FILTER" && key != "LM_AUDIT_VHLT_FEEDBACK" && key != "LM_AUDIT_VHLT_FINISH" &&
            key != "LM_AUDIT_VHLT_COMPOSE" && key != "LM_AUDIT_VHLT_SAMPLES" && key != "LM_AUDIT_VHLT_SMOOTHING" &&
            key != "LM_AUDIT_VHLT_NORMALS" && key != "LM_AUDIT_VHLT_LAYOUT" && key != "LM_AUDIT_VHLT_PVS" && key != "LM_AUDIT_VHLT_TRIANGULATIONS" &&
            key != "LM_AUDIT_VHLT_PATCHES" && key != "LM_AUDIT_VHLT_POSITIONS" && key != "LM_AUDIT_VHLT_FRAGMENTS")
            it = result.erase(it);
        else ++it;
    }
    return result;
}
struct Child : lm::Child {
    Child() : lm::Child(::check_cancelled) {}
};
unsigned worker_count(const Options &options, size_t samples) {
    auto [available, memory] = lm::available_resources();
    // Include the bounded direct cache, its atomic-write payload and the
    // compiler's transfer/sample storage when selecting parallelism.
    uint64_t per_worker = (1536ULL << 20) + samples * 512;
    unsigned memory_limit = unsigned(std::max(uint64_t(1), (memory / 2) / per_worker));
    if (options.workers)
        return std::max(1u, std::min(unsigned(options.workers), memory_limit));
    return std::max(1u, std::min({available, memory_limit, 64u}));
}
using Emissions = std::map<std::string, std::array<float, 3>>;
struct ZhltLocalData {
    struct Face {
        std::array<float, 3> emission{};
        std::vector<ZhltLocalSample> samples;
    };
    std::vector<Face> faces;
    Emissions original;
};
struct Probe {
    RGB raw, direct, bytes;
    // Lit face styles that differ from the original layout and were tolerated.
    unsigned style_mismatches = 0;
    std::vector<std::array<int, 2>> patches;
    std::vector<CompilerBoundary> boundaries;
    std::string layout, layout_error;
    std::string raw_payload_hash, lighting_payload_hash;
    std::string patch_feedback_hash;
    Bytes membership;
    bool complete = true, channels_separable = false, frozen_channels_separable = false;
    bool self_emission_only = false, achromatic_transport = false;
    std::shared_ptr<const ZhltLocalData> local;
    Emissions emissions;
    bool source_entities = true;
};
Eigen::RowVector3d recipe_values(const std::string &recipe);
std::optional<Emissions> generated_emissions(const std::string &text) {
    Emissions result;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        std::istringstream fields(line);
        std::string name, recipe;
        if (!(fields >> name)) continue;
        std::getline(fields, recipe);
        // Only the generated one-, three- and four-number syntax is eligible.
        std::istringstream numbers(recipe);
        double value;
        while (numbers >> value) if (!std::isfinite(value) || value < 0) return {};
        if (!numbers.eof()) return {};
        Eigen::RowVector3d decoded;
        try { decoded = recipe_values(recipe); } catch (const std::runtime_error &) { return {}; }
        std::array<float, 3> rgb{};
        for (int c = 0; c < 3; ++c) {
            rgb[c] = float(decoded[c]);
            if (!std::isfinite(rgb[c]) || rgb[c] < 0) return {};
        }
        if (!result.emplace(lower(name), rgb).second) return {};
    }
    // Native workers read only this generated RAD and info_texlights. With
    // overrides excluded by the replay guard, an explicit zero and an omitted
    // texture have the same emission. Preserve that equivalence in the key.
    std::erase_if(result, [](const auto &entry) { return entry.second == std::array<float, 3>{}; });
    return result;
}
std::string quoted(const std::string &text);
class Engine {
    BSP &bsp;
    Options options;
    Profile &profile;
    fs::path work, executable, socket;
    std::shared_ptr<RecoveryMath> previous_math;
    std::unique_ptr<FD> source, entityless, gpu_log, grids;
    Child gpu;
    inline static std::atomic<uint64_t> next_gpu_service{0};
    std::atomic<uint64_t> sequence{0};
    std::mutex probe_mutex;
    lm::BakeAdmission cuda_admission;
    bool encoding_ready = false;
    bool save_native_transfer_fixture = false;
    std::unordered_map<std::string, std::shared_ptr<Probe>> recent;
    std::unordered_map<std::string, std::shared_future<std::shared_ptr<Probe>>> pending;
    std::ofstream bake_trace;

    std::shared_ptr<Probe> local_emission_bake(const Probe *base, const Emissions &values, bool entities) {
        if (!base || !base->local || !base->complete || base->source_entities != entities ||
            base->emissions.size() != values.size() || !std::isfinite(bsp.encoding.casting_threshold) ||
            bsp.encoding.casting_threshold <= 0 || !std::isfinite(bsp.encoding.direct_scale) ||
            bsp.encoding.direct_scale < 0) return {};
        std::set<std::string> changed;
        for (const auto &[name, value] : values) {
            auto previous = base->emissions.find(name);
            if (previous == base->emissions.end()) return {};
            if (previous->second == value) continue;
            bool was_emitting = false, emitting = false;
            for (unsigned c = 0; c < 3; ++c) {
                // A conservative distance from the casting threshold also
                // covers the compiler's rounded float average.
                if (std::max(value[c], previous->second[c]) >= bsp.encoding.casting_threshold * .99) return {};
                was_emitting |= double(previous->second[c]) > .001;
                emitting |= double(value[c]) > .001;
            }
            if (was_emitting != emitting) return {};
            changed.insert(name);
        }
        if (changed.empty()) return {};
        for (const auto &entity : bsp.entities) {
            auto kind = entity.find("classname");
            if (kind != entity.end() && kind->second == "info_texlights") return {};
        }
        std::vector<LMEncodeSample> input;
        std::vector<size_t> destinations;
        for (size_t face = 0; face < bsp.faces.size(); ++face) {
            const auto &geometry = bsp.faces[face];
            if (!changed.contains(geometry.texture)) continue;
            const auto &data = base->local->faces[face];
            auto original = base->local->original.find(geometry.texture);
            // Verify actual compiler emission, including any face override,
            // before treating a RAD edit as a purely local change.
            if (original == base->local->original.end() || data.emission != original->second) return {};
            auto target = geometry.offsets.find(0);
            if (target == geometry.offsets.end()) return {};
            auto [offset, count] = target->second;
            if (data.samples.size() != size_t(count) || geometry.offsets.size() != 1) return {};
            for (int i = 0; i < count; ++i) {
                LMEncodeSample sample{};
                const auto &source = data.samples[i];
                memcpy(sample.light[0], source.direct, sizeof source.direct);
                memcpy(sample.light[1], values.at(geometry.texture).data(), sizeof sample.light[1]);
                memcpy(sample.indirect, source.indirect, sizeof source.indirect);
                sample.floor = float(bsp.floor[offset + i]); sample.styles = 1;
                input.push_back(sample); destinations.push_back(size_t(offset) + i);
            }
        }
        if (input.empty()) return {};
        LMEncodeConfig config{};
        for (unsigned c = 0; c < 3; ++c) {
            config.scale[c] = float(bsp.encoding.scale[c]); config.gamma[c] = float(bsp.encoding.gamma[c]);
        }
        config.preclip = float(bsp.encoding.preclip); config.postclip = float(bsp.encoding.postclip);
        config.minimum = float(bsp.encoding.minimum); config.direct_scale = float(bsp.encoding.direct_scale);
        config.zhlt_local = 1;
        auto start = Clock::now();
        double device_seconds = 0;
        auto output = lm::gpu_encode(socket, config, input, device_seconds);
        auto probe = std::make_shared<Probe>(*base);
        probe->emissions = values;
        probe->raw_payload_hash.clear(); probe->lighting_payload_hash.clear();
        for (size_t j = 0; j < output.size(); ++j) for (unsigned c = 0; c < 3; ++c) {
            if (!std::isfinite(output[j].raw[0][c])) throw std::runtime_error("Non-finite local ZHLT lighting");
            probe->raw(destinations[j], c) = output[j].raw[0][c];
            probe->bytes(destinations[j], c) = output[j].bytes[0][c];
        }
        lm_stats measured{};
        measured.gpu_encode_calls = 1; measured.gpu_encode_samples = input.size();
        measured.gpu_seconds = device_seconds;
        measured.gpu_bytes = input.size() * (sizeof(LMEncodeSample) + sizeof(LMEncodeResult));
        measured.seconds[LM_ENCODE] = seconds(start);
        profile.sample(measured, 0, measured.gpu_bytes);
        {
            std::lock_guard lock(profile.mutex);
            ++profile.local_emission_replays; profile.local_emission_samples += input.size();
        }
        return probe;
    }

    // QRAD lighting settings for subsequent bakes. They change only between
    // recovery stages, never while bakes are in flight.
    QradSettings qrad;
    NativeSettings native;
    CompilerEncoding original_encoding;

  public:
    unsigned workers;
    // Rolling wall time for completed fitting passes on this compiler/backend.
    double seconds_per_refinement = 0;
    const QradSettings &qrad_settings() const { return qrad; }
    const NativeSettings &native_settings() const { return native; }
    void set_native_settings(const NativeSettings &settings) {
        // The worker reports -scale and -gamma in its encoding; the next probe sets it.
        if (settings.scale != native.scale || settings.gamma != native.gamma) encoding_ready = false;
        native = settings;
    }
    void set_qrad_settings(const QradSettings &settings) {
        qrad = settings;
        // QRAD's -scale multiplies raw light before clipping and -gamma encodes
        // it. The fitting objective and byte encoder read both from the BSP encoding.
        if (options.compiler == "qrad") {
            for (auto &value : bsp.encoding.scale) value = settings.scale;
            for (auto &value : bsp.encoding.gamma) value = settings.gamma;
        }
    }
    Engine(BSP &bsp, const Options &options, Profile &profile, const fs::path &work)
        : bsp(bsp), options(options), profile(profile), work(work), original_encoding(bsp.encoding) {
        profile.verbose = options.verbose;
        if (!options.qrad_settings.empty()) qrad = QradSettings::parse(options.qrad_settings);
        if (options.bounces >= 0) qrad.bounce = options.bounces;
        if (options.qrad_smooth != 45) qrad.smooth = options.qrad_smooth;
        set_qrad_settings(qrad);
        if (!options.zhlt_settings.empty()) native = NativeSettings::parse(options.zhlt_settings);
        if (options.bounces >= 0) native.bounce = options.bounces;
        if (!options.profile.empty()) {
            auto path = options.profile; path += ".bakes.jsonl";
            if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
            bake_trace.open(path, std::ios::binary | std::ios::trunc);
            if (!bake_trace) throw std::runtime_error("Cannot create bake timing journal: " + path.string());
        }
        executable = lm::executable_path();
        if (options.compiler == "vhlt" || options.compiler == "sdhlt") {
            this->options.wad_dirs = lm::wad_search::directories(options.wad_dirs, options.bsp, executable, root);
            if (options.verbose)
                for (const auto &directory : this->options.wad_dirs)
                    profile.note("WAD search: " + directory.string());
        }
        workers = worker_count(options, bsp.target.rows());
        profile.fitting_threads = workers;
        const bool strip_styles = options.compiler == "zhlt" && bsp.has_unused_entity_styles();
        source = strip_styles ? memory_file(work, "radbruter-input", bsp.compiler_entities(true, true))
            : bsp.layout == lm::BspLayout::blue_shift
            ? memory_file(work, "radbruter-input", bsp.compiler_bytes())
            : memory_file(work, "radbruter-input", bsp.bytes);
        entityless = memory_file(work, "radbruter-no-entities", bsp.without_lights(strip_styles));
        std::vector<lm::LightmapGrid> original_grids(bsp.faces.size());
        for (size_t i = 0; i < bsp.faces.size(); ++i) {
            const auto &face = bsp.faces[i];
            if (!face.offsets.empty()) original_grids[i] = {face.u, face.v, face.width, face.height};
        }
        std::array<uint32_t, 2> grid_header{lm::grid_magic, lm::checked_cast<uint32_t>(original_grids.size())};
        Bytes grid_data(sizeof grid_header + original_grids.size() * sizeof(lm::LightmapGrid));
        memcpy(grid_data.data(), grid_header.data(), sizeof grid_header);
        memcpy(grid_data.data() + sizeof grid_header, original_grids.data(),
               original_grids.size() * sizeof(lm::LightmapGrid));
        grids = memory_file(work, "radbruter-original-grids", grid_data);
        if (options.compiler != "qrad" &&
            !fs::is_regular_file(executable.parent_path() / "bin" / ("radbruter-" + options.compiler + lm::executable_suffix)))
            throw std::runtime_error("Missing native compiler: " + options.compiler);
        if (options.backend != "cpu") {
            Timer timer(profile, "gpu_startup");
            // work is already private to this recovery. Keep the endpoint short
            // enough for POSIX sockaddr_un while distinguishing test engines.
            socket = work / ("gpu" + std::to_string(next_gpu_service.fetch_add(1, std::memory_order_relaxed)) + ".sock");
            gpu_log = memory_file(work, "radbruter-gpu-log");
            gpu.start({executable.string(), "--gpu-service", socket.string()}, environment(),
                      {{gpu_log->fd, 1}, {gpu_log->fd, 2}});
            auto start = Clock::now();
            while (!fs::exists(socket)) {
                check_cancelled();
                if (gpu.exited()) {
                    int code = 0;
                    gpu.wait(code);
                    auto raw = read_fd(gpu_log->fd);
                    std::string error(raw.begin(), raw.end());
                    socket.clear();
                    if (options.backend == "cuda" || code != lm::gpu_unavailable_exit)
                        throw std::runtime_error("CUDA initialization failed: " + error);
                    break;
                }
                // A cold full compiler program can exceed one minute during
                // NVRTC/driver loading. Keep startup bounded and cancellable.
                if (seconds(start) > 180) {
                    gpu.stop();
                    socket.clear();
                    throw std::runtime_error("CUDA initialization timed out");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
        if (options.verbose)
            profile.note("64-bit native recovery; " + std::to_string(workers) + " threads; " + backend() +
                         " radiosity; " + (options.cache ? "temporary cache for this recovery only"
                                                        : "lighting caches disabled"));
        profile.gpu_fit_socket = options.compiler == "zhlt" || options.compiler == "qrad" || options.compiler == "vhlt" ? socket : fs::path{};
        previous_math = bsp.gpu_math;
        profile.gpu_math.reset();
        if (!profile.gpu_fit_socket.empty()) {
            profile.gpu_math = std::make_shared<RecoveryMath>();
            profile.gpu_math->socket = profile.gpu_fit_socket;
        }
        bsp.gpu_math = profile.gpu_math;
    }
    std::string backend() const { return socket.empty() ? "cpu" : "cuda"; }
    void save_host_transfer_fixture(bool enabled) { save_native_transfer_fixture = enabled; }
    ~Engine() {
        bsp.gpu_math = previous_math;
        if (options.compiler == "qrad") bsp.encoding = original_encoding;
        gpu.stop();
        if (!socket.empty()) { std::error_code ignored; fs::remove(socket, ignored); }
    }
    std::string backend_label() const {
        if (!socket.empty())
            return "CUDA";
        return lm::cpu_avx2_enabled() ? "AVX2" : "CPU";
    }
    std::string compiler() const { return options.compiler; }
    const std::shared_ptr<RecoveryMath> &math() const { return bsp.gpu_math; }
    bool cache_enabled() const { return options.cache; }
    bool skip_lows() const { return options.skip_lows; }
    bool freeze_derivatives() const { return options.frozen_derivatives && options.compiler == "qrad"; }
    template <class Function> void parallel(size_t count, Function fn) {
        if (!count)
            return;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::exception_ptr error;
        std::mutex errors;
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < std::min(size_t(workers), count); ++t)
            threads.emplace_back([&] {
                batch_thread_share = std::max(1u, workers / unsigned(std::min(size_t(workers), count)));
                try {
                    for (;;) {
                        check_cancelled();
                        if (failed)
                            break;
                        size_t index = next++;
                        if (index >= count)
                            break;
                        fn(index);
                    }
                } catch (...) {
                    std::lock_guard lock(errors);
                    if (!error)
                        error = std::current_exception();
                    failed = true;
                }
            });
        for (auto &thread : threads)
            thread.join();
        if (error)
            std::rethrow_exception(error);
    }
    std::shared_ptr<Probe> bake(const Emissions &values, bool entities = true, bool cpu = false,
                                const std::string *formatted = nullptr, const Bytes *membership = nullptr,
                                bool uncached = false, const Probe *replay_base = nullptr,
                                const QradSettings *settings = nullptr, const NativeSettings *native_settings = nullptr) {
        check_cancelled();
        const QradSettings &qrad = settings ? *settings : this->qrad;
        const NativeSettings &native = native_settings ? *native_settings : this->native;
        std::ostringstream rad;
        if (formatted)
            rad << *formatted;
        else
            for (const auto &[name, value] : values)
                rad << name << ' ' << std::setprecision(9) << value[0] << ' ' << value[1] << ' ' << value[2]
                    << '\n';
        // The worker arguments are fixed for this bake before it can be queued.
        const auto qrad_arguments = qrad.arguments();
        std::string text = rad.str(),
                    signature = text + (entities ? "entities" : "none") + (cpu ? "cpu" : backend());
        if (options.compiler == "qrad") signature += "qrad:" + qrad.text() + "|" + options.qrad_flags;
        else signature += "native:" + native.text() + "|" + options.native_flags;
        if (membership) {
            if (cpu || formatted || options.compiler != "qrad")
                throw std::runtime_error("Only derivative probes may freeze sample membership");
            signature += "fixed-samples:" + lm::sha256(membership->data(), membership->size());
        }
        auto key = lm::sha256(signature.data(), signature.size());
        std::shared_ptr<std::promise<std::shared_ptr<Probe>>> producer;
        std::shared_future<std::shared_ptr<Probe>> waiting;
        if (options.cache && !formatted && !cpu && !uncached) {
            std::lock_guard lock(probe_mutex);
            auto it = recent.find(key);
            if (it != recent.end()) {
                ++profile.probe_cache_hits;
                return it->second;
            }
            auto active = pending.find(key);
            if (active != pending.end()) {
                waiting = active->second;
                ++profile.probe_cache_hits;
            } else {
                producer = std::make_shared<std::promise<std::shared_ptr<Probe>>>();
                pending.emplace(key, producer->get_future().share());
            }
        }
        if (waiting.valid()) {
            while (waiting.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready)
                check_cancelled();
            return waiting.get();
        }
        try {
            auto decoded = options.compiler == "zhlt" ? generated_emissions(text) : std::optional<Emissions>{};
            if (decoded && options.cache && !cpu && !uncached && !socket.empty() && !membership) {
                auto start = Clock::now();
                if (auto probe = local_emission_bake(replay_base, *decoded, entities)) {
                    uint64_t id = sequence++;
                    std::lock_guard lock(probe_mutex);
                    if (bake_trace.is_open()) {
                        bake_trace << std::setprecision(12) << "{\"id\":" << id << ",\"elapsed\":" << seconds(profile.start)
                            << ",\"wall\":" << seconds(start) << ",\"local_emission_replay\":true,\"cpu_reference\":false,\"uncached\":false"
                            << ",\"patches\":" << probe->patches.size() << ",\"layout\":" << ::quoted(probe->layout)
                            << ",\"rad\":" << ::quoted(text) << "}\n";
                        bake_trace.flush();
                        if (!bake_trace) throw std::runtime_error("Cannot write bake timing journal");
                    }
                    if (producer) {
                        if (recent.size() >= std::max(2u, workers)) recent.erase(recent.begin());
                        recent[key] = probe; pending.erase(key); producer->set_value(probe);
                    }
                    return probe;
                }
            }
            auto queue_start = Clock::now();
            bool queued_cuda = !cpu && !socket.empty() && options.compiler != "qrad";
            auto admission = cuda_admission.acquire(queued_cuda,
                ::check_cancelled, [&](int delta) { if (profile.progress) profile.progress->queue_bake(delta); });
            if (queued_cuda) profile.add("cuda_admission_wait", seconds(queue_start));
            uint64_t id = sequence++;
            auto rad_path = work / ("probe" + std::to_string(id) + ".rad");
            struct Remove {
                fs::path path;
                ~Remove() {
                    std::error_code ec;
                    fs::remove(path, ec);
                }
            } cleanup{rad_path};
            {
                Timer timer(profile, "rad_io");
                atomic_write(rad_path, text);
                std::lock_guard lock(profile.mutex);
                profile.disk_bytes_written += text.size();
            }
            auto floats = memory_file(work, "radbruter-floats"),
                 result = memory_file(work, "radbruter-result"), log = memory_file(work, "radbruter-log");
            auto status_file = memory_file(work, "radbruter-status");
            lm::WorkerStatus status;
            status.phase = LM_LOAD;
            auto last_report = Clock::now();
            int reported_phase = -1;
            auto update_status = [&] {
                lm::read_worker_status(status_file->fd, status);
                if (profile.progress) profile.progress->worker(id, status);
                if (options.verbose && status.sequence &&
                    (reported_phase != status.phase || seconds(last_report) >= 5)) {
                    reported_phase = status.phase; last_report = Clock::now();
                    profile.note("Bake " + std::to_string(id) + ": " + lm::phase_name(status.phase) +
                        ", faces " + std::to_string(status.faces) + "/" + std::to_string(status.total_faces) +
                        ", queries " + std::to_string(status.queries) + ", batches " + std::to_string(status.batches) +
                        ", capacity " + std::to_string(status.capacity) + ", GPU connection wait " +
                        std::to_string(double(status.connection_wait_ns) / 1e9) + "s");
                }
            };
            struct EndStatus {
                lm::Progress *progress; uint64_t id;
                ~EndStatus() { if (progress) progress->worker_done(id); }
            } end_status{profile.progress, id};
            auto env = environment();
            if (save_native_transfer_fixture) env["RB_TEST_ZHLT_HOST_TRANSFERS"] = "1";
            env.erase("LM_GPU_SOCKET");
            env.erase("LM_REFERENCE");
            env.erase("LM_CACHE_DIR");
            env.erase("LM_MEMBERSHIP_FD");
            env["LM_BSP_INPUT"] = lm::input_descriptor_path();
            env["LM_NO_BSP_WRITE"] = "1";
            env["LM_FLOAT_FD"] = "121";
            env["LM_RESULT_FD"] = "122";
            env["LM_GRID_FD"] = "124";
            env["LM_STATUS_FD"] = "125";
            if (options.native_batch_limit) env["LM_NATIVE_BATCH_LIMIT"] = std::to_string(options.native_batch_limit);
            if (options.native_query_limit) env["LM_NATIVE_QUERY_LIMIT"] = std::to_string(options.native_query_limit);
            if (options.self_test) env["LM_TEST_PATCH_FEEDBACK"] = "1";
            if (options.preserve_styles && options.compiler == "qrad") env["LM_PRESERVE_STYLES"] = "1";
            // An admitted CUDA worker is the only compiler running; a parallel slot share would idle the CPUs.
            unsigned threads = queued_cuda ? workers : (batch_thread_share ? batch_thread_share : workers);
            env["LM_FACE_THREADS"] = std::to_string(threads);
            if (cpu)
                env["LM_REFERENCE"] = "1";
            if (options.cache && !cpu && !uncached)
                env["LM_CACHE_DIR"] = (work / "cache").string();
            if (!cpu && !socket.empty())
                env["LM_GPU_SOCKET"] = socket.string();
            std::unique_ptr<FD> sampling;
            if (membership) {
                sampling = memory_file(work, "radbruter-derivative-samples", *membership);
                env["LM_MEMBERSHIP_FD"] = "123";
            }
            Child child;
            std::vector<std::string> command{executable.string(), "--qrad-worker"};
            if (options.qrad_flags.empty()) command.insert(command.end(), qrad_arguments.begin(), qrad_arguments.end());
            else {
                std::istringstream flags(options.qrad_flags);
                for (std::string flag; flags >> flag;) command.push_back(flag);
            }
            command.insert(command.end(), {"-lights", rad_path.string(),
                                           (work / ("probe" + std::to_string(id) + ".bsp")).string()});
            if (options.compiler != "qrad") {
                const unsigned leaf_limit = options.compiler == "zhlt" ? 8192 : LM_BSP_MAX_LEAVES;
                if (unsigned(bsp.header.lumps[LUMP_LEAFS].filelen) / sizeof(dleaf_t) > leaf_limit)
                    throw std::runtime_error(options.compiler + " supports at most " + std::to_string(leaf_limit) + " BSP leaves");
                command = {(executable.parent_path() / "bin" /
                            ("radbruter-" + options.compiler + lm::executable_suffix))
                               .string(),
                           "-nolog",
                           "-threads",
                           std::to_string(cpu ? 1 : threads)};
                const auto native_arguments = native.arguments();
                command.insert(command.end(), native_arguments.begin(), native_arguments.end());
                command.insert(command.end(), {"-lights", rad_path.string()});
                const uint32_t default_textures = options.compiler == "zhlt" ? 4u << 20 : 32u << 20;
                const auto default_lighting = lm::result_limits(options.compiler).lighting;
                for (auto [name, bytes, capacity] : {
                    std::tuple{"-texdata", uint32_t(bsp.header.lumps[LUMP_TEXTURES].filelen), default_textures},
                    std::tuple{"-lightdata", uint32_t(bsp.header.lumps[LUMP_LIGHTING].filelen), default_lighting}}) {
                    if (bytes < capacity) continue;
                    command.push_back(name);
                    command.push_back(std::to_string(lm::native_input_capacity(bytes, capacity) / 1024));
                }
                if (options.self_test) {
                    if (options.test_disable_sky_fix && options.compiler == "vhlt") command.push_back("-noskyfix");
                    for (const auto &[flag, values] : {
                            std::pair{options.compiler == "zhlt" ? "-coljitter" : "-colourjitter", options.test_colour_jitter},
                            std::pair{"-jitter", options.test_mono_jitter}}) {
                        if (std::any_of(values.begin(), values.end(), [](float value) { return value != 0; })) {
                            command.push_back(flag);
                            for (float value : values) command.push_back(std::to_string(value));
                        }
                    }
                }
                // The legacy ZHLT worker has no -waddir option; VHLT/SDHLT
                // load external texture pixels through their WAD readers.
                if (options.compiler == "vhlt" || options.compiler == "sdhlt")
                    for (const auto &directory : options.wad_dirs) {
                        command.push_back("-waddir");
                        command.push_back(directory.string());
                    }
                std::istringstream native_flags(options.native_flags);
                for (std::string flag; native_flags >> flag;) {
                    // hlrad has no flag to undo -extra.
                    if (flag == "-noextra") std::erase(command, std::string("-extra"));
                    else command.push_back(flag);
                }
                command.push_back((work / ("probe" + std::to_string(id) + ".bsp")).string());
            }
            auto start = Clock::now();
            std::vector<std::pair<int, int>> descriptors{{entities ? source->fd : entityless->fd, 120},
                                                         {floats->fd, 121},
                                                         {result->fd, 122},
                                                         {grids->fd, 124},
                                                         {status_file->fd, 125},
                                                         {log->fd, 1},
                                                         {log->fd, 2}};
            if (sampling)
                descriptors.emplace_back(sampling->fd, 123);
            child.start(command, env, descriptors);
            int code;
            auto rss = child.wait(code, update_status);
            update_status();
            if (options.verbose)
                profile.note("Bake " + std::to_string(id) + ": " + lm::phase_name(status.phase) +
                    ", faces " + std::to_string(status.faces) + "/" + std::to_string(status.total_faces) +
                    ", queries " + std::to_string(status.queries) + ", batches " + std::to_string(status.batches) +
                    ", capacity " + std::to_string(status.capacity) + ", GPU connection wait " +
                    std::to_string(double(status.connection_wait_ns) / 1e9) + "s");
            profile.add("compiler_wall_sum", seconds(start));
            if (code) {
                auto data = read_fd(log->fd);
                std::string error(data.begin(), data.end());
                if (!options.verbose)
                    error = worker_error_summary(error);
                else if (error.size() > 3000)
                    error.erase(0, error.size() - 3000);
                if (gpu_log && !socket.empty()) {
                    std::lock_guard lock(probe_mutex);
                    auto gpu_data = read_fd(gpu_log->fd);
                    if (!gpu_data.empty())
                        error += "\nCUDA service: " + worker_error_summary(std::string(gpu_data.begin(), gpu_data.end()));
                }
                throw std::runtime_error("Lighting compiler failed (" + std::to_string(code) + "): " + error);
            }
            Timer timer(profile, "probe_ipc_and_decode");
            auto binary = read_fd(result->fd), dump = read_fd(floats->fd);
            Cursor cursor{binary};
            auto limits = lm::result_limits(options.compiler);
            if (options.compiler != "qrad")
                limits.lighting = lm::native_input_capacity(uint32_t(bsp.header.lumps[LUMP_LIGHTING].filelen), limits.lighting);
            if (options.compiler != "qrad") for (const auto &entity : bsp.entities) {
                auto kind = entity.find("classname"), size = entity.find("lightdata");
                if (kind == entity.end() || kind->second != "info_compile_parameters" || size == entity.end()) continue;
                // Upstream IntForKey accepts an optional sign/space and numeric prefix.
                errno = 0;
                int64_t kib = std::strtoll(size->second.c_str(), nullptr, 10);
                if (errno == ERANGE || kib > int64_t(INT32_MAX) / 1024)
                    throw std::runtime_error("Invalid compiler lighting memory limit");
                if (kib > 0) limits.lighting = std::max(limits.lighting, uint32_t(kib * 1024));
            }
            auto payload = lm::read_result_payload(cursor, options.compiler, uint32_t(bsp.faces.size()), limits);
            auto protocol = payload.protocol;
            auto measured = payload.stats;
            auto nfaces = payload.nfaces, lighting_size = payload.lighting_size, npatches = payload.npatches;
            auto probe = std::make_shared<Probe>();
            if (decoded) probe->emissions = *decoded;
            probe->source_entities = entities;
            probe->channels_separable = entities && options.compiler == "zhlt" && (measured.native_channel_separable & LM_NATIVE_SEPARABLE);
            probe->self_emission_only = !entities && options.compiler == "zhlt" &&
                (measured.native_channel_separable & LM_NATIVE_SEPARABLE) && measured.gpu_direct_calls && !measured.gpu_direct_pairs;
            probe->achromatic_transport = !entities && options.compiler == "zhlt" &&
                (measured.native_channel_separable & LM_NATIVE_SEPARABLE) && (measured.native_channel_separable & LM_NATIVE_ACHROMATIC);
            probe->frozen_channels_separable = entities && options.compiler == "qrad" &&
                options.frozen_derivatives && measured.native_channel_separable == 1;
#ifndef _WIN32
            // QRAD's x87 parsing of four-number recipes may round differently
            // from the fitter's SSE decoding. Retain explicit checks there.
            if (formatted) probe->frozen_channels_separable = false;
#endif
            probe->layout = std::move(payload.layout);
            static_assert(sizeof(dface_t) == 20);
            std::vector<dface_t> faces(nfaces);
            memcpy(faces.data(), payload.faces.data(), payload.faces.size());
            const auto *lighting = payload.lighting.data();
            probe->patches.resize(npatches);
            memcpy(probe->patches.data(), payload.patches.data(), payload.patches.size());
            if (options.self_test) {
                probe->lighting_payload_hash = lm::sha256(payload.faces.data(),
                    payload.faces.size() + payload.lighting.size() + payload.patches.size());
                probe->raw_payload_hash = lm::sha256(dump.data(), dump.size());
            }
            if (protocol == LM_QRAD_RESULT_MAGIC) {
                auto start = cursor.pos;
                cursor.take(64);
                if (cursor.get<uint32_t>() != nfaces)
                    throw std::runtime_error("Invalid sampling faces");
                for (uint32_t i = 0; i < nfaces; ++i) {
                    auto count = cursor.get<uint32_t>();
                    if (count > 65536)
                        throw std::runtime_error("Invalid sampling mask");
                    const auto *mask = cursor.take(count);
                    if (std::any_of(mask, mask + count, [](auto v) { return v > 1; }))
                        throw std::runtime_error("Invalid sampling membership");
                }
                probe->membership.assign(binary.begin() + start, binary.begin() + cursor.pos);
            }
            if (protocol == LM_NATIVE_RESULT_MAGIC) {
                auto encoding = cursor.get<CompilerEncoding>();
                std::vector<float> floors(nfaces);
                memcpy(floors.data(), cursor.take(nfaces * sizeof(float)), nfaces * sizeof(float));
                std::lock_guard lock(probe_mutex);
                if (!encoding_ready) {
                    bsp.encoding = encoding;
                    bsp.native_encoding = true;
                    for (size_t i = 0; i < bsp.face_ids.size(); ++i)
                        bsp.floor[i] = floors[bsp.face_ids[i]];
                    encoding_ready = true;
                } else if (encoding.bounces = bsp.encoding.bounces; memcmp(&bsp.encoding, &encoding, sizeof encoding)) {
                    // Settings trials may change the bounce count, which only the
                    // profile reports; the byte encoding itself must not change.
                    throw std::runtime_error("Compiler encoding settings changed between probes");
                }
                auto count = cursor.get<uint32_t>();
                if (count > nfaces)
                    throw std::runtime_error("Invalid compiler casting boundaries");
                probe->boundaries.resize(count);
                memcpy(probe->boundaries.data(), cursor.take(count * sizeof(CompilerBoundary)),
                       count * sizeof(CompilerBoundary));
                for (const auto &boundary : probe->boundaries)
                    if (boundary.face < 0 || uint32_t(boundary.face) >= nfaces)
                        throw std::runtime_error("Invalid casting face");
                probe->patch_feedback_hash.assign(reinterpret_cast<const char *>(cursor.take(64)), 64);
                if (probe->patch_feedback_hash.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Invalid patch feedback signature");
                auto local_count = cursor.get<uint32_t>();
                if (local_count > nfaces || (local_count && (options.compiler != "zhlt" || !measured.native_channel_separable)))
                    throw std::runtime_error("Invalid local ZHLT face count");
                if (local_count) {
                    auto local = std::make_shared<ZhltLocalData>();
                    local->faces.resize(nfaces);
                    for (unsigned j = 0; j < local_count; ++j) {
                        auto face = cursor.get<uint32_t>(), count = cursor.get<uint32_t>();
                        if (face >= nfaces || !count || count > 65536 || !local->faces[face].samples.empty())
                            throw std::runtime_error("Invalid local ZHLT face samples");
                        auto &data = local->faces[face];
                        data.emission = cursor.get<std::array<float, 3>>();
                        for (float value : data.emission) if (!std::isfinite(value) || value < 0)
                            throw std::runtime_error("Invalid local ZHLT emission");
                        data.samples.resize(count);
                        memcpy(data.samples.data(), cursor.take(size_t(count) * sizeof(ZhltLocalSample)),
                               size_t(count) * sizeof(ZhltLocalSample));
                        for (const auto &sample : data.samples) for (unsigned c = 0; c < 3; ++c)
                            if (!std::isfinite(sample.direct[c]) || !std::isfinite(sample.indirect[c]))
                                throw std::runtime_error("Invalid local ZHLT lighting");
                    }
                    if (decoded) { local->original = *decoded; probe->local = std::move(local); }
                }
            }
            if (cursor.pos != binary.size())
                throw std::runtime_error("Trailing native worker data");
            probe->raw = RGB::Zero(bsp.target.rows(), 3);
            probe->direct = probe->raw;
            probe->bytes = probe->raw;
            Cursor raw{dump};
            size_t accounted = 0;
            std::vector<std::array<bool, 4>> matched(nfaces);
            unsigned extra_styles = 0, missing_styles = 0, missing_nonblack = 0;
            std::string first_extra, first_missing;
            while (raw.pos < dump.size()) {
                auto fid = raw.get<int32_t>(), style = raw.get<int32_t>(), count = raw.get<int32_t>();
                if (fid < 0 || size_t(fid) >= bsp.faces.size() || count < 0 || count > 65536 || style < 0 || style >= 255)
                    throw std::runtime_error("Invalid float lightmap record");
                auto p = raw.take(size_t(count) * 24);
                auto original = bsp.faces[fid].offsets.find(style);
                if (original == bsp.faces[fid].offsets.end()) {
                    // A style the original lighting lacks on this face. A black one
                    // changes no compared byte: the native compilers bounce style
                    // slots onwards even where no light of that style arrives.
                    bool black = options.compiler != "qrad";
                    for (size_t k = 0; black && k < size_t(count) * 6; ++k) {
                        float value;
                        memcpy(&value, p + k * 4, 4);
                        black = value == 0;
                    }
                    if (black) continue;
                    if (options.compiler == "qrad") probe->complete = false;
                    ++extra_styles;
                    if (first_extra.empty()) first_extra = "face " + std::to_string(fid) + ", style " + std::to_string(style);
                    continue;
                }
                auto [offset, expected] = original->second;
                for (unsigned slot = 0; slot < 4; ++slot)
                    if (bsp.faces[fid].disk.styles[slot] == style) {
                        if (matched[fid][slot]) throw std::runtime_error("Duplicate float lightmap record");
                        matched[fid][slot] = true;
                    }
                if (expected != count)
                    throw std::runtime_error("Native lightmap grid differs from original BSP at face " +
                                             std::to_string(fid) + ": expected " + std::to_string(expected) +
                                             ", received " + std::to_string(count));
                int slot = 0;
                while (slot < 4 && faces[fid].styles[slot] != style)
                    ++slot;
                if (slot == 4 || faces[fid].lightofs < 0 ||
                    uint64_t(faces[fid].lightofs) + uint64_t(slot + 1) * count * 3 > lighting_size)
                    throw std::runtime_error("Invalid rebuilt lighting offset");
                for (int i = 0; i < count; ++i)
                    for (int c = 0; c < 3; ++c) {
                        float direct, indirect;
                        memcpy(&direct, p + i * 24 + c * 4, 4);
                        memcpy(&indirect, p + i * 24 + 12 + c * 4, 4);
                        if (!std::isfinite(direct) || !std::isfinite(indirect))
                            throw std::runtime_error("Non-finite worker lighting");
                        probe->direct(offset + i, c) = direct;
                        probe->raw(offset + i, c) = 2.0 * direct + indirect;
                        probe->bytes(offset + i, c) =
                            lighting[faces[fid].lightofs + slot * count * 3 + i * 3 + c];
                    }
                accounted += count;
            }
            if (accounted != size_t(bsp.target.rows()) && options.compiler == "qrad")
                probe->complete = false;
            for (unsigned face = 0; face < nfaces; ++face) {
                for (unsigned slot = 0; slot < 4; ++slot) {
                    int style = bsp.faces[face].disk.styles[slot];
                    auto target = bsp.faces[face].offsets.find(style);
                    if (target == bsp.faces[face].offsets.end() || matched[face][slot]) continue;
                    ++missing_styles;
                    auto [offset, count] = target->second;
                    bool lit = bsp.target.middleRows(offset, count).maxCoeff() != 0;
                    missing_nonblack += lit;
                    if (first_missing.empty()) first_missing = "face " + std::to_string(face) + ", style " +
                        std::to_string(style) + (lit ? " (nonzero target)" : " (black target)");
                }
            }
            if (options.compiler != "qrad") {
                // Older hlrad builds light switchable styles on slightly different
                // borderline faces: de_survivor differs on 1 of 7,130 face styles,
                // cs_havana on 1.9%. Those samples cannot be reproduced and count
                // as errors; missing black styles stay black. A larger mismatch
                // is a different lighting layout.
                size_t face_styles = 0;
                for (const auto &face : bsp.faces) face_styles += face.offsets.size();
                if (size_t(extra_styles) + missing_nonblack > face_styles * 3 / 100) probe->complete = false;
                probe->style_mismatches = extra_styles + missing_nonblack;
            }
            if (!probe->complete) {
                probe->layout_error = std::to_string(extra_styles) + " extra face styles" +
                    (first_extra.empty() ? "" : " (first: " + first_extra + ")") + "; " +
                    std::to_string(missing_styles) + " missing face styles, " + std::to_string(missing_nonblack) + " nonblack" +
                    (first_missing.empty() ? "" : " (first: " + first_missing + ")");
            }
            for (size_t i = 0; i < faces.size(); ++i)
                if (memcmp(&faces[i], &bsp.faces[i].disk, 12))
                    throw std::runtime_error("Compiler changed face geometry");
            profile.sample(measured, rss, binary.size() + dump.size());
            if (bake_trace.is_open()) {
                std::lock_guard lock(probe_mutex);
                bake_trace << std::setprecision(12) << "{\"id\":" << id << ",\"elapsed\":" << seconds(profile.start)
                    << ",\"wall\":" << seconds(start) << ",\"cpu_reference\":" << (cpu ? "true" : "false")
                    << ",\"uncached\":" << (uncached ? "true" : "false")
                    << ",\"geometry\":" << measured.seconds[LM_GEOMETRY]
                    << ",\"direct\":" << measured.seconds[LM_DIRECT]
                    << ",\"transfers\":" << measured.seconds[LM_TRANSFERS]
                    << ",\"bounce\":" << measured.seconds[LM_BOUNCE]
                    << ",\"encode\":" << measured.seconds[LM_ENCODE]
                    << ",\"geometry_hits\":" << measured.geometry_hits
                    << ",\"transfer_hits\":" << measured.transfer_hits
                    << ",\"transfer_misses\":" << measured.transfer_misses
                    << ",\"sampling_hits\":" << measured.direct_hits
                    << ",\"direct_replays\":" << measured.gpu_direct_cache_hits
                    << ",\"gpu_bytes\":" << measured.gpu_bytes
                    << ",\"gpu_seconds\":" << measured.gpu_seconds
                    << ",\"patches\":" << probe->patches.size()
                    << ",\"layout\":" << ::quoted(probe->layout)
                    << ",\"raw_hash\":" << ::quoted(probe->raw_payload_hash)
                    << ",\"lighting_hash\":" << ::quoted(probe->lighting_payload_hash)
                    << ",\"rad\":" << ::quoted(text) << "}\n";
                bake_trace.flush();
                if (!bake_trace) throw std::runtime_error("Cannot write bake timing journal");
            }
            if (!formatted && !cpu && options.cache && !uncached) {
                std::lock_guard lock(probe_mutex);
                // A small bounded cache only avoids exact duplicate evaluations.
                // Derivative arrays belong to the solver, not an accumulating history.
                if (recent.size() >= std::max(2u, workers))
                    recent.erase(recent.begin());
                recent[key] = probe;
                pending.erase(key);
                producer->set_value(probe);
            }
            return probe;
        } catch (...) {
            if (!cpu && !socket.empty() && options.compiler != "qrad") cuda_admission.fail(std::current_exception());
            if (producer) {
                std::lock_guard lock(probe_mutex);
                pending.erase(key);
                producer->set_exception(std::current_exception());
            }
            throw;
        }
    }
};
bool training_sample(const BSP &bsp, int i) {
    return i == 0 || bsp.face_ids[i] != bsp.face_ids[i - 1] || bsp.styles[i] != bsp.styles[i - 1] ||
           (i + bsp.face_ids[i]) % 5 != 0;
}
std::vector<int> training_rows(const BSP &bsp, bool all = false) {
    std::vector<int> rows;
    for (int i = 0; i < bsp.target.rows(); ++i)
        if (bsp.styles[i] == 0 && (all || training_sample(bsp, i)))
            rows.push_back(i);
    if (rows.empty())
        throw std::runtime_error("Map has too few independent style-0 samples for fitting");
    return rows;
}
std::vector<unsigned char> recovery_sample_flags(const BSP &bsp) {
    std::vector<unsigned char> result(size_t(bsp.target.rows()));
    for (int i = 0; i < bsp.target.rows(); ++i)
        if (bsp.styles[i] == 0) result[i] = training_sample(bsp, i) ? 3 : 1;
    return result;
}
LMRecoveryEncoding recovery_encoding(const CompilerEncoding &settings) {
    LMRecoveryEncoding result{};
    std::copy(settings.scale, settings.scale + 3, result.scale);
    std::copy(settings.gamma, settings.gamma + 3, result.gamma);
    result.preclip = settings.preclip; result.postclip = settings.postclip;
    result.minimum = settings.minimum; result.rounding = settings.rounding;
    return result;
}
LMRecoveryQuality recovery_quality(const BSP &bsp, const Probe &probe, const Probe *previous = nullptr) {
    if (!bsp.gpu_math || probe.bytes.rows() != bsp.target.rows() || (previous && previous->bytes.rows() != bsp.target.rows()))
        throw std::logic_error("CUDA accuracy request outside its engine or sample layout");
    auto flags = recovery_sample_flags(bsp);
    auto result = lm::gpu_recovery_quality(bsp.gpu_math->socket, lm::checked_cast<unsigned>(bsp.target.rows()),
        probe.bytes.data(), bsp.target.data(), flags.data(), previous ? previous->bytes.data() : nullptr);
    bsp.gpu_math->record(LM_RECOVERY_QUALITY);
    return result;
}
struct Quality {
    double mae = 0, capped = 0, rmse = 0, exact = 0, within2 = 0, train_mae = 0, train_capped = 0,
           heldout_mae = 0, style0_exact = 0, style0_mae = 0;
};
Quality recovery_quality_metrics(const LMRecoveryQuality &q) {
    return {q.mae, q.capped, q.rmse, q.exact, q.within2, q.train_mae, q.train_capped,
            q.heldout_mae, q.style0_exact, q.style0_mae};
}
Quality quality(const BSP &bsp, const Probe &probe) {
    if (bsp.gpu_math) {
        auto q = recovery_quality(bsp, probe);
        return recovery_quality_metrics(q);
    }
    Quality result;
    size_t count = 0, train = 0, heldout = 0;
    for (int i = 0; i < bsp.target.rows(); ++i)
        for (int c = 0; c < 3; ++c) {
            double error = std::abs(probe.bytes(i, c) - bsp.target(i, c));
            ++count;
            result.mae += error;
            result.capped += std::min(error, 3.0);
            result.rmse += error * error;
            result.exact += error == 0;
            result.within2 += error <= 2;
            if (bsp.styles[i] == 0) {
                result.style0_exact += error == 0;
                result.style0_mae += error;
                if (training_sample(bsp, i)) {
                    ++train;
                    result.train_mae += error;
                    result.train_capped += std::min(error, 3.0);
                } else {
                    ++heldout;
                    result.heldout_mae += error;
                }
            }
        }
    result.mae /= count;
    result.capped /= count;
    result.rmse = std::sqrt(result.rmse / count);
    result.exact /= count;
    result.within2 /= count;
    result.train_mae /= std::max(size_t(1), train);
    result.train_capped /= std::max(size_t(1), train);
    result.heldout_mae /= std::max(size_t(1), heldout);
    result.style0_exact /= std::max(size_t(1), train + heldout);
    result.style0_mae /= std::max(size_t(1), train + heldout);
    return result;
}
Emissions emissions(const std::vector<std::string> &names, const RGB &values) {
    Emissions result;
    for (size_t i = 0; i < names.size(); ++i)
        result[names[i]] = {float(values(i, 0)), float(values(i, 1)), float(values(i, 2))};
    return result;
}
Vector nnls(const Matrix &a, const Vector &b) {
    int n = lm::checked_cast<int>(a.cols());
    Vector x = Vector::Zero(n);
    if (!n)
        return x;
    Matrix gram = a.transpose() * a;
    Vector rhs = a.transpose() * b;
    std::vector<bool> active(n, false);
    const double tolerance = 1e-11 * std::max(1.0, rhs.cwiseAbs().maxCoeff());
    for (int iteration = 0; iteration < n * 30; ++iteration) {
        Vector gradient = rhs - gram * x;
        int best = -1;
        double largest = tolerance;
        for (int j = 0; j < n; ++j)
            if (!active[j] && gradient[j] > largest) {
                largest = gradient[j];
                best = j;
            }
        if (best < 0)
            break;
        active[best] = true;
        for (int inner = 0; inner < n * 3; ++inner) {
            std::vector<int> indices;
            for (int j = 0; j < n; ++j)
                if (active[j])
                    indices.push_back(j);
            Matrix g(indices.size(), indices.size());
            Vector r(indices.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                r[i] = rhs[indices[i]];
                for (size_t j = 0; j < indices.size(); ++j)
                    g(i, j) = gram(indices[i], indices[j]);
            }
            Vector local = g.completeOrthogonalDecomposition().solve(r), candidate = Vector::Zero(n);
            for (size_t i = 0; i < indices.size(); ++i)
                candidate[indices[i]] = local[i];
            bool positive = true;
            for (auto j : indices)
                if (candidate[j] <= 0)
                    positive = false;
            if (positive) {
                x = candidate;
                break;
            }
            double alpha = 1;
            for (auto j : indices)
                if (candidate[j] <= 0 && x[j] > candidate[j])
                    alpha = std::min(alpha, x[j] / (x[j] - candidate[j]));
            x += alpha * (candidate - x);
            for (auto j : indices)
                if (x[j] <= 1e-12) {
                    x[j] = 0;
                    active[j] = false;
                }
        }
    }
    return x.cwiseMax(0);
}
std::atomic<uint64_t> next_fit_model{1};
struct LightingObjective {
    RGB base, target;
    Vector floor;
    std::array<Matrix, 3> matrix;
    struct Inputs {
        RGB base, target; Vector floor; std::array<Matrix, 3> matrix;
        const uint64_t id = next_fit_model.fetch_add(1, std::memory_order_relaxed);
    };
    std::shared_ptr<const Inputs> shared_inputs;
    void share_inputs() {
        if (shared_inputs) return;
        auto inputs = std::make_shared<Inputs>();
        inputs->base = std::move(base); inputs->target = std::move(target);
        inputs->floor = std::move(floor); inputs->matrix = std::move(matrix);
        shared_inputs = std::move(inputs);
    }
    std::string objective = "midpoint", robust = "huber";
    double width = .5, margin = .002;
    CompilerEncoding encoding;
    bool native = false;
    std::shared_ptr<lm::GpuFitter> gpu_fitter;
    void begin_gpu(const fs::path &socket) {
        if (gpu_fitter) throw std::logic_error("GPU fitting session is already active");
        share_inputs();
        const auto &data = *shared_inputs;
        LMFitConfig config{};
        std::copy(encoding.scale, encoding.scale + 3, config.scale);
        std::copy(encoding.gamma, encoding.gamma + 3, config.gamma);
        config.preclip = encoding.preclip; config.postclip = encoding.postclip;
        config.minimum = encoding.minimum; config.rounding = encoding.rounding;
        config.width = width; config.margin = margin;
        config.rows = lm::checked_cast<unsigned>(data.base.rows());
        config.parameters = lm::checked_cast<unsigned>(data.matrix[0].cols());
        config.interval = objective == "interval"; config.cauchy = robust == "cauchy";
        config.qrad = !native;
        const double *matrices[]{data.matrix[0].data(), data.matrix[1].data(), data.matrix[2].data()};
        gpu_fitter = std::make_shared<lm::GpuFitter>(socket, data.id, config, data.base.data(), data.target.data(),
                                                  data.floor.data(), matrices);
    }
    struct RowMemo { double raw[3], loss[3], gradient[3]; bool valid = false; };
    struct GammaMemo { uint64_t key = 0; double value = 0, slope = 0; bool valid = false; };
    std::vector<RowMemo> row_memo;
    using GammaTable = std::array<std::array<GammaMemo, 128>, 3>;
    GammaTable gamma_memo{};
    std::vector<GammaTable> worker_gamma;
    bool memo_enabled = false;
    uint64_t rows_reused = 0, rows_evaluated = 0;
    uint64_t gamma_reused = 0, gamma_evaluated = 0;
    std::shared_ptr<lm::FittingThreads> executor;
    RGB row_losses;
    void begin_row_memo(unsigned workers = 1) {
        const auto &base = shared_inputs ? shared_inputs->base : this->base;
        row_memo.clear(); rows_reused = rows_evaluated = 0;
        gamma_memo = {}; gamma_reused = gamma_evaluated = 0; memo_enabled = true;
        if (uint64_t(base.rows()) <= (64u << 20) / sizeof(RowMemo)) row_memo.resize(size_t(base.rows()));
        executor.reset();
        worker_gamma.clear();
        if (workers > 1 && base.rows() >= 1024) {
            row_losses.resize(base.rows(), 3);
            // Native gamma memoization belongs to each helper. Sharing the
            // mutable lookup table would race even though the inputs are fixed.
            if (native) worker_gamma.resize(std::clamp(workers, 1u, 8u));
            executor = std::make_shared<lm::FittingThreads>(workers);
        }
    }
    double operator()(const Vector &x, Vector &gradient) {
        check_cancelled();
        const auto &base = shared_inputs ? shared_inputs->base : this->base;
        const auto &target = shared_inputs ? shared_inputs->target : this->target;
        const auto &floor = shared_inputs ? shared_inputs->floor : this->floor;
        const auto &matrix = shared_inputs ? shared_inputs->matrix : this->matrix;
        int rows = lm::checked_cast<int>(base.rows()), parameters = lm::checked_cast<int>(matrix[0].cols());
        if (gpu_fitter) {
            gradient.resize(parameters * 3);
            double loss = gpu_fitter->evaluate(x.data(), gradient.data());
            rows_evaluated += rows; gamma_evaluated += uint64_t(rows) * 3;
            return loss;
        }
        RGB raw = base, g(rows, 3);
        for (int c = 0; c < 3; ++c) {
            Vector column(parameters);
            for (int j = 0; j < parameters; ++j)
                column[j] = x[j * 3 + c];
            raw.col(c) += matrix[c] * column;
        }
        double loss = 0;
        struct alignas(64) RowCounts {
            uint64_t reused = 0, evaluated = 0, gamma_reused = 0, gamma_evaluated = 0;
        } row_counts[8];
        const bool threaded = bool(executor);
        auto evaluate_rows = [&](size_t first, size_t end, unsigned worker) {
            auto &reused = threaded ? row_counts[worker].reused : rows_reused;
            auto &evaluated = threaded ? row_counts[worker].evaluated : rows_evaluated;
            auto &gamma = threaded && native ? worker_gamma[worker] : gamma_memo;
            auto &gamma_hits = threaded ? row_counts[worker].gamma_reused : gamma_reused;
            auto &gamma_misses = threaded ? row_counts[worker].gamma_evaluated : gamma_evaluated;
            for (int i = int(first); i < int(end); ++i) {
                RowMemo *memo = row_memo.empty() ? nullptr : &row_memo[i];
                if (memo && memo->valid && !memcmp(memo->raw, raw.data() + size_t(i) * 3, sizeof memo->raw)) {
                    // Retain the original three scalar additions into the global
                    // loss; summing a cached row total would change its rounding.
                    if (threaded) memcpy(row_losses.data() + size_t(i) * 3, memo->loss, sizeof memo->loss);
                    else for (int c = 0; c < 3; ++c) loss += memo->loss[c];
                    memcpy(g.data() + size_t(i) * 3, memo->gradient, sizeof memo->gradient);
                    ++reused; continue;
                }
                ++evaluated;
                auto add_loss = [&](int c, double value) {
                    if (threaded) row_losses(i, c) = value; else loss += value;
                    if (memo) memo->loss[c] = value;
                };
                auto remember = [&] {
                    if (!memo) return;
                    memcpy(memo->raw, raw.data() + size_t(i) * 3, sizeof memo->raw);
                    memcpy(memo->gradient, g.data() + size_t(i) * 3, sizeof memo->gradient);
                    memo->valid = true;
                };
                if (native) {
                    double value[3], jac[3][3]{};
                    for (int c = 0; c < 3; ++c) {
                        value[c] = std::max(raw(i, c) * encoding.scale[c], std::max(floor[i], 1e-12));
                        jac[c][c] =
                            raw(i, c) * encoding.scale[c] > std::max(floor[i], 1e-12) ? encoding.scale[c] : 0;
                    }
                    auto normalize = [&](double limit) {
                        int peak = int(std::max_element(value, value + 3) - value);
                        if (limit < 0 || value[peak] <= limit)
                            return;
                        double factor = limit / value[peak], peak_jac[3];
                        std::copy(jac[peak], jac[peak] + 3, peak_jac);
                        for (int c = 0; c < 3; ++c)
                            for (int d = 0; d < 3; ++d)
                                jac[c][d] = factor * (jac[c][d] - value[c] / value[peak] * peak_jac[d]);
                        for (auto &v : value)
                            v *= factor;
                    };
                    normalize(encoding.preclip);
                    for (int c = 0; c < 3; ++c) {
                        double input = value[c] / 256, slope;
                        uint64_t key; memcpy(&key, &input, sizeof key);
                        auto &memo = gamma[c][(key ^ (key >> 32) ^ (key >> 16)) & 127];
                        if (memo_enabled && memo.valid && memo.key == key) {
                            slope = memo.slope; value[c] = memo.value; ++gamma_hits;
                        } else {
                            slope = encoding.gamma[c] * std::pow(input, encoding.gamma[c] - 1);
                            value[c] = 256 * std::pow(input, encoding.gamma[c]);
                            if (memo_enabled) memo = {key, value[c], slope, true};
                            ++gamma_misses;
                        }
                        for (auto &v : jac[c])
                            v *= slope;
                    }
                    normalize(encoding.postclip);
                    double local[3];
                    for (int c = 0; c < 3; ++c) {
                        if (value[c] < encoding.minimum || value[c] > 255) {
                            value[c] = std::clamp(value[c], encoding.minimum, 255.0);
                            std::fill(jac[c], jac[c] + 3, 0);
                        }
                        double target = (shared_inputs ? shared_inputs->target : this->target)(i, c) - encoding.rounding;
                        double residual = objective == "interval"
                                              ? std::min(value[c] - target - margin, 0.0) +
                                                    std::max(value[c] - target - 1 + margin, 0.0)
                                              : value[c] - target - .5;
                        double z = residual / width;
                        if (robust == "cauchy") {
                            add_loss(c, .5 * width * width * std::log1p(z * z));
                            local[c] = residual / (1 + z * z);
                        } else {
                            double r = std::sqrt(1 + z * z);
                            add_loss(c, width * width * (r - 1));
                            local[c] = residual / r;
                        }
                    }
                    for (int d = 0; d < 3; ++d) {
                        g(i, d) = 0;
                        for (int c = 0; c < 3; ++c)
                            g(i, d) += local[c] * jac[c][d] / (rows * 3);
                    }
                    remember();
                    continue;
                }
                double scaled[3], clipped[3], local[3];
                int peak_channel = 0;
                for (int c = 0; c < 3; ++c) {
                    scaled[c] = std::max(raw(i, c) * encoding.scale[c], std::max(floor[i], 1e-12));
                    if (scaled[c] > scaled[peak_channel])
                        peak_channel = c;
                }
                double peak = scaled[peak_channel], factor = std::min(1.0, 255.0 / peak), weighted = 0;
                for (int c = 0; c < 3; ++c) {
                    clipped[c] = scaled[c] * factor;
                    const double power = encoding.gamma[c];
                    double prediction = power == .5 ? 16 * std::sqrt(clipped[c])
                                                    : 256 * std::pow(clipped[c] / 256, power), residual;
                    if (objective == "interval")
                        residual = std::min(prediction - target(i, c) - margin, 0.0) +
                                   std::max(prediction - target(i, c) - 1 + margin, 0.0);
                    else
                        residual = prediction - target(i, c) - .5;
                    double z = residual / width, derivative;
                    if (robust == "cauchy") {
                        add_loss(c, .5 * width * width * std::log1p(z * z));
                        derivative = residual / (1 + z * z);
                    } else {
                        double r = std::sqrt(1 + z * z);
                        add_loss(c, width * width * (r - 1));
                        derivative = residual / r;
                    }
                    local[c] = power == .5 ? derivative * 8 / std::sqrt(clipped[c])
                                           : derivative * power * std::pow(clipped[c] / 256, power - 1);
                    weighted += local[c] * scaled[c];
                    g(i, c) = local[c] * factor;
                }
                if (peak > 255)
                    g(i, peak_channel) -= factor / peak * weighted;
                for (int c = 0; c < 3; ++c)
                    g(i, c) *= raw(i, c) * encoding.scale[c] > std::max(floor[i], 1e-12) ? encoding.scale[c] / (rows * 3) : 0;
                remember();
            }
        };
        if (executor) {
            executor->run(rows, 1024, evaluate_rows);
            for (const auto &counts : row_counts) {
                rows_reused += counts.reused; rows_evaluated += counts.evaluated;
                gamma_reused += counts.gamma_reused; gamma_evaluated += counts.gamma_evaluated;
            }
            // Preserve every loss addition, including the channel order. A
            // parallel reduction would change optimization decisions.
            for (int i = 0; i < rows; ++i) for (int c = 0; c < 3; ++c) loss += row_losses(i, c);
        } else evaluate_rows(0, rows, 0);
        gradient.resize(parameters * 3);
        auto project = [&](size_t first, size_t end, unsigned) {
            for (int c = int(first); c < int(end); ++c) {
                Vector column = matrix[c].transpose() * g.col(c);
                for (int j = 0; j < parameters; ++j)
                    gradient[j * 3 + c] = column[j];
            }
        };
        if (executor) executor->run(3, 1, project); else project(0, 3, 0);
        return loss / (rows * 3);
    }
};
struct SolveInfo {
    int iterations = 0;
    double loss = 0;
    bool converged = false;
};
SolveInfo minimize(LightingObjective &function, Vector &x, const Vector &lo, const Vector &hi, int iterations,
                   Profile &profile) {
    Timer timer(profile, "optimization");
    // Four objectives may already be solving concurrently. Share the same
    // requested CPU budget rather than giving each solve a full helper pool.
    const auto rows = function.shared_inputs ? function.shared_inputs->base.rows() : function.base.rows();
    if (rows && x.size() && !profile.gpu_fit_socket.empty())
        function.begin_gpu(profile.gpu_fit_socket);
    else function.begin_row_memo(batch_thread_share ? batch_thread_share : profile.fitting_threads);
    // Targets, floors and encoding settings are immutable during one solve.
    // Never retain memoized rows across separate solves/settings changes.
    struct MemoScope {
        LightingObjective &function; Profile &profile;
        ~MemoScope() {
            std::lock_guard lock(profile.mutex);
            profile.objective_rows_reused += function.rows_reused;
            profile.objective_rows_evaluated += function.rows_evaluated;
            profile.objective_gamma_reused += function.gamma_reused;
            profile.objective_gamma_evaluated += function.gamma_evaluated;
            if (function.gpu_fitter) {
                profile.gpu_fit_evaluations += function.gpu_fitter->evaluations;
                profile.gpu_fit_checkpoints += function.gpu_fitter->solver_checkpoints;
                profile.gpu_fit_upload_bytes += function.gpu_fitter->uploaded_bytes;
                profile.gpu_fit_seconds += function.gpu_fitter->device_seconds;
                function.gpu_fitter.reset();
            }
            function.row_memo.clear(); function.memo_enabled = false;
            function.executor.reset();
        }
    } memo_scope{function, profile};
    LBFGSpp::LBFGSBParam<double> parameters;
    parameters.m = 30;
    parameters.epsilon = 2e-9;
    parameters.epsilon_rel = 2e-9;
    parameters.past = 1;
    parameters.delta = 1e-12;
    parameters.max_iterations = iterations;
    parameters.max_linesearch = 40;
    if (function.gpu_fitter) {
        LMFitSolveConfig config{lm::checked_cast<unsigned>(x.size()), unsigned(parameters.m),
            lm::checked_cast<unsigned>(iterations), unsigned(parameters.max_linesearch),
            parameters.epsilon, parameters.epsilon_rel, parameters.delta, parameters.min_step,
            parameters.max_step, parameters.ftol, parameters.wolfe};
        auto solved = function.gpu_fitter->minimize(config, x.data(), lo.data(), hi.data(), [&] {
            check_cancelled();
            if (profile.progress) profile.progress->evaluated();
        });
        function.rows_evaluated += uint64_t(solved.evaluations) * rows;
        const bool stall = solved.status >= 3;
        const char *reason = solved.status == 4 ? "the line search step became smaller than the minimum value allowed" :
            solved.status == 5 ? "the line search step became larger than the maximum value allowed" :
            "the line search routine is unable to sufficiently decrease the function value";
        {
            std::lock_guard lock(profile.mutex);
            ++profile.gpu_solver_runs;
            if (stall) { ++profile.optimizer_stalls; ++profile.optimizer_stall_reasons[reason]; }
        }
        if (stall && profile.verbose) profile.note("Optimizer retained best feasible result: " + std::string(reason));
        return {stall ? -1 : int(solved.iteration), solved.loss, solved.status == 1};
    }
    LBFGSpp::LBFGSBSolver<double> solver(parameters);
    auto solved = lm::minimize_finite(function, solver, x, lo, hi, [&] {
        if (profile.progress) profile.progress->evaluated();
    });
    SolveInfo info{solved.iterations, solved.loss, solved.stall.empty() && solved.iterations < iterations};
    if (!solved.stall.empty()) {
        std::lock_guard lock(profile.mutex);
        ++profile.optimizer_stalls;
        ++profile.optimizer_stall_reasons[solved.stall];
        if (profile.verbose) profile.note("Optimizer retained best feasible result: " + solved.stall);
    }
    return info;
}
LightingObjective make_objective(const BSP &bsp, const RGB &base, const std::array<Matrix, 3> &matrices,
                                 bool all = false, size_t sample_limit = 0) {
    auto rows = training_rows(bsp, all);
    if (sample_limit && rows.size() > sample_limit) {
        const auto count = rows.size();
        for (size_t i = 0; i < sample_limit; ++i)
            rows[i] = rows[i * count / sample_limit];
        rows.resize(sample_limit);
    }
    LightingObjective function;
    function.encoding = bsp.encoding;
    function.native = bsp.native_encoding;
    function.base.resize(rows.size(), 3);
    function.target.resize(rows.size(), 3);
    function.floor.resize(rows.size());
    for (int c = 0; c < 3; ++c)
        function.matrix[c].resize(rows.size(), matrices[c].cols());
    for (size_t i = 0; i < rows.size(); ++i) {
        function.base.row(i) = base.row(rows[i]);
        function.target.row(i) = bsp.target.row(rows[i]);
        function.floor[i] = bsp.floor[rows[i]];
        for (int c = 0; c < 3; ++c)
            function.matrix[c].row(i) = matrices[c].row(rows[i]);
    }
    return function;
}
double median(std::vector<double> values) {
    if (values.empty())
        return 0;
    auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    return values.size() % 2 ? *middle : (*middle + *std::max_element(values.begin(), middle)) * .5;
}
struct Fit {
    std::vector<std::string> names;
    RGB values;
    std::shared_ptr<Probe> probe;
    std::vector<std::string> recipes;
};
constexpr double low_emission_cutoff = 1000;
bool prune_low_emitters(Fit &fit) {
    // Compare decoded emission so RGB-only and RGB/brightness recipes use the
    // same cutoff, even when their color channels are not normalized to 255.
    if (!fit.recipes.empty())
        fit.recipes.resize(fit.names.size());
    size_t kept = 0;
    for (size_t j = 0; j < fit.names.size(); ++j) {
        if (fit.values.row(j).maxCoeff() < low_emission_cutoff)
            continue;
        if (kept != j) {
            fit.names[kept] = std::move(fit.names[j]);
            fit.values.row(kept) = fit.values.row(j);
            if (!fit.recipes.empty())
                fit.recipes[kept] = std::move(fit.recipes[j]);
        }
        ++kept;
    }
    if (kept == fit.names.size())
        return false;
    fit.names.resize(kept);
    fit.values.conservativeResize(kept, 3);
    if (!fit.recipes.empty())
        fit.recipes.resize(kept);
    fit.probe.reset();
    return true;
}
Fit skip_low_emitters(Fit fit, Engine &engine) {
    if (engine.skip_lows() && prune_low_emitters(fit))
        fit.probe = engine.bake(emissions(fit.names, fit.values));
    return fit;
}
using Basis = std::array<Matrix, 3>;
// Basis probes bake every named texture at a tiny background emission. QRAD and ZHLT chop any
// texlight above 0.001 finely but only create surface direct lights at 25 or more, so the pin
// gives every probe the shared lit patch layout (one cold visibility/transfer build) without
// multiplying the direct-lighting work by the number of pinned textures. Raw radiosity is
// linear in emission, so the slope measured from the pinned layout is the same basis column.
// VHLT/SDHLT chop by emitmode, which is the casting decision itself, so they are not pinned.
constexpr float basis_pin = .01f, basis_step = 1000;
bool layout_pinning(const Engine &engine) {
    return engine.compiler() == "qrad" || engine.compiler() == "zhlt";
}
// hlrad chops emitting faces finely, so probing a large wall as a texture
// light can exceed the compiler's patch limit (de_piranesi's outer walls do).
// A texture that cannot be lit within the limit is not a plausible texture
// light; returns false for such a probe instead of failing the recovery.
bool within_patch_limit(const std::function<void()> &probe) {
    try {
        probe();
        return true;
    } catch (const std::runtime_error &e) {
        if (cancelled || std::string(e.what()).find("MAX_PATCHES") == std::string::npos) throw;
        return false;
    }
}
RGB basis_column(const std::string &name, const Emissions &pins, const RGB &pinned, Engine &engine) {
    auto values = pins;
    float from = pins.count(name) ? basis_pin : 0;
    values[name] = {from + basis_step, from + basis_step, from + basis_step};
    auto probe = engine.bake(values, false);
    if (engine.math()) {
        const double step[3] = {basis_step, basis_step, basis_step};
        auto data = lm::gpu_recovery_difference(engine.math()->socket, lm::checked_cast<unsigned>(pinned.rows()),
            pinned.data(), probe->raw.data(), nullptr, step, nullptr, 1);
        engine.math()->record(LM_RECOVERY_DIFFERENCE);
        return Eigen::Map<const RGB>(data.data(), pinned.rows(), 3);
    }
    return (probe->raw - pinned) / basis_step;
}
// QRAD's byte value, before truncation, for linear light.
double qrad_encoded(const BSP &bsp, double value, int channel) {
    const double gamma = bsp.encoding.gamma[channel];
    return gamma == .5 ? 16 * std::sqrt(value) : 256 * std::pow(value / 256, gamma);
}
double decoded_target(const BSP &bsp, int row, int channel) {
    if (!bsp.native_encoding && bsp.encoding.gamma[channel] == .5)
        return std::pow(bsp.target(row, channel) + .5, 2) / (256 * bsp.encoding.scale[channel]);
    if (!bsp.native_encoding)
        return 256 * std::pow((bsp.target(row, channel) + .5) / 256, 1 / bsp.encoding.gamma[channel]) /
               bsp.encoding.scale[channel];
    double value = bsp.target(row, channel) + .5 - bsp.encoding.rounding;
    return 256 * std::pow(std::max(value, 0.0) / 256, 1 / bsp.encoding.gamma[channel]) /
           bsp.encoding.scale[channel];
}
double sample_ceiling(const BSP &bsp) {
    return bsp.native_encoding && bsp.encoding.postclip >= 0 ? std::min(250.0, bsp.encoding.postclip - 2)
                                                             : 250;
}
RGB coarse_fit(const BSP &bsp, const std::vector<std::string> &names, const Basis &basis, const RGB &baseline,
               bool exclude_floor, Profile &profile) {
    Timer timer(profile, "linear_initialization");
    RGB x = RGB::Zero(names.size(), 3);
    if (!profile.gpu_fit_socket.empty() && !names.empty() && bsp.target.rows()) {
        std::vector<LMFitNnlsRow> rows(size_t(bsp.target.rows()));
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < bsp.target.rows(); ++i) {
                auto &row = rows[i];
                std::copy(bsp.target.data() + size_t(i) * 3, bsp.target.data() + size_t(i) * 3 + 3, row.target);
                row.baseline = baseline(i, c); row.floor = bsp.floor[i];
                row.eligible = bsp.styles[i] == 0 && training_sample(bsp, i);
            }
            LMFitNnlsConfig config{};
            config.rows = lm::checked_cast<unsigned>(bsp.target.rows()); config.columns = lm::checked_cast<unsigned>(names.size());
            config.passes = 4; config.prepare = 1; config.native = bsp.native_encoding; config.exclude_floor = exclude_floor;
            config.channel = c; config.ceiling = sample_ceiling(bsp); config.scale = bsp.encoding.scale[c];
            config.gamma = bsp.encoding.gamma[c]; config.rounding = bsp.encoding.rounding;
            double seconds = 0;
            auto solution = lm::gpu_nnls(profile.gpu_fit_socket, config, basis[c].data(), nullptr, seconds, rows.data());
            x.col(c) = Eigen::Map<const Vector>(solution.data(), solution.size());
            std::lock_guard lock(profile.mutex);
            ++profile.gpu_initializer_runs; profile.gpu_fit_seconds += seconds;
        }
        return x;
    }
    for (int c = 0; c < 3; ++c) {
        std::vector<int> rows;
        for (int i = 0; i < bsp.target.rows(); ++i) {
            double peak = bsp.target.row(i).maxCoeff();
            if (bsp.styles[i] == 0 && training_sample(bsp, i) && peak < sample_ceiling(bsp) &&
                (exclude_floor ? (bsp.native_encoding
                                      ? decoded_target(bsp, i, c) * bsp.encoding.scale[c] > bsp.floor[i] + 1
                                      : bsp.target(i, c) > qrad_encoded(bsp, bsp.floor[i], c) + 2)
                               : peak > 5))
                rows.push_back(i);
        }
        // A genuinely dark channel can have no samples above the minimum-light
        // floor. Leave its initial emission zero; the full clipped objective
        // still evaluates every channel, including floor and saturated samples.
        if (rows.empty())
            continue;
        Matrix a(rows.size(), names.size());
        Vector y(rows.size()), weights = Vector::Ones(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            a.row(i) = basis[c].row(rows[i]);
            y[i] = decoded_target(bsp, rows[i], c) - baseline(rows[i], c);
        }
        if (!profile.gpu_fit_socket.empty() && a.cols()) {
            LMFitNnlsConfig config{lm::checked_cast<unsigned>(a.rows()), lm::checked_cast<unsigned>(a.cols()), 4, 0};
            double seconds = 0;
            auto solution = lm::gpu_nnls(profile.gpu_fit_socket, config, a.data(), y.data(), seconds);
            x.col(c) = Eigen::Map<const Vector>(solution.data(), solution.size());
            std::lock_guard lock(profile.mutex);
            ++profile.gpu_initializer_runs; profile.gpu_fit_seconds += seconds;
            continue;
        }
        for (int iteration = 0; iteration < 4; ++iteration) {
            Matrix weighted = a.array().colwise() * weights.array();
            Vector target = y.cwiseProduct(weights);
            x.col(c) = nnls(weighted, target);
            Vector residual = a * x.col(c) - y;
            for (int i = 0; i < residual.size(); ++i)
                weights[i] = std::sqrt(1 / std::max(1.0, std::abs(residual[i]) / 3));
        }
    }
    return x;
}
bool residual_emitter(const std::array<std::vector<double>, 3> &samples,
                      const std::array<double, 3> &value) {
    if (samples[0].size() < 10 ||
        !std::all_of(value.begin(), value.end(), [](double v) { return std::isfinite(v); }))
        return false;
    auto strongest = std::max_element(value.begin(), value.end());
    double weakest = *std::min_element(value.begin(), value.end());
    if (weakest > 2) return true;
    // Colored self-emission can have a weak or zero channel. Requiring all
    // three channels above 2 missed c2a4's green water (blue is about 1.76).
    // For these extra candidates require nonnegative channel medians and
    // broad support, so a few bright errors cannot invent an emitter.
    if (weakest < 0 || *strongest <= 2) return false;
    const auto &channel = samples[strongest - value.begin()];
    size_t supported = std::count_if(channel.begin(), channel.end(),
                                    [](double v) { return std::isfinite(v) && v > 2; });
    return supported * 3 >= channel.size() * 2;
}
bool zhlt_local_basis(const BSP &bsp, const std::string &name, const std::array<double, 3> &estimate,
                      const Probe *witness, RGB &response) {
    if (!witness || !witness->complete || !witness->self_emission_only ||
        !std::isfinite(bsp.encoding.direct_scale) || bsp.encoding.direct_scale <= 0 ||
        !std::isfinite(bsp.encoding.casting_threshold) || bsp.encoding.casting_threshold <= 0)
        return false;
    for (const auto &entity : bsp.entities)
        if (entity.contains("classname") && entity.at("classname") == "info_texlights") return false;
    // The residual was divided by two above. Use the compiler's actual direct
    // scale to nominate only candidates comfortably below surface casting.
    if (*std::max_element(estimate.begin(), estimate.end()) * 2 / bsp.encoding.direct_scale >=
        bsp.encoding.casting_threshold * .75) return false;
    std::vector<unsigned char> has_patch(bsp.faces.size());
    for (const auto &boundary : witness->boundaries) has_patch[boundary.face] = 1;
    response = RGB::Zero(bsp.target.rows(), 3);
    for (int i = 0; i < response.rows(); ++i)
        if (bsp.styles[i] == 0 && has_patch[bsp.face_ids[i]] && bsp.faces[bsp.face_ids[i]].texture == name)
            response.row(i).setConstant(bsp.encoding.direct_scale);
    // ZHLT adds this self-emission after patch feedback. In the certified,
    // entityless/no-direct-light probe it cannot generate bounced light.
    return true;
}
struct TextureRows {
    std::unordered_map<std::string, std::vector<int>> by_name;
    explicit TextureRows(const BSP &bsp) {
        by_name.reserve(bsp.textures.size());
        // Keep the original sample order, including disjoint faces sharing a
        // texture. The bootstrap uses style zero throughout these scans.
        for (int i = 0; i < bsp.target.rows(); ++i) if (bsp.styles[i] == 0)
            by_name[bsp.faces[bsp.face_ids[i]].texture].push_back(i);
    }
    std::span<const int> operator[](const std::string &name) const {
        auto found = by_name.find(name);
        return found == by_name.end() ? std::span<const int>{} : std::span<const int>(found->second);
    }
};
// discover: nominate weak self-emitting textures from the residual. Under a
// mismatched compiler model ordinary surfaces can look self-emitting, so the
// settings-screening seed fit leaves this to the final bootstrap.
Fit refine_initial(const BSP &bsp, std::vector<std::string> names, Basis basis, const RGB &base,
                   const Emissions &pins, const RGB &pinned, Engine &engine, Profile &profile,
                   const TextureRows &texture_rows,
                   const Probe *pinned_probe = nullptr, bool discover = true) {
    RGB x = coarse_fit(bsp, names, basis, base, false, profile);
    std::vector<bool> added(names.size(), false);
    if (discover) {
        RGB residual(bsp.target.rows(), 3);
        if (bsp.gpu_math) {
            const double *matrices[]{basis[0].data(), basis[1].data(), basis[2].data()};
            auto data = lm::gpu_recovery_residual(bsp.gpu_math->socket, lm::checked_cast<unsigned>(base.rows()),
                lm::checked_cast<unsigned>(x.rows()), base.data(), bsp.target.data(), matrices, x.data(),
                recovery_encoding(bsp.encoding), bsp.native_encoding);
            residual = Eigen::Map<const RGB>(data.data(), base.rows(), 3);
            bsp.gpu_math->record(LM_RECOVERY_RESIDUAL);
        } else {
            for (int c = 0; c < 3; ++c) {
                for (int i = 0; i < residual.rows(); ++i)
                    residual(i, c) = decoded_target(bsp, i, c);
                residual.col(c) -= base.col(c) + basis[c] * x.col(c);
            }
            residual *= .5;
        }
        for (const auto &name : bsp.textures) {
            if (std::find(names.begin(), names.end(), name) != names.end())
                continue;
            std::array<std::vector<double>, 3> samples;
            const auto rows = texture_rows[name];
            for (auto &channel : samples) channel.reserve(rows.size());
            for (int i : rows)
                if (training_sample(bsp, i) && bsp.floor[i] == 0 &&
                    bsp.target.row(i).maxCoeff() < sample_ceiling(bsp))
                    for (int c = 0; c < 3; ++c)
                        samples[c].push_back(residual(i, c));
            if (samples[0].size() < 10)
                continue;
            std::array<double, 3> value{median(samples[0]), median(samples[1]), median(samples[2])};
            if (!residual_emitter(samples, value))
                continue;
            RGB response;
            if (bsp.native_encoding) {
                if (engine.compiler() == "zhlt" && zhlt_local_basis(bsp, name, value, pinned_probe, response))
                    ++profile.local_basis_columns;
                else if (!within_patch_limit([&] { response = basis_column(name, pins, pinned, engine); }))
                    continue;
            }
            int column = lm::checked_cast<int>(names.size());
            names.push_back(name);
            added.push_back(true);
            for (auto &matrix : basis)
                matrix.conservativeResize(Eigen::NoChange, column + 1);
            x.conservativeResize(column + 1, 3);
            if (bsp.native_encoding) {
                for (int c = 0; c < 3; ++c)
                    basis[c].col(column) = response.col(c);
            } else
                for (int c = 0; c < 3; ++c) {
                    basis[c].col(column).setZero();
                    for (int i : rows) basis[c](i, column) = 2;
                }
            for (int c = 0; c < 3; ++c)
                x(column, c) = value[c];
        }
    }
    for (size_t j = 0; j < names.size(); ++j) {
        if (bsp.native_encoding || !(x.row(j).mean() < 25)) continue;
        const auto rows = texture_rows[names[j]];
        bool local = added[j];
        if (!local) {
            std::vector<double> samples; samples.reserve(rows.size());
            for (int i : rows) samples.push_back(bsp.target.row(i).maxCoeff());
            local = median(samples) < 250;
        }
        if (local) for (int c = 0; c < 3; ++c) {
            basis[c].col(j).setZero();
            for (int i : rows) basis[c](i, j) = 2;
        }
    }
    if (names.empty()) {
        Fit fit;
        fit.values.resize(0, 3);
        fit.probe = engine.bake({});
        return fit;
    }
    x = coarse_fit(bsp, names, basis, base, true, profile);
    Vector scale(names.size());
    for (size_t j = 0; j < names.size(); ++j)
        scale[j] = std::max(30.0, x.row(j).maxCoeff());
    Basis matrix;
    for (int c = 0; c < 3; ++c)
        matrix[c] = basis[c] * scale.asDiagonal();
    auto function = make_objective(bsp, base, matrix, false);
    function.width = 2;
    Vector initial(names.size() * 3);
    for (size_t j = 0; j < names.size(); ++j)
        for (int c = 0; c < 3; ++c)
            initial[j * 3 + c] = x(j, c) / scale[j];
    minimize(function, initial, Vector::Zero(initial.size()), Vector::Constant(initial.size(), INFINITY),
             discover ? 500 : 100, profile); // The seed recipe only ranks settings.
    Fit fit;
    for (size_t j = 0; j < names.size(); ++j) {
        std::array<float, 3> value{float(initial[j * 3] * scale[j]), float(initial[j * 3 + 1] * scale[j]),
                                   float(initial[j * 3 + 2] * scale[j])};
        if (*std::max_element(value.begin(), value.end()) <= 1)
            continue;
        int row = lm::checked_cast<int>(fit.names.size());
        fit.names.push_back(names[j]);
        fit.values.conservativeResize(row + 1, 3);
        for (int c = 0; c < 3; ++c)
            fit.values(row, c) = value[c];
    }
    // hlrad chops every emitting face finely, so weak emitters fitted onto
    // large surfaces can push the recipe past the patch limit (de_piranesi
    // gathers 39 such walls). Real fixtures are bright: drop the weakest
    // quarter until the recipe can be lit.
    while (!within_patch_limit([&] { fit.probe = engine.bake(emissions(fit.names, fit.values)); })) {
        if (fit.names.empty()) throw std::runtime_error("Lighting compiler failed: Exceeded MAX_PATCHES without texture lights");
        std::vector<int> order(fit.names.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return fit.values.row(a).maxCoeff() < fit.values.row(b).maxCoeff();
        });
        std::vector<char> drop(fit.names.size(), 0);
        for (size_t k = 0; k < std::max<size_t>(1, order.size() / 4); ++k) drop[order[k]] = 1;
        Fit kept;
        for (size_t j = 0; j < fit.names.size(); ++j) {
            if (drop[j]) continue;
            const int row = lm::checked_cast<int>(kept.names.size());
            kept.names.push_back(fit.names[j]);
            kept.values.conservativeResize(row + 1, 3);
            kept.values.row(row) = fit.values.row(j);
        }
        profile.note("Texture lights exceed the compiler's patch limit; dropped " +
                     std::to_string(fit.names.size() - kept.names.size()) + " weakest");
        fit.names = std::move(kept.names);
        fit.values = std::move(kept.values);
    }
    return fit;
}
std::vector<std::string> named_emitters(const BSP &bsp) {
    const std::vector<std::string> tokens{"~", "scrn", "comp", "crt", "mon", "lite", "lght", "light"};
    std::vector<std::string> names;
    for (const auto &name : bsp.textures) {
        bool used = std::any_of(bsp.faces.begin(), bsp.faces.end(),
                                [&](const Face &f) { return f.texture == name && !f.offsets.empty(); });
        if (used &&
            std::any_of(tokens.begin(), tokens.end(),
                        [&](const std::string &token) { return name.find(token) != std::string::npos; }) &&
            std::find(names.begin(), names.end(), name) == names.end())
            names.push_back(name);
    }
    return names;
}
struct BootstrapSeed {
    std::vector<std::string> names;
    std::shared_ptr<Probe> baseline;
    Emissions pins;
    RGB pinned;
    std::shared_ptr<Probe> pinned_probe;
    Basis basis;
    bool pinning = true;
    // Entityless raw light with every pinned texture lit; the reference for all basis columns.
    void pin(const std::vector<std::string> &extra, const BSP &bsp, Engine &engine, Profile &profile) {
        if (pinning) {
            for (const auto &name : extra)
                pins[name] = {basis_pin, basis_pin, basis_pin};
            if (!pins.empty()) {
                try {
                    pinned_probe = engine.bake(pins, false);
                    pinned = pinned_probe->raw;
                    return;
                } catch (const std::exception &e) {
                    if (std::string(e.what()).find("MAX_PATCHES") == std::string::npos)
                        throw;
                    pinning = false;
                    pins.clear();
                    profile.note("Shared lit layout exceeds the compiler's patch limit; probing textures separately");
                }
            }
        }
        if (pinned.rows() != bsp.target.rows()) {
            if (bsp.native_encoding) { pinned_probe = engine.bake({}, false); pinned = pinned_probe->raw; }
            else pinned = RGB::Zero(bsp.target.rows(), 3);
        }
    }
};
bool packed_zhlt_basis(const BSP &bsp, BootstrapSeed &seed, Engine &engine, Profile &profile) {
    const auto &anchor = seed.pinned_probe;
    if (engine.compiler() != "zhlt" || engine.backend() != "cuda" || !engine.cache_enabled() ||
        getenv("LM_AUDIT_ZHLT_BASIS") || !seed.pinning || seed.names.size() < 2 || !anchor ||
        !anchor->complete || !anchor->self_emission_only || !anchor->achromatic_transport || !anchor->local)
        return false;
    const float level = basis_pin + basis_step;
    if (!std::isfinite(bsp.encoding.casting_threshold) || bsp.encoding.casting_threshold <= 0 ||
        double(level) / 3 <= bsp.encoding.casting_threshold * 1.01 ||
        (seed.pinned.col(0).array() != seed.pinned.col(1).array()).any() ||
        (seed.pinned.col(0).array() != seed.pinned.col(2).array()).any()) return false;
    for (const auto &[name, value] : seed.pins)
        if (value != std::array<float, 3>{basis_pin, basis_pin, basis_pin}) return false;
    for (const auto &entity : bsp.entities) {
        auto kind = entity.find("classname");
        if (kind != entity.end() && kind->second == "info_texlights") return false;
    }
    LMEncodeConfig encoding{};
    for (unsigned c = 0; c < 3; ++c) {
        encoding.scale[c] = float(bsp.encoding.scale[c]); encoding.gamma[c] = float(bsp.encoding.gamma[c]);
    }
    encoding.preclip = float(bsp.encoding.preclip); encoding.postclip = float(bsp.encoding.postclip);
    encoding.minimum = float(bsp.encoding.minimum); encoding.direct_scale = float(bsp.encoding.direct_scale);
    encoding.zhlt_local = 1;
    std::atomic<bool> valid{true};
    const size_t groups = (seed.names.size() + 2) / 3;
    engine.parallel(groups, [&](size_t group) {
        if (!valid) return;
        size_t first = group * 3, count = std::min(size_t(3), seed.names.size() - first);
        if (count == 1) {
            auto response = basis_column(seed.names[first], seed.pins, seed.pinned, engine);
            for (unsigned c = 0; c < 3; ++c) seed.basis[c].col(first) = response.col(c);
            return;
        }
        auto values = seed.pins;
        for (size_t j = 0; j < count; ++j) {
            auto &value = values.at(seed.names[first + j]); value = {};
            value[j] = level;
        }
        auto probe = engine.bake(values, false);
        if (!probe->complete || !probe->achromatic_transport || !probe->local || probe->patches != anchor->patches) {
            valid = false; return;
        }
        RGB raw = probe->raw;
        std::vector<LMEncodeSample> corrections;
        std::vector<size_t> destinations;
        for (size_t face = 0; face < bsp.faces.size(); ++face) {
            const auto &geometry = bsp.faces[face];
            size_t slot = 0;
            while (slot < count && geometry.texture != seed.names[first + slot]) ++slot;
            if (slot == count || geometry.offsets.empty()) continue;
            auto target = geometry.offsets.find(0);
            const auto &data = probe->local->faces[face];
            if (target == geometry.offsets.end() || geometry.offsets.size() != 1 ||
                data.samples.size() != size_t(target->second.second) || data.emission != values.at(geometry.texture)) {
                valid = false; return;
            }
            auto emission = seed.pins.at(geometry.texture); emission[slot] = level;
            auto [offset, samples] = target->second;
            for (int i = 0; i < samples; ++i) {
                LMEncodeSample sample{};
                memcpy(sample.light[0], data.samples[i].direct, sizeof sample.light[0]);
                memcpy(sample.light[1], emission.data(), sizeof sample.light[1]);
                memcpy(sample.indirect, data.samples[i].indirect, sizeof sample.indirect);
                sample.styles = 1; sample.floor = float(bsp.floor[offset + i]);
                corrections.push_back(sample); destinations.push_back(size_t(offset) + i);
            }
        }
        // Other packed emitters are zero in this channel, so they cast no
        // light there. Restore their weak self-emission after patch feedback,
        // using the same float addition/scale/interpolation sequence.
        if (!corrections.empty()) {
            double seconds = 0;
            auto result = lm::gpu_encode(profile.gpu_fit_socket, encoding, corrections, seconds);
            for (size_t i = 0; i < result.size(); ++i) for (unsigned c = 0; c < 3; ++c)
                raw(destinations[i], c) = result[i].raw[0][c];
            lm_stats measured{}; measured.gpu_encode_calls = 1; measured.gpu_encode_samples = corrections.size();
            measured.gpu_seconds = seconds;
            measured.gpu_bytes = corrections.size() * (sizeof(LMEncodeSample) + sizeof(LMEncodeResult));
            profile.sample(measured, 0, measured.gpu_bytes, false);
        }
        if (count < 3 && (raw.col(count).array() != seed.pinned.col(count).array()).any()) {
            valid = false; return;
        }
        RGB response;
        if (bsp.gpu_math) {
            const double step[3] = {basis_step, basis_step, basis_step};
            auto data = lm::gpu_recovery_difference(bsp.gpu_math->socket, lm::checked_cast<unsigned>(raw.rows()),
                seed.pinned.data(), raw.data(), nullptr, step, nullptr, 1);
            response = Eigen::Map<const RGB>(data.data(), raw.rows(), 3);
            bsp.gpu_math->record(LM_RECOVERY_DIFFERENCE);
        } else response = (raw - seed.pinned) / basis_step;
        for (size_t j = 0; j < count; ++j) {
            Vector column = response.col(j);
            for (unsigned c = 0; c < 3; ++c) seed.basis[c].col(first + j) = column;
        }
    });
    if (!valid) { ++profile.packed_basis_fallbacks; return false; }
    profile.packed_basis_columns += seed.names.size() - (seed.names.size() % 3 == 1 ? 1 : 0);
    profile.packed_basis_bakes += seed.names.size() / 3 + (seed.names.size() % 3 == 2);
    return true;
}
BootstrapSeed prepare_basis(const BSP &bsp, std::vector<std::string> names, Engine &engine, Profile &profile) {
    BootstrapSeed seed;
    seed.names = std::move(names);
    seed.pinning = layout_pinning(engine);
    // The entity-lit baseline and the pinned texture layout are independent
    // cold builds. Their CPU-side work overlaps while the GPU service works.
    engine.parallel(2, [&](size_t task) {
        if (task == 0) seed.baseline = engine.bake({});
        else seed.pin(seed.names, bsp, engine, profile);
    });
    for (auto &matrix : seed.basis)
        matrix.resize(bsp.target.rows(), seed.names.size());
    if (packed_zhlt_basis(bsp, seed, engine, profile)) return seed;
    engine.parallel(seed.names.size(), [&](size_t j) {
        auto response = basis_column(seed.names[j], seed.pins, seed.pinned, engine);
        for (int c = 0; c < 3; ++c)
            seed.basis[c].col(j) = response.col(c);
    });
    return seed;
}
// known: texture lights already found by an earlier fit of this map. Basing the
// first layout on them avoids rediscovering them with further cold layouts.
Fit bootstrap(const BSP &bsp, Engine &engine, Profile &profile, const std::vector<std::string> *known = nullptr,
              bool discover = true) {
    Timer timer(profile, "initial_fit");
    auto candidates = named_emitters(bsp);
    if (known)
        for (const auto &name : *known)
            if (std::find(candidates.begin(), candidates.end(), name) == candidates.end()) candidates.push_back(name);
    auto prepared = prepare_basis(bsp, std::move(candidates), engine, profile);
    auto &names = prepared.names;
    auto &basis = prepared.basis;
    const auto &baseline = prepared.baseline;
    const TextureRows texture_rows(bsp);
    auto fit = refine_initial(bsp, names, basis, baseline->raw, prepared.pins, prepared.pinned, engine, profile,
                              texture_rows, prepared.pinned_probe.get(), discover);
    std::vector<std::string> additions;
    for (const auto &name : bsp.textures) {
        if (std::find(names.begin(), names.end(), name) != names.end() ||
            std::find(additions.begin(), additions.end(), name) != additions.end())
            continue;
        std::array<std::vector<double>, 3> difference;
        const auto rows = texture_rows[name];
        for (auto &channel : difference) channel.reserve(rows.size());
        size_t saturated = 0;
        std::array<size_t, 3> clipped_deficit{};
        for (int i : rows)
            if (bsp.floor[i] == 0) {
                saturated += bsp.target.row(i).maxCoeff() >= sample_ceiling(bsp);
                for (int c = 0; c < 3; ++c) {
                    difference[c].push_back(bsp.target(i, c) - fit.probe->bytes(i, c));
                    clipped_deficit[c] += bsp.target(i, c) >= sample_ceiling(bsp) &&
                                          difference[c].back() > 20;
                }
            }
        if (difference[0].size() < 9 || double(saturated) / difference[0].size() <= .75)
            continue;
        std::array<double, 3> value{median(difference[0]), median(difference[1]), median(difference[2])};
        // A clipped colored emitter need not have any deficit in its weak
        // channels. Require a large unexplained deficit in the same clipped
        // channel across most of the texture's samples. This only nominates a
        // compiler-probed basis: the full encoder and unsaturated neighboring
        // spill constrain its emission; 255 is never an exact raw-light target.
        bool colored_deficit = std::any_of(clipped_deficit.begin(), clipped_deficit.end(),
            [&](size_t count) { return count * 3 >= difference[0].size() * 2; });
        if ((*std::min_element(value.begin(), value.end()) > 5 &&
             *std::max_element(value.begin(), value.end()) > 20) || colored_deficit)
            additions.push_back(name);
    }
    if (!additions.empty()) {
        int original = lm::checked_cast<int>(names.size());
        names.insert(names.end(), additions.begin(), additions.end());
        for (auto &matrix : basis)
            matrix.conservativeResize(Eigen::NoChange, names.size());
        // Pin the additions too: one rebuilt shared layout instead of one per addition.
        prepared.pin(additions, bsp, engine, profile);
        std::vector<char> lit(additions.size(), 1);
        engine.parallel(additions.size(), [&](size_t j) {
            RGB response;
            if (!within_patch_limit([&] { response = basis_column(additions[j], prepared.pins, prepared.pinned, engine); })) {
                lit[j] = 0;
                return;
            }
            for (int c = 0; c < 3; ++c)
                basis[c].col(original + j) = response.col(c);
        });
        if (std::find(lit.begin(), lit.end(), 0) != lit.end()) {
            std::vector<int> keep(original);
            std::iota(keep.begin(), keep.end(), 0);
            names.resize(original);
            for (size_t j = 0; j < additions.size(); ++j)
                if (lit[j]) {
                    keep.push_back(original + lm::checked_cast<int>(j));
                    names.push_back(additions[j]);
                }
            for (auto &matrix : basis) {
                Matrix kept(matrix.rows(), Eigen::Index(keep.size()));
                for (size_t k = 0; k < keep.size(); ++k) kept.col(Eigen::Index(k)) = matrix.col(keep[k]);
                matrix = std::move(kept);
            }
        }
        fit = refine_initial(bsp, names, basis, baseline->raw, prepared.pins, prepared.pinned, engine, profile,
                              texture_rows, prepared.pinned_probe.get(), discover);
    }
    return fit;
}
struct SettingsTrial {
    QradSettings settings;
    Quality measured;
    std::string stage, error;
    size_t patches = 0;
    bool complete = false;
};
struct SettingsReport {
    bool enabled = false;
    QradSettings initial, selected;
    std::vector<SettingsTrial> trials;
    int refits = 0;
    double gamma_estimate = NAN, bounce_agreement = NAN;
    size_t gamma_pairs = 0;
};
// QRAD encodes every channel of a sample's scaled light as
// 256 * (light / 256) ^ gamma, so the ratio of two channels cancels the
// sample's brightness, the light scale and its geometry:
// log(byte_i / byte_j) = gamma * log(light_i / light_j). The median over
// strongly coloured, unclipped samples measures -gamma from any recipe whose
// colour mixture is roughly right. Bounced light mixes colours by the
// candidate settings and can rival a saturated light's weak channel, so both
// channels must be lit almost entirely by direct light. NaN without enough
// coloured samples.
double estimate_qrad_gamma(const BSP &bsp, const Probe &probe, size_t &pairs) {
    constexpr int channel_pairs[3][2]{{0, 1}, {0, 2}, {1, 2}};
    std::vector<double> estimates;
    for (int i = 0; i < bsp.target.rows(); ++i) {
        if (bsp.target.row(i).maxCoeff() > 245) continue;
        for (const auto &pair : channel_pairs) {
            const double ta = bsp.target(i, pair[0]), tb = bsp.target(i, pair[1]);
            const double ra = probe.raw(i, pair[0]), rb = probe.raw(i, pair[1]);
            if (ta < 24 || tb < 24 || !(ra > 0) || !(rb > 0)) continue;
            if (ra - 2 * probe.direct(i, pair[0]) > .1 * ra || rb - 2 * probe.direct(i, pair[1]) > .1 * rb) continue;
            const double contrast = std::log(ra / rb);
            if (std::abs(contrast) > .4) estimates.push_back(std::log(ta / tb) / contrast);
        }
    }
    pairs = estimates.size();
    if (estimates.size() < 30) return NAN;
    auto middle = estimates.begin() + estimates.size() / 2;
    std::nth_element(estimates.begin(), middle, estimates.end());
    return *middle;
}
// How well the samples a probe lights mostly by bounced light agree with the
// lightmaps, relative to the samples it lights directly. A compile without
// bounced light leaves the former only as bright as their direct share:
// c4a1 measures 0.31 under one bounce, maps with bounced light 0.90-1.04. Any
// uniform scale cancels. NaN without enough samples of both kinds.
double bounced_light_agreement(const BSP &bsp, const Probe &probe) {
    std::vector<double> direct_lit, bounce_lit;
    for (int i = 0; i < bsp.target.rows(); ++i) {
        if (bsp.styles[i] != 0 || bsp.target.row(i).minCoeff() < 12 || bsp.target.row(i).maxCoeff() > 245) continue;
        const double raw = probe.raw.row(i).sum();
        if (!(raw > 0)) continue;
        const double bounced = (raw - 2 * probe.direct.row(i).sum()) / raw;
        if (bounced >= .1 && bounced <= .6) continue;
        double light = 0;
        for (int c = 0; c < 3; ++c) light += decoded_target(bsp, i, c);
        (bounced < .1 ? direct_lit : bounce_lit).push_back(light / raw);
    }
    if (direct_lit.size() < 100 || bounce_lit.size() < 100) return NAN;
    auto median = [](std::vector<double> &values) {
        auto middle = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), middle, values.end());
        return *middle;
    };
    return median(bounce_lit) / median(direct_lit);
}
// Bake an existing recipe under other QRAD settings. Scale trials divide the
// texture lights by the scale change: their encoded contribution is unchanged
// and only the fixed entity lights change brightness.
SettingsTrial settings_trial(const BSP &bsp, const Fit &fit, double fit_scale, const QradSettings &settings,
                             Engine &engine, const std::string &stage, std::shared_ptr<Probe> &probe) {
    SettingsTrial trial{settings, {}, stage};
    RGB values = fit.values * (fit_scale / settings.scale);
    try {
        probe = engine.bake(emissions(fit.names, values), true, false, nullptr, nullptr, false, nullptr, &settings);
        trial.patches = probe->patches.size();
        trial.complete = probe->complete;
        if (probe->complete) trial.measured = quality(bsp, *probe);
    } catch (const std::runtime_error &e) {
        // A finer chop can exceed QRAD's patch limit; that layout is not a candidate.
        if (cancelled) throw;
        trial.error = e.what();
        probe.reset();
    }
    return trial;
}
// Match QRAD's layout (-extra, -chop), bounces and light scale to the BSP; the
// caller has already measured -gamma. Every trial is
// an ordinary bake of the seed recipe, so the comparison uses the complete
// compiler. Lightmap MAE decides; a layout must improve it by 1% to replace the
// current choice, which keeps seed-fit bias from flipping near-equal layouts.
// The engine keeps the selected settings; the caller refits under them.
// scale_only: re-check only the light scale, with a refitted recipe. Scale trials
// keep the patch layout, so they reuse its geometry, visibility and transfers.
Fit search_qrad_settings(const BSP &bsp, Fit fit, Engine &engine, Profile &profile, SettingsReport &report,
                         bool scale_only = false) {
    Timer timer(profile, "settings_search");
    report.enabled = true;
    if (!scale_only) report.initial = engine.qrad_settings();
    report.selected = engine.qrad_settings();
    // An empty recipe still ranks settings through the entity lighting.
    QradSettings best = engine.qrad_settings();
    double fit_scale = best.scale;
    Quality best_quality = quality(bsp, *fit.probe);
    std::shared_ptr<Probe> best_probe = fit.probe;
    report.trials.push_back({best, best_quality, scale_only ? "refit" : "seed", "", fit.probe->patches.size(), true});
    // Trials compare one recipe; a refitted recipe may rank earlier settings anew.
    std::vector<QradSettings> measured{best};
    auto tried = [&](const QradSettings &settings) {
        return std::find(measured.begin(), measured.end(), settings) != measured.end();
    };
    auto screen = [&](std::vector<QradSettings> candidates, const std::string &stage, double margin) {
        std::erase_if(candidates, tried);
        std::vector<SettingsTrial> trials(candidates.size());
        std::vector<std::shared_ptr<Probe>> probes(candidates.size());
        engine.parallel(candidates.size(), [&](size_t i) {
            trials[i] = settings_trial(bsp, fit, fit_scale, candidates[i], engine, stage, probes[i]);
        });
        int winner = -1;
        for (size_t i = 0; i < trials.size(); ++i) {
            report.trials.push_back(trials[i]);
            measured.push_back(trials[i].settings);
            if (trials[i].complete && (winner < 0 || trials[i].measured.mae < trials[winner].measured.mae))
                winner = lm::checked_cast<int>(i);
        }
        if (winner < 0 || !(trials[winner].measured.mae < best_quality.mae * (1 - margin) - 1e-9)) return false;
        best = trials[winner].settings;
        best_quality = trials[winner].measured;
        best_probe = probes[winner];
        return true;
    };
    auto layouts = [&](bool all) {
        std::vector<QradSettings> candidates;
        for (bool extra : {true, false})
            for (int chop : {32, 64, 128, 256, 512}) {
                // Four patch sizes surround the seed; 32 and 512 extend a winning edge.
                if (!all && std::abs(std::log2(double(chop) / best.chop)) > 1.01) continue;
                if (chop == 32 && (best.chop != 64 || best_probe->patches.size() * 4 > 65536)) continue; // QRAD MAX_PATCHES
                if (chop == 512 && best.chop != 256) continue;
                auto settings = best;
                settings.extra = extra;
                settings.chop = settings.maxchop = chop;
                candidates.push_back(settings);
            }
        return candidates;
    };
    auto scales = [&](std::initializer_list<double> offsets, bool absolute) {
        std::vector<QradSettings> candidates;
        for (double value : offsets) {
            auto settings = best;
            settings.scale = absolute ? value : std::round((best.scale + value) * 100) / 100;
            if (settings.scale > 0) candidates.push_back(settings);
        }
        return candidates;
    };
    // The same lightmap bytes need a brighter scale under a larger -gamma.
    auto grid = [&] {
        if (best.gamma > .5) return scales({.8, .9, 1, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 2, 2.2, 2.5}, true);
        if (best.gamma < .5) return scales({.4, .5, .6, .7, .8, .9, 1, 1.1, 1.2, 1.35, 1.5}, true);
        return scales({.8, .9, 1, 1.1, 1.2, 1.35, 1.5}, true);
    };
    if (!scale_only) {
        // Layout first, at the seed scale; then the scale for that layout. A
        // non-default gamma moves the scale far from the seed's, so it is
        // screened before the layouts too.
        if (best.gamma != .5) screen(grid(), "scale", .002);
        for (int step = 0; step < 3 && screen(layouts(step == 0), "layout", .01); ++step) {}
        screen(grid(), "scale", .002);
        // c4a1 was compiled without bounced light; its bounce-lit samples are
        // far darker than modelled. Unless the bounce-lit samples clearly
        // agree, compare no-bounce trials. Bounces and the scale both brighten
        // a map, so each competes at its own scale: the four grid scales from
        // the matched one up, since removing bounced light only darkens. They
        // keep the patch layout and need no visibility or transfers.
        report.bounce_agreement = bounced_light_agreement(bsp, *best_probe);
        if (!(report.bounce_agreement >= .7)) {
            auto unbounced = grid();
            std::erase_if(unbounced, [&](const QradSettings &settings) { return settings.scale < best.scale - 1e-9; });
            if (unbounced.size() > 4) unbounced.resize(4);
            for (auto &settings : unbounced) settings.bounce = 0;
            screen(unbounced, "bounce", .01);
        }
    } else {
        // The seed recipe can bias its scale; walk from the refitted one.
        for (int step = 0; step < 8 && screen(scales({-.1, -.05, .05, .1}, false), "rescale", .002); ++step) {}
    }
    screen(scales({-.04, -.02, .02, .04}, false), scale_only ? "rescale" : "scale", .002);
    screen(scales({-.01, .01}, false), scale_only ? "rescale" : "scale", .002);
    engine.set_qrad_settings(best);
    // Continue from the seed recipe with its encoded texture contribution kept.
    fit.values = fit.values * (fit_scale / best.scale);
    fit.probe = best_probe;
    report.selected = best;
    if (profile.verbose) profile.note("Matched QRAD settings: " + best.text());
    return fit;
}
bool forward_derivatives(const BSP &bsp, const Fit &fit, Engine &engine, Profile &profile,
                         std::array<Matrix, 3> &result, const Bytes *membership = nullptr) {
    const bool qrad = engine.compiler() == "qrad";
    auto certified = [&](const Probe &probe) {
        return qrad ? membership && probe.frozen_channels_separable : probe.channels_separable;
    };
    const double threshold = qrad ? 25.0 : bsp.encoding.casting_threshold;
    if (!certified(*fit.probe) || fit.names.empty() || !fit.values.allFinite() ||
        fit.values.minCoeff() < 0 || !std::isfinite(threshold)) return false;
    RGB steps(fit.values.rows(), 3);
    for (size_t j = 0; j < fit.names.size(); ++j) {
        double largest = fit.values.row(j).maxCoeff(), step = std::max(largest, 1.0);
        if (qrad) {
            double mean = fit.values.row(j).mean();
            if (mean < threshold) step = std::min(step, .25 * (threshold - mean));
        }
        for (const auto &boundary : fit.probe->boundaries) {
            if (bsp.faces[boundary.face].texture != fit.names[j]) continue;
            double value = 0, slope = 0;
            for (int c = 0; c < 3; ++c) {
                if (!std::isfinite(boundary.weight[c]) || boundary.weight[c] < 0) return false;
                value += double(float(fit.values(j, c))) * boundary.weight[c]; slope += boundary.weight[c];
            }
            if (slope > 0 && value < bsp.encoding.casting_threshold)
                step = std::min(step, .5 * (bsp.encoding.casting_threshold - value) / slope);
        }
        for (int c = 0; c < 3; ++c) {
            double h = step;
            if (double(float(largest)) <= .001) h = std::min(h, .5 * (.001 - double(float(fit.values(j, c)))));
            steps(j, c) = h;
            if (!(h > 0) || !std::isfinite(float(fit.values(j, c) + h))) return false;
        }
    }
    std::vector<unsigned char> valid(fit.names.size());
    engine.parallel(fit.names.size(), [&](size_t j) {
        RGB values = fit.values;
        for (int c = 0; c < 3; ++c) {
            values(j, c) = float(values(j, c) + steps(j, c));
            if (values(j, c) == double(float(fit.values(j, c)))) return;
            steps(j, c) = values(j, c) - fit.values(j, c);
        }
        auto probe = engine.bake(emissions(fit.names, values), true, false, nullptr, membership, false, fit.probe.get());
        if (!certified(*probe) || probe->layout != fit.probe->layout) return;
        if (bsp.gpu_math) {
            auto data = lm::gpu_recovery_difference(bsp.gpu_math->socket, lm::checked_cast<unsigned>(bsp.target.rows()),
                fit.probe->raw.data(), probe->raw.data(), nullptr, steps.data() + j * 3, nullptr, 1);
            auto response = Eigen::Map<const RGB>(data.data(), bsp.target.rows(), 3);
            for (unsigned c = 0; c < 3; ++c) result[c].col(j) = response.col(c);
            bsp.gpu_math->record(LM_RECOVERY_DIFFERENCE);
        } else for (int c = 0; c < 3; ++c)
            result[c].col(j) = (probe->raw.col(c) - fit.probe->raw.col(c)) / steps(j, c);
        valid[j] = 1;
    });
    if (std::find(valid.begin(), valid.end(), 0) != valid.end()) return false;
    // Verify an independent combined perturbation at every original sample,
    // using the existing model-reuse tolerance. This also checks rounding noise
    // before relying on a wide, one-sided slope in the certified linear regime.
    RGB values = fit.values;
    for (int j = 0; j < values.rows(); ++j) for (int c = 0; c < 3; ++c)
        values(j, c) = float(values(j, c) + steps(j, c) * .25);
    auto checked = engine.bake(emissions(fit.names, values), true, false, nullptr, membership, false, fit.probe.get());
    if (!certified(*checked) || checked->layout != fit.probe->layout) return false;
    if (bsp.gpu_math) {
        const double *matrices[]{result[0].data(), result[1].data(), result[2].data()};
        bool matches = lm::gpu_recovery_matches(bsp.gpu_math->socket, lm::checked_cast<unsigned>(bsp.target.rows()),
            lm::checked_cast<unsigned>(fit.names.size()), fit.probe->raw.data(), checked->raw.data(), matrices,
            values.data(), fit.values.data());
        bsp.gpu_math->record(LM_RECOVERY_MATCH);
        if (!matches) return false;
    } else for (int c = 0; c < 3; ++c) {
        Vector predicted = fit.probe->raw.col(c) + result[c] * (values.col(c) - fit.values.col(c));
        Vector tolerance = (checked->raw.col(c).cwiseAbs() * 4e-6).array() + 1e-4;
        if (((predicted - checked->raw.col(c)).cwiseAbs().array() > tolerance.array()).any()) return false;
    }
    profile.derivative_forward_columns += fit.names.size();
    profile.derivative_certified_columns += fit.names.size();
    profile.derivative_batched_columns += fit.names.size();
    return true;
}
std::array<Matrix, 3> derivatives(const BSP &bsp, const Fit &fit, Engine &engine, Profile &profile,
                                  bool batched, bool use_channel_certificate = true, bool use_forward_model = true) {
    Timer timer(profile, "derivatives");
    auto before = profile.probes;
    std::array<Matrix, 3> result;
    for (auto &matrix : result)
        matrix.resize(bsp.target.rows(), fit.names.size());
    const Bytes *membership = engine.freeze_derivatives() && !fit.probe->membership.empty() ?
                              &fit.probe->membership : nullptr;
    if (membership) ++profile.frozen_derivative_builds;
    if (batched && use_channel_certificate && use_forward_model &&
        ((engine.compiler() == "zhlt" && fit.probe->channels_separable) ||
         (membership && fit.probe->frozen_channels_separable))) {
        if (forward_derivatives(bsp, fit, engine, profile, result, membership)) {
            profile.derivative_probes += profile.probes - before;
            return result;
        }
        ++profile.derivative_forward_fallbacks;
    }
    using ProbePtr = std::shared_ptr<Probe>;
    std::vector<std::array<double, 3>> steps(fit.names.size());
    std::vector<bool> done(fit.names.size(), false);
    auto bake_derivative = [&](const RGB &values) {
        if ((values.array() == fit.values.array()).all()) return fit.probe;
        return engine.bake(emissions(fit.names, values), true, false, nullptr, membership, false, fit.probe.get());
    };
    // Native raw lighting is returned as floats. A wider, still locally
    // checked interval keeps subtraction noise out of the derivative model.
    // Layout and cross-channel checks below still reject changed regimes.
    double relative_step = engine.compiler() == "zhlt" ? .05 : .0005;
    for (size_t j = 0; j < fit.names.size(); ++j)
        for (int c = 0; c < 3; ++c)
            steps[j][c] =
                std::max({std::abs(fit.values(j, c)) * relative_step, fit.values.row(j).maxCoeff() * 1e-5, .002});
    if (engine.compiler() == "zhlt") for (size_t j = 0; j < fit.names.size(); ++j) {
        double largest = 0;
        for (int c = 0; c < 3; ++c) largest = std::max(largest, double(float(fit.values(j, c))));
        if (largest > .001) continue;
        for (int c = 0; c < 3; ++c)
            steps[j][c] = std::min(steps[j][c], (.001 - double(float(fit.values(j, c)))) * .5);
    }
    auto stable = [&](const ProbePtr &probe) { return probe->layout == fit.probe->layout; };
    auto store_column = [&](size_t j, int c, const ProbePtr &plus, const ProbePtr &minus, double hp,
                            double hm, bool good_plus, bool good_minus) {
        if (bsp.gpu_math) {
            const double positive[3] = {hp, hp, hp}, negative[3] = {hm, hm, hm};
            unsigned flags = good_plus && hp > 0 ? (good_minus && hm > 0 ? 3 : 1) : 2;
            auto data = lm::gpu_recovery_difference(bsp.gpu_math->socket, lm::checked_cast<unsigned>(bsp.target.rows()),
                fit.probe->raw.data(), plus->raw.data(), minus->raw.data(), positive, negative, flags, unsigned(c));
            result[c].col(j) = Eigen::Map<const Vector>(data.data(), data.size());
            bsp.gpu_math->record(LM_RECOVERY_DIFFERENCE); return;
        }
        if (good_plus && good_minus && hp > 0 && hm > 0)
            result[c].col(j) = (hm * (plus->raw.col(c) - fit.probe->raw.col(c)) / hp +
                                hp * (fit.probe->raw.col(c) - minus->raw.col(c)) / hm) /
                               (hp + hm);
        else if (good_plus && hp > 0)
            result[c].col(j) = (plus->raw.col(c) - fit.probe->raw.col(c)) / hp;
        else
            result[c].col(j) = (fit.probe->raw.col(c) - minus->raw.col(c)) / hm;
    };
    if (batched) {
        std::vector<std::array<ProbePtr, 3>> probes(fit.names.size());
        unsigned directions = use_channel_certificate && (fit.probe->channels_separable ||
            (membership && fit.probe->frozen_channels_separable)) ? 2 : 3;
        engine.parallel(fit.names.size() * directions, [&](size_t task) {
            size_t j = task / directions;
            int direction = task % directions;
            RGB values = fit.values;
            Eigen::Index channel;
            fit.values.row(j).maxCoeff(&channel);
            for (int c = 0; c < 3; ++c)
                if (direction != 2 || c == channel)
                    values(j, c) =
                        float(std::max(0.0, fit.values(j, c) + (direction == 1 ? -1 : 1) * steps[j][c]));
            probes[j][direction] = bake_derivative(values);
        });
        for (size_t j = 0; j < fit.names.size(); ++j) {
            auto &plus = probes[j][0], &minus = probes[j][1], &check = probes[j][2];
            bool certified = directions == 2 && ((plus->channels_separable && minus->channels_separable) ||
                (membership && plus->frozen_channels_separable && minus->frozen_channels_separable));
            bool valid = stable(plus) && stable(minus);
            Eigen::Index channel;
            fit.values.row(j).maxCoeff(&channel);
            if (valid && !certified) {
                if (!check) {
                    RGB values = fit.values;
                    values(j, channel) = float(std::max(0.0, fit.values(j, channel) + steps[j][channel]));
                    check = bake_derivative(values);
                }
                valid = stable(check);
                for (int c = 0; c < 3; ++c) {
                    const auto &expected = c == channel ? plus->raw : fit.probe->raw;
                    valid = valid && (check->raw.col(c) - expected.col(c)).cwiseAbs().maxCoeff() == 0;
                }
            }
            if (valid) {
                if (certified) ++profile.derivative_certified_columns;
                for (int c = 0; c < 3; ++c) {
                    double hp = float(fit.values(j, c) + steps[j][c]) - fit.values(j, c);
                    double hm = fit.values(j, c) - float(std::max(0.0, fit.values(j, c) - steps[j][c]));
                    store_column(j, c, plus, minus, hp, hm, true, true);
                }
                done[j] = true;
                ++profile.derivative_batched_columns;
            }
        }
    }
    std::vector<std::pair<size_t, int>> pending;
    for (size_t j = 0; j < fit.names.size(); ++j)
        if (!done[j])
        {
            ++profile.derivative_fallback_columns;
            for (int c = 0; c < 3; ++c)
                pending.emplace_back(j, c);
        }
    for (int attempt = 0; attempt < 6 && !pending.empty(); ++attempt) {
        std::vector<std::array<ProbePtr, 2>> probes(pending.size());
        std::vector<std::array<double, 2>> distances(pending.size());
        engine.parallel(pending.size() * 2, [&](size_t task) {
            auto [j, c] = pending[task / 2];
            int direction = task % 2;
            RGB values = fit.values;
            values(j, c) = float(std::max(0.0, fit.values(j, c) + (direction ? -1 : 1) * steps[j][c]));
            double distance = std::abs(values(j, c) - fit.values(j, c));
            distances[task / 2][direction] = distance;
            probes[task / 2][direction] = distance ? bake_derivative(values) : fit.probe;
        });
        std::vector<std::pair<size_t, int>> retry;
        for (size_t k = 0; k < pending.size(); ++k) {
            auto [j, c] = pending[k];
            auto &plus = probes[k][0], &minus = probes[k][1];
            double hp = distances[k][0], hm = distances[k][1];
            bool good_plus = hp > 0 && stable(plus), good_minus = hm > 0 && stable(minus);
            for (int other = 0; other < 3; ++other)
                if (other != c) {
                    good_plus = good_plus &&
                                (plus->raw.col(other) - fit.probe->raw.col(other)).cwiseAbs().maxCoeff() == 0;
                    good_minus =
                        good_minus &&
                        (minus->raw.col(other) - fit.probe->raw.col(other)).cwiseAbs().maxCoeff() == 0;
                }
            // A stable one-sided slope avoids shrinking into float cancellation noise.
            if (good_plus || good_minus)
                store_column(j, c, plus, minus, hp, hm, good_plus, good_minus);
            else {
                steps[j][c] *= .5;
                retry.push_back({j, c});
            }
        }
        pending = std::move(retry);
    }
    // A parameter whose every perturbation changes the compiler's structure
    // (patch layout, cast lights or sample membership) has no local slope.
    // Hold it fixed for this model instead of abandoning the recovery; later
    // bakes still measure its exact effect before any change is accepted.
    for (auto [j, c] : pending) {
        result[c].col(j).setZero();
        std::lock_guard lock(profile.mutex);
        ++profile.derivative_frozen_parameters;
    }
    if (!pending.empty() && profile.verbose)
        profile.note("No stable derivative for " + fit.names[pending.front().first] + "; holding it fixed");
    profile.derivative_probes += profile.probes - before;
    return result;
}
struct LinearModel {
    std::shared_ptr<RecoveryMath> gpu_math;
    RGB values, raw;
    std::vector<std::string> names;
    std::array<Matrix, 3> derivative;
    std::string structure;
    bool matches(const Fit &fit) const {
        if (structure != fit.probe->layout || names != fit.names)
            return false;
        if (gpu_math) {
            const double *matrices[]{derivative[0].data(), derivative[1].data(), derivative[2].data()};
            bool result = lm::gpu_recovery_matches(gpu_math->socket, lm::checked_cast<unsigned>(raw.rows()),
                lm::checked_cast<unsigned>(values.rows()), raw.data(), fit.probe->raw.data(), matrices,
                fit.values.data(), values.data());
            gpu_math->record(LM_RECOVERY_MATCH); return result;
        }
        for (int c = 0; c < 3; ++c) {
            Vector predicted = raw.col(c) + derivative[c] * (fit.values.col(c) - values.col(c));
            Vector tolerance = (fit.probe->raw.col(c).cwiseAbs() * 4e-6).array() + 1e-4;
            if (((predicted - fit.probe->raw.col(c)).cwiseAbs().array() > tolerance.array()).any())
                return false;
        }
        return true;
    }
};
// gain: relative reduction of the capped training error, the pass's own criterion.
// scales: QRAD light-scale candidates. The modelled raw light does not depend
// on the scale, so each candidate re-solves the texture lights exactly under
// the linear model; the lowest fitted loss selects the scale for this pass.
Fit refine_precision(const BSP &bsp, const Fit &start, Engine &engine, Profile &profile, double trust,
                     bool batched, LinearModel *reuse = nullptr, bool all = false, double *gain = nullptr,
                     const std::vector<double> *scales = nullptr) {
    auto refinement_start = Clock::now();
    const double start_scale = engine.qrad_settings().scale;
    LinearModel local;
    auto &model = reuse ? *reuse : local;
    // ZHLT's structure signature includes subdivision, casting state, patch
    // sample counts and admitted styles. Reuse still requires the model to
    // predict the current independently baked raw light at every sample.
    if (engine.cache_enabled() && (!bsp.native_encoding || engine.compiler() == "zhlt") && model.matches(start))
        ++profile.jacobian_reuses;
    else {
        model.derivative = derivatives(bsp, start, engine, profile, batched);
        model.values = start.values;
        model.names = start.names;
        model.raw = start.probe->raw;
        model.structure = start.probe->layout;
        model.gpu_math = bsp.gpu_math;
        ++profile.jacobian_builds;
    }
    const auto &deriv = model.derivative;
    RGB scale = start.values.cwiseAbs().cwiseMax(1);
    std::array<Matrix, 3> scaled;
    for (int c = 0; c < 3; ++c) {
        if (bsp.gpu_math && scale.rows()) {
            Vector column = scale.col(c);
            auto data = lm::gpu_recovery_scale(bsp.gpu_math->socket, lm::checked_cast<unsigned>(deriv[c].rows()),
                lm::checked_cast<unsigned>(deriv[c].cols()), deriv[c].data(), column.data());
            scaled[c] = Eigen::Map<const Matrix>(data.data(), deriv[c].rows(), deriv[c].cols());
            bsp.gpu_math->record(LM_RECOVERY_SCALE);
        } else scaled[c] = deriv[c] * scale.col(c).asDiagonal();
    }
    auto function = make_objective(bsp, start.probe->raw, scaled, all);
    // The four objectives differ only in their loss settings. Sharing these
    // immutable arrays avoids four large copies and competing matrix caches.
    function.share_inputs();
    auto bounds = [&](Vector &lo, Vector &hi) {
        lo.resize(start.values.size());
        hi = Vector::Constant(start.values.size(), trust);
        for (int j = 0; j < start.values.rows(); ++j)
            for (int c = 0; c < 3; ++c)
                lo[j * 3 + c] = std::max(-trust, -start.values(j, c) / scale(j, c));
    };
    if (scales && !scales->empty() && start.values.rows()) {
        // Each fitted loss needs a full solve, and solves share the GPU
        // service. Walk outward from the screened scale while the fit improves.
        std::map<double, double> losses;
        auto fit_scales = [&](std::vector<double> values) {
            std::erase_if(values, [&](double value) { return value <= 0 || losses.contains(value); });
            std::vector<double> results(values.size(), INFINITY);
            engine.parallel(values.size(), [&](size_t k) {
                auto local_function = function;
                local_function.objective = "interval";
                local_function.robust = "cauchy";
                for (auto &value : local_function.encoding.scale) value = values[k];
                Vector initial = Vector::Zero(start.values.size()), lo, hi;
                bounds(lo, hi);
                results[k] = minimize(local_function, initial, lo, hi, 1200, profile).loss;
            });
            for (size_t k = 0; k < values.size(); ++k) losses[values[k]] = results[k];
        };
        auto best_scale = [&] {
            return std::min_element(losses.begin(), losses.end(),
                                    [](const auto &a, const auto &b) { return a.second < b.second; })->first;
        };
        auto step = [](double value, int direction) { return std::round((value + direction * .01) * 100) / 100; };
        fit_scales(*scales);
        for (int walk = 0; walk < 6; ++walk) {
            const double best = best_scale();
            if (best != losses.begin()->first && best != losses.rbegin()->first) break;
            const size_t before = losses.size();
            fit_scales({step(best, best == losses.begin()->first ? -1 : 1)});
            if (losses.size() == before || best_scale() == best) break;
        }
        // Authored settings are round numbers: take the simplest scale whose
        // fit is within 0.1% of the best one.
        auto decimals = [](double value) {
            for (int places = 0; places < 6; ++places)
                if (std::abs(value * std::pow(10, places) - std::round(value * std::pow(10, places))) < 1e-9)
                    return places;
            return 6;
        };
        double chosen = best_scale();
        const double best_loss = losses[chosen];
        for (const auto &[value, loss] : losses)
            if (loss <= best_loss * 1.001 && decimals(value) < decimals(chosen)) chosen = value;
        auto settings = engine.qrad_settings();
        settings.scale = chosen;
        engine.set_qrad_settings(settings);
        for (auto &value : function.encoding.scale) value = settings.scale;
        if (profile.verbose) profile.note("Fitted QRAD light scale " + settings.scale_text());
    }
    Fit best = start;
    auto base_quality = quality(bsp, *start.probe), best_quality = base_quality;
    const std::array<std::pair<const char *, const char *>, 4> objectives{
        {{"interval", "cauchy"}, {"interval", "huber"}, {"midpoint", "huber"}, {"midpoint", "cauchy"}}};
    std::array<Fit, 4> candidates;
    engine.parallel(candidates.size(), [&](size_t index) {
        auto local_function = function;
        local_function.objective = objectives[index].first;
        local_function.robust = objectives[index].second;
        Vector initial = Vector::Zero(start.values.size()), lo, hi;
        bounds(lo, hi);
        minimize(local_function, initial, lo, hi, 1200, profile);
        auto &candidate = candidates[index];
        candidate.names = start.names;
        candidate.values.resize(start.values.rows(), 3);
        for (int j = 0; j < start.values.rows(); ++j)
            for (int c = 0; c < 3; ++c)
                candidate.values(j, c) =
                    float(std::max(0.0, start.values(j, c) + initial[j * 3 + c] * scale(j, c)));
        candidate.probe = engine.bake(emissions(candidate.names, candidate.values));
    });
    // A new scale changes every sample, including the held-out ones. Choose
    // among its candidates, then keep it only if it beats the start fit.
    const bool rescaled = engine.qrad_settings().scale != start_scale;
    const auto start_quality = base_quality;
    if (rescaled) {
        best_quality.capped = best_quality.train_capped = best_quality.mae = best_quality.train_mae = INFINITY;
        base_quality.heldout_mae = INFINITY;
    }
    for (auto &candidate : candidates) {
        auto measured = quality(bsp, *candidate.probe);
        if (all ? (measured.capped < best_quality.capped ||
                   (measured.capped == best_quality.capped && measured.mae < best_quality.mae))
                : (measured.heldout_mae <= base_quality.heldout_mae * 1.10 + 1e-5 &&
                   (measured.train_capped < best_quality.train_capped ||
                    (measured.train_capped == best_quality.train_capped &&
                     measured.train_mae < best_quality.train_mae)))) {
            best = std::move(candidate);
            best_quality = measured;
        }
    }
    base_quality = start_quality;
    if (rescaled && !(all ? best_quality.capped < start_quality.capped
                          : best_quality.train_capped < start_quality.train_capped)) {
        auto settings = engine.qrad_settings();
        settings.scale = start_scale;
        engine.set_qrad_settings(settings);
        best = start;
        best_quality = start_quality;
    }
    double elapsed = seconds(refinement_start);
    engine.seconds_per_refinement = engine.seconds_per_refinement > 0
                                        ? (engine.seconds_per_refinement + elapsed) / 2 : elapsed;
    if (gain) {
        const double before = all ? base_quality.capped : base_quality.train_capped;
        const double after = all ? best_quality.capped : best_quality.train_capped;
        *gain = before > 0 ? (before - after) / before : 0;
    }
    if (profile.verbose)
        profile.note("Precision pass: capped training error " + std::to_string(base_quality.train_capped) + " -> " +
                     std::to_string(best_quality.train_capped) + ", MAE " + std::to_string(base_quality.mae) +
                     " -> " + std::to_string(best_quality.mae));
    return best;
}
Fit explore_thresholds(const BSP &bsp, const Fit &start, Engine &engine, Profile &profile) {
    Timer timer(profile, "threshold_search");
    std::vector<Fit> candidates;
    Fit neutral = start;
    bool changed_neutral = false;
    for (int j = 0; j < start.values.rows(); ++j) {
        double mean = start.values.row(j).mean();
        if (mean <= 0)
            continue;
        std::vector<double> levels;
        if (bsp.native_encoding) {
            for (const auto &boundary : start.probe->boundaries) {
                if (bsp.faces[boundary.face].texture != start.names[j])
                    continue;
                double weighted = 0;
                for (int c = 0; c < 3; ++c)
                    weighted += start.values(j, c) * boundary.weight[c];
                if (weighted > 0) {
                    double level = mean * bsp.encoding.casting_threshold / weighted;
                    if (std::abs(mean - level) <= std::max(1.0, .04 * level) &&
                        std::none_of(levels.begin(), levels.end(),
                                     [&](double other) { return std::abs(other - level) < 1e-4; }))
                        levels.push_back(level);
                }
            }
        } else if (std::abs(mean - 25) <= 1)
            levels.push_back(25);
        for (double level : levels) {
            for (double target : {level - .0001, level + .0001}) {
                Fit candidate = start;
                for (int c = 0; c < 3; ++c)
                    candidate.values(j, c) = float(start.values(j, c) * target / mean);
                candidates.push_back(std::move(candidate));
            }
            if (start.values.row(j).maxCoeff() - start.values.row(j).minCoeff() < .25) {
                Fit candidate = start;
                candidate.values.row(j).setConstant(level);
                candidates.push_back(std::move(candidate));
                neutral.values.row(j).setConstant(level);
                changed_neutral = true;
            }
        }
    }
    if (changed_neutral)
        candidates.push_back(std::move(neutral));
    auto before = profile.probes;
    engine.parallel(candidates.size(), [&](size_t i) {
        candidates[i].probe = engine.bake(emissions(candidates[i].names, candidates[i].values));
    });
    profile.threshold_probes += profile.probes - before;
    Fit best = start;
    auto best_quality = quality(bsp, *start.probe);
    for (auto &candidate : candidates) {
        auto measured = quality(bsp, *candidate.probe);
        if (candidate.probe->complete &&
            (measured.capped < best_quality.capped ||
             (measured.capped == best_quality.capped && measured.mae < best_quality.mae))) {
            best_quality = measured;
            best = std::move(candidate);
        }
    }
    return best;
}
std::string number(double value, int decimals) {
    if (!std::isfinite(value) || value < 0)
        throw std::runtime_error("Invalid recovered light value");
    std::ostringstream out;
    out << std::fixed << std::setprecision(decimals) << value;
    auto text = out.str();
    if (decimals) {
        while (text.back() == '0')
            text.pop_back();
        if (text.back() == '.')
            text.pop_back();
    }
    return text == "-0" ? "0" : text;
}
std::string format_rad(const Fit &fit, int decimals) {
    std::ostringstream text;
    for (size_t j = 0; j < fit.names.size(); ++j) {
        double peak = fit.values.row(j).maxCoeff();
        if (peak <= 1)
            continue;
        text << std::left << std::setw(20) << upper(fit.names[j]);
        if (j < fit.recipes.size() && !fit.recipes[j].empty()) {
            text << fit.recipes[j] << '\n';
            continue;
        }
        if (fit.values(j, 0) == fit.values(j, 1) && fit.values(j, 1) == fit.values(j, 2))
            text << number(peak, decimals);
        else {
            for (int c = 0; c < 3; ++c)
                text << number(fit.values(j, c) * 255 / peak, decimals) << ' ';
            text << number(peak, decimals);
        }
        text << '\n';
    }
    return text.str();
}
// Align the already verified recipe without changing any numeric token.
// Numeric precision is applied before baking and validation in formatted_fit.
std::string format_rad_output(const std::string &rad) {
    std::vector<std::vector<std::string>> entries;
    std::array<size_t, 5> widths{};
    std::istringstream input(rad);
    for (std::string line; std::getline(input, line);) {
        std::istringstream fields(line);
        std::string name;
        if (!(fields >> name))
            continue;
        std::vector<std::string> entry{std::move(name)};
        for (std::string token; fields >> token;) {
            size_t end = 0;
            double value = std::stod(token, &end);
            if (end != token.size() || !std::isfinite(value) || value < 0)
                throw std::runtime_error("Invalid recovered RAD value");
            entry.push_back(std::move(token));
        }
        if (!fields.eof() || (entry.size() != 2 && entry.size() != 4 && entry.size() != 5))
            throw std::runtime_error("Invalid recovered RAD entry");
        for (size_t c = 0; c + 1 < entry.size(); ++c)
            widths[c] = std::max(widths[c], entry[c].size());
        entries.push_back(std::move(entry));
    }
    std::ostringstream output;
    for (const auto &entry : entries) {
        for (size_t c = 0; c < entry.size(); ++c) {
            output << entry[c];
            if (c + 1 < entry.size())
                output << std::string(widths[c] - entry[c].size() + (c ? 1 : 2), ' ');
        }
        output << '\n';
    }
    return output.str();
}
// The uniform-gamma encoders reduce to one RGB-preserving cap in linear
// light. This also includes QRAD/ZHLT, which cap before applying gamma.
struct ByteEncoder {
    CompilerEncoding settings;
    std::unique_ptr<lm::FittingThreads> threads;
    std::array<std::array<double, 257>, 3> cut{};
    double cap = INFINITY;
    int minimum = 0;
    bool supported = true;
    explicit ByteEncoder(const BSP &bsp, unsigned workers = 1) : settings(bsp.encoding) {
        if (!bsp.gpu_math && workers > 1 && bsp.target.rows() >= 8192)
            threads = std::make_unique<lm::FittingThreads>(workers);
        if (!bsp.native_encoding)
            settings.postclip = -1;
        if (bsp.gpu_math) {
            auto result = lm::gpu_recovery_encoder(bsp.gpu_math->socket, recovery_encoding(settings));
            std::copy(result.scale, result.scale + 3, settings.scale);
            memcpy(cut.data(), result.cut, sizeof result.cut);
            cap = result.cap; minimum = int(result.minimum); supported = result.supported != 0;
            bsp.gpu_math->record(LM_RECOVERY_ENCODER); return;
        }
        for (int c = 0; c < 3; ++c) {
            supported = supported && settings.gamma[c] > 0 && settings.scale[c] > 0 &&
                        settings.gamma[c] == settings.gamma[0];
            for (int q = 1; q < 256; ++q)
                cut[c][q] = 256 * std::pow(std::max(0.0, q - settings.rounding) / 256, 1 / settings.gamma[c]);
            cut[c][256] = INFINITY;
        }
        minimum = std::clamp(int(std::floor(settings.minimum + settings.rounding)), 0, 255);
        if (settings.preclip >= 0)
            cap = settings.preclip;
        if (settings.postclip >= 0)
            cap = std::min(cap, 256 * std::pow(settings.postclip / 256, 1 / settings.gamma[0]));
    }
    // Thresholds for another gamma, on the CPU: the ZHLT settings search
    // scores trials under candidate encodings without baking them again.
    void set_gamma(double gamma) {
        for (int c = 0; c < 3; ++c) {
            settings.gamma[c] = gamma;
            for (int q = 1; q < 256; ++q)
                cut[c][q] = 256 * std::pow(std::max(0.0, q - settings.rounding) / 256, 1 / gamma);
            cut[c][256] = INFINITY;
        }
        cap = settings.preclip >= 0 ? settings.preclip : INFINITY;
        if (settings.postclip >= 0) cap = std::min(cap, 256 * std::pow(settings.postclip / 256, 1 / gamma));
    }
    std::array<double, 3> linear(const Eigen::RowVector3d &raw, double floor) const {
        std::array<double, 3> result;
        for (int c = 0; c < 3; ++c)
            result[c] = std::max(raw[c] * settings.scale[c], std::max(0.0, floor));
        double peak = *std::max_element(result.begin(), result.end());
        if (peak > cap)
            for (auto &value : result)
                value *= cap / peak;
        return result;
    }
    int byte(double linear, int c) const {
        return std::max(minimum,
                         int(std::upper_bound(cut[c].begin(), cut[c].end(), linear) - cut[c].begin()) - 1);
    }
    LMRecoveryEncoder gpu_config() const {
        LMRecoveryEncoder result{};
        std::copy(settings.scale, settings.scale + 3, result.scale);
        memcpy(result.cut, cut.data(), sizeof result.cut);
        result.cap = cap; result.minimum = unsigned(minimum); result.supported = supported;
        return result;
    }
};
struct NativeTrial {
    std::string stage;
    NativeSettings settings;
    double score = NAN;
    std::string error;
};
struct NativeSettingsReport {
    bool enabled = false;
    NativeSettings initial, selected;
    size_t samples = 0;
    double gamma_estimate = NAN;
    std::vector<std::string> glowing;
    std::vector<NativeTrial> trials;
};
// Match ZHLT's -extra, bounce count, smoothing angle, -nodynbounce, sky
// strength, light scale, gamma and, for maps over hlrad's patch limits,
// -sparse or the patch size to the BSP before any texture lights are fitted.
// Each trial bakes the entity lights alone. On samples that glowing textures
// barely reach (under 2%), the fraction of exactly reproduced lightmap bytes
// then measures the settings without fitting bias. A fitted recipe would be no better a guide: under a
// mismatched model the fit lights ordinary walls, and cs_siege's would hide
// exactly the shadows that reveal its bounces. The engine keeps the selected
// settings for the first fit.
void search_native_settings(const BSP &bsp, Engine &engine, Profile &profile, NativeSettingsReport &report) {
    Timer timer(profile, "settings_search");
    report.enabled = true;
    NativeSettings best = engine.native_settings();
    report.initial = report.selected = best;
    // Glowing textures: the median sample of their faces is saturated. Light
    // fixtures look like that whether or not their names say so (cs_siege's
    // YELLOW), while light-named textures that do not glow emit little; the
    // name tokens also match crates. A texture covering more than 3% of the
    // samples is a sunlit surface, not a fixture.
    Emissions strong;
    std::map<std::string, std::vector<double>> peaks;
    for (int i = 0; i < bsp.target.rows(); ++i)
        if (bsp.styles[i] == 0) peaks[bsp.faces[bsp.face_ids[i]].texture].push_back(bsp.target.row(i).maxCoeff());
    for (auto &[name, values] : peaks) {
        if (values.size() * 33 > size_t(bsp.target.rows())) continue;
        auto middle = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), middle, values.end());
        if (*middle < 250) continue;
        strong[name] = {20000, 20000, 20000};
        report.glowing.push_back(name);
    }
    auto entity_probe = [&](const NativeSettings &settings) {
        return engine.bake({}, true, false, nullptr, nullptr, false, nullptr, nullptr, &settings);
    };
    std::shared_ptr<Probe> entities, reach;
    std::string entity_error;
    auto bake_references = [&] {
        entities = reach = nullptr;
        entity_error.clear();
        engine.parallel(2, [&](size_t i) {
            try {
                if (i == 0) entities = entity_probe(best);
                else reach = strong.empty() ? nullptr : engine.bake(strong, true, false, nullptr, nullptr, false, nullptr, nullptr, &best);
            } catch (const std::runtime_error &e) {
                if (cancelled) throw;
                if (i == 0) entity_error = e.what();
            }
        });
        // Other failures can be transient: on a machine short of memory,
        // dod_charlie once lost its first bake, and without the search its
        // fit failed on the default settings' layout. Retry once.
        if (!entities && entity_error.find("MAX_PATCHES") == std::string::npos) {
            try {
                entities = entity_probe(best);
                entity_error.clear();
            } catch (const std::runtime_error &e) {
                if (cancelled) throw;
                entity_error = e.what();
            }
        }
    };
    bake_references();
    // de_chateau exceeds hlrad's 65,535-patch visibility matrix at the default
    // 64-unit chop even without texture lights. -sparse lifts that limit and
    // keeps the default patches, which reproduce de_chateau's entity-lit bytes
    // better than -chop 128 (50.5% against 41.4%); larger patches are the
    // last resort.
    if (!entities && entity_error.find("MAX_PATCHES") != std::string::npos) {
        best.sparse = true;
        bake_references();
    }
    for (int chop : {128, 256}) {
        if (entities || entity_error.find("MAX_PATCHES") == std::string::npos) break;
        best.chop = chop;
        bake_references();
    }
    if (!entities) {
        // Recorded in the profile; the fit proceeds with the starting settings.
        report.trials.push_back({"seed", best, -INFINITY, entity_error});
        if (profile.verbose) profile.note("ZHLT settings search skipped: " + entity_error);
        best = report.initial;
    }
    // ba_canal1 lights switchable styles only on directly lit faces; bounced,
    // they reach faces whose original lighting has no such style.
    if (entities && !entities->complete && best.dynbounce) {
        best.dynbounce = false;
        bake_references();
        if (!entities || !entities->complete) best.dynbounce = true;
    }
    if (entities && !(best == report.initial)) {
        engine.set_native_settings(best);
        report.selected = best;
    }
    std::vector<int> rows;
    if (entities && entities->complete && (strong.empty() || (reach && reach->complete)))
        for (int i = 0; i < bsp.target.rows(); ++i) {
            const double entity = entities->raw.row(i).sum();
            const double texture = strong.empty() ? 0 : reach->raw.row(i).sum() - entity;
            if (entity > 0 && texture < .02 * entity) rows.push_back(i);
        }
    report.samples = rows.size();
    // Maps lit almost entirely by texture lights keep their settings.
    if (rows.size() < 200) return;
    // hlrad's -scale multiplies the raw light before clipping and gamma, as
    // the byte encoder does, so every trial is scored at its own best scale
    // without another bake: de_piranesi's lightmaps are a uniform 1.7 times
    // brighter than its lights at scale 1, and the other settings cannot be
    // judged until that is matched. Exact bytes decide; the roundest scale
    // within a tenth of a percentage point of the best wins.
    ByteEncoder map_encoder(bsp), gamma_encoder(bsp);
    const double map_gamma = bsp.encoding.gamma[0], trial_scale = best.scale;
    // The scored samples in one contiguous block: cs_havana scores 737,772 of
    // them at 69 scales per trial and encoding.
    const size_t row_count = rows.size();
    std::vector<int> targets(row_count * 3);
    std::vector<double> floors(row_count);
    for (size_t k = 0; k < row_count; ++k) {
        floors[k] = std::max(0.0, bsp.floor[rows[k]]);
        for (int c = 0; c < 3; ++c) targets[k * 3 + c] = int(bsp.target(rows[k], c));
    }
    auto compact = [&](const Probe &probe) {
        std::vector<double> raw(row_count * 3);
        for (size_t k = 0; k < row_count; ++k)
            for (int c = 0; c < 3; ++c) raw[k * 3 + c] = probe.raw(rows[k], c);
        return raw;
    };
    lm::FittingThreads scoring(std::max(1u, std::thread::hardware_concurrency()));
    // Exact-byte fractions at several scales, encoded like ByteEncoder::linear
    // and byte. Tasks cover fixed blocks of samples, so the integer totals do
    // not depend on scheduling.
    auto exact_at = [&](const ByteEncoder &encoder, const std::vector<double> &raw, const std::vector<double> &scales,
                        size_t stride) {
        constexpr size_t block = 16384;
        const size_t blocks = (row_count + block - 1) / block;
        std::vector<uint64_t> counts(scales.size() * blocks);
        scoring.run(scales.size() * blocks, 1, [&](size_t first, size_t last, unsigned) {
            for (size_t task = first; task < last; ++task) {
                const double scale = scales[task / blocks];
                const size_t end = std::min(row_count, (task % blocks + 1) * block);
                uint64_t exact = 0;
                for (size_t k = (task % blocks * block + stride - 1) / stride * stride; k < end; k += stride) {
                    double value[3];
                    for (int c = 0; c < 3; ++c) value[c] = std::max(raw[k * 3 + c] * scale, floors[k]);
                    const double peak = std::max({value[0], value[1], value[2]});
                    if (peak > encoder.cap)
                        for (double &channel : value) channel *= encoder.cap / peak;
                    for (int c = 0; c < 3; ++c) exact += encoder.byte(value[c], c) == targets[k * 3 + c];
                }
                counts[task] = exact;
            }
        });
        const double total = 3.0 * double((row_count + stride - 1) / stride);
        std::vector<double> result(scales.size());
        for (size_t i = 0; i < scales.size(); ++i) {
            uint64_t exact = 0;
            for (size_t b = 0; b < blocks; ++b) exact += counts[i * blocks + b];
            result[i] = double(exact) / total;
        }
        return result;
    };
    auto decimals = [](double value) {
        for (int places = 0; places < 6; ++places)
            if (std::abs(value * std::pow(10, places) - std::round(value * std::pow(10, places))) < 1e-9) return places;
        return 6;
    };
    auto scale_fit = [&](const ByteEncoder &encoder, const std::vector<double> &raw) {
        std::vector<double> scales;
        for (int k = 8; k <= 64; ++k) scales.push_back(k * .05);
        const auto coarse_exact = exact_at(encoder, raw, scales, 8);
        double coarse = trial_scale, top = -1;
        for (size_t k = 0; k < scales.size(); ++k)
            if (coarse_exact[k] > top) { top = coarse_exact[k]; coarse = scales[k]; }
        scales.clear();
        for (int k = -5; k <= 5; ++k) {
            const double value = std::round((coarse + k * .01) * 100) / 100;
            if (value > 0) scales.push_back(value);
        }
        scales.push_back(1);
        const auto fine_exact = exact_at(encoder, raw, scales, 1);
        std::map<double, double> fine;
        for (size_t k = 0; k < scales.size(); ++k) fine[scales[k]] = fine_exact[k];
        double scale = 1, best_value = -1;
        for (const auto &[value, exact] : fine) if (exact > best_value) { best_value = exact; scale = value; }
        for (const auto &[value, exact] : fine)
            if (exact >= best_value - .001 && decimals(value) < decimals(scale)) scale = value;
        return std::pair{fine[scale], scale};
    };
    // Gamma, measured like QRAD's: within one sample the ratio of two channels
    // cancels brightness, scale and geometry, so log(byte_i / byte_j) =
    // gamma * log(light_i / light_j). de_cbble measures 0.35 (quartiles
    // 0.345-0.357). Other settings bias the estimate, since bounced light
    // mixes the colours differently: the settings self-test's room, baked
    // with -gamma 0.6 and four bounces, measures 0.57 at one bounce. Every
    // trial is therefore scored at its own gamma as well as its own scale.
    auto gamma_estimate = [&](const std::vector<double> &raw) {
        std::vector<double> ratios;
        constexpr int channel_pairs[3][2]{{0, 1}, {0, 2}, {1, 2}};
        for (size_t k = 0; k < row_count; ++k) {
            if (std::max({targets[k * 3], targets[k * 3 + 1], targets[k * 3 + 2]}) > 245) continue;
            for (const auto &pair : channel_pairs) {
                const double ta = targets[k * 3 + pair[0]], tb = targets[k * 3 + pair[1]];
                const double ra = raw[k * 3 + pair[0]], rb = raw[k * 3 + pair[1]];
                if (ta < 24 || tb < 24 || !(ra > 0) || !(rb > 0)) continue;
                const double contrast = std::log(ra / rb);
                if (std::abs(contrast) > .3) ratios.push_back(std::log(ta / tb) / contrast);
            }
        }
        if (ratios.size() < 30) return double(NAN);
        auto middle = ratios.begin() + ratios.size() / 2;
        std::nth_element(ratios.begin(), middle, ratios.end());
        return *middle;
    };
    struct Fit {
        double score = -INFINITY, scale = 1, gamma = .5, estimate = NAN;
    };
    // Under matched settings, every map compiled at the default gamma
    // measures within 0.011 of 0.5. Further from the map's gamma, hundredths
    // climb from the rounded estimate while exact bytes rise; the optimum is
    // sharp. dod_charlie measures 0.624 and reproduces 72% of its entity-lit
    // bytes at 0.62, 67% at 0.625 and 47% at 0.6, where a scale of 0.94 must
    // make up the difference. The roundest gamma within a tenth of a
    // percentage point of the best competes with the map's, which it must
    // beat by half a percentage point.
    auto fit_raw = [&](const std::vector<double> &raw) {
        Fit result;
        std::tie(result.score, result.scale) = scale_fit(map_encoder, raw);
        result.gamma = map_gamma;
        result.estimate = gamma_estimate(raw);
        if (!std::isfinite(result.estimate) || std::abs(result.estimate - map_gamma) <= .015) return result;
        std::map<double, std::pair<double, double>> tried;
        auto at = [&](double gamma) {
            if (auto found = tried.find(gamma); found != tried.end()) return found->second.first;
            gamma_encoder.set_gamma(gamma);
            return (tried[gamma] = scale_fit(gamma_encoder, raw)).first;
        };
        const double center = std::clamp(std::round(result.estimate * 100) / 100, .2, 1.0);
        at(center);
        for (double step : {-.01, .01})
            for (double gamma = center;;) {
                const double next = std::round((gamma + step) * 100) / 100;
                if (next < .2 || next > 1 || !(at(next) > at(gamma))) break;
                gamma = next;
            }
        double peak = center;
        for (const auto &[gamma, measured] : tried)
            if (measured.first > tried[peak].first) peak = gamma;
        const double top = tried[peak].first;
        for (const auto &[gamma, measured] : tried)
            if (measured.first >= top - .001 && decimals(gamma) < decimals(peak)) peak = gamma;
        if (peak != map_gamma && tried[peak].first > result.score + .005) {
            std::tie(result.score, result.scale) = tried[peak];
            result.gamma = peak;
        }
        return result;
    };
    auto fit = [&](const Probe &probe) { return fit_raw(compact(probe)); };
    // Best scale at one given gamma.
    auto fit_at = [&](const std::vector<double> &raw, double gamma) {
        Fit result;
        result.gamma = gamma;
        if (gamma != map_gamma) gamma_encoder.set_gamma(gamma);
        std::tie(result.score, result.scale) = scale_fit(gamma == map_gamma ? map_encoder : gamma_encoder, raw);
        return result;
    };
    const Fit reference = fit(*entities);
    // The bake of the current best settings, while one exists.
    std::shared_ptr<Probe> best_probe = entities;
    double best_score = reference.score, selected_scale = reference.scale, selected_gamma = reference.gamma;
    report.gamma_estimate = reference.estimate;
    // Trials keep the map's encoding; the measured gamma, like the scale,
    // applies once the search ends.
    const double base_gamma = selected_gamma, base_scale = selected_scale;
    auto seed = best;
    seed.scale = selected_scale;
    seed.gamma = selected_gamma;
    report.trials.push_back({"seed", seed, best_score, ""});
    std::vector<NativeSettings> measured{best};
    const NativeSettings base = best;
    // A candidate must add half a percentage point of exact bytes to replace
    // the current settings.
    auto screen = [&](std::vector<NativeSettings> candidates, const std::string &stage) {
        std::erase_if(candidates, [&](const NativeSettings &settings) {
            return std::find(measured.begin(), measured.end(), settings) != measured.end();
        });
        std::vector<Fit> fits(candidates.size());
        std::vector<std::string> errors(candidates.size());
        std::vector<std::shared_ptr<Probe>> probes(candidates.size());
        engine.parallel(candidates.size(), [&](size_t i) {
            try {
                probes[i] = entity_probe(candidates[i]);
                if (!probes[i]->complete) errors[i] = probes[i]->layout_error;
            } catch (const std::runtime_error &e) {
                if (cancelled) throw;
                errors[i] = e.what();
            }
        });
        // The shared encoders score one probe at a time.
        for (size_t i = 0; i < candidates.size(); ++i)
            if (probes[i] && probes[i]->complete) fits[i] = fit(*probes[i]);
        int winner = -1;
        for (size_t i = 0; i < candidates.size(); ++i) {
            measured.push_back(candidates[i]);
            auto shown = candidates[i];
            if (std::isfinite(fits[i].score)) {
                shown.scale = fits[i].scale;
                shown.gamma = fits[i].gamma;
            }
            report.trials.push_back({stage, shown, fits[i].score, errors[i]});
            if (std::isfinite(fits[i].score) && (winner < 0 || fits[i].score > fits[winner].score))
                winner = lm::checked_cast<int>(i);
        }
        if (winner < 0 || !(fits[winner].score > best_score + .005)) return false;
        best = candidates[winner];
        best_probe = probes[winner];
        best_score = fits[winner].score;
        selected_scale = fits[winner].scale;
        selected_gamma = fits[winner].gamma;
        report.gamma_estimate = fits[winner].estimate;
        return true;
    };
    auto changed = [&](auto change) {
        auto settings = best;
        change(settings);
        return settings;
    };
    screen({changed([](NativeSettings &settings) { settings.extra = !settings.extra; })}, "extra");
    // Bounced light only accumulates, so the count doubles until that stops
    // helping. cs_siege needs 16 bounces; most maps keep ZHLT's single bounce.
    for (int count = 2; count <= 16; count *= 2)
        if (!screen({changed([&](NativeSettings &settings) { settings.bounce = count; })}, "bounce")) break;
    // Maps raise ZHLT's 50 degree smoothing; no tested map lowers it.
    if (screen({changed([](NativeSettings &settings) { settings.smooth = 80; })}, "smooth")) {
        const int found = best.smooth;
        screen({changed([&](NativeSettings &settings) { settings.smooth = found - 10; }),
                changed([&](NativeSettings &settings) { settings.smooth = found + 10; })}, "smooth");
    }
    // Maps with switchable lights may not bounce them.
    const bool switchable = std::any_of(bsp.faces.begin(), bsp.faces.end(), [](const Face &face) {
        return std::any_of(std::begin(face.disk.styles), std::end(face.disk.styles),
                           [](unsigned char style) { return style != 0 && style != 255; });
    });
    if (switchable && best.dynbounce)
        screen({changed([](NativeSettings &settings) { settings.dynbounce = false; })}, "dynbounce");
    // The sun's diffuse sky light: de_cbble was compiled with -sky 0.5 and
    // dod_avalanche without any. hlrad adds -sky times the sky's diffuse
    // light to every sample and patch and bounces it like any other light,
    // so lightmaps are linear in it: one bake without sky light, combined
    // with the current one, gives every strength. On de_cbble the
    // combinations match real -sky 0.5 and 2 bakes to 8 parts per million.
    // Strengths from 0 to 3 in quarter steps, then twentieths and hundredths
    // around the best, compete like baked trials; the roundest within a tenth
    // of a percentage point of the best wins. The optimum can be sharp:
    // dod_avalanche reproduces 84% of its entity-lit bytes at -sky 0.05, 52%
    // without sky light and 55% at 0.1. Maps whose entity lighting already
    // agrees on three quarters of its bytes skip this.
    const bool sun = std::any_of(bsp.entities.begin(), bsp.entities.end(), [](const Entity &entity) {
        return entity.contains("classname") && entity.at("classname") == "light_environment";
    });
    if (sun && best_score < .75 && best.sky > 0 && best_probe) {
        const NativeSettings lit_settings = best;
        const auto dark = changed([](NativeSettings &settings) { settings.sky = 0; });
        measured.push_back(dark);
        std::shared_ptr<Probe> unlit_probe;
        std::string error;
        try {
            unlit_probe = entity_probe(dark);
            if (!unlit_probe->complete) error = unlit_probe->layout_error;
        } catch (const std::runtime_error &e) {
            if (cancelled) throw;
            error = e.what();
        }
        if (!error.empty()) report.trials.push_back({"sky", dark, -INFINITY, error});
        else {
            const auto lit = compact(*best_probe), unlit = compact(*unlit_probe);
            auto combined = [&](double sky) {
                std::vector<double> raw(lit.size());
                const double share = sky / lit_settings.sky;
                for (size_t k = 0; k < raw.size(); ++k) raw[k] = unlit[k] + share * (lit[k] - unlit[k]);
                return raw;
            };
            // The sweep keeps the current gamma; the chosen strength then
            // measures its own.
            std::map<double, Fit> strengths;
            strengths[lit_settings.sky] = {best_score, selected_scale, selected_gamma, report.gamma_estimate};
            auto evaluate = [&](double sky) {
                sky = std::round(sky * 100) / 100;
                if (sky < 0 || strengths.contains(sky)) return;
                const auto &result = strengths[sky] = fit_at(combined(sky), selected_gamma);
                auto shown = lit_settings;
                shown.sky = sky;
                shown.scale = result.scale;
                shown.gamma = result.gamma;
                report.trials.push_back({"sky", shown, result.score, ""});
            };
            auto strongest = [&] {
                double found = lit_settings.sky;
                for (const auto &[sky, result] : strengths)
                    if (result.score > strengths[found].score) found = sky;
                return found;
            };
            for (int k = 0; k <= 12; ++k) evaluate(k * .25);
            const double coarse = strongest();
            for (int k = -3; k <= 3; ++k) evaluate(coarse + k * .05);
            const double near = strongest();
            for (int k = -4; k <= 4; ++k) evaluate(near + k * .01);
            double found = strongest();
            const double top = strengths[found].score;
            for (const auto &[sky, result] : strengths)
                if (result.score >= top - .001 && decimals(sky) < decimals(found)) found = sky;
            Fit chosen = strengths[found];
            if (found != lit_settings.sky) {
                const Fit own = fit_raw(combined(found));
                if (own.score > chosen.score) {
                    chosen = own;
                    auto shown = lit_settings;
                    shown.sky = found;
                    shown.scale = own.scale;
                    shown.gamma = own.gamma;
                    report.trials.push_back({"sky", shown, own.score, ""});
                }
                chosen.estimate = own.estimate;
            }
            if (found != lit_settings.sky && chosen.score > best_score + .005) {
                best.sky = found;
                best_score = chosen.score;
                selected_scale = chosen.scale;
                selected_gamma = chosen.gamma;
                report.gamma_estimate = chosen.estimate;
                best_probe = found == 0 ? unlit_probe : nullptr;
                // Diffuse sky and bounced light both fill shadows.
                for (int count = std::max(2, best.bounce * 2); count <= 16; count *= 2)
                    if (!screen({changed([&](NativeSettings &settings) { settings.bounce = count; })}, "bounce")) break;
            }
        }
    }
    // Brighter shadows and smoother shading also change which sampling wins.
    if (!(best.extra == report.initial.extra && best.bounce == report.initial.bounce &&
          best.smooth == report.initial.smooth && best.sky == report.initial.sky))
        screen({changed([](NativeSettings &settings) { settings.extra = !settings.extra; })}, "extra");
    // A map whose best trial reproduces under a fifth of its entity-lit bytes
    // is not explained by hlrad's model, and the trials only rank one mismatch
    // against another; it keeps the starting settings. Before light scales and
    // gamma were matched, de_vegas and de_cbble reproduced under 6%.
    best.scale = selected_scale;
    best.gamma = selected_gamma;
    if (best_score < .2) {
        // A gamma measured from the map's own colours stays, with its scale.
        best = base;
        if (base_gamma != report.initial.gamma) {
            best.gamma = base_gamma;
            best.scale = base_scale;
        }
    }
    engine.set_native_settings(best);
    report.selected = best;
    if (profile.verbose) profile.note("Matched ZHLT settings: " + best.options());
}
struct Interval {
    double lo = 0, hi = 0;
};
struct Vote {
    double point;
    int change;
};
struct Plateau {
    double lo = 0, hi = 0;
    int support = 0, current = 0, votes = 0;
    bool limited = false;
};
Plateau maximum_overlap(std::vector<Vote> &events, Interval bounds) {
    Plateau result{bounds.lo, bounds.hi};
    result.votes = lm::checked_cast<int>(events.size() / 2);
    if (events.empty()) {
        result.limited = true;
        return result;
    }
    std::sort(events.begin(), events.end(), [](auto a, auto b) { return a.point < b.point; });
    int count = 0, best = -1;
    double previous = bounds.lo;
    auto segment = [&](double end) {
        if (end <= previous)
            return;
        if (previous <= 0 && end > 0)
            result.current = count;
        double distance = previous > 0 ? previous : end < 0 ? -end : 0;
        double old_distance = result.lo > 0 ? result.lo : result.hi < 0 ? -result.hi : 0;
        if (count > best || (count == best && distance < old_distance)) {
            best = count;
            result.lo = previous;
            result.hi = end;
        } else if (count == best && previous == result.hi)
            result.hi = end;
    };
    for (size_t i = 0; i < events.size();) {
        double point = events[i].point;
        segment(point);
        do {
            count += events[i++].change;
        } while (i < events.size() && events[i].point == point);
        previous = point;
    }
    segment(bounds.hi);
    result.support = std::max(0, best);
    result.limited = result.lo == bounds.lo || result.hi == bounds.hi;
    return result;
}
// Allowed un-floored intensity on channel 'moving', while an output byte
// remains in its quantization bin. Other channels may change through clipping.
Interval sample_interval(const ByteEncoder &encoder, const Eigen::RowVector3d &raw, double floor, int moving,
                         int output, int target) {
    if (target < encoder.minimum)
        return {1, 0};
    double lo = target == encoder.minimum ? 0 : encoder.cut[output][target];
    double hi = encoder.cut[output][target + 1];
    std::array<double, 3> fixed;
    double other_peak = 0;
    for (int c = 0; c < 3; ++c) {
        fixed[c] = std::max(raw[c] * encoder.settings.scale[c], std::max(0.0, floor));
        if (c != moving)
            other_peak = std::max(other_peak, fixed[c]);
    }
    double factor = other_peak > encoder.cap ? encoder.cap / other_peak : 1;
    Interval intensity{-INFINITY, INFINITY};
    if (moving == output) {
        if (lo > encoder.cap || hi <= 0 || factor <= 0)
            return {1, 0};
        intensity.lo = lo / factor;
        if (hi <= encoder.cap)
            intensity.hi = hi / factor;
    } else {
        double maximum = fixed[output] * factor;
        if (lo > maximum || hi <= 0)
            return {1, 0};
        if (!std::isfinite(encoder.cap) || fixed[output] == 0)
            return maximum >= lo && maximum < hi ? intensity : Interval{1, 0};
        if (hi <= maximum)
            intensity.lo = fixed[output] * encoder.cap / hi;
        if (lo > 0)
            intensity.hi = fixed[output] * encoder.cap / lo;
    }
    // max(unfloored, floor) extends bins containing the floor to -infinity.
    floor = std::max(0.0, floor);
    if (intensity.hi <= floor)
        return {1, 0};
    if (intensity.lo <= floor)
        intensity.lo = -INFINITY;
    return intensity;
}
struct AccuracyReport {
    Quality before, consensus, after;
    std::string status = "disabled";
    int moves = 0, sweeps = 0, consensus_bakes = 0, snapped = 0;
    size_t snap_bakes = 0;
    struct Range {
        std::string name;
        int channel;
        double lo, hi;
        int support, votes;
        bool limited;
    };
    std::vector<Range> ranges;
    struct Attempt {
        Quality measured;
        bool accepted, structure_changed;
        double largest_error_increase = 0;
    };
    std::vector<Attempt> attempts;
};
struct ByteScore {
    uint64_t exact = 0, absolute = 0;
};
ByteScore style0_score(const BSP &bsp, const Probe &probe) {
    if (bsp.gpu_math) {
        auto result = recovery_quality(bsp, probe);
        return {result.style0_exact_count, result.style0_absolute};
    }
    ByteScore result;
    for (int i = 0; i < bsp.target.rows(); ++i)
        if (bsp.styles[i] == 0)
            for (int c = 0; c < 3; ++c) {
                int error = std::abs(int(probe.bytes(i, c)) - int(bsp.target(i, c)));
                result.exact += error == 0;
                result.absolute += error;
            }
    return result;
}
bool accuracy_accept(const BSP &bsp, const Probe &candidate, const Probe &current, bool allow_equal,
                     const LMRecoveryQuality *candidate_metrics = nullptr,
                     const LMRecoveryQuality *current_metrics = nullptr) {
    if (!candidate.complete)
        return false;
    if (bsp.gpu_math) {
        // The candidate reduction includes its outlier comparison. Reuse only
        // metrics supplied for this exact comparison; probes remain mutable.
        const auto qa = candidate_metrics ? *candidate_metrics : recovery_quality(bsp, candidate, &current);
        const auto qb = current_metrics ? *current_metrics : recovery_quality(bsp, current);
        if (qa.style0_exact_count < qb.style0_exact_count ||
            (qa.style0_exact_count == qb.style0_exact_count &&
             (qa.style0_absolute > qb.style0_absolute || (!allow_equal && qa.style0_absolute == qb.style0_absolute))))
            return false;
        double mild_budget = double(std::max<uint64_t>(1, (qa.style0_exact_count - qb.style0_exact_count) / 100)) / bsp.target.size();
        return qa.mae <= qb.mae + 1e-6 && qa.rmse <= qb.rmse + 1e-5 &&
               qa.within2 + mild_budget + 1e-12 >= qb.within2 && qa.max_increase <= 4;
    }
    auto a = style0_score(bsp, candidate), b = style0_score(bsp, current);
    if (a.exact < b.exact ||
        (a.exact == b.exact && (a.absolute > b.absolute || (!allow_equal && a.absolute == b.absolute))))
        return false;
    auto qa = quality(bsp, candidate), qb = quality(bsp, current);
    // A handful of 2->3 byte crossings must not veto thousands of corrected
    // bytes. Aggregate errors still cannot increase, and new outliers are bounded.
    double mild_budget = double(std::max<uint64_t>(1, (a.exact - b.exact) / 100)) / bsp.target.size();
    if (qa.mae > qb.mae + 1e-6 || qa.rmse > qb.rmse + 1e-5 || qa.within2 + mild_budget + 1e-12 < qb.within2)
        return false;
    for (int i = 0; i < bsp.target.rows(); ++i)
        for (int c = 0; c < 3; ++c)
            if (std::abs(candidate.bytes(i, c) - bsp.target(i, c)) >
                std::abs(current.bytes(i, c) - bsp.target(i, c)) + 4)
                return false;
    return true;
}
Eigen::RowVector3d recipe_values(const std::string &recipe) {
    std::istringstream input(recipe);
    std::vector<float> values;
    float value;
    while (input >> value)
        values.push_back(value);
    if (values.size() == 1)
        return Eigen::RowVector3d::Constant(values[0]);
    if (values.size() != 3 && values.size() != 4)
        throw std::runtime_error("Invalid generated RAD recipe");
    Eigen::RowVector3d result(values[0], values[1], values[2]);
    if (values.size() == 4)
        for (int c = 0; c < 3; ++c)
            result[c] = float(result[c] * (double(values[3]) / 255));
    return result;
}
Fit formatted_fit(Fit fit, int decimals, Engine &engine) {
    auto text = format_rad(fit, decimals);
    std::istringstream input(text);
    std::string line;
    size_t row = 0;
    fit.recipes.resize(fit.names.size());
    while (std::getline(input, line)) {
        std::istringstream entry(line);
        std::string name, recipe;
        entry >> name;
        std::getline(entry, recipe);
        while (row < fit.names.size() && upper(fit.names[row]) != name)
            ++row;
        if (row == fit.names.size())
            throw std::runtime_error("Generated RAD rows changed order");
        recipe.erase(0, recipe.find_first_not_of(" \t"));
        auto values = recipe_values(recipe);
        if (values[0] == values[1] && values[1] == values[2])
            recipe = number(values[0], decimals);
        fit.recipes[row] = recipe;
        fit.values.row(row++) = recipe_values(recipe);
    }
    // The export omits rows at or below one, including rows that rounded down
    // to one above. The fit must describe that same zero-emission setup before
    // measuring further derivatives.
    for (int j = 0; j < fit.values.rows(); ++j) if (fit.values.row(j).maxCoeff() <= 1) {
        fit.values.row(j).setZero(); fit.recipes[j].clear();
    }
    if (engine.compiler() == "qrad") {
        // A texture omitted from the export is already off. QRAD changes its
        // patch layout at zero, so repeated attempts to differentiate it can
        // never produce the fixed-layout model used by final rounding.
        size_t kept = 0;
        for (size_t j = 0; j < fit.names.size(); ++j) {
            if (fit.values.row(j).maxCoeff() <= 1) continue;
            if (kept != j) {
                fit.names[kept] = std::move(fit.names[j]); fit.recipes[kept] = std::move(fit.recipes[j]);
                fit.values.row(kept) = fit.values.row(j);
            }
            ++kept;
        }
        fit.names.resize(kept); fit.recipes.resize(kept); fit.values.conservativeResize(kept, 3);
    }
    // Recheck the decoded, rounded recipe so equivalent RAD forms obey the
    // same cutoff and the validation probe describes exactly what is exported.
    if (engine.skip_lows())
        prune_low_emitters(fit);
    text = format_rad(fit, decimals);
    fit.probe = engine.bake({}, true, false, &text, nullptr, false, fit.probe.get());
    return fit;
}
void update_model(const BSP &bsp, const Fit &fit, Engine &engine, Profile &profile, LinearModel &model,
                  bool batched) {
    if (engine.cache_enabled() && (!bsp.native_encoding || engine.compiler() == "zhlt") && model.matches(fit)) {
        ++profile.jacobian_reuses;
        return;
    }
    model.derivative = derivatives(bsp, fit, engine, profile, batched);
    model.values = fit.values;
    model.raw = fit.probe->raw;
    model.names = fit.names;
    model.structure = fit.probe->layout;
    model.gpu_math = bsp.gpu_math;
    ++profile.jacobian_builds;
}
Interval coordinate_bounds(const BSP &bsp, const Fit &fit, const RGB &values, int j, int channel) {
    double origin = values(j, channel), radius = std::max(.25, std::abs(fit.values(j, channel)) * .01);
    Interval result{std::max(0.0, fit.values(j, channel) - radius) - origin,
                    fit.values(j, channel) + radius - origin};
    auto constrain = [&](const float *weight, double threshold) {
        if (weight[channel] <= 0)
            return;
        double value = 0;
        for (int c = 0; c < 3; ++c)
            value += values(j, c) * weight[c];
        double edge = (threshold - value) / weight[channel];
        if (value >= threshold)
            result.lo = std::max(result.lo, edge);
        else
            result.hi = std::min(result.hi, edge);
    };
    if (bsp.native_encoding) {
        for (const auto &boundary : fit.probe->boundaries)
            if (bsp.faces[boundary.face].texture == fit.names[j])
                constrain(boundary.weight, bsp.encoding.casting_threshold);
    } else {
        const float weights[3] = {1.0f / 3, 1.0f / 3, 1.0f / 3};
        constrain(weights, 25);
    }
    return result;
}
Plateau parameter_plateau(const BSP &bsp, const ByteEncoder &encoder, const RGB &raw,
                          Eigen::Ref<const Vector> derivative, int channel, Interval bounds) {
    if (bsp.gpu_math) {
        auto flags = recovery_sample_flags(bsp);
        auto result = lm::gpu_recovery_plateau(bsp.gpu_math->socket, lm::checked_cast<unsigned>(bsp.target.rows()),
            raw.data(), bsp.floor.data(), bsp.target.data(), derivative.data(), flags.data(), encoder.gpu_config(),
            unsigned(channel), bounds.lo, bounds.hi);
        bsp.gpu_math->record(LM_RECOVERY_PLATEAU);
        return {result.lo, result.hi, result.support, result.current, result.votes, result.limited != 0};
    }
    std::vector<Vote> events;
    events.reserve(bsp.target.rows() * 2);
    if (!(bounds.hi > bounds.lo))
        return {0, 0, 0, 0, 0, true};
    auto collect = [&](size_t begin, size_t end, std::vector<Vote> &out) {
        for (size_t i = begin; i < end; ++i) {
            if (bsp.styles[i] != 0 || std::abs(derivative[i]) * (bounds.hi - bounds.lo) < 1e-10)
                continue;
            double slope = derivative[i] * encoder.settings.scale[channel];
            for (int c = 0; c < 3; ++c) {
                auto intensity =
                    sample_interval(encoder, raw.row(i), bsp.floor[i], channel, c, int(bsp.target(i, c)));
                if (intensity.hi <= intensity.lo)
                    continue;
                double a = (intensity.lo - raw(i, channel) * encoder.settings.scale[channel]) / slope;
                double b = (intensity.hi - raw(i, channel) * encoder.settings.scale[channel]) / slope;
                if (a > b)
                    std::swap(a, b);
                a = std::max(a, bounds.lo);
                b = std::min(b, bounds.hi);
                // Bins that cover the entire search range cannot favor any move.
                if (a >= b || (a == bounds.lo && b == bounds.hi))
                    continue;
                out.push_back({a, 1});
                out.push_back({b, -1});
            }
        }
    };
    if (encoder.threads) {
        constexpr size_t grain = 4096;
        size_t rows = size_t(bsp.target.rows());
        std::vector<std::vector<Vote>> chunks((rows + grain - 1) / grain);
        encoder.threads->run(chunks.size(), 1, [&](size_t first, size_t last, unsigned) {
            for (size_t j = first; j < last; ++j) {
                chunks[j].reserve(grain * 2);
                collect(j * grain, std::min((j + 1) * grain, rows), chunks[j]);
            }
        });
        // Preserve the serial input order, including tied quantization edges.
        for (const auto &chunk : chunks) events.insert(events.end(), chunk.begin(), chunk.end());
    } else {
        collect(0, size_t(bsp.target.rows()), events);
    }
    return maximum_overlap(events, bounds);
}
std::unique_ptr<lm::GpuRecoveryConsensus> recovery_consensus(const BSP &bsp, const ByteEncoder &encoder,
                                                           const RGB &raw, const LinearModel &model) {
    if (!bsp.gpu_math || !model.derivative[0].cols()) return {};
    auto flags = recovery_sample_flags(bsp);
    const double *matrices[]{model.derivative[0].data(), model.derivative[1].data(), model.derivative[2].data()};
    auto result = std::make_unique<lm::GpuRecoveryConsensus>(bsp.gpu_math->socket,
        lm::checked_cast<unsigned>(raw.rows()), lm::checked_cast<unsigned>(model.derivative[0].cols()),
        raw.data(), bsp.floor.data(), bsp.target.data(), matrices, flags.data(), encoder.gpu_config());
    bsp.gpu_math->consensus_sessions.fetch_add(1, std::memory_order_relaxed);
    bsp.gpu_math->consensus_upload_bytes.fetch_add(result->uploaded_bytes, std::memory_order_relaxed);
    return result;
}
Plateau model_plateau(const BSP &bsp, const ByteEncoder &encoder, const RGB &raw, const LinearModel &model,
                      int column, int channel, Interval bounds, lm::GpuRecoveryConsensus *session) {
    if (!session) return parameter_plateau(bsp, encoder, raw, model.derivative[channel].col(column), channel, bounds);
    auto result = session->plateau(unsigned(column), unsigned(channel), bounds.lo, bounds.hi);
    bsp.gpu_math->record(LM_RECOVERY_PLATEAU);
    return {result.lo, result.hi, result.support, result.current, result.votes, result.limited != 0};
}
Fit consensus_refine(const BSP &bsp, Fit fit, Engine &engine, const Options &options, Profile &profile,
                     LinearModel &model, AccuracyReport &report) {
    Timer timer(profile, "byte_consensus");
    ByteEncoder encoder(bsp, engine.workers);
    if (!encoder.supported) {
        report.status = "unsupported_nonuniform_gamma";
        return fit;
    }
    report.status = "checked";
    update_model(bsp, fit, engine, profile, model, options.batched);
    for (int pass = 0; pass < 2; ++pass) {
        RGB values = fit.values, raw = fit.probe->raw;
        auto session = recovery_consensus(bsp, encoder, raw, model);
        int moves = 0;
        for (int sweep = 0; sweep < 6; ++sweep) {
            ++report.sweeps;
            bool changed = false;
            for (int j = 0; j < values.rows(); ++j)
                for (int c = 0; c < 3; ++c) {
                    check_cancelled();
                    auto bounds = coordinate_bounds(bsp, fit, values, j, c);
                    auto plateau = model_plateau(bsp, encoder, raw, model, j, c, bounds, session.get());
                    if (plateau.support <= plateau.current)
                        continue;
                    double step = float(values(j, c) + (plateau.lo + plateau.hi) * .5) - values(j, c);
                    if (!step)
                        continue;
                    values(j, c) += step;
                    if (session) {
                        session->update(unsigned(j), unsigned(c), step);
                        bsp.gpu_math->record(LM_RECOVERY_UPDATE);
                    } else raw.col(c) += model.derivative[c].col(j) * step;
                    ++moves;
                    changed = true;
                }
            if (!changed)
                break;
        }
        report.moves += moves;
        if (!moves)
            break;
        session.reset(); // Release the service before the uncached candidate bake.
        Fit candidate = fit;
        candidate.values = values;
        candidate.recipes.clear();
        candidate = formatted_fit(std::move(candidate), options.decimals, engine);
        ++report.consensus_bakes;
        std::optional<LMRecoveryQuality> candidate_metrics, current_metrics;
        if (bsp.gpu_math) {
            candidate_metrics = recovery_quality(bsp, *candidate.probe, fit.probe.get());
            current_metrics = recovery_quality(bsp, *fit.probe);
        }
        bool accepted = accuracy_accept(bsp, *candidate.probe, *fit.probe, false,
            candidate_metrics ? &*candidate_metrics : nullptr, current_metrics ? &*current_metrics : nullptr);
        report.attempts.push_back(
            {candidate_metrics ? recovery_quality_metrics(*candidate_metrics) : quality(bsp, *candidate.probe),
             accepted, candidate.probe->layout != fit.probe->layout});
        report.attempts.back().largest_error_increase = candidate_metrics
            ? candidate_metrics->max_increase
            : ((candidate.probe->bytes - bsp.target).cwiseAbs() - (fit.probe->bytes - bsp.target).cwiseAbs()).maxCoeff();
        if (!accepted)
            break;
        fit = std::move(candidate);
        if (fit.names.empty())
            break;
        if (!model.matches(fit)) {
            update_model(bsp, fit, engine, profile, model, options.batched);
        }
    }
    return fit;
}
void measure_plateaus(const BSP &bsp, const Fit &fit, const LinearModel &model, AccuracyReport &report,
                      unsigned workers = 1) {
    report.ranges.clear();
    ByteEncoder encoder(bsp, workers);
    if (!encoder.supported || !model.matches(fit))
        return;
    auto session = recovery_consensus(bsp, encoder, fit.probe->raw, model);
    for (int j = 0; j < fit.values.rows(); ++j)
        for (int c = 0; c < 3; ++c) {
            auto bounds = coordinate_bounds(bsp, fit, fit.values, j, c);
            auto p = model_plateau(bsp, encoder, fit.probe->raw, model, j, c, bounds, session.get());
            report.ranges.push_back({fit.names[j], c, fit.values(j, c) + p.lo, fit.values(j, c) + p.hi,
                                     p.support, p.votes, p.limited});
        }
}
struct RecipeCandidate {
    std::string recipe;
    Eigen::RowVector3d values;
    double cost = 0, distance = 0;
    ByteScore score{};
};
double recipe_cost(const std::string &recipe) {
    std::istringstream input(recipe);
    std::vector<double> values;
    std::string token;
    double cost = 0;
    while (input >> token) {
        values.push_back(std::stod(token));
        if (token.find('.') == std::string::npos)
            while (token.size() > 1 && token.back() == '0')
                token.pop_back();
        cost += 2 + token.size();
    }
    if (values.size() == 4)
        cost += (255 - *std::max_element(values.begin(), values.begin() + 3)) / 255;
    return cost;
}
std::vector<RecipeCandidate> rounded_recipes(const Eigen::RowVector3d &values,
                                             const std::array<Interval, 3> &plateaus, int decimals) {
    std::map<std::string, RecipeCandidate> unique;
    auto add = [&](std::vector<double> numbers) {
        std::string text;
        for (double n : numbers) {
            if (!std::isfinite(n) || n < 0)
                return;
            auto digits = number(n, 0);
            if (!text.empty())
                text += ' ';
            text += digits;
        }
        if (numbers.size() == 4) {
            double peak = *std::max_element(numbers.begin(), numbers.begin() + 3);
            if (peak < 128 || peak > 255)
                return;
        }
        auto decoded = recipe_values(text);
        if (decoded[0] == decoded[1] && decoded[1] == decoded[2]) {
            text = number(decoded[0], decimals);
            decoded = recipe_values(text);
        }
        if (decoded.maxCoeff() <= 1)
            return;
        double distance = 0;
        for (int c = 0; c < 3; ++c) {
            double radius = std::max(.25, std::abs(values[c]) * .01);
            if (std::abs(decoded[c] - values[c]) > radius)
                return;
            double outside = std::max({plateaus[c].lo - decoded[c], decoded[c] - plateaus[c].hi, 0.0});
            double width = std::max({plateaus[c].hi - plateaus[c].lo, std::abs(values[c]) * 1e-5, .001});
            distance += std::pow(outside / width, 2) + .001 * std::pow((decoded[c] - values[c]) / radius, 2);
        }
        unique.emplace(text, RecipeCandidate{text, decoded, recipe_cost(text), distance});
    };
    const double units[] = {1, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 25000, 50000, 100000};
    for (double step : units) {
        add({std::round(values.mean() / step) * step});
        add({std::round(values[0] / step) * step, std::round(values[1] / step) * step,
             std::round(values[2] / step) * step});
    }
    // Enumerate a generic authored-color prior; no texture names or reference
    // RAD values participate. Prefer the brighter of equivalent RGB aliases.
    for (int peak_color = 128; peak_color <= 255; ++peak_color) {
        double estimate = values.maxCoeff() * 255 / peak_color;
        for (double unit : units) {
            double brightness = std::round(estimate / unit) * unit;
            if (brightness <= 0)
                continue;
            for (int mask = 0; mask < 8; ++mask) {
                std::vector<double> numbers(4);
                for (int c = 0; c < 3; ++c) {
                    double color = values[c] * 255 / brightness;
                    numbers[c] = mask & (1 << c) ? std::ceil(color) : std::floor(color);
                }
                numbers[3] = brightness;
                add(std::move(numbers));
            }
        }
    }
    std::vector<RecipeCandidate> result;
    for (auto &[key, candidate] : unique)
        result.push_back(std::move(candidate));
    std::sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
        return a.distance != b.distance ? a.distance < b.distance : a.cost < b.cost;
    });
    // Keep both evidence-near and simple alternatives before the more expensive
    // whole-lightmap prediction. Actual bakes decide which may be accepted.
    if (result.size() > 48) {
        std::partial_sort(result.begin() + 40, result.begin() + 48, result.end(),
                          [](const auto &a, const auto &b) {
                              return a.cost != b.cost ? a.cost < b.cost : a.distance < b.distance;
                          });
        result.resize(48);
    }
    return result;
}
void score_recipe_sample(const BSP &bsp, const ByteEncoder &encoder, int i, const Eigen::RowVector3d &raw,
                         ByteScore &result) {
    auto linear = encoder.linear(raw, bsp.floor[i]);
    for (int c = 0; c < 3; ++c) {
        int target = int(bsp.target(i, c));
        bool exact = target >= encoder.minimum &&
                     (target == encoder.minimum || linear[c] >= encoder.cut[c][target]) &&
                     linear[c] < encoder.cut[c][target + 1];
        result.exact += exact;
        if (!exact)
            result.absolute += std::abs(encoder.byte(linear[c], c) - target);
    }
}
struct RecipeSamples {
    std::vector<int> affected;
    ByteScore fixed;
};
RecipeSamples recipe_samples(const BSP &bsp, const ByteEncoder &encoder, const Fit &fit,
                             const LinearModel &model, int j) {
    RecipeSamples result;
    for (int i = 0; i < bsp.target.rows(); ++i) {
        if (bsp.styles[i] != 0)
            continue;
        // Only exactly zero influence can be shared between candidates. Keep
        // all RGB channels of affected samples because clipping couples them.
        if (model.derivative[0](i, j) != 0 || model.derivative[1](i, j) != 0 ||
            model.derivative[2](i, j) != 0)
            result.affected.push_back(i);
        else
            score_recipe_sample(bsp, encoder, i, fit.probe->raw.row(i), result.fixed);
    }
    return result;
}
ByteScore recipe_prediction(const BSP &bsp, const ByteEncoder &encoder, const Fit &fit,
                            const LinearModel &model, int j, const Eigen::RowVector3d &values,
                            const RecipeSamples *samples = nullptr) {
    ByteScore result = samples ? samples->fixed : ByteScore{};
    auto delta = (values - fit.values.row(j)).eval();
    auto evaluate = [&](int i) {
        Eigen::RowVector3d raw = fit.probe->raw.row(i);
        for (int c = 0; c < 3; ++c)
            raw[c] += model.derivative[c](i, j) * delta[c];
        score_recipe_sample(bsp, encoder, i, raw, result);
    };
    if (samples) {
        for (int i : samples->affected)
            evaluate(i);
    } else {
        for (int i = 0; i < bsp.target.rows(); ++i)
            if (bsp.styles[i] == 0)
                evaluate(i);
    }
    return result;
}
// Rounded authored-recipe candidates for texture j, ranked by the verified
// linear model at fit. Returns up to three alternatives to the current recipe.
std::vector<std::pair<std::string, double>> snap_candidates(const BSP &bsp, const ByteEncoder &encoder,
                                                            const Fit &fit, const LinearModel &model, int j,
                                                            const Options &options, Engine &engine) {
    std::array<Interval, 3> ranges;
    for (int c = 0; c < 3; ++c) {
        auto bounds = coordinate_bounds(bsp, fit, fit.values, j, c);
        auto p = parameter_plateau(bsp, encoder, fit.probe->raw, model.derivative[c].col(j), c, bounds);
        ranges[c] = {fit.values(j, c) + p.lo, fit.values(j, c) + p.hi};
    }
    auto candidates = rounded_recipes(fit.values.row(j), ranges, options.decimals);
    if (engine.skip_lows())
        std::erase_if(candidates, [](const auto &candidate) {
            return candidate.values.maxCoeff() < low_emission_cutoff;
        });
    if (bsp.gpu_math && !candidates.empty()) {
        RGB values(candidates.size(), 3);
        for (size_t k = 0; k < candidates.size(); ++k) values.row(k) = candidates[k].values;
        const double *columns[]{model.derivative[0].col(j).data(), model.derivative[1].col(j).data(),
                                model.derivative[2].col(j).data()};
        auto flags = recovery_sample_flags(bsp);
        auto scores = lm::gpu_recovery_recipes(bsp.gpu_math->socket, lm::checked_cast<unsigned>(bsp.target.rows()),
            lm::checked_cast<unsigned>(candidates.size()), fit.probe->raw.data(), columns, values.data(),
            fit.values.data() + size_t(j) * 3, bsp.floor.data(), bsp.target.data(), flags.data(), encoder.gpu_config());
        for (size_t k = 0; k < candidates.size(); ++k) candidates[k].score = {scores[k].exact, scores[k].absolute};
        bsp.gpu_math->record(LM_RECOVERY_RECIPES);
    } else {
        const auto samples = recipe_samples(bsp, encoder, fit, model, j);
        engine.parallel(candidates.size(), [&](size_t k) {
            candidates[k].score = recipe_prediction(bsp, encoder, fit, model, j, candidates[k].values, &samples);
        });
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
        if (a.score.exact != b.score.exact)
            return a.score.exact > b.score.exact;
        if (a.score.absolute != b.score.absolute)
            return a.score.absolute < b.score.absolute;
        if (a.cost != b.cost)
            return a.cost < b.cost;
        return a.distance < b.distance;
    });
    std::vector<std::pair<std::string, double>> result;
    for (const auto &candidate : candidates) {
        if (candidate.recipe == fit.recipes[j])
            continue;
        result.emplace_back(candidate.recipe, candidate.cost);
        if (result.size() == 3)
            break;
    }
    return result;
}
// The best baked alternative for texture j that the byte-accuracy rules accept
// against fit, or -1. Equal accuracy is accepted only for a simpler recipe.
int snap_choice(const BSP &bsp, const Fit &fit, int j, const std::vector<Fit> &probes,
                const std::vector<double> &costs) {
    int best = -1;
    std::optional<LMRecoveryQuality> current_metrics;
    if (bsp.gpu_math) current_metrics = recovery_quality(bsp, *fit.probe);
    const auto unchanged = current_metrics
        ? ByteScore{current_metrics->style0_exact_count, current_metrics->style0_absolute} : style0_score(bsp, *fit.probe);
    std::vector<ByteScore> scores(probes.size());
    const double unchanged_cost = recipe_cost(fit.recipes[j]);
    for (size_t k = 0; k < probes.size(); ++k) {
        if (!probes[k].probe->complete) continue;
        std::optional<LMRecoveryQuality> candidate_metrics;
        if (bsp.gpu_math) candidate_metrics = recovery_quality(bsp, *probes[k].probe, fit.probe.get());
        if (!accuracy_accept(bsp, *probes[k].probe, *fit.probe, true,
            candidate_metrics ? &*candidate_metrics : nullptr, current_metrics ? &*current_metrics : nullptr))
            continue;
        auto a = scores[k] = candidate_metrics
            ? ByteScore{candidate_metrics->style0_exact_count, candidate_metrics->style0_absolute} : style0_score(bsp, *probes[k].probe);
        if (a.exact == unchanged.exact && a.absolute == unchanged.absolute && costs[k] >= unchanged_cost)
            continue;
        auto b = best < 0 ? ByteScore{} : scores[best];
        if (best < 0 || a.exact > b.exact ||
            (a.exact == b.exact &&
             (a.absolute < b.absolute || (a.absolute == b.absolute && costs[k] < costs[best]))))
            best = lm::checked_cast<int>(k);
    }
    return best;
}
// Round every texture against the same verified fit in one parallel wave of
// bakes, then verify all accepted roundings together with one more bake.
// Interacting roundings fall back to one-at-a-time verification.
Fit snap_refine(const BSP &bsp, Fit fit, Engine &engine, const Options &options, Profile &profile,
                LinearModel &model, AccuracyReport &report) {
    Timer timer(profile, "authored_rounding");
    ByteEncoder encoder(bsp, engine.workers);
    if (!encoder.supported || !fit.values.rows())
        return fit;
    check_cancelled();
    if (!model.matches(fit))
        update_model(bsp, fit, engine, profile, model, options.batched);
    const int textures = lm::checked_cast<int>(fit.values.rows());
    std::vector<std::vector<Fit>> probes(textures);
    std::vector<std::vector<double>> costs(textures);
    std::vector<std::pair<int, int>> tasks;
    for (int j = 0; j < textures; ++j) {
        for (auto &[recipe, cost] : snap_candidates(bsp, encoder, fit, model, j, options, engine)) {
            Fit next = fit;
            next.recipes[j] = recipe;
            tasks.emplace_back(j, lm::checked_cast<int>(probes[j].size()));
            probes[j].push_back(std::move(next));
            costs[j].push_back(cost);
        }
    }
    engine.parallel(tasks.size(), [&](size_t t) {
        auto [j, k] = tasks[t];
        probes[j][k] = formatted_fit(std::move(probes[j][k]), options.decimals, engine);
    });
    report.snap_bakes += tasks.size();
    std::vector<int> winners, choice(textures, -1);
    for (int j = 0; j < textures; ++j)
        if ((choice[j] = snap_choice(bsp, fit, j, probes[j], costs[j])) >= 0) winners.push_back(j);
    if (winners.empty())
        return fit;
    // Rank individual results: more exact bytes, then less absolute error.
    std::vector<ByteScore> gains(textures);
    for (int j : winners) gains[j] = style0_score(bsp, *probes[j][choice[j]].probe);
    auto better = [](const ByteScore &a, const ByteScore &b) {
        return a.exact != b.exact ? a.exact > b.exact : a.absolute < b.absolute;
    };
    std::stable_sort(winners.begin(), winners.end(), [&](int a, int b) { return better(gains[a], gains[b]); });
    if (winners.size() > 1) {
        Fit combined = fit;
        for (int j : winners) combined.recipes[j] = probes[j][choice[j]].recipes[j];
        combined = formatted_fit(std::move(combined), options.decimals, engine);
        ++report.snap_bakes;
        // Keep the combination only when it is acceptable against the current
        // fit and at least as accurate as the best single rounding.
        if (combined.probe->complete && accuracy_accept(bsp, *combined.probe, *fit.probe, true) &&
            !better(gains[winners.front()], style0_score(bsp, *combined.probe))) {
            report.snapped += lm::checked_cast<int>(winners.size());
            return combined;
        }
    }
    // Apply the largest verified improvement first, then re-verify the rest.
    fit = std::move(probes[winners.front()][choice[winners.front()]]);
    ++report.snapped;
    for (size_t i = 1; i < winners.size(); ++i) {
        check_cancelled();
        const int j = winners[i];
        std::vector<Fit> next{fit};
        next.front().recipes[j] = probes[j][choice[j]].recipes[j];
        next.front() = formatted_fit(std::move(next.front()), options.decimals, engine);
        ++report.snap_bakes;
        if (snap_choice(bsp, fit, j, next, {costs[j][choice[j]]}) == 0) {
            fit = std::move(next.front());
            ++report.snapped;
        }
    }
    return fit;
}
Fit refine_accuracy(const BSP &bsp, Fit fit, Engine &engine, const Options &options, Profile &profile,
                    LinearModel &model, AccuracyReport &report) {
    Timer timer(profile, "accuracy_refinement");
    fit = formatted_fit(std::move(fit), options.decimals, engine);
    report.before = report.consensus = report.after = quality(bsp, *fit.probe);
    if (fit.names.empty())
        return fit;
    fit = consensus_refine(bsp, std::move(fit), engine, options, profile, model, report);
    report.consensus = quality(bsp, *fit.probe);
    fit = snap_refine(bsp, std::move(fit), engine, options, profile, model, report);
    report.after = quality(bsp, *fit.probe);
    if (!options.profile.empty()) measure_plateaus(bsp, fit, model, report, engine.workers);
    return fit;
}
std::string quoted(const std::string &text) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\')
            out << '\\' << c;
        else if (c < 32)
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        else
            out << c;
    }
    out << '"';
    return out.str();
}
struct Selection {
    Fingerprint fingerprint;
    std::string compiler, method;
    double elapsed = 0;
    bool automatic = false;
};
Selection select_compiler(const BSP &bsp, const Options &options, Profile &profile) {
    Timer timer(profile, "compiler_selection");
    const auto start = Clock::now();
    Selection result;
    result.automatic = options.compiler == "auto";
    if (result.automatic) {
        result.fingerprint = fingerprint(bsp);
        result.compiler = result.fingerprint.selected;
        result.method = result.fingerprint.fallback ? "qrad_fallback" : "bsp_fingerprint";
    } else {
        result.compiler = options.compiler;
        result.method = "forced";
    }
    result.elapsed = seconds(start);
    if (options.verbose) {
        for (const auto &evidence : result.fingerprint.evidence) profile.note(evidence);
        profile.note("Selected " + upper(result.compiler) + " (" + result.method + ")");
    }
    return result;
}
std::string profile_json(const Profile &profile, const Options &options, const Engine &engine, const BSP &bsp,
                         const Quality &result, const Probe &validation, const Selection &selection,
                         const AccuracyReport &accuracy, const SettingsReport &settings,
                         const NativeSettingsReport &native_settings = {}) {
    std::ostringstream out;
    out << std::setprecision(10);
    out << "{\n  \"schema\": 3,\n  \"source\": " << quoted(options.bsp.string())
        << ",\n  \"source_sha256\": " << quoted(bsp.digest)
        << ",\n  \"compiler\": " << quoted(engine.compiler())
        << ",\n  \"recovery_method\": \"automatic\""
        << ",\n  \"preserve_original_styles\": " << (options.preserve_styles && engine.compiler() == "qrad" ? "true" : "false")
        << ",\n  \"refinement_passes\": " << options.passes
        << ",\n  \"skip_lows\": " << (options.skip_lows ? "true" : "false")
        << ",\n  \"minimum_emission\": " << (options.skip_lows ? low_emission_cutoff : 0)
        << ",\n  \"compiler_selection\": {\"automatic\": " << (selection.automatic ? "true" : "false")
        << ", \"method\": " << quoted(selection.method)
        << ", \"identity_proven\": false, \"probes\": 0, \"seconds\": " << selection.elapsed
        << ", \"confidence\": " << quoted(selection.automatic ? selection.fingerprint.confidence : "forced")
        << ", \"fallback\": " << (selection.automatic && selection.fingerprint.fallback ? "true" : "false")
        << ", \"reason\": " << quoted(selection.automatic ? selection.fingerprint.reason : "user_override")
        << ", \"evidence\": [";
    for (size_t i = 0; i < selection.fingerprint.evidence.size(); ++i)
        out << (i ? ", " : "") << quoted(selection.fingerprint.evidence[i]);
    out << "], \"conflicting_evidence\": " << (selection.fingerprint.conflicting ? "true" : "false")
        << ", \"preferred\": [";
    for (size_t i = 0; i < selection.fingerprint.preferred.size(); ++i)
        out << (i ? ", " : "") << quoted(selection.fingerprint.preferred[i]);
    out << "], \"unsupported_hints\": [";
    for (size_t i = 0; i < selection.fingerprint.unsupported.size(); ++i)
        out << (i ? ", " : "") << quoted(selection.fingerprint.unsupported[i]);
    out << "], \"matches\": [";
    for (size_t i = 0; i < selection.fingerprint.matches.size(); ++i)
        out << (i ? ", " : "") << quoted(selection.fingerprint.matches[i]);
    out << "], \"signatures\": [";
    for (size_t i = 0; i < selection.fingerprint.signatures.size(); ++i)
        out << (i ? ", " : "") << quoted(selection.fingerprint.signatures[i]);
    out << "]},\n  \"encoding\": {\"scale\": [";
    for (int c = 0; c < 3; ++c)
        out << (c ? ", " : "") << bsp.encoding.scale[c];
    out << "], \"gamma\": [";
    for (int c = 0; c < 3; ++c)
        out << (c ? ", " : "") << bsp.encoding.gamma[c];
    out << "], \"preclip\": " << bsp.encoding.preclip << ", \"postclip\": " << bsp.encoding.postclip
        << ", \"rounding\": " << bsp.encoding.rounding
        << ", \"bounces\": " << (options.bounces >= 0 ? options.bounces
                               : engine.compiler() == "zhlt" && engine.native_settings().bounce >= 0
                                   ? engine.native_settings().bounce : int(bsp.encoding.bounces)) << '}'
        << ",\n  \"backend\": " << quoted(engine.backend())
        << ",\n  \"validation_backend\": " << quoted(lower(engine.backend_label()) + "_uncached")
        << ",\n  \"cpu_avx2_available\": "
        << (lm::cpu_avx2_available() ? "true" : "false")
        << ",\n  \"cpu_avx2_calls\": " << profile.compiler.cpu_avx2_calls
        << ",\n  \"cpu_avx2_patches\": " << profile.compiler.cpu_avx2_patches
        << ",\n  \"prep_parallel_passes\": " << profile.compiler.prep_parallel_passes
        << ",\n  \"prep_max_threads\": " << profile.compiler.prep_max_threads
        << ",\n  \"visibility_reused_rays\": " << profile.compiler.visibility_reused_rays
        << ",\n  \"visibility_new_rays\": " << profile.compiler.visibility_new_rays
        << ",\n  \"visibility_cache_hits\": " << profile.compiler.visibility_cache_hits
        << ",\n  \"workers\": " << engine.workers
        << ",\n  \"wall_seconds\": " << seconds(profile.start) << ",\n  \"stages_seconds\": {";
    bool first = true;
    for (const auto &[name, time] : profile.stages) {
        if (!first)
            out << ',';
        first = false;
        out << "\n    " << quoted(name) << ": " << time;
    }
    out << "\n  },\n  \"compiler_seconds_sum\": {";
    const char *phases[] = {"bsp_read_parse", "geometry",          "direct_lighting", "transfers",
                            "radiosity",      "lightmap_encoding", "bsp_write"};
    for (int i = 0; i < LM_PHASE_COUNT; ++i)
        out << (i ? "," : "") << "\n    " << quoted(phases[i]) << ": " << profile.compiler.seconds[i];
    out << "\n  },\n  \"compiler_cpu_seconds_sum\": {";
    for (int i = 0; i < LM_PHASE_COUNT; ++i)
        out << (i ? "," : "") << "\n    " << quoted(phases[i]) << ": " << profile.compiler.cpu_seconds[i];
    out << "\n  },\n  \"probes\": " << profile.probes
        << ",\n  \"lighting_cache\": " << (options.cache ? "true" : "false")
        << ",\n  \"cache_scope\": " << quoted(options.cache ? "current_recovery_only" : "disabled")
        << ",\n  \"duplicate_probes_reused\": " << profile.probe_cache_hits
        << ",\n  \"derivative_probes\": " << profile.derivative_probes
        << ",\n  \"frozen_derivatives\": " << (options.frozen_derivatives ? "true" : "false")
        << ",\n  \"qrad_smooth\": " << options.qrad_smooth;
    if (engine.compiler() == "qrad") {
        out << ",\n  \"qrad_settings\": {\"searched\": " << (settings.enabled ? "true" : "false")
            << ", \"initial\": " << quoted(settings.enabled ? settings.initial.text() : engine.qrad_settings().text())
            << ", \"selected\": " << quoted(engine.qrad_settings().text())
            << ", \"qrad_options\": " << quoted(engine.qrad_settings().options())
            << ", \"gamma_estimate\": " << (std::isfinite(settings.gamma_estimate) ? std::to_string(settings.gamma_estimate) : "null")
            << ", \"gamma_pairs\": " << settings.gamma_pairs
            << ", \"bounce_agreement\": " << (std::isfinite(settings.bounce_agreement) ? std::to_string(settings.bounce_agreement) : "null")
            << ", \"refits\": " << settings.refits << ", \"trials\": [";
        for (size_t i = 0; i < settings.trials.size(); ++i) {
            const auto &trial = settings.trials[i];
            out << (i ? "," : "") << "\n    {\"stage\": " << quoted(trial.stage)
                << ", \"settings\": " << quoted(trial.settings.text())
                << ", \"complete\": " << (trial.complete ? "true" : "false")
                << ", \"patches\": " << trial.patches << ", \"mae\": " << trial.measured.mae
                << ", \"exact_fraction\": " << trial.measured.exact
                << ", \"within_two_fraction\": " << trial.measured.within2
                << ", \"error\": " << quoted(trial.error) << '}';
        }
        out << "]}";
    }
    if (engine.compiler() == "zhlt") {
        out << ",\n  \"zhlt_settings\": {\"searched\": " << (native_settings.enabled ? "true" : "false")
            << ", \"initial\": " << quoted(native_settings.enabled ? native_settings.initial.text() : engine.native_settings().text())
            << ", \"selected\": " << quoted(engine.native_settings().text())
            << ", \"zhlt_options\": " << quoted(engine.native_settings().options())
            << ", \"samples\": " << native_settings.samples << ", \"glowing_textures\": " << native_settings.glowing.size()
            << ", \"gamma_estimate\": " << (std::isfinite(native_settings.gamma_estimate) ? std::to_string(native_settings.gamma_estimate) : "null")
            << ", \"trials\": [";
        for (size_t i = 0; i < native_settings.trials.size(); ++i) {
            const auto &trial = native_settings.trials[i];
            out << (i ? "," : "") << "\n    {\"stage\": " << quoted(trial.stage)
                << ", \"settings\": " << quoted(trial.settings.text()) << ", \"score\": "
                << (std::isfinite(trial.score) ? std::to_string(trial.score) : "null")
                << ", \"error\": " << quoted(trial.error) << '}';
        }
        out << "]}";
    }
    out
        << ",\n  \"frozen_derivative_builds\": " << profile.frozen_derivative_builds
        << ",\n  \"derivative_batched_columns\": " << profile.derivative_batched_columns
        << ",\n  \"derivative_fallback_columns\": " << profile.derivative_fallback_columns
        << ",\n  \"derivative_frozen_parameters\": " << profile.derivative_frozen_parameters
        << ",\n  \"jacobian_builds\": " << profile.jacobian_builds
        << ",\n  \"jacobian_reuses\": " << profile.jacobian_reuses
        << ",\n  \"threshold_probes\": " << profile.threshold_probes
        << ",\n  \"optimizer_stalls\": " << profile.optimizer_stalls;
    out << ",\n  \"recovery_gpu_calls\": {";
    const char *math_names[]{"difference", "scale", "model_check", "accuracy", "recipe_scores", "consensus", "encoder", "residual", "update"};
    for (unsigned i = 0; i < std::size(math_names); ++i)
        out << (i ? ", " : "") << quoted(math_names[i]) << ": "
            << (profile.gpu_math ? profile.gpu_math->calls[i].load(std::memory_order_relaxed) : 0);
    out << "}"
        << ",\n  \"recovery_consensus_sessions\": "
        << (profile.gpu_math ? profile.gpu_math->consensus_sessions.load(std::memory_order_relaxed) : 0)
        << ",\n  \"recovery_consensus_upload_bytes\": "
        << (profile.gpu_math ? profile.gpu_math->consensus_upload_bytes.load(std::memory_order_relaxed) : 0);
    out << ",\n  \"optimizer_stall_reasons\": {";
    bool first_stall = true;
    for (const auto &[reason, count] : profile.optimizer_stall_reasons) {
        out << (first_stall ? "" : ",") << quoted(reason) << ": " << count;
        first_stall = false;
    }
    out << "}"
        << ",\n  \"geometry_cache_hits\": " << profile.compiler.geometry_hits
        << ",\n  \"transfer_cache_hits\": " << profile.compiler.transfer_hits
        << ",\n  \"transfer_cache_misses\": " << profile.compiler.transfer_misses
        << ",\n  \"direct_cache_hits\": " << profile.compiler.direct_hits
        << ",\n  \"direct_cache_misses\": " << profile.compiler.direct_misses
        << ",\n  \"cache_bytes_read\": " << profile.compiler.cache_read_bytes
        << ",\n  \"cache_bytes_written\": " << profile.compiler.cache_write_bytes
        << ",\n  \"disk_bytes_read\": " << profile.disk_bytes_read
        << ",\n  \"disk_bytes_written\": " << profile.disk_bytes_written
        << ",\n  \"memory_transport_bytes\": " << profile.ipc_bytes
        << ",\n  \"worker_peak_rss_bytes\": " << profile.worker_peak_rss
        << ",\n  \"gpu_scene_uploads\": " << profile.compiler.gpu_scene_uploads
        << ",\n  \"gpu_transfer_uploads\": " << profile.compiler.gpu_transfer_uploads
        << ",\n  \"gpu_transfer_handoffs\": " << profile.compiler.gpu_transfer_handoffs
        << ",\n  \"gpu_transfer_reuses\": " << profile.compiler.gpu_transfer_reuses
        << ",\n  \"cache_verified_bytes\": " << profile.compiler.cache_verified_bytes
        << ",\n  \"gpu_plan_uploads\": " << profile.compiler.gpu_plan_uploads
        << ",\n  \"gpu_calls\": " << profile.compiler.gpu_calls
        << ",\n  \"gpu_ipc_bytes\": " << profile.compiler.gpu_bytes
        << ",\n  \"gpu_service_seconds\": " << profile.compiler.gpu_seconds
        << ",\n  \"native_sampling_seconds\": " << profile.compiler.native_seconds[LM_NATIVE_SAMPLES]
        << ",\n  \"native_sampling_gpu_seconds\": " << profile.compiler.native_gpu_seconds[LM_NATIVE_SAMPLES]
        << ",\n  \"native_direct_evaluation_seconds\": " << profile.compiler.native_seconds[LM_NATIVE_DIRECT]
        << ",\n  \"native_direct_evaluation_gpu_seconds\": " << profile.compiler.native_gpu_seconds[LM_NATIVE_DIRECT]
        << ",\n  \"native_face_processing_seconds\": " << profile.compiler.native_seconds[LM_NATIVE_FACES]
        << ",\n  \"native_face_processing_gpu_seconds\": " << profile.compiler.native_gpu_seconds[LM_NATIVE_FACES]
        << ",\n  \"native_interpolation_seconds\": " << profile.compiler.native_seconds[LM_NATIVE_INTERPOLATION]
        << ",\n  \"native_interpolation_gpu_seconds\": " << profile.compiler.native_gpu_seconds[LM_NATIVE_INTERPOLATION]
        << ",\n  \"native_bounce_seconds\": " << profile.compiler.native_seconds[LM_NATIVE_BOUNCES]
        << ",\n  \"native_bounce_gpu_seconds\": " << profile.compiler.native_gpu_seconds[LM_NATIVE_BOUNCES]
        << ",\n  \"gpu_direct_batches\": " << profile.compiler.gpu_direct_calls
        << ",\n  \"gpu_direct_queries\": " << profile.compiler.gpu_direct_queries
        << ",\n  \"gpu_direct_faces\": " << profile.compiler.gpu_direct_faces
        << ",\n  \"gpu_batch_capacity\": " << profile.compiler.gpu_batch_capacity
        << ",\n  \"gpu_connection_wait_seconds\": " << double(profile.compiler.gpu_connection_wait_ns) / 1e9
        << ",\n  \"gpu_direct_pairs\": " << profile.compiler.gpu_direct_pairs
        << ",\n  \"gpu_direct_cache_hits\": " << profile.compiler.gpu_direct_cache_hits
        << ",\n  \"gpu_direct_cached_pairs\": " << profile.compiler.gpu_direct_cached_pairs
        << ",\n  \"derivative_certified_columns\": " << profile.derivative_certified_columns
        << ",\n  \"derivative_forward_columns\": " << profile.derivative_forward_columns
        << ",\n  \"derivative_forward_fallbacks\": " << profile.derivative_forward_fallbacks
        << ",\n  \"local_basis_columns\": " << profile.local_basis_columns
        << ",\n  \"packed_basis_columns\": " << profile.packed_basis_columns
        << ",\n  \"packed_basis_bakes\": " << profile.packed_basis_bakes
        << ",\n  \"packed_basis_fallbacks\": " << profile.packed_basis_fallbacks
        << ",\n  \"local_emission_replays\": " << profile.local_emission_replays
        << ",\n  \"local_emission_samples\": " << profile.local_emission_samples
        << ",\n  \"fitting_gpu_evaluations\": " << profile.gpu_fit_evaluations
        << ",\n  \"fitting_gpu_checkpoints\": " << profile.gpu_fit_checkpoints
        << ",\n  \"fitting_gpu_solver_runs\": " << profile.gpu_solver_runs
        << ",\n  \"fitting_gpu_initializer_runs\": " << profile.gpu_initializer_runs
        << ",\n  \"cpu_engine_isa\": \"" << lm::cpu_engine_isa() << '"'
        << ",\n  \"fitting_gpu_upload_bytes\": " << profile.gpu_fit_upload_bytes
        << ",\n  \"fitting_gpu_seconds\": " << profile.gpu_fit_seconds
        << ",\n  \"objective_rows_reused\": " << profile.objective_rows_reused
        << ",\n  \"objective_rows_evaluated\": " << profile.objective_rows_evaluated
        << ",\n  \"objective_gamma_reused\": " << profile.objective_gamma_reused
        << ",\n  \"objective_gamma_evaluated\": " << profile.objective_gamma_evaluated
        << ",\n  \"gpu_direct_cpu_fallbacks\": " << profile.compiler.gpu_direct_uncertain
        << ",\n  \"direct_cache_overflows\": " << profile.compiler.direct_overflows
        << ",\n  \"cache_producer_contentions\": " << profile.compiler.cache_lock_contentions
        << ",\n  \"gpu_trace_batches\": " << profile.compiler.gpu_trace_calls
        << ",\n  \"gpu_trace_rays\": " << profile.compiler.gpu_trace_rays
        << ",\n  \"gpu_trace_cpu_fallbacks\": " << profile.compiler.gpu_trace_uncertain
        << ",\n  \"interpolation_cache_hits\": " << profile.compiler.indirect_hits
        << ",\n  \"interpolation_cache_misses\": " << profile.compiler.indirect_misses
        << ",\n  \"gpu_interpolation_batches\": " << profile.compiler.gpu_indirect_calls
        << ",\n  \"gpu_sample_filter_batches\": " << profile.compiler.gpu_filter_calls
        << ",\n  \"gpu_sample_filter_samples\": " << profile.compiler.gpu_filter_samples
        << ",\n  \"gpu_patch_feedback_batches\": " << profile.compiler.gpu_feedback_calls
        << ",\n  \"gpu_patch_feedback_patches\": " << profile.compiler.gpu_feedback_patches
        << ",\n  \"gpu_face_finish_batches\": " << profile.compiler.gpu_face_finish_calls
        << ",\n  \"gpu_face_finish_patches\": " << profile.compiler.gpu_face_finish_patches
        << ",\n  \"gpu_sample_composition_batches\": " << profile.compiler.gpu_compose_calls
        << ",\n  \"gpu_sample_composition_rows\": " << profile.compiler.gpu_compose_rows
        << ",\n  \"gpu_sample_preparation_batches\": " << profile.compiler.gpu_sample_prep_calls
        << ",\n  \"gpu_sample_preparation_faces\": " << profile.compiler.gpu_sample_prep_faces
        << ",\n  \"gpu_cache_coordinate_batches\": " << profile.compiler.gpu_cache_coordinate_calls
        << ",\n  \"gpu_cache_coordinate_points\": " << profile.compiler.gpu_cache_coordinate_points
        << ",\n  \"gpu_smoothing_batches\": " << profile.compiler.gpu_smoothing_calls
        << ",\n  \"gpu_smoothing_edges\": " << profile.compiler.gpu_smoothing_edges
        << ",\n  \"gpu_lighting_normal_batches\": " << profile.compiler.gpu_normal_calls
        << ",\n  \"gpu_lighting_normal_points\": " << profile.compiler.gpu_normal_points
        << ",\n  \"gpu_lightmap_layout_batches\": " << profile.compiler.gpu_layout_calls
        << ",\n  \"gpu_lightmap_layout_faces\": " << profile.compiler.gpu_layout_faces
        << ",\n  \"gpu_pvs_preparation_batches\": " << profile.compiler.gpu_pvs_setup_calls
        << ",\n  \"gpu_bsp_leaf_batches\": " << profile.compiler.gpu_leaf_calls
        << ",\n  \"gpu_bsp_leaf_points\": " << profile.compiler.gpu_leaf_points
        << ",\n  \"gpu_triangulation_builds\": " << profile.compiler.gpu_triangulation_calls
        << ",\n  \"gpu_triangulation_patches\": " << profile.compiler.gpu_triangulation_patches
        << ",\n  \"gpu_patch_geometry_batches\": " << profile.compiler.gpu_patch_geometry_calls
        << ",\n  \"gpu_patch_geometry_patches\": " << profile.compiler.gpu_patch_geometry_patches
        << ",\n  \"gpu_position_map_batches\": " << profile.compiler.gpu_position_map_calls
        << ",\n  \"gpu_position_map_points\": " << profile.compiler.gpu_position_map_points
        << ",\n  \"gpu_fragment_batches\": " << profile.compiler.gpu_fragment_calls
        << ",\n  \"gpu_fragment_samples\": " << profile.compiler.gpu_fragment_samples
        << ",\n  \"gpu_interpolation_samples\": " << profile.compiler.gpu_indirect_samples
        << ",\n  \"gpu_encoding_calls\": " << profile.compiler.gpu_encode_calls
        << ",\n  \"gpu_encoding_samples\": " << profile.compiler.gpu_encode_samples
        << ",\n  \"gpu_bounce_runs\": " << profile.compiler.gpu_bounce_runs
        << ",\n  \"gpu_transfer_builds\": " << profile.compiler.gpu_transfer_builds
        << ",\n  \"gpu_interpolation_cpu_fallbacks\": " << profile.compiler.gpu_indirect_uncertain
        << ",\n  \"validation\": {\"mae\": " << result.mae << ", \"rmse\": " << result.rmse
        << ", \"exact_fraction\": " << result.exact << ", \"within_two_fraction\": " << result.within2
        << ", \"style0_exact_fraction\": " << result.style0_exact << ", \"style0_mae\": " << result.style0_mae
        << "},\n  \"accuracy_refinement\": {\"status\": " << quoted(accuracy.status)
        << ", \"consensus_enabled\": true, \"rounding_enabled\": true"
        << ", \"moves\": " << accuracy.moves << ", \"sweeps\": " << accuracy.sweeps
        << ", \"consensus_bakes\": " << accuracy.consensus_bakes
        << ", \"rounding_bakes\": " << accuracy.snap_bakes << ", \"rounded_textures\": " << accuracy.snapped;
    const std::pair<const char *, const Quality *> steps[] = {{"before", &accuracy.before},
                                                              {"after_consensus", &accuracy.consensus},
                                                              {"after_rounding", &accuracy.after}};
    for (auto [name, measured] : steps)
        out << ", " << quoted(name) << ": {\"exact_fraction\": " << measured->exact
            << ", \"mae\": " << measured->mae << ", \"style0_exact_fraction\": " << measured->style0_exact
            << ", \"style0_mae\": " << measured->style0_mae << '}';
    out << ", \"consensus_attempts\": [";
    for (size_t i = 0; i < accuracy.attempts.size(); ++i) {
        const auto &attempt = accuracy.attempts[i];
        out << (i ? ", " : "") << "{\"accepted\": " << (attempt.accepted ? "true" : "false")
            << ", \"structure_changed\": " << (attempt.structure_changed ? "true" : "false")
            << ", \"style0_exact_fraction\": " << attempt.measured.style0_exact
            << ", \"mae\": " << attempt.measured.mae << ", \"rmse\": " << attempt.measured.rmse
            << ", \"largest_error_increase\": " << attempt.largest_error_increase << '}';
    }
    out << ']';
    out << ", \"range_interpretation\": \"Local maximum-consensus intervals in effective RGB; other "
           "parameters held fixed. "
           "Search-bounded, approximate and conditional on this compiler model; not confidence intervals.\", "
           "\"ranges\": [";
    for (size_t i = 0; i < accuracy.ranges.size(); ++i) {
        const auto &range = accuracy.ranges[i];
        out << (i ? "," : "") << "\n    {\"texture\": " << quoted(upper(range.name))
            << ", \"channel\": " << range.channel << ", \"low\": " << range.lo << ", \"high\": " << range.hi
            << ", \"support\": " << range.support << ", \"varying_votes\": " << range.votes
            << ", \"search_limited\": " << (range.limited ? "true" : "false") << '}';
    }
    out << "]},\n  \"largest_face_residuals\": [";
    struct Residual {
        size_t count = 0;
        double absolute = 0, squared = 0, maximum = 0;
    };
    std::vector<Residual> residuals(bsp.faces.size());
    for (int i = 0; i < bsp.target.rows(); ++i)
        for (int c = 0; c < 3; ++c) {
            double error = std::abs(validation.bytes(i, c) - bsp.target(i, c));
            auto &face = residuals[bsp.face_ids[i]];
            ++face.count;
            face.absolute += error;
            face.squared += error * error;
            face.maximum = std::max(face.maximum, error);
        }
    std::vector<size_t> order(residuals.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return residuals[a].absolute > residuals[b].absolute; });
    for (size_t i = 0; i < std::min(size_t(20), order.size()); ++i) {
        size_t fid = order[i];
        const auto &face = residuals[fid];
        if (!face.count || !face.absolute)
            break;
        out << (i ? "," : "") << "\n    {\"face\": " << fid
            << ", \"texture\": " << quoted(upper(bsp.faces[fid].texture)) << ", \"channels\": " << face.count
            << ", \"mae\": " << face.absolute / face.count
            << ", \"rmse\": " << std::sqrt(face.squared / face.count)
            << ", \"maximum_error\": " << face.maximum << '}';
    }
    out << "\n  ]\n}\n";
    return out.str();
}
void recover(Options options) {
    options.preserve_styles = true;
    Profile profile;
    lm::Progress progress(options.verbose);
    profile.progress = &progress;
    profile.status("Reading " + options.bsp.filename().string());
    Bytes bytes;
    {
        Timer timer(profile, "input_io");
        bytes = read_file(options.bsp);
        profile.disk_bytes_read += bytes.size();
    }
    auto start = Clock::now();
    BSP bsp(std::move(bytes));
    profile.add("bsp_parse", seconds(start));
    auto selection = select_compiler(bsp, options, profile);
    TempDir temporary;
    auto compiler_options = options;
    compiler_options.compiler = selection.compiler;
    profile.status("Starting " + upper(selection.compiler));
    Engine engine(bsp, compiler_options, profile, temporary.path);
    profile.status("Bruting " + options.bsp.stem().string() + " with " + upper(engine.compiler()) + " - " +
                   engine.backend_label() + ", " + std::to_string(engine.workers) + " threads");
    const bool match_settings =
        engine.compiler() == "qrad" && options.settings_search && !options.explicit_qrad_settings();
    if (match_settings) {
        // The seed recipe only ranks candidate settings. A coarse patch layout
        // is several times cheaper to build than -extra/-chop 64 and ranks
        // them the same way; the final bootstrap uses the selected layout.
        auto seed = engine.qrad_settings();
        seed.extra = false;
        seed.chop = seed.maxchop = 128;
        seed.scale = 1;
        engine.set_qrad_settings(seed);
    }
    const bool match_native = engine.compiler() == "zhlt" && options.settings_search &&
                              options.zhlt_settings.empty() && options.native_flags.empty() && options.bounces < 0;
    NativeSettingsReport native_settings;
    if (match_native) {
        profile.status("Bruting " + options.bsp.stem().string() + " with ZHLT - matching ZHLT settings");
        search_native_settings(bsp, engine, profile, native_settings);
    }
    auto initial = bootstrap(bsp, engine, profile, nullptr, !match_settings);
    if (!initial.probe->complete)
        throw std::runtime_error("Face/style layout does not match this compiler: " + initial.probe->layout_error);
    // Select the fitting model first, then avoid spending refinement probes
    // on texture lights the user has asked us to omit.
    auto fit = skip_low_emitters(std::move(initial), engine);
    const auto brute_label = "Bruting " + options.bsp.stem().string() + " with " + upper(engine.compiler()) + " - ";
    auto brute_status = [&](const std::string &stage, int remaining_phases) {
        profile.status(brute_label + stage, remaining_phases, engine.seconds_per_refinement);
    };
    SettingsReport settings;
    if (match_settings) {
        brute_status("matching QRAD settings", options.passes + 4);
        // Channel ratios measure -gamma without trial bakes. c4a1 and c4a2
        // were compiled with -gamma 0.6; a different gamma also changes the
        // recipe, so the seed is refitted under it before any screening.
        // Texture lights fitted under the wrong gamma bias the colour mixture
        // toward it, so each refit measures again until the rounded value holds.
        settings.gamma_estimate = estimate_qrad_gamma(bsp, *fit.probe, settings.gamma_pairs);
        for (int round = 0; round < 3 && std::isfinite(settings.gamma_estimate); ++round) {
            auto seed = engine.qrad_settings();
            const double measured = std::abs(settings.gamma_estimate - .5) > .04
                ? std::clamp(std::round(settings.gamma_estimate * 20) / 20, .2, 2.0) : .5;
            if (measured == seed.gamma) break;
            seed.gamma = measured;
            engine.set_qrad_settings(seed);
            fit = skip_low_emitters(bootstrap(bsp, engine, profile, &fit.names, false), engine);
            ++settings.refits;
            settings.gamma_estimate = estimate_qrad_gamma(bsp, *fit.probe, settings.gamma_pairs);
        }
        fit = search_qrad_settings(bsp, std::move(fit), engine, profile, settings);
        // Refit the texture-light basis under the matched settings, now also
        // discovering weak self-emitting textures. Keep the seed recipe only
        // if it still reproduces the lightmaps better.
        auto refit = bootstrap(bsp, engine, profile, &fit.names, true);
        ++settings.refits;
        const bool use_refit = refit.probe->complete &&
            (fit.names.empty() || quality(bsp, *refit.probe).mae <= quality(bsp, *fit.probe).mae);
        fit = skip_low_emitters(use_refit ? std::move(refit) : std::move(fit), engine);
        settings.trials.push_back({engine.qrad_settings(), quality(bsp, *fit.probe), "refit", "",
                                   fit.probe->patches.size(), true});
    }
    fit = explore_thresholds(bsp, fit, engine, profile);
    LinearModel linear;
    for (int pass = 0; pass < options.passes && !fit.names.empty(); ++pass) {
        // Remaining passes, final refinement, RAD rounding, and uncached validation.
        brute_status("pass " + std::to_string(pass + 1) + '/' + std::to_string(options.passes),
                     options.passes - pass + 3);
        Timer timer(profile, "precision_passes");
        double gain = 0;
        // The first pass refines the screened light scale jointly with the
        // texture lights, in 0.01 steps around it.
        std::vector<double> scales;
        if (pass == 0 && match_settings)
            for (int step = -1; step <= 1; ++step)
                scales.push_back(std::round((engine.qrad_settings().scale + step * .01) * 100) / 100);
        auto next = skip_low_emitters(
            refine_precision(bsp, fit, engine, profile, pass < 2 ? 1.0 : .35, options.batched, &linear, false, &gain,
                             scales.empty() ? nullptr : &scales), engine);
        bool unchanged = next.names == fit.names && (next.values - fit.values).cwiseAbs().maxCoeff() == 0;
        fit = std::move(next);
        // A pass that removes under 2% of the capped training error has
        // converged; further passes were measured to change only noise.
        if (unchanged || gain < .02)
            break;
    }
    if (options.passes && !fit.names.empty()) {
        if (options.verbose)
            profile.note("Refitting all samples and checking casting thresholds");
        brute_status("final refinement", 3);
        fit = skip_low_emitters(
            refine_precision(bsp, fit, engine, profile, .1, options.batched, &linear, true), engine);
        fit = explore_thresholds(bsp, fit, engine, profile);
    }
    AccuracyReport accuracy;
    if (options.verbose)
        profile.note("Refining byte agreement and verified RAD rounding");
    brute_status("rounding RAD values", 2);
    fit = refine_accuracy(bsp, std::move(fit), engine, options, profile, linear, accuracy);
    brute_status(engine.backend_label() + " validation", 1);
    auto text = format_rad_output(format_rad(fit, options.decimals));
    auto accelerated = engine.bake({}, true, false, &text);
    if (!accelerated->complete ||
        (accelerated->raw - fit.probe->raw).cwiseAbs().maxCoeff() != 0 ||
        (accelerated->bytes - fit.probe->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("Final RAD formatting changed the verified lighting");
    std::shared_ptr<Probe> validation;
    {
        Timer timer(profile, "final_validation");
        validation = engine.bake({}, true, false, &text, nullptr, true);
    }
    if (!validation->complete)
        throw std::runtime_error("Final bake does not reproduce the original face/style layout");
    if ((accelerated->raw - validation->raw).cwiseAbs().maxCoeff() != 0 ||
        (accelerated->bytes - validation->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("Lighting differs between cached and uncached validation");
    auto measured = quality(bsp, *validation);
    {
        Timer timer(profile, "source_integrity_io");
        auto current = read_file(options.bsp);
        profile.disk_bytes_read += current.size();
        if (lm::sha256(current.data(), current.size()) != bsp.digest)
            throw std::runtime_error("Input BSP changed during recovery");
    }
    {
        Timer timer(profile, "result_io");
        atomic_write(options.output, text);
        profile.disk_bytes_written += text.size();
    }
    if (!options.profile.empty())
        atomic_write(options.profile, profile_json(profile, options, engine, bsp, measured, *validation, selection,
                                                   accuracy, settings, native_settings));
    progress.finish();
    std::cout << "Bruteforce is done. Took " << elapsed_time(seconds(profile.start)) << '\n';
    if (engine.compiler() == "qrad")
        std::cout << "QRAD settings: " << engine.qrad_settings().options() << '\n';
    if (engine.compiler() == "zhlt")
        std::cout << "ZHLT settings: " << engine.native_settings().options() << '\n';
    std::cout << "Saved file: " << options.output.string() << '\n' << std::flush;
}
// Diagnostic: bake an existing RAD without caches and compare it with the BSP.
void evaluate(Options options) {
    options.preserve_styles = true;
    Profile profile;
    BSP bsp(read_file(options.bsp));
    auto selection = select_compiler(bsp, options, profile);
    TempDir temporary;
    auto compiler_options = options;
    compiler_options.compiler = selection.compiler;
    Engine engine(bsp, compiler_options, profile, temporary.path);
    auto data = read_file(options.evaluate_rad);
    std::string text(data.begin(), data.end());
    auto start = Clock::now();
    auto probe = engine.bake({}, true, false, &text, nullptr, true);
    auto bake_seconds = seconds(start);
    auto q = quality(bsp, *probe);
    std::cout << std::setprecision(10) << "{\"compiler\": " << quoted(engine.compiler());
    if (engine.compiler() == "qrad") std::cout << ", \"qrad_settings\": " << quoted(engine.qrad_settings().options());
    if (engine.compiler() == "zhlt") std::cout << ", \"zhlt_settings\": " << quoted(engine.native_settings().options());
    std::cout << ", \"complete\": " << (probe->complete ? "true" : "false")
              << ", \"layout_error\": " << quoted(probe->layout_error) << ", \"mae\": " << q.mae
              << ", \"rmse\": " << q.rmse << ", \"exact\": " << q.exact << ", \"within2\": " << q.within2
              << ", \"style0_exact\": " << q.style0_exact << ", \"style0_mae\": " << q.style0_mae
              << ", \"bake_seconds\": " << bake_seconds << "}\n";
    if (options.dump_samples.empty()) return;
    std::ofstream out(options.dump_samples, std::ios::binary | std::ios::trunc);
    const uint32_t rows = lm::checked_cast<uint32_t>(bsp.target.rows());
    out.write("RBD1", 4);
    out.write(reinterpret_cast<const char *>(&rows), sizeof rows);
    out.write(reinterpret_cast<const char *>(bsp.face_ids.data()), rows * sizeof(int));
    out.write(reinterpret_cast<const char *>(bsp.styles.data()), rows * sizeof(int));
    for (const RGB *matrix : {&bsp.target, &probe->bytes, &probe->raw, &probe->direct})
        out.write(reinterpret_cast<const char *>(matrix->data()), rows * 3 * sizeof(double));
    out.write(reinterpret_cast<const char *>(bsp.floor.data()), rows * sizeof(double));
    if (!out) throw std::runtime_error("Cannot write sample dump");
}
void numerical_self_test() {
    if (lm::checked_cast<int32_t>(int64_t(std::numeric_limits<int32_t>::min())) !=
            std::numeric_limits<int32_t>::min() ||
        lm::checked_cast<uint32_t>(uint64_t(std::numeric_limits<uint32_t>::max())) !=
            std::numeric_limits<uint32_t>::max() ||
        lm::checked_cast<int>(std::floor(-1.25)) != -2 ||
        lm::checked_cast<unsigned char>(255.0) != 255)
        throw std::runtime_error("Valid numeric boundary conversion failed");
    auto reject_overflow = [](auto convert) {
        try { convert(); }
        catch (const std::overflow_error &) { return; }
        throw std::runtime_error("Out-of-range numeric conversion was accepted");
    };
    reject_overflow([] { lm::checked_cast<uint32_t>(-1); });
    reject_overflow([] { lm::checked_cast<int32_t>(std::numeric_limits<uint64_t>::max()); });
    reject_overflow([] { lm::checked_cast<uint32_t>(uint64_t(std::numeric_limits<uint32_t>::max()) + 1); });
    reject_overflow([] { lm::checked_cast<int32_t>(double(std::numeric_limits<int32_t>::max()) + 1.0); });
    reject_overflow([] { lm::checked_cast<unsigned char>(256.0); });
    reject_overflow([] { lm::checked_cast<int>(std::numeric_limits<double>::infinity()); });
    reject_overflow([] { lm::checked_cast<int>(std::numeric_limits<double>::quiet_NaN()); });
    Matrix a(6, 3);
    a << 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 2, 3, 3, 1, 2, 2, 3, 1;
    Vector known(3);
    known << 0, 4, 7;
    if ((nnls(a, a * known) - known).norm() > 1e-8)
        throw std::runtime_error("Nonnegative initializer failed");
    LightingObjective function;
    function.base.resize(6, 3);
    function.target.resize(6, 3);
    function.floor.resize(6);
    for (int i = 0; i < 6; ++i) {
        function.floor[i] = i == 1 ? 50 : 0;
        for (int c = 0; c < 3; ++c) {
            function.base(i, c) = i == 2 ? 400 + c * 20 : 5 + i * 3 + c;
            function.target(i, c) = 20 + i * 23 + c * 7;
        }
    }
    for (int c = 0; c < 3; ++c) {
        function.matrix[c].resize(6, 2);
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 2; ++j)
                function.matrix[c](i, j) = .5 + (i + j + c) % 5;
    }
    Vector point = Vector::Constant(6, .7), gradient;
    for (int mode = 0; mode < 4; ++mode) {
        function.native = mode != 0;
        function.encoding.preclip = mode == 1 ? 180 : -1;
        function.encoding.postclip = mode == 2 ? 188 : 255;
        function.encoding.minimum = mode == 3 ? 70 : 0;
        function.encoding.rounding = mode >= 2 ? .5 : 0;
        for (int c = 0; c < 3; ++c) {
            function.encoding.scale[c] = 1.5 + .1 * c;
            function.encoding.gamma[c] = .5 + .02 * c;
        }
        for (auto [objective, robust] : {std::pair{"interval", "cauchy"}, std::pair{"interval", "huber"},
                                         std::pair{"midpoint", "huber"}}) {
            function.objective = objective;
            function.robust = robust;
            function(point, gradient);
            for (int j = 0; j < point.size(); ++j) {
                auto plus = point, minus = point;
                plus[j] += 1e-5;
                minus[j] -= 1e-5;
                Vector ignore;
                double numerical = (function(plus, ignore) - function(minus, ignore)) / 2e-5;
                if (std::abs(numerical - gradient[j]) > 1e-6)
                    throw std::runtime_error("Lighting gradient differs from finite differences");
            }
        }
    }
    Fit format;
    format.names = {"~color", "gray"};
    format.values.resize(2, 3);
    format.values << 100, 50, 25, 20, 20, 20;
    if (format_rad(format, 3) != "~COLOR              255 127.5 63.75 100\nGRAY                20\n")
        throw std::runtime_error("Clean RAD formatting failed");
    if (format_rad_output(format_rad(format, 3)) !=
        "~COLOR  255 127.5 63.75 100\nGRAY    20\n")
        throw std::runtime_error("Final RAD alignment changed fractional emission values");
    format.values.row(1).setConstant(100.95);
    if (format_rad_output(format_rad(format, Options{}.decimals)) !=
        "~COLOR  255 128 64 100\nGRAY    101\n")
        throw std::runtime_error("Default RAD output did not round colors and brightness to whole numbers");
    Fit cutoff;
    cutoff.names = {"dim", "gray", "near", "red", "dim_color", "scaled", "skylite"};
    cutoff.recipes = {"999", "1000", "999.999 0 0", "1000 0 0", "127.5 0 0 1000",
                      "127.5 0 0 2000", "1515 1915 2270"};
    cutoff.values.resize(cutoff.names.size(), 3);
    for (size_t j = 0; j < cutoff.names.size(); ++j)
        cutoff.values.row(j) = recipe_values(cutoff.recipes[j]);
    if (!prune_low_emitters(cutoff) ||
        cutoff.names != std::vector<std::string>{"gray", "red", "scaled", "skylite"} ||
        cutoff.recipes != std::vector<std::string>{"1000", "1000 0 0", "127.5 0 0 2000", "1515 1915 2270"} ||
        prune_low_emitters(cutoff))
        throw std::runtime_error("Low-emission cutoff changed a boundary, recipe or row order");
    for (size_t j = 0; j < cutoff.names.size(); ++j)
        if (cutoff.values.row(j) != recipe_values(cutoff.recipes[j]))
            throw std::runtime_error("Low-emission filtering mismatched a recipe and its RGB values");
    cutoff.values.setZero();
    if (!prune_low_emitters(cutoff) || !cutoff.names.empty() || cutoff.values.rows() ||
        !cutoff.recipes.empty() || !format_rad(cutoff, 0).empty())
        throw std::runtime_error("Filtering every low emitter did not produce an empty RAD");
    try {
        BSP invalid(Bytes(124));
        throw std::runtime_error("Invalid BSP accepted");
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()) != "Expected a GoldSrc BSP30 map")
            throw;
    }
    std::cout << "Native fitting: initializer, clipping/minlight gradients, RAD formatting and invalid BSP "
                 "handling passed\n";
}
void process_self_test(const fs::path &directory) {
    if (lm::sha256("abc", 3) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        throw std::runtime_error("SHA-256 known-answer check failed");
    auto transport = memory_file(directory, "radbruter-self-test", Bytes{0, 1, 10, 13, 26, 255});
    auto log = memory_file(directory, "radbruter-self-test-log");
    Child child;
    child.start({lm::executable_path().string(), "--transport-self-test", "space \"quoted\" trailing\\"}, environment(),
                {{transport->fd, 120}, {log->fd, 1}, {log->fd, 2}});
    int code;
    child.wait(code);
    if (code || read_fd(log->fd) != Bytes({0, 1, 10, 13, 26, 255}))
        throw std::runtime_error("Memory probe transport failed");
    {
        auto path = directory / "stream test.sock";
        lm::StreamServer server(path);
        Child peer;
        peer.start({lm::executable_path().string(), "--stream-self-test", path.string()}, environment(), {});
        FD stream(server.accept());
        Bytes sent(256 * 1024), received(sent.size());
        for (size_t i = 0; i < sent.size(); ++i) sent[i] = static_cast<unsigned char>(i * 31);
        write_all(stream.fd, sent.data(), sent.size());
        read_all(stream.fd, received.data(), received.size());
        peer.wait(code);
        if (code || sent != received) throw std::runtime_error("Binary worker stream failed");
    }
    auto destination = directory / "result.rad";
    atomic_write(destination, "OLD 20\n");
    atomic_write(destination, "NEW 30\n");
    if (read_file(destination) != Bytes({'N', 'E', 'W', ' ', '3', '0', '\n'}))
        throw std::runtime_error("Atomic RAD save failed");
    fs::path bad = directory / "directory";
    fs::create_directory(bad);
    try {
        atomic_write(bad, "test");
        throw std::runtime_error("Invalid save accepted");
    } catch (const fs::filesystem_error &) {
    }
    for (auto &path : fs::directory_iterator(directory))
        if (path.path().filename().string().starts_with(".directory."))
            throw std::runtime_error("Failed save leaked a temporary file");
    Child sleeper;
    sleeper.start({lm::executable_path().string(), "--sleep-self-test"}, environment(), {});
    auto pid = sleeper.id();
    sleeper.stop();
    if (lm::process_exists(pid))
        throw std::runtime_error("Cancelled worker survived cleanup");
    std::cout << "Runtime: memory transport, atomic writes and worker cancellation passed\n";
}
Bytes room_fixture(std::string entities = "{\n\"classname\" \"worldspawn\"\n}\n", bool padded = false,
                   bool sky = false, const char *panel_name = "~panel", int extra_style = -1, bool varied_palette = false,
                   unsigned extra_leaves = 0, bool shear = false) {
    // A small generated BSP exercises the integrated compiler without game assets.
    std::array<Bytes, 15> lumps;
    auto store = [&](int index, const auto &values) {
        if (values.empty())
            return;
        const auto *data = reinterpret_cast<const unsigned char *>(values.data());
        lumps[index].assign(data, data + values.size() * sizeof(values[0]));
    };
    entities.push_back('\0');
    store(0, entities);
    std::vector<dvertex_t> vertices(8);
    for (int i = 0; i < 8; ++i)
        for (int c = 0; c < 3; ++c)
            vertices[i].point[c] = i & (4 >> c) ? 64.0f : -64.0f;
    store(3, vertices);
    const int polygons[6][4] = {{4, 5, 7, 6}, {0, 2, 3, 1}, {2, 6, 7, 3},
                                {0, 1, 5, 4}, {1, 3, 7, 5}, {0, 4, 6, 2}};
    std::vector<dedge_t> edges(1);
    std::vector<int32_t> surfedges;
    std::vector<dface_t> faces(6);
    std::vector<dplane_t> planes(6);
    std::vector<dnode_t> nodes(6);
    std::vector<texinfo_t> info(6);
    std::map<std::pair<int, int>, int> edge_ids;
    for (int i = 0; i < 6; ++i) {
        planes[i].normal[i / 2] = 1;
        planes[i].dist = i % 2 ? -64.0f : 64.0f;
        planes[i].type = i / 2;
        nodes[i].planenum = i;
        int next = i == 5 ? -2 : i + 1;
        nodes[i].children[0] = i % 2 ? next : -1;
        nodes[i].children[1] = i % 2 ? -1 : next;
        for (int c = 0; c < 3; ++c) {
            nodes[i].mins[c] = -64;
            nodes[i].maxs[c] = 64;
        }
        nodes[i].firstface = i;
        nodes[i].numfaces = 1;
        faces[i].planenum = i;
        faces[i].side = i % 2 ? 0 : 1;
        faces[i].firstedge = lm::checked_cast<int32_t>(surfedges.size());
        faces[i].numedges = 4;
        faces[i].texinfo = i;
        faces[i].styles[0] = 0;
        faces[i].styles[1] = faces[i].styles[2] = faces[i].styles[3] = 255;
        if (extra_style >= 0)
            faces[i].styles[1] = lm::checked_cast<unsigned char>(extra_style);
        faces[i].lightofs = i * (shear ? 11 : 9) * 9 * 3 * (extra_style >= 0 ? 2 : 1);
        info[i].vecs[0][i / 2 == 0 ? 1 : 0] = 1;
        info[i].vecs[1][i / 2 == 2 ? 1 : 2] = 1;
        if (shear) for (unsigned c = 0; c < 3; ++c) info[i].vecs[0][c] += .25f * info[i].vecs[1][c];
        info[i].miptex = i == 4 ? 1 : 0;
        if (sky) {
            info[i].miptex = i == 0 ? 1 : 0;
            if (i == 4) {
                info[i].miptex = 2;
                info[i].flags = TEX_SPECIAL;
                faces[i].lightofs = -1;
                nodes[i].children[0] = -3;
            }
        }
        for (int k = 0; k < 4; ++k) {
            int a = polygons[i][k], b = polygons[i][(k + 1) % 4];
            auto key = std::minmax(a, b);
            auto found = edge_ids.find(key);
            if (found == edge_ids.end()) {
                int id = lm::checked_cast<int>(edges.size());
                dedge_t edge{};
                edge.v[0] = a;
                edge.v[1] = b;
                edges.push_back(edge);
                edge_ids[key] = id;
                surfedges.push_back(id);
            } else {
                int id = found->second;
                surfedges.push_back(edges[id].v[0] == a ? id : -id);
            }
        }
    }
    store(1, planes);
    store(5, nodes);
    store(6, info);
    store(7, faces);
    store(12, edges);
    store(13, surfedges);
    std::vector<dleaf_t> leaves((sky ? 3 : 2) + extra_leaves);
    leaves[0].contents = CONTENTS_SOLID;
    leaves[0].visofs = -1;
    leaves[1].contents = CONTENTS_EMPTY;
    leaves[1].visofs = 0;
    if (sky) {
        leaves[2].contents = CONTENTS_SKY;
        leaves[2].visofs = -1;
    }
    for (size_t i = sky ? 3 : 2; i < leaves.size(); ++i) {
        leaves[i].contents = CONTENTS_SOLID;
        leaves[i].visofs = -1;
    }
    for (auto &leaf : leaves)
        for (int c = 0; c < 3; ++c) {
            leaf.mins[c] = -64;
            leaf.maxs[c] = 64;
        }
    leaves[1].nummarksurfaces = 6;
    store(10, leaves);
    store(11, std::vector<uint16_t>{0, 1, 2, 3, 4, 5});
    lumps[4] = {1};
    lumps[8] = Bytes(6 * (shear ? 11 : 9) * 9 * 3 * (extra_style >= 0 ? 2 : 1), 20);
    if (padded)
        lumps[8].resize(5 * 9 * 9 * 3 + 17 * 17 * 3, 0);
    std::vector<dmodel_t> models(1);
    models[0].numfaces = 6;
    models[0].visleafs = sky ? 2 : 1;
    for (int c = 0; c < 3; ++c) {
        models[0].mins[c] = -64;
        models[0].maxs[c] = 64;
    }
    store(14, models);
    int texture_count = sky ? 3 : 2;
    lumps[2].resize(4 + texture_count * 4);
    memcpy(lumps[2].data(), &texture_count, 4);
    for (int i = 0; i < texture_count; ++i) {
        int offset = lm::checked_cast<int>(lumps[2].size());
        memcpy(lumps[2].data() + 4 + i * 4, &offset, 4);
        miptex_t texture{};
        if (strlen(panel_name) >= sizeof texture.name)
            throw std::runtime_error("Fixture texture name is too long");
        strcpy(texture.name, i == 2 ? "sky" : i ? panel_name : "wall");
        texture.width = texture.height = 16;
        int position = sizeof texture;
        for (int mip = 0; mip < 4; ++mip) {
            texture.offsets[mip] = position;
            position += 256 >> (mip * 2);
        }
        Bytes data(position + 2 + 768, 0);
        memcpy(data.data(), &texture, sizeof texture);
        uint16_t palette = 256;
        memcpy(data.data() + position, &palette, 2);
        std::fill(data.begin() + position + 2, data.end(), 128);
        if (varied_palette) {
            for (unsigned color = 0; color < 256; ++color) {
                data[texture.offsets[0] + color] = static_cast<unsigned char>(color);
                for (unsigned channel = 0; channel < 3; ++channel)
                    data[position + 2 + color * 3 + channel] = static_cast<unsigned char>(color * (channel * 12 + 1));
            }
        }
        lumps[2].insert(lumps[2].end(), data.begin(), data.end());
    }
    dheader_t header{};
    header.version = 30;
    Bytes bytes(sizeof header);
    for (int i = 0; i < 15; ++i) {
        while (bytes.size() % 4)
            bytes.push_back(0);
        header.lumps[i].fileofs = lm::checked_cast<int32_t>(bytes.size());
        header.lumps[i].filelen = lm::checked_cast<int32_t>(lumps[i].size());
        bytes.insert(bytes.end(), lumps[i].begin(), lumps[i].end());
    }
    memcpy(bytes.data(), &header, sizeof header);
    return bytes;
}
#include "bsp_input_tests.h"
Bytes fractional_grid_fixture(bool extended) {
    auto bytes = room_fixture();
    auto header = value_at<dheader_t>(bytes, 0);
    // A closed 126-unit room. Its first face straddles an old x87/SSE grid boundary.
    for (int i = 0; i < 8; ++i) {
        size_t offset = size_t(header.lumps[3].fileofs) + i * sizeof(dvertex_t);
        auto vertex = value_at<dvertex_t>(bytes, offset);
        for (auto &coordinate : vertex.point) coordinate *= 63.0f / 64.0f;
        memcpy(bytes.data() + offset, &vertex, sizeof vertex);
    }
    for (int i = 0; i < 6; ++i) {
        size_t offset = size_t(header.lumps[1].fileofs) + i * sizeof(dplane_t);
        auto plane = value_at<dplane_t>(bytes, offset);
        plane.dist *= 63.0f / 64.0f;
        memcpy(bytes.data() + offset, &plane, sizeof plane);
    }
    auto texture = value_at<texinfo_t>(bytes, header.lumps[6].fileofs);
    texture.vecs[0][1] = 4.0f / 3.0f;
    texture.vecs[0][3] = 52.0f;
    memcpy(bytes.data() + header.lumps[6].fileofs, &texture, sizeof texture);
    int added = ((extended ? 13 : 12) - 9) * 9 * 3;
    for (int i = 1; i < 6; ++i) {
        size_t offset = size_t(header.lumps[7].fileofs) + i * sizeof(dface_t);
        auto face = value_at<dface_t>(bytes, offset);
        face.lightofs += added;
        memcpy(bytes.data() + offset, &face, sizeof face);
    }
    int end = header.lumps[8].fileofs + header.lumps[8].filelen;
    bytes.insert(bytes.begin() + end, added, 0);
    header.lumps[8].filelen += added;
    for (int i = 0; i < 15; ++i)
        if (i != 8 && header.lumps[i].fileofs >= end) header.lumps[i].fileofs += added;
    memcpy(bytes.data(), &header, sizeof header);
    return bytes;
}
void original_grid_self_test(const fs::path &directory, const Options &options) {
    for (bool extended : {false, true}) {
        BSP bsp(fractional_grid_fixture(extended));
        const auto &face = bsp.faces[0];
        if (face.u != (extended ? -3 : -2) || face.width != (extended ? 13 : 12) || face.height != 9)
            throw std::runtime_error("Original fractional grid was parsed incorrectly");
        auto work = directory / (extended ? "grid-extended" : "grid-float");
        fs::create_directories(work);
        Profile profile;
        Engine engine(bsp, options, profile, work);
        auto probe = engine.bake({{"~panel", {80, 50, 20}}});
        auto reference = engine.bake({{"~panel", {80, 50, 20}}}, true, true);
        if (!probe->complete || !reference->complete ||
            (probe->raw - reference->raw).cwiseAbs().maxCoeff() != 0 ||
            (probe->bytes - reference->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Original fractional grids differ from CPU validation");
    }
    std::cout << "Original grids: float and extended-precision layouts preserved\n";
}
void bsp_grid_self_test() {
    auto bytes = room_fixture();
    auto header = value_at<dheader_t>(bytes, 0);
    // A fractional texture scale near a luxel boundary: float operations give
    // 3x7, doubles give 4x8, and QRAD's x87 product stored as float gives 3x8.
    for (int i = 0; i < 8; ++i) {
        size_t offset = header.lumps[3].fileofs + i * sizeof(dvertex_t);
        auto vertex = value_at<dvertex_t>(bytes, offset);
        vertex.point[1] = vertex.point[1] > 0 ? 960.0f : 912.0f;
        vertex.point[2] = vertex.point[2] > 0 ? -1536.0f : -1680.0f;
        memcpy(bytes.data() + offset, &vertex, sizeof vertex);
    }
    auto texture = value_at<texinfo_t>(bytes, header.lumps[6].fileofs);
    texture.vecs[0][1] = 2.0f / 3;
    texture.vecs[1][2] = -2.0f / 3;
    texture.vecs[1][3] = -128;
    memcpy(bytes.data() + header.lumps[6].fileofs, &texture, sizeof texture);
    for (int i = 0; i < 6; ++i) {
        size_t offset = header.lumps[7].fileofs + i * sizeof(dface_t);
        auto face = value_at<dface_t>(bytes, offset);
        face.lightofs = i == 0 ? 0 : -1;
        memcpy(bytes.data() + offset, &face, sizeof face);
    }
    header.lumps[8].filelen = 3 * 8 * 3;
    for (int i = 0; i < header.lumps[8].filelen; ++i)
        bytes[header.lumps[8].fileofs + i] = i;
    memcpy(bytes.data(), &header, sizeof header);
    BSP bsp(std::move(bytes));
    const auto &face = bsp.faces[0];
    if (face.u != 38 || face.v != 56 || face.width != 3 || face.height != 8 || bsp.target.rows() != 24 ||
        bsp.target(23, 2) != 71)
        throw std::runtime_error("QRAD fractional-scale lightmap grid parsing failed");
    std::cout << "BSP reader: QRAD fractional-scale lightmap grid passed\n";
}
void accuracy_self_test() {
    {
        std::array<std::vector<double>, 3> samples;
        auto detected = [&](std::array<double, 3> value) {
            for (int c = 0; c < 3; ++c) samples[c].assign(12, value[c]);
            return residual_emitter(samples, value);
        };
        if (!detected({18, 23, 1.76}) || !detected({18, 0, 0}) ||
            detected({1.9, 1.9, 1.9}) || detected({18, -1, 0}) ||
            detected({18, 0, std::numeric_limits<double>::quiet_NaN()}))
            throw std::runtime_error("Colored emitter discovery lost signal or accepted invalid residuals");
        samples[0] = {0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3};
        samples[1].assign(12, 0);
        samples[2].assign(12, 0);
        if (residual_emitter(samples, {3, 0, 0}))
            throw std::runtime_error("Weak-channel discovery accepted poorly supported residuals");
    }
    std::vector<Vote> events{{-1, 1}, {1, -1}, {-.25, 1}, {.25, -1}, {.1, 1}, {.5, -1}, {3, 1}, {4, -1}};
    auto p = maximum_overlap(events, {-5, 5});
    if (p.support != 3 || p.current != 2 || p.lo != .1 || p.hi != .25)
        throw std::runtime_error("Maximum byte-interval consensus failed");
    BSP bsp(room_fixture());
    uint32_t random = 7;
    auto sample = [&]() {
        random = random * 1664525u + 1013904223u;
        return random / double(UINT32_MAX);
    };
    for (int mode = 0; mode < 4; ++mode) {
        bsp.native_encoding = mode != 0;
        bsp.encoding = CompilerEncoding{};
        bsp.encoding.postclip = -1;
        if (mode >= 2) {
            bsp.encoding.preclip = -1;
            bsp.encoding.postclip = mode == 2 ? 188 : 255;
            bsp.encoding.minimum = mode == 3 ? 20 : 0;
            bsp.encoding.rounding = .5;
            for (int c = 0; c < 3; ++c) {
                bsp.encoding.scale[c] = 2;
                bsp.encoding.gamma[c] = .55;
            }
        }
        ByteEncoder encoder(bsp);
        for (int test = 0; test < 300; ++test) {
            Eigen::RowVector3d raw(sample() * 600, sample() * 600, sample() * 600);
            double floor = test % 3 ? 0 : 30;
            for (int moving = 0; moving < 3; ++moving)
                for (int output = 0; output < 3; ++output) {
                    int target = encoder.byte(encoder.linear(raw, floor)[output], output);
                    auto interval = sample_interval(encoder, raw, floor, moving, output, target);
                    for (double value : {-100.0, 0.0, sample() * 100, sample() * 500, sample() * 1000}) {
                        auto point = raw;
                        point[moving] = value;
                        bool actual = encoder.byte(encoder.linear(point, floor)[output], output) == target;
                        double scaled = value * encoder.settings.scale[moving];
                        bool predicted = scaled > interval.lo && scaled < interval.hi;
                        if (actual != predicted)
                            throw std::runtime_error("Clipped byte interval disagrees with encoder");
                    }
                }
        }
        {
            BSP scoring(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n", false, false, "~panel", 7));
            scoring.native_encoding = bsp.native_encoding;
            scoring.encoding = bsp.encoding;
            ByteEncoder encoded(scoring);
            Fit fit;
            fit.values.resize(2, 3);
            fit.values << 80, 50, 20, 30, 90, 100;
            fit.probe = std::make_shared<Probe>();
            fit.probe->raw.resize(scoring.target.rows(), 3);
            LinearModel model;
            for (auto &matrix : model.derivative)
                matrix = Matrix::Zero(scoring.target.rows(), 2);
            for (int i = 0; i < scoring.target.rows(); ++i) {
                scoring.floor[i] = i % 3 ? 0 : 30;
                for (int c = 0; c < 3; ++c) {
                    fit.probe->raw(i, c) = sample() * 650 - 20;
                    scoring.target(i, c) = int(sample() * 256);
                    if (i % 11 == 0 && (c == 0 || i % 22 == 0))
                        model.derivative[c](i, 0) = (c + 1) * .125;
                }
            }
            for (int j = 0; j < 2; ++j) {
                const auto domain = recipe_samples(scoring, encoded, fit, model, j);
                for (double step : {-10.0, 0.0, 17.0, 42.0}) {
                    Eigen::RowVector3d values = fit.values.row(j);
                    values += Eigen::RowVector3d(step, step * .25, -step * .125);
                    auto full = recipe_prediction(scoring, encoded, fit, model, j, values);
                    auto sparse = recipe_prediction(scoring, encoded, fit, model, j, values, &domain);
                    if (full.exact != sparse.exact || full.absolute != sparse.absolute)
                        throw std::runtime_error(
                            "Unaffected-sample reuse changed clipped/style/floor recipe scores");
                }
            }
        }
    }
    Probe base, bad;
    base.bytes = bsp.target.array() + 1;
    bad.bytes = bsp.target;
    bad.bytes(0, 0) += 100;
    if (accuracy_accept(bsp, bad, base, false))
        throw std::runtime_error("Byte-count improvement bypassed the residual guard");
    auto a = recipe_values("26 34 46 1000"), b = recipe_values("13 17 23 2000");
    if ((a - b).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("Equivalent RAD representations changed emission");
    std::cout << "Accuracy: interval sweep, clipped/minimum-light bins and residual guards passed\n";
}
void detection_self_test(const fs::path &directory) {
    const auto start = Clock::now();
    auto stamped = [](const std::string &stamp, const std::string &key = "rad_compiler") {
        return BSP(room_fixture("{\n\"classname\" \"worldspawn\"\n\"" + key + "\" \"" + stamp + "\"\n}\n"));
    };
    auto require = [](bool condition, const char *message) {
        if (!condition) throw std::runtime_error(message);
    };
    auto signature = [](const Fingerprint &value, const std::string &id) {
        return std::find(value.signatures.begin(), value.signatures.end(), id) != value.signatures.end();
    };
    for (const auto &[stamp, expected] : std::vector<std::pair<std::string, std::string>>{
             {"QRAD 1.5", "qrad"}, {"Valve", "qrad"}, {"ZHLT 3.4", "zhlt"},
             {"vHlT", "vhlt"}, {"vluzacn", "vhlt"}, {"SDHLT 1.3 (ZHLT VL34)", "sdhlt"},
             {"ZHLT v3.4 VL26 (Apr 30 2012)", "vhlt"}, {"ZHLT v3.4 VL33 (Feb  2 2014)", "vhlt"},
             {"sdHLRAD", "sdhlt"}}) {
        auto value = fingerprint(stamped(stamp));
        require(!value.fallback && value.selected == expected && value.confidence == "high",
                "Explicit RAD fingerprint recognition failed");
        value = fingerprint(stamped(stamp, "compiler"));
        require(!value.fallback && value.selected == expected, "Toolchain fingerprint recognition failed");
    }
    for (const auto *stamp : {"", "notzhlt", "devl build", "SCHLT", "P2RAD", "ZHLT v3.4 VL34", "VL0", "VL33extra", "VL99999999999999"}) {
        auto value = fingerprint(stamped(stamp));
        require(value.fallback && value.selected == "qrad", "Unknown/shared fingerprint did not fall back to QRAD");
    }
    require(fingerprint(stamped("HLRAD")).selected == "zhlt",
            "Shared HLRAD metadata and legacy layout did not narrow the family");
    BSP incidental(room_fixture("{\"classname\" \"info_target\" \"compiler\" \"SDHLT\"}\n"
                                "{\"ClassName\" \"WorldSpawn\" \"Compiler\" \"QRAD\"}\n"));
    require(fingerprint(incidental).selected == "qrad" && !fingerprint(incidental).fallback,
            "Unrelated entity text overrode worldspawn metadata");
    auto priority = stamped("SDHLT"); priority.entities[0]["compiler"] = "QRAD";
    require(fingerprint(priority).selected == "sdhlt", "CSG stamp overrode RAD metadata");
    auto conflict = stamped("SDHLT"); conflict.entities[0]["_radcompiler"] = "VHLT";
    require(fingerprint(conflict).conflicting && fingerprint(conflict).fallback,
            "Conflicting RAD metadata did not use the fallback");
    auto toolchain_conflict = stamped("SDHLT", "compiler");
    toolchain_conflict.entities[0]["_compiler"] = "VHLT";
    require(fingerprint(toolchain_conflict).conflicting && fingerprint(toolchain_conflict).fallback,
            "Conflicting toolchain stamps did not use the fallback");
    require(fingerprint(stamped("QRAD / ZHLT")).fallback, "Conflicting names in one stamp were accepted");

    BSP padded(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n", true));
    auto value = fingerprint(padded);
    require(signature(value, "vl_lightmap_guard") && value.fallback &&
                value.matches == std::vector<std::string>{"vhlt", "sdhlt"}, "Exact lightmap guard signature missed");
    padded.entities[0]["compiler"] = "VHLT";
    require(fingerprint(padded).selected == "vhlt" && !fingerprint(padded).fallback,
            "Compatible binary and toolchain signatures were not combined");
    padded.entities[0]["rad_compiler"] = "QRAD";
    require(fingerprint(padded).conflicting && fingerprint(padded).fallback,
            "RAD stamp conflicting with baked output was accepted");
    padded.bytes[padded.header.lumps[8].fileofs + padded.header.lumps[8].filelen - 1] = 1;
    require(!signature(fingerprint(padded), "vl_lightmap_guard"), "Nonzero tail was mistaken for a safety buffer");
    for (const auto *name : {"__rad00000abcde", "{_rad00000abcde", "a_radpanel", "__radtexture", "__rad00000a!cde"}) {
        BSP textured(room_fixture("{\"classname\" \"worldspawn\"}\n", false, false, name));
        bool generated = std::string(name) == "__rad00000abcde" || std::string(name) == "{_rad00000abcde";
        require(signature(fingerprint(textured), "vl_embedded_texture") == generated,
                "Generated texture signature matched an ordinary texture name");
    }
    auto empty_style = room_fixture();
    auto header = value_at<dheader_t>(empty_style, 0);
    for (unsigned i = 0; i < 4; ++i) empty_style[header.lumps[7].fileofs + 12 + i] = 255;
    BSP reduced(std::move(empty_style));
    require(signature(fingerprint(reduced), "vl_reduced_styles"), "Allocated empty-face signature missed");
    auto no_base = room_fixture();
    header = value_at<dheader_t>(no_base, 0);
    no_base[header.lumps[7].fileofs + 12] = 32;
    require(signature(fingerprint(BSP(std::move(no_base))), "vl_reduced_styles"), "Removed base style signature missed");
    auto black = room_fixture(); header = value_at<dheader_t>(black, 0);
    std::fill_n(black.begin() + header.lumps[8].fileofs, 9 * 9 * 3, 0);
    require(signature(fingerprint(BSP(std::move(black))), "legacy_black_styles"), "Retained black style signature missed");
    BSP brush(room_fixture("{\"classname\" \"worldspawn\"}\n"
        "{\"classname\" \"func_wall\" \"model\" \"*0\" \"zhlt_lightflags\" \"2\"}\n"));
    value = fingerprint(brush);
    require(value.selected == "zhlt" && !value.fallback && signature(value, "legacy_lightmap_tail"),
            "Legacy layout and ZHLT brush fingerprints were not combined");
    brush.entities[1]["zhlt_lightflags"] = "0";
    require(!signature(fingerprint(brush), "zhlt_brush_flags"), "Disabled brush setting matched");
    BSP minlights(room_fixture("{\"classname\" \"worldspawn\"}\n"
        "{\"classname\" \"info_minlights\" \"wall\" \"30\"}\n"));
    require(fingerprint(minlights).selected == "sdhlt", "SDHLT minimum-light fingerprint missed");
    BSP shadow(room_fixture("{\"classname\" \"worldspawn\"}\n"
        "{\"classname\" \"cycler\" \"model\" \"models/test.mdl\" \"zhlt_studioshadow\" \"1\"}\n"));
    require(fingerprint(shadow).selected == "sdhlt", "SDHLT model-shadow fingerprint missed");
    shadow.entities[1]["model"] = "*1";
    require(!signature(fingerprint(shadow), "sdhlt_model_shadows"), "Brush model matched studio fingerprint");

    // Test the actual automatic selection entry point with CUDA requested.
    // It must work without starting a GPU service or looking for native workers.
    Profile profile;
    Options options; options.compiler = "auto"; options.backend = "cuda";
    lm::Progress quiet(false, false); profile.progress = &quiet;
    std::ostringstream diagnostics;
    struct Capture {
        std::streambuf *previous;
        ~Capture() { std::cerr.rdbuf(previous); }
    } capture{std::cerr.rdbuf(diagnostics.rdbuf())};
    for (const auto &family : supported_compilers) {
        auto bsp = stamped(upper(family));
        const auto original = bsp.bytes; const auto floor = bsp.floor;
        auto selection = select_compiler(bsp, options, profile);
        require(selection.compiler == family && selection.method == "bsp_fingerprint" &&
                    profile.probes == 0 && profile.compiler.gpu_calls == 0 &&
                    profile.compiler.cpu_avx2_calls == 0 && bsp.bytes == original && bsp.floor == floor &&
                    !bsp.native_encoding, "Fingerprint selection started compiler work or changed the input");
        options.compiler = "qrad";
        require(select_compiler(bsp, options, profile).method == "forced", "Explicit compiler override lost");
        options.compiler = "auto";
    }
    auto unknown = stamped("");
    auto fallback = select_compiler(unknown, options, profile);
    require(fallback.compiler == "qrad" && fallback.method == "qrad_fallback" && profile.probes == 0,
            "Automatic QRAD fallback performed a bake");
    require(diagnostics.str().empty() && fs::is_empty(directory), "Default detection produced output or worker files");
    std::cout << "Compiler detection: BSP fingerprints, ambiguity/QRAD fallback, overrides and quiet automatic selection passed; "
              << "0 bakes (" << std::fixed << std::setprecision(1) << seconds(start) * 1000 << " ms)\n";
}
void pvs_self_test(const fs::path &directory, const std::string &family) {
    const unsigned char compressed[]{0xA5, 0, 255};
    unsigned char decoded[5]{0xCC, 0xCC, 0xCC, 0xCC, 0xCC};
    if (!lm_decode_pvs(compressed, 1, compressed, 8, decoded + 1, 3, 3) ||
        decoded[0] != 0xCC || decoded[1] != 0xA5 || decoded[2] || decoded[3] || decoded[4] != 0xCC ||
        lm_decode_pvs(compressed, 1, compressed, 9, decoded + 1, 3, 3) ||
        lm_decode_pvs(compressed, 2, compressed + 1, 8, decoded + 1, 3, 3))
        throw std::runtime_error("World PVS bounds or padded row decoding failed");
    const unsigned char zero_run[]{0, 0};
    if (lm_decode_pvs(zero_run, 2, zero_run, 8, decoded + 1, 3, 3) ||
        !lm_decode_pvs(compressed, 3, compressed + 1, 8, decoded + 1, 3, 3) || decoded[1] ||
        decoded[4] != 0xCC)
        throw std::runtime_error("PVS zero run validation failed");
    if (std::find(supported_compilers.begin(), supported_compilers.end(), family) == supported_compilers.end())
        throw std::runtime_error("Unknown PVS test compiler");
    Options options; options.compiler = family; options.backend = "cuda";
    options.workers = 2; options.bounces = 1; options.cache = false;
    const Emissions lights{{"~panel", {80, 50, 20}}};
    // The VIS lump ends after one literal byte. Sixteen extra non-world leaves
    // must not make the decoder read a longer compressed row.
    BSP ordinary(room_fixture());
    BSP extended(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n", false, false, "~panel", -1, false, 16));
    auto base_directory = directory / "base", extra_directory = directory / "extra";
    fs::create_directories(base_directory); fs::create_directories(extra_directory);
    Profile reference_profile, measured;
    auto cpu = options; cpu.backend = "cpu";
    Engine reference(ordinary, cpu, reference_profile, base_directory);
    auto expected = reference.bake(lights, true, true);
    Engine test(extended, options, measured, extra_directory);
    auto actual = test.bake(lights);
    auto extended_reference = test.bake(lights, true, true);
    if (!actual->complete || !extended_reference->complete || measured.compiler.gpu_transfer_builds != 1 ||
        (actual->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
        (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0 ||
        (actual->raw - extended_reference->raw).cwiseAbs().maxCoeff() != 0 ||
        (actual->bytes - extended_reference->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error(family + " non-world BSP leaves changed CUDA or CPU lighting");
    std::cout << family << ": world-sized PVS, extra leaves, malformed rows and exact CUDA/CPU lighting passed\n";
}
void zhlt_geometry_self_test(const fs::path &directory) {
    Options options; options.compiler = "zhlt"; options.backend = "cuda";
    options.workers = 2; options.bounces = 1; options.cache = false;
    for (unsigned variant = 0; variant < 5; ++variant) {
        bool brush = variant == 2 || variant == 3;
        const std::string entities = "{\n\"classname\" \"worldspawn\"\n}\n"
            "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n\"_light\" \"90 140 180 150\"\n}\n" +
            std::string(brush ?
            "{\n\"classname\" \"func_wall\"\n\"model\" \"*1\"\n\"origin\" \"500 0 0\"\n"
            "\"light_origin\" \"brush-light-origin\"\n\"model_center\" \"8 0 0\"\n"
            "\"style\" \"-32\"\n\"zhlt_lightflags\" \"2\"\n\"zhlt_customshadow\" \"0.25 0.5 1\"\n}\n"
            "{\n\"classname\" \"info_target\"\n\"targetname\" \"brush-light-origin\"\n\"origin\" \"16 4 0\"\n}\n" : "");
        auto data = room_fixture(entities, false, false, "~panel", brush ? 32 : -1, false, 0, (variant & 1) != 0);
        if (variant == 4) {
            auto header = value_at<dheader_t>(data, 0);
            // Shear the room itself while preserving texture coordinates. The
            // resulting acute corners exercise nonzero smoothing normals.
            for (unsigned i = 0; i < 8; ++i) {
                auto at = size_t(header.lumps[3].fileofs) + i * sizeof(dvertex_t);
                auto vertex = value_at<dvertex_t>(data, at);
                vertex.point[0] += 2 * vertex.point[1];
                memcpy(data.data() + at, &vertex, sizeof vertex);
            }
            for (unsigned i = 0; i < 2; ++i) {
                auto at = size_t(header.lumps[1].fileofs) + i * sizeof(dplane_t);
                auto plane = value_at<dplane_t>(data, at);
                plane.normal[0] = float(1.0 / std::sqrt(5.0)); plane.normal[1] = -2 * plane.normal[0];
                plane.dist *= plane.normal[0]; plane.type = 3;
                memcpy(data.data() + at, &plane, sizeof plane);
            }
            for (unsigned i = 0; i < 6; ++i) {
                auto at = size_t(header.lumps[6].fileofs) + i * sizeof(texinfo_t);
                auto texture = value_at<texinfo_t>(data, at);
                for (unsigned axis = 0; axis < 2; ++axis) texture.vecs[axis][1] -= 2 * texture.vecs[axis][0];
                memcpy(data.data() + at, &texture, sizeof texture);
            }
            auto model = value_at<dmodel_t>(data, header.lumps[14].fileofs);
            model.mins[0] = -192; model.maxs[0] = 192;
            memcpy(data.data() + header.lumps[14].fileofs, &model, sizeof model);
        }
        if (brush) {
            auto header = value_at<dheader_t>(data, 0);
            auto world = value_at<dmodel_t>(data, header.lumps[14].fileofs);
            auto model = world;
            world.numfaces = 4; model.firstface = 4; model.numfaces = 2; model.visleafs = 0;
            header.lumps[14].filelen = 2 * sizeof(dmodel_t);
            data.resize(size_t(header.lumps[14].fileofs) + header.lumps[14].filelen);
            memcpy(data.data(), &header, sizeof header);
            memcpy(data.data() + header.lumps[14].fileofs, &world, sizeof world);
            memcpy(data.data() + header.lumps[14].fileofs + sizeof world, &model, sizeof model);
        }
        BSP bsp(std::move(data));
        auto work = directory / ("geometry-" + std::to_string(variant)); fs::create_directories(work);
        Profile profile; Engine engine(bsp, options, profile, work);
        const Emissions lights{{"~panel", {80, 50, 20}}};
        auto actual = engine.bake(lights);
        auto expected = engine.bake(lights, true, true);
        if (!actual->complete || !expected->complete ||
            (actual->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
            (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("ZHLT CUDA geometry lighting differs from CPU for variant " + std::to_string(variant));
    }
    std::cout << "ZHLT geometry: axis/sheared grids, smoothing, alternate model origins, opaque transparency, styles and exact CPU lighting passed\n";
}
void qrad_style_layout_self_test(const fs::path &directory) {
    const std::string entities = "{\n\"classname\" \"worldspawn\"\n}\n"
        "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n\"style\" \"32\"\n\"_light\" \"180 80 40 200\"\n}\n"
        "{\n\"classname\" \"light\"\n\"origin\" \"16 0 0\"\n\"style\" \"33\"\n\"_light\" \"30 60 90 150\"\n}\n";
    for (int style : {32, 35}) {
        BSP bsp(room_fixture(entities, false, false, "~panel", style));
        Options options; options.compiler = "qrad"; options.backend = "cuda"; options.workers = 2;
        auto work = directory / std::to_string(style); fs::create_directories(work / "original");
        fs::create_directories(work / "preserved");
        Profile original_profile, preserved_profile;
        const Emissions lights{{"~panel", {80, 50, 20}}};
        std::shared_ptr<Probe> natural;
        {
            Engine original(bsp, options, original_profile, work / "original");
            natural = original.bake(lights);
        }
        options.preserve_styles = true;
        Engine preserved(bsp, options, preserved_profile, work / "preserved");
        auto actual = preserved.bake(lights);
        auto expected = preserved.bake(lights, true, true);
        if (natural->complete || !actual->complete || !expected->complete ||
            (actual->raw - natural->raw).cwiseAbs().maxCoeff() != 0 ||
            (actual->bytes - natural->bytes).cwiseAbs().maxCoeff() != 0 ||
            (actual->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
            (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("QRAD original style slots changed lighting or lost target coverage");
        if (style == 35) for (int row = 0; row < bsp.target.rows(); ++row)
            if (bsp.styles[row] == 35 && actual->raw.row(row).maxCoeff() != 0)
                throw std::runtime_error("Missing style copied target pixels instead of calculating light");
        auto changed = lights; changed["~panel"][0] = 81;
        auto warm = preserved.bake(changed);
        auto reference = preserved.bake(changed, true, true);
        if (!warm->complete || !preserved_profile.compiler.direct_hits ||
            (warm->raw - reference->raw).cwiseAbs().maxCoeff() != 0 ||
            (warm->bytes - reference->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("QRAD style slots changed after cache reuse");
    }
    std::cout << "QRAD target styles: extra and missing animated channels, unchanged light, cache reuse and CUDA/reference agreement passed\n";
}
void pvs_map_self_test(const fs::path &directory, const std::string &family, const fs::path &path,
                       const std::string *rad = nullptr, bool preserve_styles = false,
                       const std::vector<fs::path> &wad_dirs = {}) {
    BSP bsp(read_file(path));
    Options options; options.compiler = family; options.backend = "cuda";
    options.bsp = path;
    options.workers = 8; options.cache = false;
    options.wad_dirs = wad_dirs;
    options.preserve_styles = preserve_styles;
    fs::create_directories(directory);
    Profile profile;
    Engine engine(bsp, options, profile, directory);
    const auto start = Clock::now();
    std::cout << path.filename().string() << ": checking a complete uncached " << family << " CUDA bake\n" << std::flush;
    auto actual = engine.bake({}, true, false, rad);
    std::cout << "CUDA bake completed in " << seconds(start) << " s; checking CPU reference\n" << std::flush;
    if (!actual->complete) std::cout << "Target layout: " << actual->layout_error << '\n' << std::flush;
    if (preserve_styles && !actual->complete)
        throw std::runtime_error("Original style layout was not preserved: " + actual->layout_error);
    auto expected = engine.bake({}, true, true, rad);
    double raw_error = (actual->raw - expected->raw).cwiseAbs().maxCoeff();
    double byte_error = (actual->bytes - expected->bytes).cwiseAbs().maxCoeff();
    // A probe recipe may omit styles present in the original BSP. Both
    // backends must produce the same layout and coverage for that recipe.
    if (actual->complete != expected->complete || actual->layout != expected->layout ||
        profile.compiler.gpu_transfer_builds != 1 || raw_error || byte_error) {
        std::ostringstream error;
        error << "Full-map CUDA/CPU comparison failed: raw " << std::scientific << raw_error <<
            ", bytes " << byte_error << ", layouts " << (actual->layout == expected->layout) <<
            ", complete " << actual->complete << '/' << expected->complete <<
            ", GPU transfer builds " << profile.compiler.gpu_transfer_builds;
        throw std::runtime_error(error.str());
    }
    std::cout << path.filename().string() << ": full CUDA visibility/transfers, lighting and CPU reference agree exactly ("
              << actual->bytes.rows() << " samples)\n";
}
void compiler_self_test(const fs::path &directory, const std::string &backend) {
    BSP bsp(room_fixture());
    Options options;
    options.backend = backend;
    options.workers = 2;
    original_grid_self_test(directory, options);
    Profile profile;
    auto fixture_engine = std::make_unique<Engine>(bsp, options, profile, directory);
    auto &engine = *fixture_engine;
    bool cuda = engine.backend() == "cuda";
    if (backend == "auto")
        std::cout << "Automatic backend: " << engine.backend() << '\n';
    if (cuda)
        lm::gpu_self_test();
    Emissions lights{{"~panel", {80, 50, 20}}};
    auto original = engine.bake(lights);
    std::string rad = "~panel 80 50 20\n";
    auto cached = engine.bake({}, true, false, &rad);
    if (!original->complete || !cached->complete ||
        (original->raw - cached->raw).cwiseAbs().maxCoeff() != 0 ||
        (original->bytes - cached->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("Cached compiler changed lighting");
    if (profile.compiler.gpu_encode_calls != (cuda ? 2u : 0u) ||
        (cuda && !profile.compiler.gpu_encode_samples))
        throw std::runtime_error("QRAD did not execute lightmap encoding on CUDA");
    if (profile.compiler.gpu_bounce_runs !=
        (cuda && !getenv("LM_AUDIT_GPU_GATHER") ? 2u : 0u))
        throw std::runtime_error("QRAD did not execute its complete bounce loop on CUDA");
    if (profile.compiler.gpu_transfer_builds != (cuda ? 1u : 0u))
        throw std::runtime_error("QRAD did not construct uncached visibility and transfers on CUDA");
    if (!profile.compiler.geometry_hits || !profile.compiler.transfer_hits || !profile.compiler.direct_hits)
        throw std::runtime_error("Integrated compiler did not reuse geometry, direct lighting and transfers");
    if (!cuda && !getenv("LM_DISABLE_PREP_PARALLEL") &&
        (profile.compiler.prep_parallel_passes < 2 || profile.compiler.prep_max_threads != 2))
        throw std::runtime_error("QRAD did not use its requested preparation thread budget");
    auto avx2_calls = profile.compiler.cpu_avx2_calls;
    auto reference = engine.bake(lights, true, true);
    if (profile.compiler.cpu_avx2_calls != avx2_calls ||
        avx2_calls != ((!cuda && lm::cpu_avx2_enabled()) ? 2u : 0u))
        throw std::runtime_error("QRAD AVX2 dispatch or CPU reference isolation failed");
    if ((reference->raw - original->raw).cwiseAbs().maxCoeff() != 0 ||
        (reference->bytes - original->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error(
            "Accelerated compiler differs from uncached CPU reference: raw=" +
            std::to_string((reference->raw - original->raw).cwiseAbs().maxCoeff()) +
            ", bytes=" + std::to_string((reference->bytes - original->bytes).cwiseAbs().maxCoeff()));
    if (cuda && (profile.compiler.gpu_calls != 2 ||
                 profile.compiler.gpu_transfer_uploads + profile.compiler.gpu_transfer_handoffs != 1 ||
                 profile.compiler.gpu_transfer_reuses != 1 + profile.compiler.gpu_transfer_handoffs))
        throw std::runtime_error("Integrated compiler did not reuse compatible CUDA transfers");
    if (cuda && (!profile.compiler.gpu_direct_calls || !profile.compiler.gpu_trace_calls))
        throw std::runtime_error("Integrated compiler did not use CUDA direct/transfer tracing");
    if (cuda && (!profile.compiler.gpu_indirect_calls || !profile.compiler.indirect_hits))
        throw std::runtime_error("Integrated compiler did not reuse CUDA interpolation geometry");
    if (!cuda && !profile.compiler.indirect_hits)
        throw std::runtime_error("CPU interpolation did not reuse its geometry recipes");
    {
        // Turning a texlight off changes the patch layout. Unchanged directed
        // pairs should reuse visibility; new/coarsened patches still need tracing.
        auto reused = profile.compiler.visibility_reused_rays;
        auto zero = engine.bake({});
        if (profile.compiler.visibility_reused_rays == reused)
            throw std::runtime_error("A changed patch layout did not reuse visibility");
        auto zero_reference = engine.bake({}, true, true);
        if ((zero->raw - zero_reference->raw).cwiseAbs().maxCoeff() != 0 ||
            (zero->bytes - zero_reference->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Reused visibility changed a dark probe");
    }
    {
        // An exact repeated request may reuse its result only with caching enabled.
        auto count = profile.probes;
        auto duplicate = engine.bake(lights);
        if (profile.probes != count || !profile.probe_cache_hits || duplicate != original)
            throw std::runtime_error("Identical probe did not reuse its current-run result");
        std::array<std::shared_ptr<Probe>, 4> simultaneous;
        count = profile.probes;
        engine.parallel(simultaneous.size(),
                        [&](size_t i) { simultaneous[i] = engine.bake({{"~panel", {81, 50, 20}}}); });
        if (profile.probes != count + 1 ||
            std::any_of(simultaneous.begin(), simultaneous.end(),
                        [&](const auto &probe) { return probe != simultaneous[0]; }))
            throw std::runtime_error("Simultaneous identical probes ran multiple compilers");
        Emissions invalid;
        for (int i = 0; i < 129; ++i)
            invalid["invalid" + std::to_string(i)] = {1, 1, 1};
        std::array<bool, 2> failed{};
        engine.parallel(failed.size(), [&](size_t i) {
            try {
                engine.bake(invalid);
            } catch (const std::exception &e) {
                failed[i] = std::string(e.what()).find("MAX_TEXLIGHTS") != std::string::npos;
            }
        });
        if (!failed[0] || !failed[1])
            throw std::runtime_error("A shared failed probe did not release its waiters");

    }
    for (float level : {24.9999f, 25.0f, 25.0001f, 80.0f}) {
        Emissions changed{{"~panel", {level, level, level}}};
        auto fast = engine.bake(changed);
        auto exact = engine.bake(changed, true, true);
        if ((fast->raw - exact->raw).cwiseAbs().maxCoeff() != 0 ||
            (fast->bytes - exact->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Cache or face threads changed threshold lighting at " +
                                     std::to_string(level) + ": raw=" +
                                     std::to_string((fast->raw - exact->raw).cwiseAbs().maxCoeff()) +
                                     ", direct=" +
                                     std::to_string((fast->direct - exact->direct).cwiseAbs().maxCoeff()) +
                                     ", layout=" + (fast->layout == exact->layout ? "same" : "different") +
                                     ", bytes=" +
                                     std::to_string((fast->bytes - exact->bytes).cwiseAbs().maxCoeff()));
    }
    // These are separate recoveries. Keep only the currently tested CUDA
    // session resident; the remaining uses of engine below are CPU-only.
    if (cuda) fixture_engine.reset();
    {
        Options uncached_options = options;
        uncached_options.cache = false;
        Profile uncached_profile;
        fs::create_directories(directory / "uncached");
        Engine uncached(bsp, uncached_options, uncached_profile, directory / "uncached");
        auto first = uncached.bake(lights), second = uncached.bake(lights);
        if (uncached_profile.probes != 2 || uncached_profile.probe_cache_hits ||
            uncached_profile.compiler.geometry_hits || uncached_profile.compiler.direct_hits ||
            uncached_profile.compiler.transfer_hits || uncached_profile.compiler.indirect_hits ||
            fs::exists(directory / "uncached" / "cache") ||
            (first->raw - reference->raw).cwiseAbs().maxCoeff() != 0 ||
            (second->raw - reference->raw).cwiseAbs().maxCoeff() != 0 ||
            (second->bytes - reference->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Uncached mode reused lighting or changed its result");
    }
    {
        const std::string world = "{\n\"classname\" \"worldspawn\"\n\"_minlight\" \".25\"\n}\n";
        BSP floor_bsp(room_fixture(world));
        if ((floor_bsp.floor.array() != 32).any())
            throw std::runtime_error("Worldspawn minimum light mismatch");
        BSP owner_bsp(room_fixture(world + "{\n\"model\" \"*0\"\n\"_minlight\" \".5\"\n}\n"
                                           "{\n\"model\" \"*0\"\n\"_minlight\" \".75\"\n}\n"));
        if ((owner_bsp.floor.array() != 64).any())
            throw std::runtime_error("Model owner minimum light mismatch");
        BSP point_bsp(room_fixture(world +
                                   "{\n\"classname\" \"light\"\n\"origin\" \"0 0 16\"\n\"_light\" \"40\"\n}\n"
                                   "{\n\"classname\" \"light_spot\"\n\"origin\" \"0 0 0\"\n\"angle\" "
                                   "\"-1\"\n\"_light\" \"30\"\n}\n"));
        Profile point_profile;
        Engine points(point_bsp, options, point_profile, directory);
        auto point_cold = points.bake(lights);
        auto point_fast = points.bake({}, true, false, &rad), point_exact = points.bake(lights, true, true);
        if (!point_profile.compiler.direct_hits ||
            (point_cold->raw - point_exact->raw).cwiseAbs().maxCoeff() != 0 ||
            (point_fast->raw - point_exact->raw).cwiseAbs().maxCoeff() != 0 ||
            (point_fast->bytes - point_exact->bytes).cwiseAbs().maxCoeff() != 0 ||
            (cuda && !point_profile.compiler.gpu_direct_calls))
            throw std::runtime_error("Point/spot direct cache changed lighting");
    }
    if (!cuda) {
        // Place a real QRAD sample on its RGB-average membership threshold.
        // Derivative bakes may freeze that mask; ordinary candidates must not.
        auto bright = engine.bake({{"~panel", {100, 100, 100}}});
        bool crossed = false;
        for (int row = 0; row < bright->direct.rows() && !crossed; ++row) {
            double level = 100 / bright->direct.row(row).mean();
            if (!std::isfinite(level) || level < 30 || level > 300) continue;
            float base_level = float(level * (1 - .00005));
            Emissions base_lights{{"~panel", {base_level, base_level, base_level}}};
            auto base = engine.bake(base_lights);
            auto changed = base_lights;
            changed["~panel"][0] += base_level * .0005f;
            auto normal = engine.bake(changed);
            if (normal->layout == base->layout) continue;
            auto frozen = engine.bake(changed, true, false, nullptr, &base->membership);
            if (frozen->layout != base->layout ||
                (frozen->raw.rightCols(2) - base->raw.rightCols(2)).cwiseAbs().maxCoeff() != 0)
                throw std::runtime_error("Frozen derivative changed another channel or its sampling structure");
            auto exact = engine.bake(changed, true, true);
            if ((normal->raw - exact->raw).cwiseAbs().maxCoeff() != 0 ||
                (normal->raw - frozen->raw).cwiseAbs().maxCoeff() == 0)
                throw std::runtime_error("Derivative-only sampling leaked into ordinary candidate lighting");
            Fit threshold;
            threshold.names = {"~panel"};
            threshold.values = RGB::Constant(1, 3, base_level);
            threshold.probe = base;
            auto before = profile.derivative_probes;
            derivatives(bsp, threshold, engine, profile, true);
            if (profile.derivative_probes - before > 3)
                throw std::runtime_error("Frozen sample threshold still required derivative fallback");
            crossed = true;
        }
        if (!crossed) throw std::runtime_error("Fixture did not exercise a sampling membership crossing");
    }
    for (int variant = 0; variant < 3; ++variant) {
        std::string world = "{\n\"classname\" \"worldspawn\"\n}\n";
        std::string sun = "{\n\"classname\" \"light_environment\"\n\"origin\" \"0 0 16\"\n"
                          "\"_light\" \"255 160 80 100\"\n\"pitch\" \"" +
                          std::string(variant == 2 ? "90" : "-90") + "\"\n}\n";
        sun += "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n\"_light\" \"30\"\n}\n";
        auto sky_work = directory / ("sky" + std::to_string(variant));
        fs::create_directories(sky_work);
        BSP sky_bsp(room_fixture(world + sun, false, variant != 0));
        Profile sky_profile;
        Engine sky_engine(sky_bsp, options, sky_profile, sky_work);
        auto cold = sky_engine.bake(lights);
        auto warm = sky_engine.bake({}, true, false, &rad);
        auto exact = sky_engine.bake(lights, true, true);
        Emissions changed{{"~panel", {120, 75, 30}}};
        auto modified = sky_engine.bake(changed);
        auto changed_exact = sky_engine.bake(changed, true, true);
        if (!sky_profile.compiler.direct_hits ||
            (cold->raw - exact->raw).cwiseAbs().maxCoeff() != 0 ||
            (warm->raw - exact->raw).cwiseAbs().maxCoeff() != 0 ||
            (warm->bytes - exact->bytes).cwiseAbs().maxCoeff() != 0 ||
            (modified->raw - changed_exact->raw).cwiseAbs().maxCoeff() != 0 ||
            (modified->bytes - changed_exact->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Skylight cache differs from CPU, variant " + std::to_string(variant));
        if (variant == 1) {
            auto without = sky_engine.bake(lights, false, true);
            if ((exact->raw - without->raw).cwiseAbs().maxCoeff() < 10)
                throw std::runtime_error("Sky fixture did not produce meaningful sunlight");
        }
    }
    if (!cuda) {
        // "wall" has no light-like name. Its weak blue channel must be found
        // from measured residuals, independently of the named panel emitter.
        Emissions colored{{"wall", {18, 23, 1.76f}}, {"~panel", {80, 50, 20}}};
        auto colored_reference = engine.bake(colored, true, true);
        Bytes colored_bytes = bsp.bytes;
        for (int i = 0; i < bsp.target.rows(); ++i)
            for (int c = 0; c < 3; ++c)
                colored_bytes[bsp.header.lumps[8].fileofs + i * 3 + c] = lm::checked_cast<unsigned char>(colored_reference->bytes(i, c));
        BSP colored_target(std::move(colored_bytes));
        auto colored_work = directory / "colored-discovery";
        fs::create_directories(colored_work);
        Profile colored_profile;
        Engine colored_recovery(colored_target, options, colored_profile, colored_work);
        auto colored_fit = bootstrap(colored_target, colored_recovery, colored_profile);
        auto wall = std::find(colored_fit.names.begin(), colored_fit.names.end(), "wall");
        if (wall == colored_fit.names.end())
            throw std::runtime_error("Recovery missed the unnamed weak-channel colored emitter");
        colored_fit = refine_precision(colored_target, colored_fit, colored_recovery,
                                       colored_profile, .35, true);
        if (quality(colored_target, *colored_fit.probe).mae > 1)
            throw std::runtime_error("Recovered colored-emitter recipe does not reproduce its fixture");
        colored_fit = formatted_fit(std::move(colored_fit), options.decimals, colored_recovery);
        auto exported = format_rad_output(format_rad(colored_fit, options.decimals));
        auto exported_probe = colored_recovery.bake({}, true, true, &exported);
        if ((exported_probe->raw - colored_fit.probe->raw).cwiseAbs().maxCoeff() != 0 ||
            (exported_probe->bytes - colored_fit.probe->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Final colored RAD export changed the verified lightmap");
    }
    if (!cuda) {
        // The emitting panel has no naming hint and every self-lit red luxel
        // clips. Only unsaturated spill onto the non-emitting walls constrains
        // its strength; clipped bytes must not become exact raw-light targets.
        BSP saturated_bsp(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n",
                                       false, false, "paint"));
        auto saturated_work = directory / "saturated-discovery";
        fs::create_directories(saturated_work);
        Profile saturated_profile;
        Engine saturated_engine(saturated_bsp, options, saturated_profile, saturated_work);
        auto saturated_reference = saturated_engine.bake({{"paint", {200, 0, 0}}}, true, true);
        size_t emitter_samples = 0, clipped_samples = 0, spill_samples = 0;
        Bytes measured = saturated_bsp.bytes;
        for (int i = 0; i < saturated_bsp.target.rows(); ++i) {
            if (saturated_bsp.faces[saturated_bsp.face_ids[i]].texture == "paint") {
                ++emitter_samples;
                clipped_samples += saturated_reference->bytes(i, 0) == 255;
            } else
                spill_samples += saturated_reference->bytes(i, 0) > 5 &&
                                 saturated_reference->bytes(i, 0) < 250;
            for (int c = 0; c < 3; ++c)
                measured[saturated_bsp.header.lumps[8].fileofs + i * 3 + c] =
                    lm::checked_cast<unsigned char>(saturated_reference->bytes(i, c));
        }
        if (!emitter_samples || clipped_samples != emitter_samples || spill_samples < 10)
            throw std::runtime_error("Saturated fixture lacks clipped self-light or unsaturated spill");
        BSP saturated_target(std::move(measured));
        auto recovery_work = saturated_work / "recovery";
        fs::create_directories(recovery_work);
        Engine saturated_recovery(saturated_target, options, saturated_profile, recovery_work);
        auto fit = bootstrap(saturated_target, saturated_recovery, saturated_profile);
        if (fit.names != std::vector<std::string>{"paint"})
            throw std::runtime_error("Saturated discovery missed paint or invented a wall emitter");
        fit = refine_precision(saturated_target, fit, saturated_recovery, saturated_profile, .35, true);
        fit = formatted_fit(std::move(fit), options.decimals, saturated_recovery);
        if (quality(saturated_target, *fit.probe).mae > 1 ||
            std::abs(fit.values(0, 0) - 200) > 2 || fit.values(0, 1) > 1 || fit.values(0, 2) > 1)
            throw std::runtime_error("Saturated recovery did not recover strength from neighboring spill");
        auto exported = format_rad_output(format_rad(fit, options.decimals));
        auto checked = saturated_recovery.bake({}, true, true, &exported);
        if ((checked->raw - fit.probe->raw).cwiseAbs().maxCoeff() != 0 ||
            (checked->bytes - fit.probe->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error("Saturated RAD export changed the validated lighting");

        // The same clipped red appearance caused by a known point light must
        // not invent texture emission. Baseline compiler lighting explains it.
        BSP point_bsp(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n"
            "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n"
            "\"_light\" \"255 0 0 10000\"\n}\n", false, false, "paint"));
        auto point_work = saturated_work / "point-control";
        fs::create_directories(point_work);
        Profile point_profile;
        Engine point_engine(point_bsp, options, point_profile, point_work);
        auto point_reference = point_engine.bake({}, true, true);
        point_bsp.target = point_reference->bytes;
        if (point_bsp.target.col(0).maxCoeff() != 255)
            throw std::runtime_error("Point-light control does not contain clipped red samples");
        auto point_fit = bootstrap(point_bsp, point_engine, point_profile);
        if (!point_fit.names.empty() || quality(point_bsp, *point_fit.probe).mae != 0)
            throw std::runtime_error("Known saturated point lighting invented texture emission");
    }
    if (!cuda) {
        Bytes measured = bsp.bytes;
        for (int i = 0; i < bsp.target.rows(); ++i)
            for (int c = 0; c < 3; ++c)
                measured[bsp.header.lumps[8].fileofs + i * 3 + c] = lm::checked_cast<unsigned char>(reference->bytes(i, c));
        BSP target(std::move(measured));
        Profile fitting;
        Engine recovery(target, options, fitting, directory);
        auto fit = bootstrap(target, recovery, fitting);
        if (fit.names.empty())
            throw std::runtime_error("Native recovery found no fixture emitter");
        fit = refine_precision(target, fit, recovery, fitting, .35, true);
        if (quality(target, *fit.probe).mae > 2)
            throw std::runtime_error("Native recovery could not fit the generated fixture");
        fit.values.row(0) = Eigen::RowVector3d(80.25, 50.2, 20.12);
        fit.probe = recovery.bake(emissions(fit.names, fit.values));
        AccuracyReport accuracy;
        LinearModel model;
        auto refined = refine_accuracy(target, fit, recovery, options, fitting, model, accuracy);
        if (accuracy.after.style0_exact < accuracy.before.style0_exact ||
            accuracy.after.mae > accuracy.before.mae ||
            (refined.values.row(0) - Eigen::RowVector3d(80, 50, 20)).cwiseAbs().maxCoeff() > .15)
            throw std::runtime_error("Byte consensus did not recover perturbed fixture emission");
        Fit gray;
        gray.names = {"~panel"};
        gray.values = RGB::Constant(1, 3, 25);
        gray.probe = recovery.bake(emissions(gray.names, gray.values));
        target.target = gray.probe->bytes;
        AccuracyReport gray_accuracy;
        LinearModel gray_model;
        gray =
            refine_accuracy(target, std::move(gray), recovery, options, fitting, gray_model, gray_accuracy);
        if (gray.recipes != std::vector<std::string>{"25"})
            throw std::runtime_error(
                "Rounding replaced an exact simple recipe with an equal-quality alternative");
    }
    std::cout << "Integrated compiler: memory-only probes, cache reuse and CPU reference agreement passed ("
              << options.backend << ")\n";
}
void native_compiler_self_test(const fs::path &directory, const std::string &family,
                               const std::string &backend) {
    BSP bsp(room_fixture());
    Options options;
    options.compiler = family;
    options.backend = backend;
    options.bounces = 3;
    options.workers = 2;
    original_grid_self_test(directory, options);
    Profile profile;
    auto fixture_engine = std::make_unique<Engine>(bsp, options, profile, directory);
    auto &engine = *fixture_engine;
    const auto selected_backend = engine.backend();
    bool cuda = engine.backend() == "cuda";
    if (backend == "auto")
        std::cout << "Automatic backend: " << engine.backend() << '\n';
    Emissions lights{{"~panel", {80, 50, 20}}};
    // The corruption test explicitly needs a disk artifact; ordinary ZHLT
    // CUDA recovery keeps its freshly constructed table on the device.
    engine.save_host_transfer_fixture(family == "zhlt" && cuda);
    auto original = engine.bake(lights);
    engine.save_host_transfer_fixture(false);
    std::string rad = "~panel 80 50 20\n";
    auto cached = engine.bake({}, true, false, &rad);
    auto gpu_calls = profile.compiler.gpu_calls;
    auto avx2_calls = profile.compiler.cpu_avx2_calls;
    if (profile.compiler.gpu_encode_calls != (cuda ? 2u : 0u) ||
        (cuda && !profile.compiler.gpu_encode_samples))
        throw std::runtime_error(family + " did not execute lightmap encoding on CUDA");
    if (profile.compiler.gpu_bounce_runs !=
        (cuda && !getenv("LM_AUDIT_GPU_GATHER") ? 2u : 0u))
        throw std::runtime_error(family + " did not execute its complete bounce loop on CUDA");
    if (profile.compiler.gpu_transfer_builds != (cuda ? 1u : 0u))
        throw std::runtime_error(family + " did not construct uncached visibility and transfers on CUDA");
    if (cuda && !profile.compiler.gpu_direct_calls)
        throw std::runtime_error(family + " did not evaluate direct lighting on CUDA");
    if (family == "vhlt" && (bool(profile.compiler.gpu_filter_calls) != cuda ||
                            bool(profile.compiler.gpu_filter_samples) != cuda))
        throw std::runtime_error("VHLT sample filter dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_feedback_calls) != cuda ||
                            bool(profile.compiler.gpu_feedback_patches) != cuda))
        throw std::runtime_error("VHLT patch feedback dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_face_finish_calls) != cuda ||
                            bool(profile.compiler.gpu_face_finish_patches) != cuda))
        throw std::runtime_error("VHLT face additions and style selection dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_sample_prep_calls) != cuda ||
                            bool(profile.compiler.gpu_cache_coordinate_points) != cuda))
        throw std::runtime_error("VHLT texture mapping and cache coordinate dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_smoothing_calls) != cuda || bool(profile.compiler.gpu_smoothing_edges) != cuda))
        throw std::runtime_error("VHLT smoothing geometry dispatch failed");
    if (family == "vhlt" && bool(profile.compiler.gpu_normal_points) != cuda)
        throw std::runtime_error("VHLT lighting normal dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_layout_calls) != cuda || bool(profile.compiler.gpu_layout_faces) != cuda))
        throw std::runtime_error("VHLT final lightmap layout dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_pvs_setup_calls) != cuda || bool(profile.compiler.gpu_leaf_points) != cuda))
        throw std::runtime_error("VHLT visibility setup and BSP leaf dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_triangulation_calls) != cuda || bool(profile.compiler.gpu_triangulation_patches) != cuda))
        throw std::runtime_error("VHLT interpolation construction dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_patch_geometry_calls) != cuda || bool(profile.compiler.gpu_patch_geometry_patches) != cuda))
        throw std::runtime_error("VHLT patch geometry dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_position_map_calls) != cuda || bool(profile.compiler.gpu_position_map_points) != cuda))
        throw std::runtime_error("VHLT position map dispatch failed");
    if (family == "vhlt" && (bool(profile.compiler.gpu_fragment_calls) != cuda || bool(profile.compiler.gpu_fragment_samples) != cuda))
        throw std::runtime_error("VHLT fragment placement dispatch failed");
    if (profile.compiler.gpu_indirect_calls != (cuda ? 2u : 0u))
        throw std::runtime_error(family + " did not evaluate interpolation on CUDA");
    if (profile.compiler.transfer_hits != 1)
        throw std::runtime_error(family + " did not reuse its native transfer cache");
    auto reference = engine.bake(lights, true, true);
    if (profile.compiler.cpu_avx2_calls != avx2_calls ||
        avx2_calls != ((!cuda && lm::cpu_avx2_enabled()) ? 6u : 0u))
        throw std::runtime_error(family + " AVX2 dispatch or CPU reference isolation failed");
    if (!original->complete || !reference->complete || !cached->complete ||
        (original->raw - cached->raw).cwiseAbs().maxCoeff() != 0 ||
        (original->bytes - cached->bytes).cwiseAbs().maxCoeff() != 0 ||
        (original->raw - reference->raw).cwiseAbs().maxCoeff() != 0 ||
        (original->bytes - reference->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error(family + " accelerated and CPU reference lighting differ");
    if (profile.compiler.gpu_calls != gpu_calls)
        throw std::runtime_error(family + " CPU reference used CUDA");
    if (cuda && (gpu_calls != 6 || profile.compiler.gpu_transfer_uploads + profile.compiler.gpu_transfer_handoffs != 1 ||
                 profile.compiler.gpu_transfer_reuses != 5))
        throw std::runtime_error(family + " did not gather all bounces and reuse CUDA transfers");
    {
        bool damaged = false;
        for (const auto &entry : fs::directory_iterator(directory / "cache")) {
            auto name = entry.path().filename().string();
            if (!name.starts_with("native-transfers-") || name.ends_with(".lock")) continue;
            std::fstream file(entry.path(), std::ios::binary | std::ios::in | std::ios::out);
            file.seekp(64);
            char invalid = 0;
            file.write(&invalid, 1);
            damaged = true;
            break;
        }
        if (!damaged) throw std::runtime_error("Missing native cache corruption fixture");
        auto misses = profile.compiler.transfer_misses;
        auto repaired = engine.bake({}, true, false, &rad);
        if (family == "zhlt" && cuda && profile.compiler.transfer_misses == misses) {
            // A healthy resident CUDA table does not read the damaged disk file.
            // Evict it with different geometry, then exercise disk verification.
            if ((repaired->raw - original->raw).cwiseAbs().maxCoeff() != 0 ||
                (repaired->bytes - original->bytes).cwiseAbs().maxCoeff() != 0)
                throw std::runtime_error("Resident ZHLT transfers changed after disk corruption");
            engine.bake({});
            misses = profile.compiler.transfer_misses;
            repaired = engine.bake({}, true, false, &rad);
        }
        if (profile.compiler.transfer_misses != misses + 1 ||
            (repaired->raw - original->raw).cwiseAbs().maxCoeff() != 0 ||
            (repaired->bytes - original->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error(family + " corrupt transfer cache was not safely rebuilt");
    }
    // Test the encoder against observed compiler bytes, not another copy of its formula.
    bsp.target = original->bytes;
    std::array<Matrix, 3> matrix;
    for (auto &channel : matrix)
        channel = Matrix::Zero(bsp.target.rows(), 1);
    auto objective = make_objective(bsp, original->raw, matrix, true);
    objective.objective = "interval";
    objective.margin = 0;
    Vector gradient;
    if (objective(Vector::Zero(3), gradient) > 1e-9)
        throw std::runtime_error(family + " raw samples do not match its byte encoder");
    auto saturated = engine.bake({{"~panel", {800, 500, 200}}});
    auto saturated_reference = engine.bake({{"~panel", {800, 500, 200}}}, true, true);
    if ((saturated->raw - saturated_reference->raw).cwiseAbs().maxCoeff() != 0 ||
        (saturated->bytes - saturated_reference->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error(family + " changed-emission CUDA/CPU samples differ");
    bsp.target = saturated->bytes;
    auto clipped_objective = make_objective(bsp, saturated->raw, matrix, true);
    clipped_objective.objective = "interval";
    clipped_objective.margin = 0;
    if (clipped_objective(Vector::Zero(3), gradient) > 1e-9)
        throw std::runtime_error(family + " saturated samples do not match its byte encoder");
    bsp.target = original->bytes;
    auto fit = bootstrap(bsp, engine, profile);
    if (fit.names.empty())
        throw std::runtime_error(family + " found no fixture emitter");
    fit = refine_precision(bsp, fit, engine, profile, .35, true);
    auto measured = quality(bsp, *fit.probe);
    if (measured.mae > .5 || (fit.values.row(0) - Eigen::RowVector3d(80, 50, 20)).cwiseAbs().maxCoeff() > 2)
        throw std::runtime_error(family + " could not recover known fixture emissions; MAE " +
                                 std::to_string(measured.mae));
    std::string text = format_rad(fit, options.decimals);
    auto formatted = engine.bake({}, true, true, &text);
    if (!formatted->complete || quality(bsp, *formatted).mae > .5)
        throw std::runtime_error(family + " formatted RAD did not reproduce the fixture");
    AccuracyReport accuracy;
    LinearModel model;
    fit = refine_accuracy(bsp, std::move(fit), engine, options, profile, model, accuracy);
    if (cuda && family == "vhlt" && (!profile.gpu_solver_runs || !profile.gpu_initializer_runs ||
        !profile.gpu_fit_evaluations || !profile.gpu_math || !profile.gpu_math->calls[LM_RECOVERY_QUALITY]))
        throw std::runtime_error("VHLT recovery did not execute CUDA initialization, fitting and accuracy calculations");
    if (accuracy.after.style0_exact < accuracy.before.style0_exact ||
        accuracy.after.mae > accuracy.before.mae + 1e-6)
        throw std::runtime_error(family + " byte refinement regressed the fixture");
    fixture_engine.reset(); // Remaining variants are independent recoveries.
    for (int variant = 0; variant < 6; ++variant) {
        bool rgb = (variant & 1) != 0, styled = (variant & 2) != 0;
        std::string entities = "{\n\"classname\" \"worldspawn\"\n}\n"
                               "{\n\"classname\" \"info_compile_parameters\"\n\"hlrad\" \"1\"\n"
                               "\"rgbtransfers\" \"" +
                               std::string(rgb ? "1" : "0") + "\"\n}\n";
        if (styled)
            entities += "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n"
                        "\"_light\" \"40 90 160 200\"\n\"style\" \"32\"\n}\n";
        BSP test_bsp(room_fixture(entities, false, false, "~panel", styled ? 32 : -1));
        auto local = options;
        local.cache = variant < 4;
        local.bounces = variant == 4 ? 0 : 3;
        auto work = directory / ("native-variant-" + std::to_string(variant));
        fs::create_directories(work);
        Profile measured;
        Engine test(test_bsp, local, measured, work);
        auto actual = test.bake(lights);
        if (local.cache) {
            auto warm = test.bake({}, true, false, &rad);
            if ((warm->raw - actual->raw).cwiseAbs().maxCoeff() != 0 ||
                (warm->bytes - actual->bytes).cwiseAbs().maxCoeff() != 0 || measured.compiler.transfer_hits != 1)
                throw std::runtime_error(family + " cached RGB/style transfers changed lighting");
        }
        auto expected = test.bake(lights, true, true);
        if (!actual->complete || !expected->complete ||
            (actual->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
            (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error(family + " RGB/style/zero-bounce CPU agreement failed (" +
                                     std::to_string(variant) + ")");
        auto expected_calls = uint64_t(local.bounces) * (local.cache ? 2 : 1);
        if (cuda && measured.compiler.gpu_calls != expected_calls)
            throw std::runtime_error(family + " RGB/style/zero-bounce CUDA dispatch failed");
        if (measured.compiler.cpu_avx2_calls !=
            (!cuda && lm::cpu_avx2_enabled() ? expected_calls : 0))
            throw std::runtime_error(family + " CUDA/AVX2/scalar priority failed");
    }
    if (cuda && !getenv("LM_AUDIT_GPU_GATHER")) {
        // A narrow styled spotlight initially reaches only part of the room.
        // Bouncing must introduce styles on other patches entirely on the GPU.
        BSP styled(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n"
            "{\n\"classname\" \"light_spot\"\n\"origin\" \"0 0 0\"\n\"angles\" \"0 0 0\"\n"
            "\"_cone\" \"15\"\n\"_cone2\" \"25\"\n\"_light\" \"40 90 160 400\"\n\"style\" \"32\"\n}\n",
            false, false, "~panel", 32));
        auto work = directory / "style-spread";
        fs::create_directories(work);
        Profile measured;
        Engine test(styled, options, measured, work);
        auto actual = test.bake(lights);
        auto expected = test.bake(lights, true, true);
        if (!actual->complete || !expected->complete || measured.compiler.gpu_bounce_runs != 1 ||
            measured.compiler.cpu_avx2_calls ||
            (actual->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
            (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error(family + " CUDA style propagation differs from the CPU reference");
    }
    if (cuda) {
        for (const char *spread : {"0", "7.5", "25"}) {
            const std::string entities = "{\n\"classname\" \"worldspawn\"\n}\n"
                "{\n\"classname\" \"light_environment\"\n\"origin\" \"0 0 0\"\n"
                "\"angles\" \"-45 30 0\"\n\"_light\" \"120 180 220 100\"\n"
                "\"_diffuse_light\" \"50 70 110 30\"\n\"_diffuse_light2\" \"100 60 30 15\"\n"
                "\"_spread\" \"" + std::string(spread) + "\"\n}\n"
                "{\n\"classname\" \"light_spot\"\n\"origin\" \"-24 16 8\"\n"
                "\"_light\" \"90 130 180 100\"\n\"target\" \"spot-target\"\n\"_cone\" \"12\"\n\"_cone2\" \"24\"\n}\n"
                "{\n\"classname\" \"info_target\"\n\"targetname\" \"spot-target\"\n\"origin\" \"16 -8 -32\"\n}\n";
            BSP sky_bsp(room_fixture(entities, false, true, "~panel", -1, true));
            auto local = options; local.cache = false; local.bounces = 0;
            auto work = directory / ("native-sun-" + std::string(spread)); fs::create_directories(work);
            Profile measured;
            Engine test(sky_bsp, local, measured, work);
            auto actual = test.bake(lights);
            auto expected = test.bake(lights, true, true);
            if (!actual->complete || !expected->complete ||
                (actual->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
                (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
                throw std::runtime_error(family + " CUDA sun/spot construction differs from CPU at spread " + spread);
        }
    }
    if (cuda && family != "zhlt") {
        const std::string base = "{\n\"classname\" \"worldspawn\"\n}\n"
            "{\n\"classname\" \"light\"\n\"origin\" \"-40 0 16\"\n\"_light\" \"40 70 130 160\"\n}\n"
            "{\n\"classname\" \"light\"\n\"origin\" \"40 0 0\"\n\"_light\" \"130 70 40 160\"\n\"style\" \"32\"\n}\n";
        const std::string copies = "{\n\"classname\" \"info_target\"\n\"targetname\" \"source\"\n\"origin\" \"-48 0 0\"\n}\n"
            "{\n\"classname\" \"info_target\"\n\"targetname\" \"middle\"\n\"origin\" \"48 0 0\"\n\"zhlt_copylight\" \"source\"\n}\n"
            "{\n\"classname\" \"info_target\"\n\"origin\" \"-16 32 0\"\n\"zhlt_copylight\" \"middle\"\n}\n";
        auto local = options; local.cache = false; local.bounces = 0;
        BSP copy_bsp(room_fixture(base + copies, false, false, "{panel", 32, true));
        BSP baseline_bsp(room_fixture(base, false, false, "{panel", 32, true));
        Emissions copy_lights{{"{panel", {80, 50, 20}}};
        auto work = directory / "model-light-copy"; fs::create_directories(work);
        Profile measured, baseline_profile;
        Engine test(copy_bsp, local, measured, work);
        auto reference_options = local; reference_options.backend = "cpu";
        Engine baseline(baseline_bsp, reference_options, baseline_profile, work);
        auto actual = test.bake(copy_lights);
        auto expected = test.bake(copy_lights, true, true);
        auto unchanged = baseline.bake(copy_lights, true, true);
        if (!actual->complete || !expected->complete ||
            (actual->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error(family + " CUDA model-light copies differ from CPU");
        if ((expected->bytes - unchanged->bytes).cwiseAbs().maxCoeff() == 0)
            throw std::runtime_error(family + " model-light fixture did not change any lightmap samples");
    }
    std::cout << family << ": " << selected_backend
              << " gathering, RGB/styles, transfer reuse, CPU agreement, encoder and known-emission recovery "
                 "passed\n";
}

// Lightmaps baked under non-default QRAD settings must lead recovery back to
// those settings: -extra and the patch size through the lightmaps' sampling and
// bounced light, the light scale through the fixed entity lights, a map
// compiled without bounced light through its darker shadows, and -gamma
// through the channel ratios of its coloured light (c4a1 has all of those).
struct QradSettingsCase {
    QradSettings truth;
    // Saturated entity lights alone, without the ~PANEL texture light: like
    // Xen's, their channel ratios measure -gamma in a small room.
    bool xen_lighting = false;
};
std::vector<QradSettingsCase> qrad_settings_cases() {
    QradSettings bright;
    bright.extra = true;
    bright.chop = 64;
    bright.scale = 1.2;
    QradSettings retail;
    retail.extra = false;
    retail.chop = 64;
    retail.scale = 1;
    QradSettings unbounced;
    unbounced.extra = true;
    unbounced.chop = unbounced.maxchop = 128;
    unbounced.scale = 1.3;
    unbounced.bounce = 0;
    // The seed's own layout and bounce: in this small room the lights are
    // close enough that -extra supersampling and bounced light change most
    // samples' colour mixture, which c4a1's large spaces do not show. The
    // other cases cover layout and bounce matching.
    QradSettings xen;
    xen.extra = false;
    xen.chop = xen.maxchop = 128;
    xen.scale = 1.8;
    xen.gamma = .6;
    return {{bright}, {retail}, {unbounced}, {xen, true}};
}
// A room lit by two entity lights and one texture light, or by two saturated
// entity lights, baked by the CPU reference under the given QRAD settings.
Bytes qrad_settings_fixture(const QradSettings &truth, bool xen_lighting, const fs::path &directory,
                            Options options) {
    options.compiler = "qrad";
    options.workers = 2;
    const std::string first = xen_lighting ? "255 80 30 90" : "255 200 150 90";
    const std::string second = xen_lighting ? "30 80 255 70" : "150 200 255 70";
    BSP bsp(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n"
                         "{\n\"classname\" \"light\"\n\"origin\" \"-40 -30 20\"\n\"_light\" \"" + first + "\"\n}\n"
                         "{\n\"classname\" \"light\"\n\"origin\" \"35 40 -45\"\n\"_light\" \"" + second + "\"\n}\n"));
    Bytes target = bsp.bytes;
    Profile profile;
    Engine engine(bsp, options, profile, directory);
    engine.set_qrad_settings(truth);
    auto baked = engine.bake(xen_lighting ? Emissions{} : Emissions{{"~panel", {40, 30, 20}}}, true, true);
    if (!baked->complete) throw std::runtime_error("QRAD settings fixture did not bake");
    for (int i = 0; i < bsp.target.rows(); ++i)
        for (int c = 0; c < 3; ++c)
            target[bsp.header.lumps[8].fileofs + i * 3 + c] = lm::checked_cast<unsigned char>(baked->bytes(i, c));
    return target;
}
// A ZHLT map baked without -extra, with four bounces, -scale 1.5 and
// -gamma 0.6 must lead recovery back to those settings through its entity-lit
// lightmaps; the two saturated lights let their channel ratios measure gamma. The
// closed room bounces light between all six walls; its 90 degree corners
// leave smoothing untouched.
void zhlt_settings_self_test(const fs::path &directory, Options options) {
    options.compiler = "zhlt";
    options.workers = 2;
    options.passes = 1;
    fs::create_directories(directory);
    NativeSettings truth;
    truth.extra = false;
    truth.bounce = 4;
    truth.scale = 1.5;
    truth.gamma = .6;
    BSP bsp(room_fixture("{\n\"classname\" \"worldspawn\"\n}\n"
                         "{\n\"classname\" \"light\"\n\"origin\" \"-40 -30 20\"\n\"_light\" \"255 120 60 90\"\n}\n"
                         "{\n\"classname\" \"light\"\n\"origin\" \"35 40 -45\"\n\"_light\" \"60 160 255 70\"\n}\n"));
    Bytes target = bsp.bytes;
    {
        Profile profile;
        Engine engine(bsp, options, profile, directory);
        engine.set_native_settings(truth);
        auto baked = engine.bake({}, true, true);
        if (!baked->complete) throw std::runtime_error("ZHLT settings fixture did not bake");
        for (int i = 0; i < bsp.target.rows(); ++i)
            for (int c = 0; c < 3; ++c)
                target[bsp.header.lumps[8].fileofs + i * 3 + c] = lm::checked_cast<unsigned char>(baked->bytes(i, c));
    }
    options.bsp = directory / "settings.bsp";
    options.output = directory / "settings.rad";
    options.profile = directory / "settings.json";
    atomic_write(options.bsp, std::string(target.begin(), target.end()));
    {
        std::ostringstream progress, output;
        struct Restore {
            std::streambuf *error, *out;
            ~Restore() { std::cerr.rdbuf(error); std::cout.rdbuf(out); }
        } restore{std::cerr.rdbuf(progress.rdbuf()), std::cout.rdbuf(output.rdbuf())};
        recover(options);
    }
    auto bytes = read_file(options.profile);
    std::string report(bytes.begin(), bytes.end());
    auto field = [&](const std::string &key, size_t from) {
        auto at = report.find("\"" + key + "\": ", from);
        if (at == std::string::npos) throw std::runtime_error("ZHLT settings report lacks " + key);
        at += key.size() + 4;
        return report.substr(at, report.find_first_of(",}", at) - at);
    };
    const auto selected = field("selected", report.find("\"zhlt_settings\": {"));
    const auto exact = field("exact_fraction", report.find("\"validation\": {"));
    if (selected != "\"" + truth.text() + "\"" || std::stod(exact) < .99)
        throw std::runtime_error("ZHLT settings matching selected " + selected + " for a map baked with " +
                                 truth.text() + " (exact " + exact + ")");
    std::cout << "ZHLT settings: recovered " << selected << " for " << truth.text() << '\n';
}
void qrad_settings_self_test(const fs::path &directory, Options options) {
    options.compiler = "qrad";
    options.workers = 2;
    options.passes = 1;
    fs::create_directories(directory);
    for (const auto &[truth, xen_lighting] : qrad_settings_cases()) {
        const auto target = qrad_settings_fixture(truth, xen_lighting, directory, options);
        options.bsp = directory / "settings.bsp";
        options.output = directory / "settings.rad";
        options.profile = directory / "settings.json";
        atomic_write(options.bsp, std::string(target.begin(), target.end()));
        std::ostringstream progress;
        struct Capture {
            std::streambuf *previous;
            ~Capture() { std::cerr.rdbuf(previous); }
        } capture{std::cerr.rdbuf(progress.rdbuf())};
        {
            std::ostringstream output;
            struct Output {
                std::streambuf *previous;
                ~Output() { std::cout.rdbuf(previous); }
            } quiet{std::cout.rdbuf(output.rdbuf())};
            recover(options);
        }
        auto bytes = read_file(options.profile);
        std::string report(bytes.begin(), bytes.end());
        auto field = [&](const std::string &key, size_t from = 0) {
            auto at = report.find("\"" + key + "\": ", from);
            if (at == std::string::npos) throw std::runtime_error("QRAD settings report lacks " + key);
            at += key.size() + 4;
            return report.substr(at, report.find_first_of(",}", at) - at);
        };
        auto selected = field("selected");
        const auto exact = field("exact_fraction", report.find("\"validation\": {"));
        const auto expected_chop = "-chop " + std::to_string(truth.chop) + " -maxchop";
        const auto expected_bounce = "-bounce " + std::to_string(truth.bounce) + " ";
        const auto expected_gamma = "-gamma " + truth.gamma_text() + " ";
        const auto scale_at = selected.find("-scale ");
        const double scale = scale_at == std::string::npos ? 0 : std::stod(selected.substr(scale_at + 7));
        if (selected.find(expected_chop) == std::string::npos || selected.find(expected_bounce) == std::string::npos ||
            selected.find(expected_gamma) == std::string::npos ||
            (selected.find("-extra") != std::string::npos) != truth.extra || std::abs(scale - truth.scale) > 1e-9 ||
            std::stod(exact) < .99)
            throw std::runtime_error("QRAD settings matching selected " + selected + " for a map baked with " +
                                     truth.text() + " (exact " + exact + ")");
        std::cout << "QRAD settings: recovered " << selected << " for " << truth.text() << '\n';
    }
}
void skip_lows_self_test(const fs::path &directory, Options options) {
    if (options.compiler == "auto")
        options.compiler = "qrad";
    options.workers = 2;
    options.passes = 1;
    fs::create_directories(directory);
    const auto family = options.compiler;
    const std::string stamp = family == "qrad" ? "" : "\"rad_compiler\" \"" + upper(family) + "\"\n";
    BSP bsp(room_fixture("{\n\"classname\" \"worldspawn\"\n" + stamp + "}\n"
                         "{\n\"classname\" \"light\"\n\"origin\" \"0 0 0\"\n"
                         "\"_light\" \"255 255 255 100\"\n}\n"));
    Profile profile;
    auto fixture_engine = std::make_unique<Engine>(bsp, options, profile, directory);
    auto &engine = *fixture_engine;
    const auto selected_backend = engine.backend_label();
    Fit mixed;
    mixed.names = {"wall", "~panel"};
    mixed.values.resize(2, 3);
    mixed.values << 8, 5, 2, 1200, 600, 300;
    mixed.probe = engine.bake(emissions(mixed.names, mixed.values));
    bsp.target = mixed.probe->bytes;
    auto filtered = skip_low_emitters(mixed, engine);
    auto expected = engine.bake({{"~panel", {1200, 600, 300}}}, true, true);
    if (filtered.names != std::vector<std::string>{"~panel"} || !filtered.probe->complete ||
        (filtered.probe->raw - expected->raw).cwiseAbs().maxCoeff() != 0 ||
        (filtered.probe->bytes - expected->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("Low-emission filtering did not rebake the retained light and entities");
    LinearModel model;
    AccuracyReport accuracy;
    filtered = refine_accuracy(bsp, std::move(filtered), engine, options, profile, model, accuracy);
    auto rad = format_rad_output(format_rad(filtered, options.decimals));
    auto checked = engine.bake({}, true, true, &rad);
    if (filtered.names != std::vector<std::string>{"~panel"} ||
        filtered.values.row(0).maxCoeff() < low_emission_cutoff || !checked->complete ||
        (checked->raw - filtered.probe->raw).cwiseAbs().maxCoeff() != 0 ||
        (checked->bytes - filtered.probe->bytes).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("Refining or formatting low-filtered lights changed the verified RAD");
    Fit rounded;
    rounded.names = {"~panel", "wall"};
    rounded.values = RGB::Constant(2, 3, 1200);
    rounded.recipes = {"127.5 0 0 1000", "1000 0 0"};
    rounded = formatted_fit(std::move(rounded), options.decimals, engine);
    auto rounded_expected = engine.bake({{"wall", {1000, 0, 0}}}, true, true);
    if (rounded.names != std::vector<std::string>{"wall"} ||
        (rounded.probe->raw - rounded_expected->raw).cwiseAbs().maxCoeff() != 0)
        throw std::runtime_error("RAD formatting filtered nominal brightness instead of decoded emission");

    // Exercise the CLI recovery path when every texture light is below the
    // cutoff. Entity lighting must remain, and default recovery must still find
    // the real weak emitter. The source file must survive both runs unchanged.
    auto low = engine.bake({{"~panel", {80, 50, 20}}}, true, true);
    Bytes target = bsp.bytes;
    for (int i = 0; i < bsp.target.rows(); ++i)
        for (int c = 0; c < 3; ++c)
            target[bsp.header.lumps[8].fileofs + i * 3 + c] =
                lm::checked_cast<unsigned char>(low->bytes(i, c));
    options.bsp = directory / "low.bsp";
    options.output = directory / "filtered.rad";
    options.profile = directory / "filtered.json";
    atomic_write(options.bsp, std::string(target.begin(), target.end()));
    std::ostringstream progress;
    struct Capture {
        std::streambuf *previous;
        ~Capture() { std::cerr.rdbuf(previous); }
    } capture{std::cerr.rdbuf(progress.rdbuf())};
    fixture_engine.reset(); // Release the completed fixture before CLI recoveries.
    options.compiler = "auto";
    recover(options);
    options.compiler = family;
    auto report_bytes = read_file(options.profile);
    std::string report(report_bytes.begin(), report_bytes.end());
    const auto detection_method = family == "qrad" ? "qrad_fallback" : "bsp_fingerprint";
    if (report.find("\"compiler\": \"" + family + "\"") == std::string::npos ||
        report.find("\"compiler_selection\": {\"automatic\": true, \"method\": \"" + std::string(detection_method) +
                    "\", \"identity_proven\": false, \"probes\": 0") == std::string::npos ||
        progress.str().find("Detecting compiler") != std::string::npos ||
        progress.str().find("fingerprint") != std::string::npos)
        throw std::runtime_error("Automatic recovery did not select its compiler quietly from BSP fingerprints");
    if (report.find("\"validation_backend\": \"" + lower(selected_backend) + "_uncached\"") ==
        std::string::npos)
        throw std::runtime_error("Normal validation changed the selected acceleration backend");
    if (!read_file(options.output).empty() || report.find("\"derivative_probes\": 0") == std::string::npos ||
        report.find("\"skip_lows\": true") == std::string::npos)
        throw std::runtime_error("Recovery refined or exported a skipped low emitter");
    options.skip_lows = false;
    options.output = directory / "default.rad";
    options.profile.clear();
    recover(options);
    if (read_file(options.output).empty() || read_file(options.bsp) != target)
        throw std::runtime_error("Low-emission option changed default recovery or the input BSP");
    std::cout << options.compiler << ": skip-lows filtering, refinement, export and CPU agreement passed\n";
}
void help() {
    std::cout << "RadBruter - recover texture lights from a GoldSrc BSP\n\n"
              << "Usage: radbruter map[.bsp] [-o lights.rad]\n\n"
              << "Compiler, CUDA/CPU and thread count are detected automatically.\n"
              << "Default output: output/<map>.rad. Live progress updates in place.\n\n"
              << "WADs beside the map or executable are found automatically.\n"
              << "Recovery starts automatically with accuracy refinement and validation.\n\n"
              << "  -o, --output FILE   Save the recovered RAD here\n"
              << "      --waddir PATH  Search a WAD folder or game root and its mod folders\n"
              << "                    Spaces work with or without quotes; repeat for more folders\n"
              << "      --skip-lows    Skip texture lights with emission below 1000\n"
              << "  -qrad              Force QRAD\n"
              << "  -zhlt              Force ZHLT\n"
              << "  -vhlt              Force VHLT\n"
              << "  -sdhlt             Force SDHLT\n"
              << "      --qrad-settings \"OPTIONS\"  Use these original QRAD options instead of\n"
              << "                    matching them, e.g. \"-extra -scale 1.1\" or \"defaults\"\n"
              << "      --zhlt-settings \"OPTIONS\"  Use these original ZHLT hlrad options instead of\n"
              << "                    matching them, e.g. \"-extra -bounce 16 -smooth 80\" or \"defaults\"\n"
              << "      --evaluate-rad FILE  Bake FILE with --qrad-settings and report its agreement\n"
              << "      --backend auto|cpu|cuda  Select the processing backend\n"
              << "      --threads N    Limit CPU threads (CUDA batch width is automatic)\n"
              << "      --profile FILE Save timings, counters and optimizer stall reasons\n"
              << "  -v, --verbose       Show detailed diagnostics\n"
              << "  -h, --help          Show this help\n";
}
Options parse(int argc, char **argv) {
    Options options;
    options.compiler = "auto";
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        auto value = [&]() {
            if (++i == argc)
                throw std::runtime_error("Missing value after " + flag);
            return std::string(argv[i]);
        };
        auto integer = [&]() {
            const auto text = value();
            int result;
            auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
            if (error != std::errc{} || end != text.data() + text.size())
                throw std::runtime_error("Expected an integer after " + flag);
            return result;
        };
        if (flag == "--output" || flag == "-o")
            options.output = fs::weakly_canonical(fs::absolute(value()));
        else if (flag == "--profile")
            options.profile = fs::weakly_canonical(fs::absolute(value()));
        else if (flag == "--backend")
            options.backend = value();
        else if (flag == "--compiler")
            options.compiler = lower(value());
        else if (flag == "-qrad" || flag == "-zhlt" || flag == "-vhlt" || flag == "-sdhlt")
            options.compiler = flag.substr(1);
        else if (flag == "--waddir") {
            options.wad_dirs.push_back(lm::wad_search::argument(argc, argv, i));
        } else if (flag == "--skip-lows")
            options.skip_lows = true;
        else if (flag == "--bounces")
            options.bounces = integer();
        else if (flag == "--qrad-smooth")
            options.qrad_smooth = integer();
        else if (flag == "--threads" || flag == "--workers")
            options.workers = integer();
        else if (flag == "--decimals")
            options.decimals = integer();
        else if (flag == "--no-cache")
            options.cache = false;
        else if (flag == "--independent-probes")
            options.batched = false;
        else if (flag == "--no-frozen-derivatives")
            options.frozen_derivatives = false;
        else if (flag == "--verbose" || flag == "-v")
            options.verbose = true;
        else if (flag == "--self-test")
            options.self_test = true;
        else if (flag == "--evaluate-rad")
            options.evaluate_rad = fs::weakly_canonical(fs::absolute(value()));
        else if (flag == "--dump-samples")
            options.dump_samples = fs::weakly_canonical(fs::absolute(value()));
        else if (flag == "--qrad-flags")
            options.qrad_flags = value();
        else if (flag == "--native-flags")
            options.native_flags = value();
        else if (flag == "--zhlt-settings") {
            options.zhlt_settings = value();
            NativeSettings::parse(options.zhlt_settings);
        }
        else if (flag == "--no-settings-search")
            options.settings_search = false;
        else if (flag == "--passes")
            options.passes = integer();
        else if (flag == "--qrad-settings") {
            options.qrad_settings = value();
            QradSettings::parse(options.qrad_settings);
        }
        else if (!flag.starts_with('-') && options.bsp.empty())
            options.bsp = fs::weakly_canonical(fs::absolute(flag));
        else
            throw std::runtime_error("Unknown argument: " + flag);
    }
    if (options.backend != "auto" && options.backend != "cpu" && options.backend != "cuda")
        throw std::runtime_error("Backend must be auto, cpu or cuda");
    if (options.compiler == "schlt" || options.compiler == "p2rad")
        throw std::runtime_error(options.compiler + " has no integrated backend; P2RAD is not SCHLT");
    if (options.compiler != "auto" && options.compiler != "qrad" && options.compiler != "zhlt" &&
        options.compiler != "vhlt" && options.compiler != "sdhlt")
        throw std::runtime_error("Compiler must be auto, qrad, zhlt, vhlt or sdhlt");
    if (options.bounces < -1 || options.bounces > 100)
        throw std::runtime_error("Invalid bounce count");
    if (options.qrad_smooth < 0 || options.qrad_smooth > 180)
        throw std::runtime_error("Invalid QRAD smoothing angle");
    if (options.qrad_smooth != 45 && options.compiler != "qrad")
        throw std::runtime_error("A QRAD smoothing override requires --compiler qrad");
    if (options.explicit_qrad_settings() && options.compiler != "qrad" && options.compiler != "auto")
        throw std::runtime_error("QRAD settings require the QRAD compiler");
    if (options.workers < 0 || options.workers > 64 || options.passes < 0 || options.passes > 10 ||
        options.decimals < 0 || options.decimals > 9)
        throw std::runtime_error("Invalid thread/pass/decimal limit");
    if (!options.self_test) {
        if (!options.bsp.empty() && options.bsp.extension().empty()) options.bsp += ".bsp";
        if (options.bsp.empty() || lower(options.bsp.extension().string()) != ".bsp" ||
            !fs::is_regular_file(options.bsp))
            throw std::runtime_error("Supply an existing .bsp file");
        if (options.output.empty())
            options.output = fs::weakly_canonical(root / "output" / (options.bsp.stem().string() + ".rad"));
        if (lower(options.output.extension().string()) != ".rad")
            throw std::runtime_error("Output must be a .rad file");
        if (!options.profile.empty() && (options.profile == options.bsp || options.profile == options.output))
            throw std::runtime_error("Profile must have a separate destination");
    }
    return options;
}
#include "wad_search_tests.h"
} // namespace

RB_APPLICATION_MAIN(int argc, char **argv) {
    try {
#ifndef RB_GPU_TESTS
        if (auto result = lm::dispatch_avx2("radbruter", argc, argv)) return *result;
#endif
        lm::initialize_process();
        if (argc == 2 && std::string(argv[1]) == "--cpu-pipeline-self-test") {
            lm::cpu_self_test();
            numerical_self_test();
            std::cout << "CPU engine ISA: " << lm::cpu_engine_isa() << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--write-qrad-settings-fixtures") {
            // Development aid: the self-test's fixture maps, for manual recoveries.
            TempDir work;
            Options options;
            fs::create_directories(argv[2]);
            for (const auto &[truth, xen_lighting] : qrad_settings_cases()) {
                auto bytes = qrad_settings_fixture(truth, xen_lighting, work.path, options);
                auto name = "fixture" + std::string(truth.extra ? "-extra" : "") + "-chop" + std::to_string(truth.chop) +
                            "-scale" + truth.scale_text() + "-bounce" + std::to_string(truth.bounce) +
                            "-gamma" + truth.gamma_text() + (xen_lighting ? "-xen" : "") + ".bsp";
                atomic_write(fs::path(argv[2]) / name, std::string(bytes.begin(), bytes.end()));
                std::cout << name << '\n';
            }
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--wad-search-self-test") {
            wad_search_self_test();
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--transport-self-test") {
            if (std::string(argv[2]) != "space \"quoted\" trailing\\")
                throw std::runtime_error("Worker argument quoting failed");
            auto bytes = read_fd(120);
            write_all(1, bytes.data(), bytes.size());
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--sleep-self-test") {
            std::this_thread::sleep_for(std::chrono::seconds(60));
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--stream-self-test") {
            FD stream(lm::connect_stream(argv[2]));
            Bytes bytes(256 * 1024);
            read_all(stream.fd, bytes.data(), bytes.size());
            write_all(stream.fd, bytes.data(), bytes.size());
            return 0;
        }
        std::signal(SIGINT, cancel_handler);
        std::signal(SIGTERM, cancel_handler);
#ifndef _WIN32
        std::signal(SIGPIPE, SIG_IGN);
#endif
        if (argc > 1 && std::string(argv[1]) == "--qrad-worker") {
            if (!getenv("LM_NO_BSP_WRITE") || !getenv("LM_BSP_INPUT") || !getenv("LM_RESULT_FD"))
                throw std::runtime_error("Compiler workers must be started through the native runner");
            for (int i = 2; i + 1 < argc; ++i)
                if (std::string(argv[i]) == "-lights" && !inside_project(argv[i + 1]))
                    throw std::runtime_error("RAD files must stay inside this project");
            // Worker signals terminate immediately; the parent owns cleanup.
            std::signal(SIGINT, SIG_DFL);
            std::signal(SIGTERM, SIG_DFL);
            return qrad_main(argc - 1, argv + 1);
        }
        if (argc == 3 && std::string(argv[1]) == "--gpu-service") {
            if (!inside_project(argv[2]))
                throw std::runtime_error("GPU socket must stay inside the project");
            std::signal(SIGINT, SIG_DFL);
            std::signal(SIGTERM, SIG_DFL);
            try { return lm::gpu_service(argv[2]); }
            catch (const lm::GpuUnavailable &e) {
                std::cerr << e.what() << '\n'; return lm::gpu_unavailable_exit;
            }
        }
        if (argc == 1 || (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))) {
            help();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--cpu-benchmark") {
            lm::cpu_benchmark();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--cpu-self-test") {
            lm::cpu_self_test();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bsp-input-self-test") {
            TempDir work;
            bsp_input_self_test(work.path);
            return 0;
        }
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--detection-self-test") {
            TempDir work;
            detection_self_test(work.path);
            if (argc == 3) {
                const auto start = Clock::now();
                BSP bsp(read_file(argv[2]));
                Profile profile;
                Options options; options.compiler = "auto";
                const auto selection = select_compiler(bsp, options, profile);
                std::cout << fs::path(argv[2]).filename().string() << ": " << upper(selection.compiler)
                          << " (" << selection.method << ", " << selection.fingerprint.confidence << "); "
                          << seconds(start) * 1000 << " ms including BSP load; "
                          << selection.elapsed * 1000 << " ms fingerprint scan; " << profile.probes << " bakes\n";
                for (const auto &evidence : selection.fingerprint.evidence) std::cout << "  " << evidence << '\n';
            }
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--zhlt-geometry-self-test") {
            TempDir work;
            zhlt_geometry_self_test(work.path);
            return 0;
        }
        if (argc >= 2 && argc <= 4 && std::string(argv[1]) == "--qrad-style-layout-self-test") {
            TempDir work;
            qrad_style_layout_self_test(work.path);
            std::string rad;
            if (argc == 4) { auto bytes = read_file(argv[3]); rad.assign(bytes.begin(), bytes.end()); }
            if (argc >= 3) pvs_map_self_test(work.path / "map", "qrad", argv[2], argc == 4 ? &rad : nullptr, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--cuda-encoding-self-test") {
            lm::gpu_encoding_self_test();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--qrad-geometry-cache-self-test") {
            lm::qrad_geometry_cache_self_test();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--qrad-interpolation-self-test") {
            lm::qrad_interpolation_self_test();
            std::cout << "QRAD CUDA interpolation: more than 2048 points, preserved patch order and fresh workspace passed\n";
            return 0;
        }
        if (argc >= 3 && argc <= 5 && std::string(argv[1]) == "--pvs-self-test") {
            TempDir work;
            pvs_self_test(work.path, argv[2]);
            std::string rad;
            if (argc == 5) {
                auto bytes = read_file(argv[4]);
                rad.assign(bytes.begin(), bytes.end());
            }
            if (argc >= 4) pvs_map_self_test(work.path / "map", argv[2], argv[3], argc == 5 ? &rad : nullptr);
            return 0;
        }
        auto options = parse(argc, argv);
        if (options.self_test) {
            TempDir work;
            lm::cpu_self_test();
            numerical_self_test();
            bsp_grid_self_test();
            accuracy_self_test();
            process_self_test(work.path);
            lm::cache_self_test(work.path / "cache");
            fs::create_directory(work.path / "compiler");
            if (options.skip_lows)
                skip_lows_self_test(work.path / "compiler", options);
            else if (options.compiler == "auto" || options.compiler == "qrad") {
                compiler_self_test(work.path / "compiler", options.backend);
                qrad_settings_self_test(work.path / "settings", options);
            }
            else {
                native_compiler_self_test(work.path / "compiler", options.compiler, options.backend);
                if (options.compiler == "zhlt") zhlt_settings_self_test(work.path / "settings", options);
            }
            return 0;
        }
        if (!options.evaluate_rad.empty()) evaluate(options);
        else recover(options);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << (cancelled ? "Cancelled; temporary files removed.\n"
                                : "Error: " + std::string(e.what()) + "\n");
        return cancelled ? 130 : 1;
    }
}
