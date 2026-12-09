#pragma once
#include <stddef.h>
#include <stdint.h>
#include "gpu_types.h"
#include "fit_solver_types.h"
#include "fit_nnls_types.h"

#ifdef __cplusplus
extern "C" {
#endif
int lm_qrad_texlight_begin(void *file);
int lm_qrad_texlight_read(char *scan, unsigned size);
int lm_qrad_texlight_next(unsigned arguments, float *r, float *g, float *b, float brightness);
void lm_qrad_texlight_end(void);

enum lm_phase {
    LM_LOAD,
    LM_GEOMETRY,
    LM_DIRECT,
    LM_TRANSFERS,
    LM_BOUNCE,
    LM_ENCODE,
    LM_WRITE,
    LM_PHASE_COUNT
};
enum lm_result_protocol {
    LM_QRAD_RESULT_MAGIC = 0x4c4d5268,
    LM_NATIVE_RESULT_MAGIC = 0x4c4d5269
};
enum lm_native_stage { LM_NATIVE_SAMPLES, LM_NATIVE_DIRECT, LM_NATIVE_FACES, LM_NATIVE_INTERPOLATION, LM_NATIVE_BOUNCES, LM_NATIVE_STAGE_COUNT };
enum { LM_NATIVE_SEPARABLE = 1, LM_NATIVE_ACHROMATIC = 2 };
typedef struct lm_stats {
    double seconds[LM_PHASE_COUNT];
    double cpu_seconds[LM_PHASE_COUNT];
    uint64_t geometry_hits, transfer_hits, transfer_misses;
    uint64_t cache_read_bytes, cache_write_bytes, gpu_calls, gpu_bytes;
    uint64_t direct_hits, direct_misses;
    double gpu_seconds;
    uint64_t gpu_direct_calls, gpu_direct_pairs, gpu_direct_uncertain;
    uint64_t direct_overflows, cache_lock_contentions;
    uint64_t gpu_trace_calls, gpu_trace_rays, gpu_trace_uncertain;
    uint64_t indirect_hits, indirect_misses;
    uint64_t gpu_indirect_calls, gpu_indirect_samples, gpu_indirect_uncertain;
    uint64_t gpu_scene_uploads, gpu_transfer_uploads, gpu_plan_uploads;
    uint64_t gpu_transfer_reuses, cache_verified_bytes;
    uint64_t cpu_avx2_calls, cpu_avx2_patches;
    uint64_t prep_parallel_passes, prep_max_threads;
    uint64_t visibility_reused_rays, visibility_new_rays, visibility_cache_hits;
    uint64_t gpu_encode_calls, gpu_encode_samples;
    uint64_t gpu_bounce_runs;
    uint64_t gpu_transfer_builds;
    uint64_t gpu_direct_queries, gpu_batch_capacity, gpu_connection_wait_ns, gpu_direct_faces;
    double native_seconds[LM_NATIVE_STAGE_COUNT], native_gpu_seconds[LM_NATIVE_STAGE_COUNT];
    uint64_t gpu_direct_cache_hits, gpu_direct_cached_pairs;
    uint64_t native_channel_separable; // LM_NATIVE_* certificate bits; wire size is unchanged.
    uint64_t gpu_transfer_handoffs;
    uint64_t gpu_filter_calls, gpu_filter_samples;
    uint64_t gpu_feedback_calls, gpu_feedback_patches;
    uint64_t gpu_face_finish_calls, gpu_face_finish_patches;
    uint64_t gpu_compose_calls, gpu_compose_rows;
    uint64_t gpu_sample_prep_calls, gpu_sample_prep_faces, gpu_cache_coordinate_calls, gpu_cache_coordinate_points;
    uint64_t gpu_smoothing_calls, gpu_smoothing_edges;
    uint64_t gpu_normal_calls, gpu_normal_points;
    uint64_t gpu_layout_calls, gpu_layout_faces;
    uint64_t gpu_pvs_setup_calls, gpu_leaf_calls, gpu_leaf_points;
    uint64_t gpu_triangulation_calls, gpu_triangulation_patches;
    uint64_t gpu_patch_geometry_calls, gpu_patch_geometry_patches;
    uint64_t gpu_position_map_calls, gpu_position_map_points;
    uint64_t gpu_fragment_calls, gpu_fragment_samples;
} lm_stats;

void lm_mark(int phase);
void lm_initialize(void);
int lm_thread_count(int requested);
void lm_thread_lock(void);
void lm_thread_unlock(void);
int lm_thread_work(void);
void lm_run_threads(int count, int show, int individual, void (*function)(int));
void lm_set_visbit(unsigned int bit);
void lm_visibility_begin(size_t matrix_bytes);
int lm_visibility_cached(unsigned int from, unsigned int to);
void lm_visibility_thread_done(void);
void lm_visibility_finish(size_t matrix_bytes);
int lm_original_grid(int face, int *mins, int *size);
int lm_qrad_original_styles(int face, unsigned char *styles);
int lm_qrad_style_allowed(int face, int style);
extern int lm_reference_mode;
extern int lm_audit_gpu_direct;
typedef struct lm_direct_hit {
    uint32_t light;
    union { float ratio; uint32_t sky; };
} lm_direct_hit;
#define LM_SKY_DIRECT 0x80000000u
#define LM_SKY_DIFFUSE 0x40000000u
#define LM_LIGHT_INDEX 0x3fffffffu
void lm_build_facelights(void);
int lm_direct_lookup(int face, int point, const lm_direct_hit **hits, uint32_t *count);
void lm_direct_record(int face, uint32_t light, float ratio);
void lm_direct_record_sky(int face, uint32_t light, const float *value, int diffuse);
const float *lm_direct_sky(int face, uint32_t index);
int lm_direct_recording(void);
int lm_direct_prepass(void);
void lm_gpu_direct_group(int face, int sample, const float *position);
int lm_gpu_direct_query(int face, int point, const float *position, const float *normal, int leaf, int weight);
void lm_accept_direct_face(int face, int count, const LMQradDirectGroup *groups,
                          const void *light, unsigned int light_styles, const unsigned char *styles);
void lm_add_direct_ray(int face, unsigned int light, const float *position, const float *origin);
void lm_collect_direct(int face, int point, const float *position, const float *normal);
int lm_direct_visibility(int face, int point, unsigned int light, const float *position, const float *normal);
int lm_enqueue_patch_ray(int node, const float *start, const float *stop, unsigned int bit);
void lm_flush_patch_rays(void);
int lm_sample_membership(int face, int sample, int included);
int lm_emission_class(const float *emission);
int lm_geometry_load(void *data, size_t size);
void lm_geometry_save(const void *data, size_t size);
int lm_gpu_geometry(void);
int lm_gpu_create_lights(void);
void lm_accept_qrad_lights(const LMQradDirectLight *lights, const unsigned char *active, unsigned int count);
void lm_accept_qrad_edges(const LMQradGeometryEdgeResult *edges, unsigned int count);
int lm_qrad_edges_equal(const LMQradGeometryEdgeResult *edges, unsigned int count);
int lm_transfers_load(void);
void lm_transfers_save(void);
int lm_gpu_transfers(void);
int lm_gpu_gather(void);
int lm_gpu_bounces(void);
int lm_gpu_bounced(void);
int lm_cpu_gather(void);
void lm_build_indirect(void);
int lm_indirect_ready(void);
int lm_indirect_sample(int face, int sample, float *result);
int lm_cuda_encoding_enabled(void);
int lm_defer_encoding(int face, int slot, int sample, int styles, int count,
                      const float *direct, const float *indirect, float floor);
int lm_defer_face_encoding(int face, int count, int styles, const float *const *direct,
                          size_t stride, float floor);
int lm_face_sample_count(int face);
const float *lm_face_sample_position(int face, int sample);
void lm_prepare_indirect_plan(LMIndirectSample *plans, const uint32_t *offsets);
void lm_reference_plan_samples(const float *normal, const uint32_t *order, unsigned points,
                               const float *positions, unsigned samples, LMIndirectSample *plans);
void lm_evaluate_indirect(const LMIndirectSample *plan, float *result);
void lm_finish(void);
int qrad_main(int argc, char **argv);

#ifdef __cplusplus
}
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "recovery_math_types.h"
namespace lm {
std::vector<double> gpu_recovery_difference(const std::filesystem::path &socket, unsigned rows,
    const double *base, const double *plus, const double *minus, const double *positive,
    const double *negative, unsigned flags, unsigned channel = 3);
std::vector<double> gpu_recovery_scale(const std::filesystem::path &socket, unsigned rows,
    unsigned columns, const double *matrix, const double *scale);
bool gpu_recovery_matches(const std::filesystem::path &socket, unsigned rows, unsigned columns,
    const double *base, const double *actual, const double *const *matrices,
    const double *values, const double *origin);
LMRecoveryQuality gpu_recovery_quality(const std::filesystem::path &socket, unsigned rows,
    const double *bytes, const double *target, const unsigned char *flags, const double *previous = nullptr);
LMRecoveryEncoder gpu_recovery_encoder(const std::filesystem::path &socket, LMRecoveryEncoding config);
std::vector<LMRecoveryScore> gpu_recovery_recipes(const std::filesystem::path &socket, unsigned rows,
    unsigned count, const double *raw, const double *const *derivative, const double *candidates,
    const double *origin, const double *floor, const double *target, const unsigned char *flags,
    const LMRecoveryEncoder &encoder);
LMRecoveryPlateau gpu_recovery_plateau(const std::filesystem::path &socket, unsigned rows,
    const double *raw, const double *floor, const double *target, const double *derivative,
    const unsigned char *flags, const LMRecoveryEncoder &encoder, unsigned channel, double lo, double hi);
std::vector<double> gpu_recovery_residual(const std::filesystem::path &socket, unsigned rows,
    unsigned columns, const double *base, const double *target, const double *const *matrices,
    const double *values, LMRecoveryEncoding encoding, bool native);
std::vector<double> gpu_recovery_update(const std::filesystem::path &socket, unsigned rows,
    const double *raw, const double *derivative, unsigned channel, double step);
// The ordered consensus sweep keeps its full lighting/model arrays in VRAM.
// Destroy the session before requesting a compiler bake from the same service.
class GpuRecoveryConsensus {
    struct Impl;
    std::unique_ptr<Impl> impl;
  public:
    uint64_t uploaded_bytes = 0;
    GpuRecoveryConsensus(const std::filesystem::path &socket, unsigned rows, unsigned columns,
        const double *raw, const double *floor, const double *target, const double *const *matrices,
        const unsigned char *flags, const LMRecoveryEncoder &encoder);
    ~GpuRecoveryConsensus();
    LMRecoveryPlateau plateau(unsigned column, unsigned channel, double lo, double hi);
    void update(unsigned column, unsigned channel, double step);
    std::vector<double> read();
};
std::vector<double> gpu_nnls(const std::filesystem::path &socket, LMFitNnlsConfig config,
                             const double *matrix, const double *target, double &seconds,
                             const LMFitNnlsRow *rows = nullptr);
std::vector<LMEncodeResult> gpu_encode(const std::filesystem::path &socket, const LMEncodeConfig &config,
                                     const std::vector<LMEncodeSample> &samples, double &seconds,
                                     const std::vector<LMEncodeJitterGroup> &groups = {});
class GpuFitter {
    struct Impl;
    std::unique_ptr<Impl> impl;
  public:
    uint64_t evaluations = 0, uploaded_bytes = 0, solver_checkpoints = 0;
    double device_seconds = 0;
    GpuFitter(const std::filesystem::path &socket, uint64_t model, LMFitConfig config,
              const double *base, const double *target, const double *floor,
              const double *const *matrices);
    ~GpuFitter();
    double evaluate(const double *x, double *gradient);
    LMFitSolveState minimize(LMFitSolveConfig config, double *x, const double *lo, const double *hi,
                             const std::function<void()> &progress = {}, bool single_step_reference = false);
};
std::string sha256(const void *data, size_t size);
int gpu_service(const std::filesystem::path &socket);
void gpu_self_test();
void gpu_encoding_self_test();
void vhlt_sample_propagation_self_test();
void zhlt_texlight_self_test();
void qrad_interpolation_self_test();
void qrad_geometry_error_self_test();
void qrad_geometry_cache_self_test();
void cache_self_test(const std::filesystem::path &directory);
} // namespace lm
#endif
