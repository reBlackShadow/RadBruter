#pragma once
#include <cstdint>

// Shared, fixed-width metadata for the separately linked upstream RAD workers.
struct CompilerEncoding {
    double scale[3] = {1.1, 1.1, 1.1};
    double gamma[3] = {.5, .5, .5};
    double preclip = 255, postclip = 255, minimum = 0, rounding = 0;
    double direct_scale = 2, casting_threshold = 25;
    uint32_t bounces = 1, reserved = 0;
};
struct CompilerBoundary {
    int32_t face = 0;
    float weight[3] = {1.0f / 3, 1.0f / 3, 1.0f / 3};
};
struct ZhltLocalSample {
    float direct[3]{}, indirect[3]{};
};

#ifdef LM_NATIVE_WORKER
void lm_native_loaded();
void lm_native_structure();
void lm_native_sample(int face, int slot, int sample, int count, const float *raw, float floor);
bool lm_native_defer_encoding(int face, int slot, int sample, int count, const float *raw, float floor);
void lm_native_local_direct(int face, int sample, int count, const float *direct, const float *emission);
void lm_native_local_indirect(int face, int sample, int count, const float *indirect);
void lm_native_capture();
void lm_native_flush_encoding();
void lm_native_finish();
bool lm_native_transfers_load();
bool lm_native_build_cuda_transfers(int method);
bool lm_native_build_cuda_facelights(void (*build)(int));
uint64_t lm_native_face_task_bytes();
bool lm_native_process_cuda_lightmaps();
bool lm_native_prepare_cuda_lightmap_layout();
bool lm_native_build_cuda_triangulations();
bool lm_native_build_cuda_sky();
bool lm_native_copy_cuda_light();
bool lm_native_create_cuda_lights();
struct LMZhltTexlightInput;
void lm_native_convert_zhlt_texlights(const LMZhltTexlightInput *input, unsigned count, float *output);
void lm_native_cuda_reflectivity();
bool lm_native_direct_query(int face, int texture, int step, const float *position, const float *normal,
                            const unsigned char *pvs, float *light, unsigned char *styles);
bool lm_native_compose_value(const float *front, const float *back, const float *initial,
                             const float *translucent, const unsigned char *styles, float *output,
                             bool additive, bool drawnudge, unsigned wallflags);
bool lm_native_vhlt_normal(int face, const float *position, float *normal, bool reverse = false);
bool lm_native_vhlt_leaf(const float *position, unsigned &leaf);
void lm_native_direct_reference(int face, int texture, int step, const float *position, const float *normal,
                                const unsigned char *pvs, float *light, unsigned char *styles);
void lm_native_transfers_save();
bool lm_native_transfers_audit_begin();
void lm_native_transfers_audit_end();
void lm_native_bounce(const float *emission);
bool lm_native_run_cuda_bounces();
bool lm_native_gpu_bounced();
bool lm_native_cuda_active();
float lm_native_vhlt_smoothing_threshold(double angle);
float lm_native_vhlt_scaled_parameter(float value);
bool lm_native_cuda_geometry_active();
bool lm_native_build_cuda_geometry();
void lm_native_vhlt_patch_begin();
void lm_native_vhlt_patch_end();
bool lm_native_build_cuda_position_maps();
void lm_native_audit_vhlt_position_map(int face);
void lm_native_prepare_cuda_samples();
bool lm_native_gather_result(int patch, float *result);
void lm_native_gather_check(int patch, const float *result);
#endif
