#pragma once
#include <cstdint>

struct GpuHeader {
    uint32_t magic = 0x4c4d4732, rows = 0;
    uint64_t entries = 0;
};
struct GpuReply {
    uint32_t status = 0, reserved = 0;
    double seconds = 0;
};
// Native transfers have their own format and resident buffers; they never share
// QRAD's packed 16-bit transfer table. All three native workers use this protocol.
inline constexpr uint32_t native_gpu_magic = 0x4c4d4e31;
inline constexpr uint32_t native_bounces_gpu_magic = 0x4c4d4e32;
inline constexpr uint32_t encode_gpu_magic = 0x4c4d4540;
inline constexpr uint32_t qrad_encode_bytes_gpu_magic = 0x4c4d4541;
inline constexpr uint32_t qrad_encode_base_gpu_magic = 0x4c4d4542;
inline constexpr uint32_t zhlt_encode_bytes_gpu_magic = 0x4c4d4543;
inline constexpr uint32_t qrad_bounces_gpu_magic = 0x4c4d4734;
inline constexpr uint32_t qrad_resident_bounces_gpu_magic = 0x4c4d4735;
inline constexpr uint32_t qrad_direct_gpu_magic = 0x4c4d4437;
inline constexpr uint32_t qrad_transfers_gpu_magic = 0x4c4d5436;
inline constexpr uint32_t zhlt_transfers_gpu_magic = 0x4c4d5a34;
inline constexpr uint32_t native_trace_gpu_magic = 0x4c4d5434;
inline constexpr uint32_t native_geometry_gpu_magic = 0x4c4d4831;
inline constexpr uint32_t native_transfers_gpu_magic = 0x4c4d4d31;
inline constexpr uint32_t native_transfer_handoff_gpu_magic = 0x4c4d4d32;
inline constexpr uint32_t native_direct_gpu_magic = 0x4c4d4439;
inline constexpr uint32_t native_filter_gpu_magic = 0x4c4d4635;
inline constexpr uint32_t native_feedback_gpu_magic = 0x4c4d4636;
inline constexpr uint32_t native_finish_gpu_magic = 0x4c4d4637;
inline constexpr uint32_t native_compose_gpu_magic = 0x4c4d4638;
inline constexpr uint32_t vhlt_sample_mapping_gpu_magic = 0x4c4d5338;
inline constexpr uint32_t vhlt_cache_coordinates_gpu_magic = 0x4c4d5339;
inline constexpr uint32_t vhlt_smoothing_gpu_magic = 0x4c4d4838;
inline constexpr uint32_t vhlt_normals_gpu_magic = 0x4c4d5038;
inline constexpr uint32_t vhlt_layout_gpu_magic = 0x4c4d4c38;
inline constexpr uint32_t vhlt_pvs_setup_gpu_magic = 0x4c4d5638;
inline constexpr uint32_t vhlt_leaf_gpu_magic = 0x4c4d5639;
inline constexpr uint32_t vhlt_triangulations_gpu_magic = 0x4c4d493a;
inline constexpr uint32_t vhlt_patch_scene_gpu_magic = 0x4c4d483a;
inline constexpr uint32_t vhlt_patch_face_gpu_magic = 0x4c4d483e;
inline constexpr uint32_t vhlt_patch_winding_gpu_magic = 0x4c4d483f;
inline constexpr uint32_t vhlt_patch_end_gpu_magic = 0x4c4d483c;
inline constexpr uint32_t vhlt_position_scene_gpu_magic = 0x4c4d5340;
inline constexpr uint32_t vhlt_position_face_gpu_magic = 0x4c4d5341;
inline constexpr uint32_t vhlt_position_end_gpu_magic = 0x4c4d5342;
inline constexpr uint32_t vhlt_position_batch_gpu_magic = 0x4c4d534b;
inline constexpr uint32_t vhlt_fragment_scene_gpu_magic = 0x4c4d5343;
inline constexpr uint32_t vhlt_fragment_query_gpu_magic = 0x4c4d5344;
inline constexpr uint32_t vhlt_fragment_evaluation_gpu_magic = 0x4c4d534c;
inline constexpr uint32_t vhlt_cache_geometry_gpu_magic = 0x4c4d534d;
inline constexpr uint32_t vhlt_patch_winding_batch_gpu_magic = 0x4c4d534e;
inline constexpr uint32_t vhlt_cache_lighting_gpu_magic = 0x4c4d5350;
inline constexpr uint32_t vhlt_filter_feedback_gpu_magic = 0x4c4d5351;
inline constexpr uint32_t vhlt_cache_batch_gpu_magic = 0x4c4d5352;
inline constexpr uint32_t vhlt_filter_feedback_batch_gpu_magic = 0x4c4d5353;
inline constexpr uint32_t vhlt_finish_batch_gpu_magic = 0x4c4d5354;
inline constexpr uint32_t vhlt_patch_batch_gpu_magic = 0x4c4d5355;
inline constexpr uint32_t vhlt_coordinate_batch_gpu_magic = 0x4c4d5356;
inline constexpr uint32_t vhlt_parameter_gpu_magic = 0x4c4d534a;
inline constexpr uint32_t vhlt_texlight_select_gpu_magic = 0x4c4d5346;
inline constexpr uint32_t vhlt_opaque_scene_gpu_magic = 0x4c4d5347;
inline constexpr uint32_t vhlt_back_position_gpu_magic = 0x4c4d5348;
inline constexpr uint32_t vhlt_sample_propagation_gpu_magic = 0x4c4d5349;
inline constexpr uint32_t native_direct_face_query_limit = 1u << 16;
inline constexpr uint32_t vhlt_cache_direct_query_limit = 1u << 16;
inline constexpr uint32_t native_interpolation_gpu_magic = 0x4c4d4933;
inline constexpr uint32_t zhlt_interpolation_gpu_magic = 0x4c4d4938;
inline constexpr uint32_t zhlt_cached_interpolation_plan_gpu_magic = 0x4c4d493b;
inline constexpr uint32_t zhlt_resident_transfer_build_gpu_magic = 0x4c4d543b;
inline constexpr uint32_t qrad_geometry_gpu_magic = 0x4c4d4832;
inline constexpr uint32_t qrad_cached_geometry_gpu_magic = 0x4c4d4833;
inline constexpr uint32_t qrad_samples_gpu_magic = 0x4c4d5331;
inline constexpr uint32_t qrad_lights_gpu_magic = 0x4c4d4433;
inline constexpr uint32_t qrad_plans_gpu_magic = 0x4c4d4935;
inline constexpr uint32_t qrad_interpolation_gpu_magic = 0x4c4d4937;
inline constexpr uint32_t qrad_resident_interpolation_gpu_magic = 0x4c4d4939;
inline constexpr uint32_t native_sky_gpu_magic = 0x4c4d5332;
inline constexpr uint32_t native_copy_gpu_magic = 0x4c4d4331;
inline constexpr uint32_t native_lights_gpu_magic = 0x4c4d4434;
inline constexpr uint32_t native_reflect_gpu_magic = 0x4c4d5231;
inline constexpr uint32_t zhlt_geometry_gpu_magic = 0x4c4d4834;
inline constexpr uint32_t zhlt_samples_gpu_magic = 0x4c4d5335;
inline constexpr uint32_t native_resident_transfers_gpu_magic = 0x4c4d4e34;
inline constexpr uint32_t zhlt_face_lighting_gpu_magic = 0x4c4d4632;
inline constexpr uint32_t zhlt_direct_handoff_gpu_magic = 0x4c4d4633;
inline constexpr uint32_t zhlt_face_handoff_gpu_magic = 0x4c4d4634;
inline constexpr uint32_t zhlt_layout_gpu_magic = 0x4c4d4c31;
inline constexpr uint32_t zhlt_texlights_gpu_magic = 0x4c4d5232;
inline constexpr uint32_t qrad_texlights_gpu_magic = 0x4c4d5233;
inline constexpr uint32_t fitting_gpu_magic = 0x4c4d4f32;
inline constexpr uint32_t fitting_nnls_gpu_magic = 0x4c4d4f33;
inline constexpr uint32_t recovery_math_gpu_magic = 0x4c4d4f34;
struct NativeGpuConfig {
    uint32_t mode = 0; // 0: ZHLT (four fixed slots), 1: VHLT/SDHLT (64 styles)
    uint32_t bounce_dynamic = 1;
};
struct NativeGpuRun {
    uint32_t bounces = 0, reserved = 0;
    double epsilon = .00001, transfer_scale = 1;
};
static_assert(sizeof(GpuHeader) == 16 && sizeof(GpuReply) == 16);
static_assert(sizeof(NativeGpuConfig) == 8);
static_assert(sizeof(NativeGpuRun) == 24);
