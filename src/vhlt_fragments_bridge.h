// Included immediately before SetSampleFromST, after its private types and
// original fragment helpers. Audits execute those original helpers explicitly.
#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
#include <string>
#if !defined(HLRAD_GROWSAMPLE) || !defined(HLRAD_AVOIDWALLBLEED) || !defined(HLRAD_BLUR_MINIMALSQUARE)
#error Unsupported VHLT fragment placement configuration
#endif
static light_flag_t SetSampleFromST(float *, float *, int *, bool *, const lightinfo_t *, float, float,
                                    const float [2][2], eModelLightmodes);
static bool lm_vhlt_fragment_reference = false;
static std::vector<LMVhltFragmentResult> lm_vhlt_prepare_surface_placements(const lightinfo_t *light,
    const std::vector<LMVhltCacheCoordinate> &coordinates) {
    if (!lm_native_cuda_active() || coordinates.empty()) return {};
    for (const char *audit : {"LM_AUDIT_VHLT_SAMPLES", "LM_AUDIT_VHLT_FRAGMENTS", "LM_AUDIT_VHLT_NORMALS", "LM_AUDIT_VHLT_PVS"})
        if (getenv(audit)) return {};
    if (coordinates.size() != unsigned(light->numsurfpt))
        throw std::runtime_error("Invalid VHLT CUDA surface lattice");
    std::vector<LMVhltFragmentQuery> queries(coordinates.size());
    for (size_t i = 0; i < queries.size(); ++i) {
        auto &query = queries[i]; query.face = unsigned(light->surfnum);
        query.s = coordinates[i].s_vec; query.t = coordinates[i].t_vec;
        memcpy(query.square, coordinates[i].square, sizeof query.square);
        memcpy(query.texture_origin, light->texorg, sizeof query.texture_origin);
        memcpy(query.texture_to_world, light->textoworld, sizeof query.texture_to_world);
    }
    std::vector<LMVhltFragmentResult> results;
    if (!lm_native_vhlt_fragment_samples(queries, results)) return {};
    return results;
}
static bool lm_vhlt_set_sample(float *point, float *position, int *surface, bool *nudged,
    const lightinfo_t *light, float s, float t, const float square[2][2], eModelLightmodes mode, light_flag_t &flag) {
    if (lm_vhlt_fragment_reference) return false;
    LMVhltFragmentQuery query{}; query.face = unsigned(light->surfnum); query.s = s; query.t = t;
    memcpy(query.square, square, sizeof query.square); memcpy(query.texture_origin, light->texorg, sizeof(vec3_t));
    memcpy(query.texture_to_world, light->textoworld, sizeof query.texture_to_world);
    LMVhltFragmentResult result{};
    if (!lm_native_vhlt_fragment_sample(query, result)) return false;
    light_flag_t expected_flag = result.found ? LightNormal : LightOutside;
    if (getenv("LM_AUDIT_VHLT_FRAGMENTS")) {
        float expected_point[3], expected_position[3]; int expected_surface; bool expected_nudged;
        lm_vhlt_fragment_reference = true;
        auto original = SetSampleFromST(expected_point, expected_position, &expected_surface, &expected_nudged,
                                        light, s, t, square, mode);
        lm_vhlt_fragment_reference = false;
        if (original != expected_flag || expected_surface != int(result.surface) || expected_nudged != bool(result.nudged) ||
            memcmp(expected_point, result.point, sizeof(vec3_t)) || memcmp(expected_position, result.position, sizeof(vec3_t))) {
            throw std::runtime_error("VHLT CUDA fragment placement differs on face " + std::to_string(light->surfnum) +
                ", s " + std::to_string(s) + ", t " + std::to_string(t));
        }
    }
    memcpy(point, result.point, sizeof(vec3_t)); memcpy(position, result.position, sizeof(vec3_t));
    *surface = int(result.surface); *nudged = result.nudged != 0; flag = expected_flag; return true;
}
