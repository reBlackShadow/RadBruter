#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
static bool lm_vhlt_surface_back(int surface, const float *spot, float *output) {
    if (!lm_native_cuda_active()) return false;
    LMVhltBackPositionQuery query{}; query.face = surface; query.depth = g_translucentdepth;
    memcpy(query.position, spot, sizeof query.position); lm_native_vhlt_back_position(query, output);
    if (getenv("LM_AUDIT_VHLT_FRAGMENTS") || getenv("LM_AUDIT_VHLT_COMPOSE")) {
        const auto *plane = getPlaneFromFaceNumber(surface); Winding winding(g_dfaces[surface]); vec3_t expected;
        memcpy(expected, spot, sizeof expected);
        for (unsigned p = 0; p < winding.m_NumPoints; ++p) VectorAdd(winding.m_Points[p], g_face_offset[surface], winding.m_Points[p]);
        if (!point_in_winding_noedge(winding, *plane, expected, .2)) snap_to_winding_noedge(winding, *plane, expected, .2, 4 * .2);
        VectorMA(expected, -(g_translucentdepth + 2 * DEFAULT_HUNT_OFFSET), plane->normal, expected);
        if (memcmp(expected, output, sizeof expected)) throw std::runtime_error("VHLT CUDA translucent surface back position differs from CPU");
    }
    return true;
}
static bool lm_vhlt_patch_back(const float *origin, const float *normal, float *output) {
    if (!lm_native_cuda_active()) return false;
    LMVhltBackPositionQuery query{}; query.mode = 1; query.depth = g_translucentdepth;
    memcpy(query.position, origin, sizeof query.position); memcpy(query.normal, normal, sizeof query.normal);
    lm_native_vhlt_back_position(query, output);
    if (getenv("LM_AUDIT_VHLT_FRAGMENTS") || getenv("LM_AUDIT_VHLT_COMPOSE")) {
        vec3_t expected; VectorMA(origin, -(g_translucentdepth + 2 * PATCH_HUNT_OFFSET), normal, expected);
        if (memcmp(expected, output, sizeof expected)) throw std::runtime_error("VHLT CUDA translucent patch back position differs from CPU");
    }
    return true;
}
