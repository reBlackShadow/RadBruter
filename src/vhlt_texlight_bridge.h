#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
static entity_t *FindTexlightEntity(int);
static bool lm_vhlt_texlight_reference = false;
static bool lm_vhlt_find_texlight(int facenum, entity_t *&selected) {
    if (!lm_native_cuda_active() || lm_vhlt_texlight_reference) return false;
    const auto &face = g_dfaces[facenum]; const char *texture = GetTextureByNumber(face.texinfo);
    auto *face_entity = g_face_entity[facenum];
    std::vector<LMVhltTexlightCandidate> candidates; std::vector<entity_t *> entities;
    for (int i = 0; i < g_numentities; ++i) {
        auto *entity = &g_entities[i];
        if (strcmp(ValueForKey(entity, "classname"), "light_surface") || strcasecmp(ValueForKey(entity, "_tex"), texture)) continue;
        const char *kind = ValueForKey(entity, "_fclass"), *name = ValueForKey(entity, "_fname");
        if ((*kind && strcmp(ValueForKey(face_entity, "classname"), kind)) ||
            (*name && strcmp(ValueForKey(face_entity, "targetname"), name))) continue;
        LMVhltTexlightCandidate candidate{}; GetVectorForKey(entity, "origin", candidate.origin);
        if (*ValueForKey(entity, "_frange")) { candidate.flags |= 1; candidate.range = FloatForKey(entity, "_frange"); }
        if (*ValueForKey(entity, "_fdist")) { candidate.flags |= 2; candidate.plane_range = FloatForKey(entity, "_fdist"); }
        candidates.push_back(candidate); entities.push_back(entity);
    }
    selected = nullptr;
    if (!candidates.empty()) {
        LMVhltTexlightFace input{}; memcpy(input.normal, getPlaneFromFace(&face)->normal, sizeof(vec3_t));
        memcpy(input.offset, g_face_offset[facenum], sizeof(vec3_t));
        std::vector<float> raw(size_t(face.numedges) * 3);
        for (unsigned i = 0; i < unsigned(face.numedges); ++i) {
            int index = g_dsurfedges[face.firstedge + i]; const auto &edge = g_dedges[abs(index)];
            memcpy(raw.data() + size_t(i) * 3, g_dvertexes[edge.v[index < 0 ? 1 : 0]].point, sizeof(vec3_t));
        }
        unsigned found = lm_native_vhlt_texlight(input, raw, candidates);
        if (found != ~0u) selected = entities.at(found);
    }
    if (getenv("LM_AUDIT_VHLT_PATCHES")) {
        struct Reference { Reference() { lm_vhlt_texlight_reference = true; } ~Reference() { lm_vhlt_texlight_reference = false; } } reference;
        if (FindTexlightEntity(facenum) != selected) throw std::runtime_error("VHLT CUDA texture-light selection differs from CPU");
    }
    return true;
}
