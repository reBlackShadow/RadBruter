// Submit independent cache points together. Color/coring remains on CUDA;
// this bridge binds returned style IDs to the native face's existing slots.
#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>

static bool lm_vhlt_batch_cache(lightinfo_t *light, byte *styles,
    const std::vector<LMVhltCacheCoordinate> &coordinates) {
    if (!lm_native_cuda_active() || coordinates.empty() || light->translucent_b || g_drawnudge) return false;
#ifdef ZHLT_XASH
    return false;
#endif
    for (const char *audit : {"LM_AUDIT_VHLT_SAMPLES", "LM_AUDIT_VHLT_FRAGMENTS", "LM_AUDIT_VHLT_NORMALS",
            "LM_AUDIT_VHLT_PVS", "LM_AUDIT_VHLT_COMPOSE", "LM_AUDIT_NATIVE_DIRECT", "LM_AUDIT_GPU_DIRECT"})
        if (getenv(audit)) return false;
    if (!lm_vhlt_pvs_scene) throw std::runtime_error("VHLT cache PVS scene unavailable");
    std::vector<LMVhltFragmentQuery> placements(coordinates.size());
    for (size_t i = 0; i < placements.size(); ++i) {
        auto &query = placements[i]; query.face = unsigned(light->surfnum);
        query.s = coordinates[i].s_vec; query.t = coordinates[i].t_vec;
        memcpy(query.square, coordinates[i].square, sizeof query.square);
        memcpy(query.texture_origin, light->texorg, sizeof query.texture_origin);
        memcpy(query.texture_to_world, light->textoworld, sizeof query.texture_to_world);
    }
    std::vector<LMVhltSurfaceSample> surfaces(light->numsurfpt);
    for (unsigned i = 0; i < surfaces.size(); ++i) {
        memcpy(surfaces[i].point, light->surfpt[i], sizeof surfaces[i].point);
        memcpy(surfaces[i].position, light->surfpt_position[i], sizeof surfaces[i].position);
        surfaces[i].surface = unsigned(light->surfpt_surface[i]); surfaces[i].flag = light->surfpt_lightoutside[i] ? 1 : 0;
    }
    std::vector<LMVhltCacheGeometrySample> geometry;
    LMNativeDirectOutput lighting;
    lm_native_vhlt_cache_geometry(unsigned(light->texsize[0] + 1), placements, coordinates, surfaces, geometry, unsigned(light->miptex), &lighting);
    std::vector<unsigned> indices;
    for (unsigned i = 0; i < geometry.size(); ++i) {
        const auto &sample = geometry[i];
        memcpy(light->lmcache_normal[i], sample.normal, sizeof sample.normal); light->lmcache_wallflags[i] = int(sample.wallflags);
        if (sample.wallflags & 2) continue;
        indices.push_back(i);
    }
    memset(light->lmcache, 0, coordinates.size() * sizeof(vec3_t[ALLSTYLES]));
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        for (unsigned s = 0; s < lighting.counts[i]; ++s) {
            unsigned char style = lighting.styles[offset + s]; unsigned slot = 0;
            if (style >= ALLSTYLES) throw std::runtime_error("Invalid VHLT cache style");
            while (slot < ALLSTYLES && styles[slot] != 255 && styles[slot] != style) ++slot;
            if (slot == ALLSTYLES) break;
            styles[slot] = style;
            memcpy(light->lmcache[indices[i]][slot], lighting.light.data() + (offset + s) * 3, sizeof(vec3_t));
        }
        offset += lighting.counts[i];
    }
    return true;
}
