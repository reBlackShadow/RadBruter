// The native engine retains allocations and topology binding. CUDA computes
// texture bases, both extent conventions, blur dimensions and cache coordinates.
#include "gpu_scene.h"
#include <memory>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
static_assert(sizeof(decltype(::pow(1.f, 1.f))) == sizeof(float), "VHLT angular fade must retain its native float pow overload");
#endif

static void CalcFaceVectors(lightinfo_t *);
static void CalcFaceExtents(lightinfo_t *);
static std::unique_ptr<LMVhltSampleBatch> lm_vhlt_sample_maps;
static bool lm_vhlt_sample_reference = false;
static bool lm_vhlt_normal_reference = false;

static bool lm_vhlt_lighting_normal(int face, const float *position, float *normal) {
    if (lm_vhlt_normal_reference) return false;
    float result[3];
    if (!lm_native_vhlt_normal(face, position, result)) return false;
    if (getenv("LM_AUDIT_VHLT_NORMALS")) {
        lm_vhlt_normal_reference = true; GetPhongNormal(face, position, normal); lm_vhlt_normal_reference = false;
        if (memcmp(normal, result, sizeof result)) Error("VHLT CUDA lighting normal differs on face %d", face);
    }
    memcpy(normal, result, sizeof result); return true;
}

void lm_native_export_vhlt_samples(LMVhltSampleBatch &batch) {
    auto &c = batch.config;
    c.faces = g_numfaces; c.extra = g_extra; c.fastmode = g_fastmode; c.blur = g_blur; c.max_extent = MAX_SURFACE_EXTENT;
    batch.faces.resize(c.faces);
    for (unsigned i = 0; i < c.faces; ++i) {
        auto &out = batch.faces[i]; const auto &face = g_dfaces[i];
        const auto *plane = getPlaneFromFace(&face);
        memcpy(out.normal, plane->normal, sizeof out.normal); out.distance = plane->dist;
        memcpy(out.texture, g_texinfo[face.texinfo].vecs, sizeof out.texture);
        memcpy(out.canonical_texture, g_texinfo[ParseTexinfoForFace(&face)].vecs, sizeof out.canonical_texture);
        out.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        out.original_grid = lm_original_grid(i, out.mins, out.size);
        out.first = unsigned(batch.vertices.size() / 3); out.count = face.numedges;
        for (unsigned j = 0; j < out.count; ++j) {
            int edge = g_dsurfedges[face.firstedge + j];
            const auto &value = g_dedges[edge < 0 ? -edge : edge];
            const float *point = g_dvertexes[value.v[edge < 0 ? 1 : 0]].point;
            batch.vertices.insert(batch.vertices.end(), point, point + 3);
        }
    }
    c.vertices = unsigned(batch.vertices.size() / 3);
}
void lm_native_accept_vhlt_samples(const LMVhltSampleBatch &batch) {
    if (batch.mappings.size() != unsigned(g_numfaces)) throw std::runtime_error("Invalid VHLT CUDA sample map count");
    lm_vhlt_sample_maps = std::make_unique<LMVhltSampleBatch>(batch);
    lm_vhlt_sample_maps->faces.clear(); lm_vhlt_sample_maps->vertices.clear();
}
static const LMVhltSampleMapping *lm_vhlt_mapping(const lightinfo_t *l) {
    if (!lm_vhlt_sample_maps || lm_vhlt_sample_reference) return nullptr;
    return &lm_vhlt_sample_maps->mappings.at(l->surfnum);
}
static bool lm_vhlt_sample_vectors(lightinfo_t *l) {
    const auto *m = lm_vhlt_mapping(l); if (!m) return false;
    if (getenv("LM_AUDIT_VHLT_SAMPLES")) {
        lm_vhlt_sample_reference = true;
        CalcFaceVectors(l);
        lm_vhlt_sample_reference = false;
        if (memcmp(l->worldtotex, m->worldtotex, sizeof m->worldtotex) ||
            memcmp(l->textoworld, m->textoworld, sizeof m->textoworld) ||
            memcmp(l->texorg, m->origin, sizeof m->origin) || memcmp(l->texnormal, m->normal, sizeof m->normal))
            Error("VHLT CUDA texture vectors differ on face %d", l->surfnum);
    }
    memcpy(l->worldtotex, m->worldtotex, sizeof m->worldtotex); memcpy(l->textoworld, m->textoworld, sizeof m->textoworld);
    memcpy(l->texorg, m->origin, sizeof m->origin); memcpy(l->texnormal, m->normal, sizeof m->normal);
    return true;
}
static bool lm_vhlt_sample_extents(lightinfo_t *l) {
    const auto *m = lm_vhlt_mapping(l); if (!m) return false;
    const bool audit = getenv("LM_AUDIT_VHLT_SAMPLES") != nullptr;
    if (audit) {
        lm_vhlt_sample_reference = true; CalcFaceExtents(l); lm_vhlt_sample_reference = false;
        if (memcmp(l->exactmins, m->exact_mins, sizeof m->exact_mins) || memcmp(l->exactmaxs, m->exact_maxs, sizeof m->exact_maxs) ||
            memcmp(l->texmins, m->mins, sizeof m->mins) || memcmp(l->texsize, m->size, sizeof m->size) ||
            l->lmcache_density != m->density || l->lmcache_side != m->side || l->lmcache_offset != m->offset ||
            l->lmcachewidth != m->width || l->lmcacheheight != m->height)
            Error("VHLT CUDA texture/cache extents differ on face %d", l->surfnum);
    }
    memcpy(l->exactmins, m->exact_mins, sizeof m->exact_mins); memcpy(l->exactmaxs, m->exact_maxs, sizeof m->exact_maxs);
    memcpy(l->texmins, m->mins, sizeof m->mins); memcpy(l->texsize, m->size, sizeof m->size);
    l->lmcache_density = m->density; l->lmcache_side = m->side; l->lmcache_offset = m->offset;
    l->lmcachewidth = m->width; l->lmcacheheight = m->height;
    if (!audit) {
        size_t points = size_t(m->width) * m->height;
        l->lmcache = static_cast<vec3_t (*)[ALLSTYLES]>(malloc(points * sizeof(vec3_t[ALLSTYLES])));
        l->lmcache_normal = static_cast<vec3_t *>(malloc(points * sizeof(vec3_t)));
        l->lmcache_wallflags = static_cast<int *>(malloc(points * sizeof(int)));
        l->surfpt_position = static_cast<vec3_t *>(malloc(size_t(MAX_SINGLEMAP) * sizeof(vec3_t)));
        l->surfpt_surface = static_cast<int *>(malloc(size_t(MAX_SINGLEMAP) * sizeof(int)));
        hlassume(l->lmcache && l->lmcache_normal && l->lmcache_wallflags && l->surfpt_position && l->surfpt_surface, assume_NoMemory);
    }
    return true;
}
static std::vector<LMVhltCacheCoordinate> lm_vhlt_prepare_cache_coordinates(const lightinfo_t *l) {
    const auto *mapping = lm_vhlt_mapping(l);
    std::vector<LMVhltCacheCoordinate> result;
    if (mapping) lm_native_vhlt_cache_coordinates(*mapping, result);
    return result;
}
static std::vector<LMVhltCacheCoordinate> lm_vhlt_prepare_surface_coordinates(const lightinfo_t *l) {
    const auto *source = lm_vhlt_mapping(l); std::vector<LMVhltCacheCoordinate> result;
    if (!source) return result;
    auto mapping = *source;
    mapping.density = 1; mapping.side = mapping.offset = 0;
    mapping.width = unsigned(mapping.size[0]) + 1; mapping.height = unsigned(mapping.size[1]) + 1;
    lm_native_vhlt_cache_coordinates(mapping, result); return result;
}
static void lm_vhlt_import_surface_coordinate(const LMVhltCacheCoordinate &coordinate, float &s, float &t,
    float square[2][2], bool audit, int face) {
    if (audit && (memcmp(&s, &coordinate.s_vec, sizeof(float)) || memcmp(&t, &coordinate.t_vec, sizeof(float)) ||
        memcmp(square, coordinate.square, sizeof coordinate.square)))
        Error("VHLT CUDA surface lattice differs on face %d", face);
    s = coordinate.s_vec; t = coordinate.t_vec; memcpy(square, coordinate.square, sizeof coordinate.square);
}
static void lm_vhlt_import_cache_base(const LMVhltCacheCoordinate &c, float &s, float &t,
                                      float &s_vec, float &t_vec, int &nearest_s, int &nearest_t, bool audit, int face) {
    if (audit && (memcmp(&s, &c.s, 4) || memcmp(&t, &c.t, 4) || memcmp(&s_vec, &c.s_vec, 4) ||
        memcmp(&t_vec, &c.t_vec, 4) || nearest_s != c.nearest[0] || nearest_t != c.nearest[1]))
        Error("VHLT CUDA cache coordinates differ on face %d", face);
    s = c.s; t = c.t; s_vec = c.s_vec; t_vec = c.t_vec; nearest_s = c.nearest[0]; nearest_t = c.nearest[1];
}
static void lm_vhlt_import_cache_square(const LMVhltCacheCoordinate &c, float square[2][2], bool audit, int face) {
    if (audit && memcmp(square, c.square, sizeof c.square)) Error("VHLT CUDA cache support square differs on face %d", face);
    memcpy(square, c.square, sizeof c.square);
}
