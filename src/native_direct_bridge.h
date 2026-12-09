// Access the original engine's private direct-light list without recomputing
// its linked-list order, light parameters, face planes or texture data.
#undef min
#undef max
#include "gpu_scene.h"
#include <cmath>
#include <stdexcept>

// Account for the pinned engine's per-face heap allocations in addition to
// the scheduler's stack reservation. Use the largest actual preserved grid.
uint64_t lm_native_face_task_bytes() {
    uint64_t maximum = 0;
    for (int face = 0; face < g_numfaces; ++face) {
        if (g_texinfo[g_dfaces[face].texinfo].flags & TEX_SPECIAL) continue;
        int mins[2], size[2];
        if (!lm_original_grid(face, mins, size)) {
#if defined(LM_ZHLT)
            size[0] = size[1] = 35;
#else
            size[0] = size[1] = MAX_SURFACE_EXTENT;
#endif
        }
        uint64_t samples = uint64_t(size[0] + 1) * uint64_t(size[1] + 1);
#if defined(LM_ZHLT)
        uint64_t bytes = samples * MAXLIGHTMAPS * sizeof(sample_t);
#else
        unsigned density = g_extra && !g_fastmode ? 3 : 1;
        double side_value = ceil((0.5 * g_blur * density - 0.5) * (1 - NORMAL_EPSILON));
        if (!std::isfinite(side_value) || side_value < 0 || side_value > 65536)
            throw std::runtime_error("Invalid native light cache extent");
        uint64_t side = uint64_t(side_value);
        uint64_t cache = (uint64_t(size[0]) * density + 1 + 2 * side) *
                         (uint64_t(size[1]) * density + 1 + 2 * side);
        uint64_t bytes = cache * (sizeof(vec3_t) * ALLSTYLES + sizeof(vec3_t) + sizeof(int)) +
            uint64_t(MAX_SINGLEMAP) * (sizeof(vec3_t) + sizeof(int)) +
            samples * (ALLSTYLES + MAXLIGHTMAPS) * sizeof(sample_t) +
            (2 * side + 1) * (2 * side + 1) * sizeof(int);
#if defined(LM_VHLT)
        bytes += (cache + samples) * sizeof(LMVhltCacheCoordinate);
        bytes += samples * sizeof(LMVhltSurfaceSample) * 3;
        // Face-wide CUDA query/geometry transport and the worst-case compact
        // style result coexist with the native light cache during submission.
        bytes += cache * (sizeof(LMVhltFragmentQuery) + sizeof(LMVhltCacheGeometrySample) +
            sizeof(LMNativeDirectQuery) + sizeof(unsigned) * 2 + 64 * (1 + 3 * sizeof(float)) +
            unsigned(g_dmodels[0].visleafs + 7) / 8);
#endif
#ifdef ZHLT_XASH
        bytes += cache * sizeof(vec3_t) * ALLSTYLES;
#endif
#endif
        maximum = std::max(maximum, bytes);
    }
#if !defined(LM_ZHLT)
    // Patch feedback arrays are face-owned while gathering all styles.
    uint64_t patch_max = 0;
    for (int face = 0; face < g_numfaces; ++face) {
        uint64_t count = 0;
        for (auto *patch = g_face_patches[face]; patch; patch = patch->next) ++count;
        patch_max = std::max(patch_max, count);
    }
    maximum += patch_max * ALLSTYLES * (1 + 6 * sizeof(vec3_t));
#endif
    return maximum;
}

void lm_native_export_direct_scene(LMNativeDirectBatch &batch) {
    auto &config = batch.config;
    config.faces = g_numfaces; config.sky_fix = g_sky_lighting_fix;
    config.indirect_sun = g_indirect_sun; config.pcf = 1;
#if defined(LM_ZHLT)
    config.family = 0; config.textures = 1; config.pvs_stride = (g_numleafs + 7) / 8;
    config.coring[0] = g_coring; config.fade = g_fade; config.falloff = g_falloff;
    batch.cones = {1, 1};
    memcpy(batch.legacy_sky.data(), r_avertexnormals, sizeof r_avertexnormals);
    batch.legacy_faces.resize(g_opaque_face_count);
    for (unsigned i = 0; i < g_opaque_face_count; ++i) {
        const auto &face = g_opaque_face_list[i]; auto &out = batch.legacy_faces[i];
        memcpy(out.normal, face.plane.normal, sizeof out.normal); out.distance = face.plane.dist;
        memcpy(out.mins, face.mins, sizeof out.mins); memcpy(out.maxs, face.maxs, sizeof out.maxs);
        memcpy(out.transparency, face.transparency_scale, sizeof out.transparency);
        out.transparent = face.transparency; out.face = face.facenum;
        out.first = unsigned(batch.legacy_vertices.size() / 3); out.count = face.winding->m_NumPoints;
        const float *points = &face.winding->m_Points[0][0];
        batch.legacy_vertices.insert(batch.legacy_vertices.end(), points, points + size_t(out.count) * 3);
    }
    config.legacy_faces = unsigned(batch.legacy_faces.size()); config.legacy_vertices = unsigned(batch.legacy_vertices.size() / 3);
    unsigned first_leaf = 1, end_leaf = g_numleafs;
#else
    config.family = 1; config.textures = g_numtextures; config.pvs_stride = (g_dmodels[0].visleafs + 7) / 8;
    config.softsky = g_softsky; config.fastmode = g_fastmode;
    memcpy(config.coring, g_corings, sizeof config.coring);
    batch.cones.resize(size_t(g_numtextures) * 2);
    for (int texture = 0; texture < g_numtextures; ++texture)
        memcpy(batch.cones.data() + size_t(texture) * 2, g_lightingconeinfo[texture], 2 * sizeof(float));
#if defined(LM_SDHLT)
    config.family = 2; config.pcf = g_pcf;
#endif
    unsigned first_leaf = 0, end_leaf = 1 + g_dmodels[0].visleafs;
#endif
    batch.faces.resize(g_numfaces);
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i];
        const auto *plane = getPlaneFromFace(&face);
        memcpy(out.normal, plane->normal, sizeof out.normal);
        memcpy(out.texvec, g_texinfo[face.texinfo].vecs, sizeof out.texvec);
#if !defined(LM_ZHLT)
        if (config.pcf > 1 && !(g_texinfo[face.texinfo].flags & TEX_SPECIAL)) {
            int maximum[2]; GetFaceExtents(i, out.mins, maximum);
            out.size[0] = maximum[0] - out.mins[0]; out.size[1] = maximum[1] - out.mins[1];
        }
#endif
    }
    for (unsigned leaf = first_leaf; leaf < end_leaf; ++leaf) {
        for (const auto *light = directlights[leaf]; light; light = light->next) {
            LMNativeDirectLight out{};
            memcpy(out.origin, light->origin, sizeof out.origin); memcpy(out.normal, light->normal, sizeof out.normal);
            memcpy(out.intensity, light->intensity, sizeof out.intensity); memcpy(out.diffuse, light->diffuse_intensity, sizeof out.diffuse);
            out.fade = light->fade; out.stopdot = light->stopdot; out.stopdot2 = light->stopdot2;
            out.type = light->type; out.style = light->style; out.leaf = leaf;
            out.patch = ~0u; out.head_sky = directlights[leaf]->type == emit_skylight;
#if defined(LM_ZHLT)
            out.falloff = light->falloff;
#else
            memcpy(out.diffuse2, light->diffuse_intensity2, sizeof out.diffuse2);
            out.area = light->patch_area; out.range = light->patch_emitter_range; out.gap = light->texlightgap;
            out.topatch = light->topatch;
            if (light->patch) out.patch = unsigned(light->patch - g_patches);
            out.sun_first = unsigned(batch.sun_weights.size()); out.sun_count = light->numsunnormals;
            if (out.sun_count) {
                const float *normals = &light->sunnormals[0][0];
                batch.sun_normals.insert(batch.sun_normals.end(), normals, normals + size_t(out.sun_count) * 3);
                batch.sun_weights.insert(batch.sun_weights.end(), light->sunnormalweights, light->sunnormalweights + out.sun_count);
            }
#endif
            batch.lights.push_back(out);
        }
    }
    config.lights = unsigned(batch.lights.size()); config.sun_normals = unsigned(batch.sun_weights.size());
}
void lm_native_direct_reference(int face, int texture, int step, const float *position, const float *normal,
                                const unsigned char *pvs, float *light, unsigned char *styles) {
#if defined(LM_ZHLT)
    GatherSampleLight(face, position, pvs, normal, reinterpret_cast<vec3_t *>(light), styles);
#else
    GatherSampleLight(position, pvs, normal, reinterpret_cast<vec3_t *>(light), styles, step, texture, face);
#endif
}
void lm_native_export_lightmap_samples(std::vector<LMNativeLightmapSample> &samples) {
    for (int face = 0; face < g_numfaces; ++face) {
        if (g_texinfo[g_dfaces[face].texinfo].flags & TEX_SPECIAL) continue;
        const auto &light = facelight[face];
        for (unsigned style = 0; style < MAXLIGHTMAPS && g_dfaces[face].styles[style] != 255; ++style)
            for (int i = 0; i < light.numsamples; ++i) {
                const auto &source = light.samples[style][i];
                LMNativeLightmapSample sample;
                memcpy(sample.position, source.pos, sizeof sample.position); memcpy(sample.light, source.light, sizeof sample.light);
#if defined(LM_ZHLT)
                sample.surface = face;
#else
                sample.surface = source.surface;
#endif
                sample.style = g_dfaces[face].styles[style];
                samples.push_back(sample);
            }
    }
}
#if !defined(LM_ZHLT)
void lm_native_accept_lightmap_samples(const std::vector<float> &samples) {
    size_t cursor = 0;
    for (int face = 0; face < g_numfaces; ++face) {
        if (g_texinfo[g_dfaces[face].texinfo].flags & TEX_SPECIAL) continue;
        auto &light = facelight[face];
        for (unsigned style = 0; style < MAXLIGHTMAPS && g_dfaces[face].styles[style] != 255; ++style)
            for (int i = 0; i < light.numsamples; ++i) {
                if (cursor + 3 > samples.size()) Error("Truncated CUDA interpolated lightmap");
                memcpy(light.samples[style][i].light, samples.data() + cursor, sizeof(vec3_t)); cursor += 3;
            }
    }
    if (cursor != samples.size()) Error("Unexpected CUDA interpolated lightmap size");
}
#else
void lm_native_defer_zhlt_samples(const std::vector<LMZhltInterpResult> &samples) {
    size_t cursor = 0;
    for (int face = 0; face < g_numfaces; ++face) {
        if (g_texinfo[g_dfaces[face].texinfo].flags & TEX_SPECIAL) continue;
        const auto &light = facelight[face];
        for (unsigned style = 0; style < MAXLIGHTMAPS && g_dfaces[face].styles[style] != 255; ++style)
            for (int i = 0; i < light.numsamples; ++i) {
                if (cursor >= samples.size()) Error("Truncated ZHLT CUDA lightmap");
                const auto &value = samples[cursor++];
                lm_native_defer_encoding(face, style, i, light.numsamples, value.light, value.floor);
                if (!style) lm_native_local_indirect(face, i, light.numsamples, value.indirect);
            }
    }
    if (cursor != samples.size()) Error("Unexpected ZHLT CUDA lightmap size");
}
#endif
