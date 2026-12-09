// Parsed input and original linked-list transport for CUDA light construction.
#include "gpu_scene.h"
#include <stdexcept>
#include <string>

void lm_native_export_light_inputs(LMNativeLightBatch &batch) {
    auto &config = batch.config;
    config.nodes = g_numnodes;
    config.leaves = g_numleafs;
    config.patches = g_num_patches;
    config.fade = g_fade;
#if defined(LM_ZHLT)
    config.family = 0;
    config.threshold = g_dlight_threshold;
    config.falloff = g_falloff;
    memcpy(config.softlight, g_softlight_hack, sizeof config.softlight);
    config.softlight_distance = g_softlight_hack_distance;
#else
    config.family = 1;
    config.fastmode = g_fastmode;
    config.allow_spread = g_allow_spread;
    config.gap = g_texlightgap;
    memcpy(config.coring, g_corings, sizeof config.coring);
    config.sky_count = g_numskynormals[SKYLEVEL_SOFTSKYON];
    const float *sky = &g_skynormals[SKYLEVEL_SOFTSKYON][0][0];
    batch.sky_normals.assign(sky, sky + size_t(config.sky_count) * 3);
    batch.sky_weights.assign(g_skynormalsizes[SKYLEVEL_SOFTSKYON],
                             g_skynormalsizes[SKYLEVEL_SOFTSKYON] + config.sky_count);
#if defined(LM_SDHLT)
    config.family = 2;
#endif
#endif
    batch.nodes.resize(g_numnodes);
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = g_dnodes[i];
        const auto &plane = g_dplanes[node.planenum];
        auto &out = batch.nodes[i];
        memcpy(out.normal, plane.normal, sizeof out.normal);
        out.dist = plane.dist;
        out.type = plane.type;
        out.children[0] = node.children[0];
        out.children[1] = node.children[1];
    }
    batch.patches.resize(g_num_patches);
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &patch = g_patches[i];
        auto &out = batch.patches[i];
        memcpy(out.origin, patch.origin, sizeof out.origin);
        memcpy(out.light, patch.baselight, sizeof out.light);
        memcpy(out.normal, getPlaneFromFaceNumber(patch.faceNumber)->normal, sizeof out.normal);
        out.area = patch.area;
        out.style = patch.emitstyle;
#if !defined(LM_ZHLT)
        memcpy(out.reflectivity, patch.texturereflectivity, sizeof out.reflectivity);
        out.exposure = patch.exposure;
        out.range = patch.emitter_range;
        out.emitmode = patch.emitmode;
        auto *entity = g_face_texlights[patch.faceNumber];
        if (entity) {
            out.has_scale = *ValueForKey(entity, "_scale") != 0;
            out.scale = FloatForKey(entity, "_scale");
            out.has_gap = *ValueForKey(entity, "_texlightgap") != 0;
            out.gap = FloatForKey(entity, "_texlightgap");
            out.has_cone = *ValueForKey(entity, "_cone") != 0;
            out.cone = FloatForKey(entity, "_cone");
            out.has_cone2 = *ValueForKey(entity, "_cone2") != 0;
            out.cone2 = FloatForKey(entity, "_cone2");
        }
        out.two_sided = g_face_entity[patch.faceNumber] != g_entities &&
                        GetTextureByNumber(g_dfaces[patch.faceNumber].texinfo)[0] == '!';
#endif
    }
    for (int i = 0; i < g_numentities; ++i) {
        auto *entity = &g_entities[i];
        const char *name = ValueForKey(entity, "classname");
        if (strncmp(name, "light", 5))
            continue;
        LMNativeLightEntity out{};
        GetVectorForKey(entity, "origin", out.origin);
        GetVectorForKey(entity, "angles", out.angles);
        out.style = IntForKey(entity, "style");
        auto parse_light = [&](const char *key, float *values) {
            double parsed[4]{};
            int count = sscanf(ValueForKey(entity, key), "%lf %lf %lf %lf", &parsed[0], &parsed[1],
                               &parsed[2], &parsed[3]);
            for (unsigned c = 0; c < 4; ++c)
                values[c] = float(parsed[c]);
            return count;
        };
        out.arguments = parse_light("_light", out.light);
        out.diffuse_arguments = parse_light("_diffuse_light", out.diffuse);
        out.diffuse2_arguments = parse_light("_diffuse_light2", out.diffuse2);
        out.angle = FloatForKey(entity, "angle");
        out.pitch = FloatForKey(entity, "pitch");
        out.cone = FloatForKey(entity, "_cone");
        out.cone2 = FloatForKey(entity, "_cone2");
        out.sky_key = FloatForKey(entity, "_sky");
        out.fade = FloatForKey(entity, "_fade");
        out.falloff = IntForKey(entity, "_falloff");
        out.fast = IntForKey(entity, "_fast");
        out.spread = FloatForKey(entity, "_spread");
        out.coring = FloatForKey(entity, "zhlt_stylecoring");
        out.has_coring = *ValueForKey(entity, "zhlt_stylecoring") != 0;
        out.skip =
            !strcmp(name, "light_shadow") || !strcmp(name, "light_bounce") || !strcmp(name, "light_surface");
        const char *target = ValueForKey(entity, "target");
        out.spot = !strcmp(name, "light_spot") || !strcmp(name, "light_environment") || *target;
        out.sky = out.sky_key || !strcmp(name, "light_environment");
        if (*target) {
            out.target_mode = 1;
            auto *destination = FindTargetEntity(target);
            if (destination) {
                GetVectorForKey(destination, "origin", out.target);
                out.target_mode = 2;
            }
        }
        if (!config.family || !out.skip) {
            if (out.arguments != 1 && out.arguments != 3 && out.arguments != 4)
                Log("light at (%f,%f,%f) has bad or missing '_light' value : '%s'\n", out.origin[0],
                    out.origin[1], out.origin[2], ValueForKey(entity, "_light"));
            else if (out.spot && out.target_mode == 1)
                Warning("light at (%i %i %i) has missing target", (int)out.origin[0], (int)out.origin[1],
                        (int)out.origin[2]);
        }
        batch.entities.push_back(out);
    }
    config.entities = unsigned(batch.entities.size());
}

void lm_native_accept_lights(const LMNativeLightBatch &batch) {
    std::vector<directlight_t *> heads(g_numleafs, nullptr);
    int count = 0;
    for (const auto &record : batch.lights) {
        if (!record.active)
            continue;
        const auto &value = record.light;
        auto *light = static_cast<directlight_t *>(calloc(1, sizeof(directlight_t)));
        if (!light)
            throw std::runtime_error("Cannot allocate native light transport");
        light->type = static_cast<emittype_t>(value.type);
        light->style = value.style;
        memcpy(light->origin, value.origin, sizeof light->origin);
        memcpy(light->normal, value.normal, sizeof light->normal);
        memcpy(light->intensity, value.intensity, sizeof light->intensity);
        memcpy(light->diffuse_intensity, value.diffuse, sizeof light->diffuse_intensity);
        light->stopdot = value.stopdot;
        light->stopdot2 = value.stopdot2;
        light->fade = value.fade;
#if defined(LM_ZHLT)
        light->falloff = value.falloff;
#else
        memcpy(light->diffuse_intensity2, value.diffuse2, sizeof light->diffuse_intensity2);
        light->topatch = value.topatch != 0;
        light->patch_area = value.area;
        light->patch_emitter_range = value.range;
        light->patch = value.patch == ~0u ? nullptr : g_patches + value.patch;
        light->texlightgap = value.gap;
        light->sunspreadangle = record.spread;
        light->numsunnormals = value.sun_count;
        if (value.sun_count) {
            light->sunnormals = static_cast<vec3_t *>(malloc(size_t(value.sun_count) * sizeof(vec3_t)));
            light->sunnormalweights = static_cast<float *>(malloc(size_t(value.sun_count) * sizeof(float)));
            if (!light->sunnormals || !light->sunnormalweights)
                throw std::runtime_error("Cannot allocate sunlight transport");
            memcpy(light->sunnormals, batch.sun_normals.data() + size_t(value.sun_first) * 3,
                   size_t(value.sun_count) * sizeof(vec3_t));
            memcpy(light->sunnormalweights, batch.sun_weights.data() + value.sun_first,
                   size_t(value.sun_count) * sizeof(float));
        }
#endif
        light->next = heads.at(value.leaf);
        heads[value.leaf] = light;
        ++count;
    }
#if !defined(LM_ZHLT)
    if (g_sky_lighting_fix) {
        directlight_t *sky = nullptr;
        for (int leaf = 0; leaf < 1 + g_dmodels[0].visleafs; ++leaf) {
            auto **link = &heads[leaf];
            while (*link) {
                auto *light = *link;
                if (light->type == emit_skylight) {
                    *link = light->next;
                    light->next = sky;
                    sky = light;
                } else
                    link = &light->next;
            }
        }
        while (auto *light = heads[0]) {
            heads[0] = light->next;
            free(light);
        }
        heads[0] = sky;
    }
#endif
    if (getenv("LM_AUDIT_NATIVE_LIGHTS")) {
        if (numdlights != count)
            throw std::runtime_error("CUDA native light count differs from CPU");
        for (int leaf = 0; leaf < g_numleafs; ++leaf) {
            const auto *actual = heads[leaf], *expected = directlights[leaf];
            while (actual && expected) {
                bool same = actual->type == expected->type && actual->style == expected->style &&
                            !memcmp(actual->origin, expected->origin, sizeof actual->origin) &&
                            !memcmp(actual->normal, expected->normal, sizeof actual->normal) &&
                            !memcmp(actual->intensity, expected->intensity, sizeof actual->intensity) &&
                            !memcmp(actual->diffuse_intensity, expected->diffuse_intensity,
                                    sizeof actual->diffuse_intensity) &&
                            actual->stopdot == expected->stopdot && actual->stopdot2 == expected->stopdot2 &&
                            actual->fade == expected->fade;
#if defined(LM_ZHLT)
                same = same && actual->falloff == expected->falloff;
#else
                same = same &&
                       !memcmp(actual->diffuse_intensity2, expected->diffuse_intensity2,
                               sizeof actual->diffuse_intensity2) &&
                       actual->topatch == expected->topatch && actual->patch_area == expected->patch_area &&
                       actual->patch_emitter_range == expected->patch_emitter_range &&
                       actual->patch == expected->patch && actual->texlightgap == expected->texlightgap &&
                       actual->sunspreadangle == expected->sunspreadangle &&
                       actual->numsunnormals == expected->numsunnormals;
                if (same && actual->numsunnormals)
                    same = !memcmp(actual->sunnormals, expected->sunnormals,
                                   size_t(actual->numsunnormals) * sizeof(vec3_t)) &&
                           !memcmp(actual->sunnormalweights, expected->sunnormalweights,
                                   size_t(actual->numsunnormals) * sizeof(float));
#endif
                if (!same)
                    throw std::runtime_error("CUDA native light construction differs from CPU at leaf " +
                                             std::to_string(leaf));
                actual = actual->next;
                expected = expected->next;
            }
            if (actual || expected)
                throw std::runtime_error("CUDA native light list differs from CPU");
        }
#if !defined(LM_ZHLT)
        if (memcmp(g_corings, batch.coring.data(), sizeof g_corings))
            throw std::runtime_error("CUDA native style thresholds differ from CPU");
#endif
        DeleteDirectLights();
    }
    for (int leaf = 0; leaf < g_numleafs; ++leaf)
        directlights[leaf] = heads[leaf];
    numdlights = count;
#if !defined(LM_ZHLT)
    memcpy(g_corings, batch.coring.data(), sizeof g_corings);
#endif
    Log("%i direct lights\n", numdlights);
}
