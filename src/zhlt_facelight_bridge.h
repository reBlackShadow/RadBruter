#undef min
#undef max
#include "gpu_scene.h"

void lm_native_export_zhlt_face_lighting(LMZhltFaceLightingBatch &batch) {
    const auto &samples = lm_native_zhlt_sample_data();
    auto &c = batch.config;
    c.faces = g_numfaces; c.points = unsigned(samples.points.size() / 3);
    c.queries = unsigned(samples.queries.size()); c.patches = g_num_patches;
    c.extra = g_extra; c.bounces = g_numbounce; c.circus = g_circus;
    memcpy(c.ambient, g_ambient, sizeof c.ambient);
    batch.points = samples.points;
    batch.weights.reserve(c.queries);
    for (const auto &query : samples.queries) batch.weights.push_back(query.weight);
    batch.faces.resize(c.faces); batch.patches.resize(c.patches);
    for (unsigned id = 0; id < c.patches; ++id) {
        const auto &p = g_patches[id]; auto &out = batch.patches[id];
        out.first = unsigned(batch.vertices.size() / 3); out.count = p.winding->m_NumPoints;
        const float *points = &p.winding->m_Points[0][0];
        batch.vertices.insert(batch.vertices.end(), points, points + size_t(out.count) * 3);
        memcpy(out.styles, p.totalstyle, sizeof out.styles); memcpy(out.samples, p.samples, sizeof out.samples);
        memcpy(out.samplelight, p.samplelight, sizeof out.samplelight);
        memcpy(out.total, p.totallight, sizeof out.total); memcpy(out.direct, p.directlight, sizeof out.direct);
        memcpy(out.baselight, p.baselight, sizeof out.baselight); out.emitstyle = p.emitstyle;
    }
    for (unsigned id = 0; id < c.faces; ++id) {
        auto &out = batch.faces[id]; const auto &mapping = samples.mappings.at(id);
        out.first = mapping.first; out.count = mapping.count;
        out.query_first = mapping.query_first; out.queries = mapping.queries;
        out.special = (g_texinfo[g_dfaces[id].texinfo].flags & TEX_SPECIAL) != 0;
        out.patch_first = unsigned(batch.indices.size());
        for (auto *p = g_face_patches[id]; p; p = p->next) {
            batch.indices.push_back(unsigned(p - g_patches)); ++out.patch_count;
        }
        for (unsigned j = 0; j < g_opaque_face_count; ++j)
            if (g_opaque_face_list[j].facenum == int(id) && g_opaque_face_list[j].transparency) {
                out.transparency = float(g_opaque_face_list[j].transparency); break;
            }
    }
    c.indices = unsigned(batch.indices.size()); c.vertices = unsigned(batch.vertices.size() / 3);
}
void lm_native_restore_zhlt_patch_lighting(const std::vector<LMZhltFaceLightPatch> &values) {
    if (values.size() != g_num_patches) throw std::runtime_error("Invalid ZHLT patch lighting result");
    for (unsigned id = 0; id < values.size(); ++id) {
        const auto &in = values[id]; auto &p = g_patches[id];
        memcpy(p.totalstyle, in.styles, sizeof in.styles); memcpy(p.samples, in.samples, sizeof in.samples);
        memcpy(p.samplelight, in.samplelight, sizeof in.samplelight);
        memcpy(p.totallight, in.total, sizeof in.total); memcpy(p.directlight, in.direct, sizeof in.direct);
    }
}
void lm_native_import_zhlt_face_lighting(const LMZhltFaceLightingBatch &batch) {
    if (batch.faces.size() != unsigned(g_numfaces) || batch.results.size() != unsigned(g_numfaces) ||
        batch.samples.size() != batch.config.points) throw std::runtime_error("Invalid ZHLT face lighting result");
    lm_native_restore_zhlt_patch_lighting(batch.patches);
    for (unsigned id = 0; id < batch.faces.size(); ++id) {
        const auto &input = batch.faces[id]; const auto &result = batch.results[id];
        auto &face = g_dfaces[id]; auto &light = facelight[id];
        face.lightofs = -1; memcpy(face.styles, result.styles, sizeof face.styles);
        light.numsamples = input.count;
        for (unsigned slot = 0; slot < MAXLIGHTMAPS; ++slot) {
            free(light.samples[slot]); light.samples[slot] = nullptr;
            if (input.special || !input.count) continue;
            light.samples[slot] = static_cast<sample_t *>(calloc(input.count, sizeof(sample_t)));
            if (!light.samples[slot]) throw std::bad_alloc();
            for (unsigned i = 0; i < input.count; ++i) {
                auto &sample = light.samples[slot][i];
                memcpy(sample.pos, batch.points.data() + size_t(input.first + i) * 3, sizeof sample.pos);
                memcpy(sample.light, batch.samples[input.first + i].light[slot], sizeof sample.light);
                if (!slot && input.patch_count) {
                    const auto &patch = batch.patches[batch.indices[input.patch_first]];
                    lm_native_local_direct(id, i, input.count, batch.samples[input.first + i].before_emission,
                                           patch.baselight);
                }
            }
        }
    }
}
void lm_native_audit_zhlt_face_lighting(const LMZhltFaceLightingBatch &batch) {
    for (unsigned id = 0; id < batch.faces.size(); ++id) {
        const auto &face = batch.faces[id];
        if (memcmp(g_dfaces[id].styles, batch.results[id].styles, MAXLIGHTMAPS) ||
            unsigned(facelight[id].numsamples) != face.count)
            throw std::runtime_error("ZHLT CUDA face styles/count differ at face " + std::to_string(id));
        if (face.special) continue;
        for (unsigned slot = 0; slot < MAXLIGHTMAPS; ++slot) for (unsigned i = 0; i < face.count; ++i) {
            const auto &sample = facelight[id].samples[slot][i];
            if (memcmp(sample.pos, batch.points.data() + size_t(face.first + i) * 3, sizeof sample.pos) ||
                memcmp(sample.light, batch.samples[face.first + i].light[slot], sizeof sample.light))
                throw std::runtime_error("ZHLT CUDA face accumulation differs at face " + std::to_string(id) +
                    ", sample " + std::to_string(i) + ", slot " + std::to_string(slot));
        }
    }
    for (unsigned id = 0; id < batch.patches.size(); ++id) {
        const auto &expected = batch.patches[id]; const auto &actual = g_patches[id];
        if (memcmp(actual.totalstyle, expected.styles, sizeof expected.styles) ||
            memcmp(actual.samples, expected.samples, sizeof expected.samples) ||
            memcmp(actual.samplelight, expected.samplelight, sizeof expected.samplelight) ||
            memcmp(actual.totallight, expected.total, sizeof expected.total) ||
            memcmp(actual.directlight, expected.direct, sizeof expected.direct))
            throw std::runtime_error("ZHLT CUDA patch feedback differs at patch " + std::to_string(id));
    }
}

void lm_native_export_zhlt_layout(std::vector<LMZhltLightmapLayout> &faces) {
    faces.resize(g_numfaces);
    for (int i = 0; i < g_numfaces; ++i) {
        auto &out = faces[i]; const auto &face = g_dfaces[i];
        out.samples = facelight[i].numsamples;
        out.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        memcpy(out.styles, face.styles, sizeof out.styles); out.offset = face.lightofs;
        const auto *patch = g_face_patches[i]; out.has_patch = patch != nullptr;
        if (patch) for (unsigned s = 0; s < 4; ++s) out.patch_styles[s] = patch->totalstyle[s];
    }
}
void lm_native_accept_zhlt_layout(const std::vector<LMZhltLightmapLayout> &faces, unsigned bytes, bool audit) {
    if (audit) {
        PrecompLightmapOffsets();
        if (bytes != unsigned(g_lightdatasize)) throw std::runtime_error("ZHLT CUDA lightmap size differs from CPU");
        for (int i = 0; i < g_numfaces; ++i)
            if (memcmp(faces[i].styles, g_dfaces[i].styles, sizeof faces[i].styles) || faces[i].offset != g_dfaces[i].lightofs)
                throw std::runtime_error("ZHLT CUDA lightmap layout differs at face " + std::to_string(i));
    }
    for (int i = 0; i < g_numfaces; ++i) {
        memcpy(g_dfaces[i].styles, faces[i].styles, sizeof faces[i].styles); g_dfaces[i].lightofs = faces[i].offset;
        for (unsigned j = 0; !audit && j < faces[i].warnings; ++j) {
            if (!g_warned_direct || g_verbose) {
                const auto *patch = g_face_patches[i];
                Warning("Too many direct light styles on a face(%f,%f,%f)", patch->origin[0], patch->origin[1], patch->origin[2]);
                g_warned_direct = true;
            }
        }
    }
    g_lightdatasize = bytes;
}

