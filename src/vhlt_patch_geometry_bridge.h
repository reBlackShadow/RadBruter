// Source-pinned VL34 patch transport and explicit original-constructor audit.
#undef min
#undef max
#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
#include <string>
#if !defined(HLRAD_SUBDIVIDEPATCH_NEW) || !defined(HLRAD_PATCHBLACK_FIX) || !defined(ZHLT_FREETEXTUREAXIS) || !defined(HLRAD_ACCURATEBOUNCE_REDUCEAREA)
#error Unsupported VHLT patch geometry configuration
#endif
static bool lm_vhlt_patch_reference = false;
static std::vector<std::array<float, 3>> lm_vhlt_patch_centers;
static unsigned lm_vhlt_winding_first = 0;
static std::vector<LMVhltPatchWindingResult> lm_vhlt_model_windings;
struct LMVhltPendingPatch { LMVhltPatchJob job; int face, style, bounce; Winding *winding; };
static std::vector<LMVhltPendingPatch> lm_vhlt_pending_patches;
static bool lm_vhlt_defer_patches = false;
static bool lm_vhlt_accept_patch(const LMVhltPatchJob &, const LMVhltPatchSummary &,
    const std::vector<LMVhltPatchResult> &, int, Winding *, int, int);
static void lm_vhlt_prepare_model_windings(const dmodel_t *model, const float *offset) {
    if (!lm_native_cuda_active() || !model->numfaces) return;
    if (getenv("LM_AUDIT_VHLT_PATCHES") && !lm_vhlt_pending_patches.empty())
        throw std::runtime_error("Unconsumed VHLT model patches");
    lm_vhlt_defer_patches = true;
    std::vector<LMVhltWindingRange> ranges(model->numfaces); std::vector<float> raw, endpoints;
    for (unsigned i = 0; i < ranges.size(); ++i) {
        const auto &face = g_dfaces[model->firstface + i]; auto &range = ranges[i]; range.first = unsigned(raw.size() / 3);
        if (g_texinfo[face.texinfo].flags & TEX_SPECIAL || face.numedges < 3) continue;
        range.count = face.numedges;
        for (unsigned edge_id = 0; edge_id < range.count; ++edge_id) {
            int index = g_dsurfedges[face.firstedge + edge_id]; const auto &edge = g_dedges[abs(index)];
            const float *point = g_dvertexes[edge.v[index < 0 ? 1 : 0]].point; raw.insert(raw.end(), point, point + 3);
            for (unsigned side : {index > 0 ? 0u : 1u, index > 0 ? 1u : 0u}) {
                const float *endpoint = g_dvertexes[edge.v[side]].point; endpoints.insert(endpoints.end(), endpoint, endpoint + 3);
            }
        }
    }
    lm_native_vhlt_model_windings(ranges, raw, endpoints, offset, lm_vhlt_model_windings);
    lm_vhlt_winding_first = unsigned(model->firstface);
    if (lm_vhlt_patch_centers.size() != unsigned(g_numfaces)) lm_vhlt_patch_centers.resize(g_numfaces);
    for (unsigned i = 0; i < ranges.size(); ++i)
        memcpy(lm_vhlt_patch_centers[lm_vhlt_winding_first + i].data(), lm_vhlt_model_windings[i].center, sizeof(vec3_t));
}
static bool lm_vhlt_model_offset(const float *first, const float *second, float *result) {
    if (!lm_native_cuda_active()) return false;
    std::vector<LMVhltParameter> input(3); std::vector<std::array<float,3>> output;
    for (unsigned c = 0; c < 3; ++c) { input[c].operation = 4; input[c].first = first[c]; input[c].second = second[c]; }
    lm_native_vhlt_parameters(input, output);
    for (unsigned c = 0; c < 3; ++c) {
        if (getenv("LM_AUDIT_VHLT_PATCHES")) {
            float expected = first[c] - second[c];
            if (memcmp(&expected, &output[c][0], sizeof(float))) throw std::runtime_error("VHLT CUDA alternate model origin differs");
        }
        result[c] = output[c][0];
    }
    return true;
}
static Winding *lm_vhlt_patch_winding(const dface_t &face) {
    if (!lm_native_cuda_active()) return new Winding(face);
    if ((g_texinfo[face.texinfo].flags & TEX_SPECIAL) || face.numedges < 3) return new Winding(0);
    unsigned id = unsigned(&face - g_dfaces);
    if (id >= lm_vhlt_winding_first && id - lm_vhlt_winding_first < lm_vhlt_model_windings.size()) {
        const auto &result = lm_vhlt_model_windings[id - lm_vhlt_winding_first];
        auto *w = new Winding(std::max(3u, result.winding.count)); w->m_NumPoints = result.winding.count;
        memcpy(w->m_Points, result.winding.point, size_t(result.winding.count) * sizeof(vec3_t)); return w;
    }
    std::vector<float> raw(size_t(face.numedges) * 3), endpoints(size_t(face.numedges) * 6);
    for (unsigned i = 0; i < unsigned(face.numedges); ++i) {
        int index = g_dsurfedges[face.firstedge + i]; const auto &edge = g_dedges[abs(index)];
        memcpy(raw.data() + size_t(i) * 3, g_dvertexes[edge.v[index < 0 ? 1 : 0]].point, sizeof(vec3_t));
        memcpy(endpoints.data() + size_t(i) * 6, g_dvertexes[edge.v[index > 0 ? 0 : 1]].point, sizeof(vec3_t));
        memcpy(endpoints.data() + size_t(i) * 6 + 3, g_dvertexes[edge.v[index > 0 ? 1 : 0]].point, sizeof(vec3_t));
    }
    unsigned fn = unsigned(&face - g_dfaces); LMVhltPatchWindingResult result{};
    lm_native_vhlt_patch_winding(raw, endpoints, g_face_offset[fn], result);
    if (lm_vhlt_patch_centers.size() != unsigned(g_numfaces)) lm_vhlt_patch_centers.resize(g_numfaces);
    memcpy(lm_vhlt_patch_centers[fn].data(), result.center, sizeof(vec3_t));
    auto *w = new Winding(std::max(3u, result.winding.count)); w->m_NumPoints = result.winding.count;
    memcpy(w->m_Points, result.winding.point, size_t(result.winding.count) * sizeof(vec3_t));
    return w;
}
static bool lm_vhlt_make_patch(int fn, Winding *w, int style, int bouncestyle) {
    if (!lm_native_cuda_active() || lm_vhlt_patch_reference) return false;
    const auto &face = g_dfaces[fn];
    if (g_texinfo[face.texinfo].flags & TEX_SPECIAL || w->m_NumPoints < 3) { delete w; return true; }
    if (w->m_NumPoints > 128) Error("VHLT patch winding exceeds native limit");
    LMVhltPatchJob job{}; const auto *plane = getPlaneFromFaceNumber(fn);
    memcpy(job.plane.normal, plane->normal, sizeof(vec3_t)); job.plane.distance = plane->dist; job.plane.face = fn;
    memcpy(job.plane.offset, g_face_offset[fn], sizeof(vec3_t)); job.winding.count = w->m_NumPoints;
    memcpy(job.winding.point, w->m_Points, size_t(w->m_NumPoints) * sizeof(vec3_t)); job.edges = face.numedges;
    job.prepared_center = 1; memcpy(job.center, lm_vhlt_patch_centers.at(fn).data(), sizeof(vec3_t));
    for (unsigned axis = 0; axis < 2; ++axis) memcpy(job.texture[axis], g_texinfo[face.texinfo].vecs[axis], sizeof(vec3_t));
    const auto &texture = g_textures[g_texinfo[face.texinfo].miptex];
    LightForTexture(texture.name, job.emission); memcpy(job.reflectivity, texture.reflectivity, sizeof(vec3_t));
    memcpy(job.translucent, g_translucenttextures[g_texinfo[face.texinfo].miptex], sizeof(vec3_t));
    job.style = style; job.bounce_style = bouncestyle; job.chop_scale = ChopScaleForTexture(fn); job.previous_area = totalarea;
    auto *light = g_face_texlights[fn];
    if (light) {
        job.style = IntForKey(light, "style"); if (job.style < 0) job.style = -job.style; job.style = (unsigned char)job.style;
        if (job.style >= ALLSTYLES) Error("invalid VHLT light style %d", job.style);
        job.has_custom_light = 1;
        int values = sscanf(ValueForKey(light, "_light"), "%lf %lf %lf %lf", &job.custom_light[0], &job.custom_light[1],
                            &job.custom_light[2], &job.custom_light[3]);
        job.light_values = values > 0 ? unsigned(values) : 0;
        job.has_texture_color = *ValueForKey(light, "_texcolor") != 0;
        if (job.has_texture_color) GetVectorForKey(light, "_texcolor", job.texture_color);
        job.has_custom_chop = *ValueForKey(light, "_chop") != 0; job.custom_chop = FloatForKey(light, "_chop");
        job.has_emission_scale = *ValueForKey(light, "_scale") != 0; job.emission_scale = FloatForKey(light, "_scale");
        job.fast = IntForKey(light, "_fast");
    }
    int entity = int(g_face_entity[fn] - g_entities); job.world = entity == 0; job.opaque = ~0u;
    if (!job.world) for (unsigned i = 0; i < g_opaque_face_count; ++i) {
        const auto &opaque = g_opaque_face_list[i]; if (opaque.entitynum != entity) continue;
        job.opaque = unsigned(opaque.transparency) | (opaque.style != -1 ? 2u : 0u);
        memcpy(job.transparency, opaque.transparency_scale, sizeof(vec3_t)); break;
    }
#ifdef ZHLT_HIDDENSOUNDTEXTURE
    if (g_dmodels[0].firstface <= fn && fn < g_dmodels[0].firstface + g_dmodels[0].numfaces) {
        job.hidden = 1;
        for (int i = 0; i < g_nummarksurfaces; ++i) if (g_dmarksurfaces[i] == fn) { job.hidden = 0; break; }
    }
#endif
    if (lm_vhlt_defer_patches) {
        lm_vhlt_pending_patches.push_back({job, fn, style, bouncestyle, w}); return true;
    }
    LMVhltPatchSummary summary{}; std::vector<LMVhltPatchResult> patches;
    lm_native_vhlt_patch_geometry(job, summary, patches);
    return lm_vhlt_accept_patch(job, summary, patches, fn, w, style, bouncestyle);
}
static bool lm_vhlt_accept_patch(const LMVhltPatchJob &job, const LMVhltPatchSummary &summary,
    const std::vector<LMVhltPatchResult> &patches, int fn, Winding *w, int style, int bouncestyle) {
    const auto &face = g_dfaces[fn];
    if (uint64_t(g_num_patches) + patches.size() >= MAX_PATCHES) Error("VHLT CUDA patch limit exceeded");
    unsigned first = g_num_patches;
    if (getenv("LM_AUDIT_VHLT_PATCHES")) {
        delete w; w = new Winding(face);
        for (unsigned i = 0; i < w->m_NumPoints; ++i) VectorAdd(w->m_Points[i], g_face_offset[fn], w->m_Points[i]);
        lm_vhlt_patch_reference = true;
        MakePatchForFace(fn, w, style, bouncestyle);
        lm_vhlt_patch_reference = false;
        if (g_num_patches - first != patches.size() || totalarea != summary.total_area ||
            memcmp(g_face_centroids[fn], summary.center, sizeof(vec3_t)))
            throw std::runtime_error("VHLT CUDA patch counts/centroid differ on face " + std::to_string(fn));
        for (unsigned i = 0; i < patches.size(); ++i) {
            const auto &expected = g_patches[first + i]; const auto &actual = patches[i];
            auto fail = [&](const char *field) {
                throw std::runtime_error("VHLT CUDA patch " + std::string(field) + " differs on face " + std::to_string(fn) +
                                         ", patch " + std::to_string(i));
            };
            if (expected.winding->m_NumPoints != actual.winding.count ||
                memcmp(expected.winding->m_Points, actual.winding.point, size_t(actual.winding.count) * sizeof(vec3_t))) fail("winding");
            if (expected.area != actual.area) fail("area");
            if (memcmp(expected.origin, actual.origin, sizeof(vec3_t)) || unsigned(expected.flags) != actual.flags) fail("origin");
            if (expected.exposure != actual.exposure) fail("exposure");
            if (expected.emitter_skylevel != actual.sky_level || expected.emitter_range != actual.emitter_range) fail("emitter range");
            if (expected.scale != summary.scale || expected.chop != summary.chop) fail("scale/chop");
            if (memcmp(expected.baselight, summary.emission, sizeof(vec3_t)) || expected.emitstyle != summary.style ||
                expected.emitmode != bool(summary.emit_mode)) fail("emission");
            if (memcmp(expected.texturereflectivity, summary.reflectivity, sizeof(vec3_t))) fail("texture reflectivity");
            if (memcmp(expected.bouncereflectivity, summary.bounce_reflectivity, sizeof(vec3_t))) {
                char detail[200]; snprintf(detail, sizeof detail, "bounce reflectivity (CPU %a %a %a; CUDA %a %a %a; world %u hidden %u)",
                    double(expected.bouncereflectivity[0]), double(expected.bouncereflectivity[1]), double(expected.bouncereflectivity[2]),
                    double(summary.bounce_reflectivity[0]), double(summary.bounce_reflectivity[1]), double(summary.bounce_reflectivity[2]),
                    job.world, job.hidden); fail(detail);
            }
            if (expected.bouncestyle != summary.bounce_style) fail("bounce style");
            if (expected.translucent_b != bool(summary.translucent)) fail("translucency");
            if (unsigned(PointInLeaf(expected.origin) - g_dleafs) != actual.leaf) fail("leaf");
            g_patches[first + i].leafnum = actual.leaf;
        }
        return true;
    }
    if (patches.empty()) { delete w; return true; }
    totalarea = summary.total_area; memcpy(g_face_centroids[fn], summary.center, sizeof(vec3_t));
    for (unsigned i = 0; i < patches.size(); ++i) {
        const auto &input = patches[i]; auto &patch = g_patches[first + i]; memset(&patch, 0, sizeof patch);
        patch.faceNumber = fn; patch.flags = static_cast<ePatchFlags>(input.flags); patch.area = input.area;
        memcpy(patch.origin, input.origin, sizeof(vec3_t)); patch.scale = summary.scale; patch.chop = summary.chop;
        patch.emitstyle = summary.style; patch.emitmode = summary.emit_mode != 0; patch.bouncestyle = summary.bounce_style;
        memcpy(patch.baselight, summary.emission, sizeof(vec3_t)); memcpy(patch.texturereflectivity, summary.reflectivity, sizeof(vec3_t));
        memcpy(patch.bouncereflectivity, summary.bounce_reflectivity, sizeof(vec3_t));
        memcpy(patch.translucent_v, job.translucent, sizeof(vec3_t)); patch.translucent_b = summary.translucent != 0;
        patch.exposure = input.exposure; patch.emitter_range = input.emitter_range; patch.emitter_skylevel = input.sky_level;
        patch.leafnum = input.leaf; patch.winding = new Winding(input.winding.count);
        memcpy(patch.winding->m_Points, input.winding.point, size_t(input.winding.count) * sizeof(vec3_t));
    }
    delete w; g_face_patches[fn] = g_patches + first; g_num_patches += unsigned(patches.size()); return true;
}
static void lm_vhlt_finish_model_patches(bool final) {
    if (!lm_native_cuda_active()) return;
    if (!final && !getenv("LM_AUDIT_VHLT_PATCHES")) return;
    lm_vhlt_defer_patches = false;
    if (lm_vhlt_pending_patches.empty()) return;
    std::vector<LMVhltPatchJob> jobs; jobs.reserve(lm_vhlt_pending_patches.size());
    for (const auto &pending : lm_vhlt_pending_patches) jobs.push_back(pending.job);
    std::vector<LMVhltPatchSummary> summaries; std::vector<unsigned> offsets; std::vector<LMVhltPatchResult> patches;
    lm_native_vhlt_patch_batch(jobs, summaries, offsets, patches);
    for (unsigned i = 0; i < jobs.size(); ++i) {
        const auto &pending = lm_vhlt_pending_patches[i];
        std::vector<LMVhltPatchResult> face_patches(patches.begin() + offsets[i], patches.begin() + offsets[i + 1]);
        lm_vhlt_accept_patch(pending.job, summaries[i], face_patches, pending.face, pending.winding, pending.style, pending.bounce);
    }
    lm_vhlt_pending_patches.clear();
}
