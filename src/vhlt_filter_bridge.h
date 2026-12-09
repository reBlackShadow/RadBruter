// Included after the pinned VHLT lightinfo_t/sample_t declarations. Packing
// retains native cache/style order; all filtering arithmetic runs on CUDA.
#include "gpu_scene.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

static std::vector<std::unique_ptr<LMNativeFeedbackBatch>> lm_vhlt_filtered_feedback;
static void lm_vhlt_prepare_feedback(const unsigned char *styles, int face,
    const lightinfo_t *l, LMNativeFeedbackBatch &batch) {
    auto &c = batch.config;
    memcpy(c.worldtotex, l->worldtotex, sizeof c.worldtotex); memcpy(c.texorg, l->texorg, sizeof c.texorg);
    memcpy(c.face_offset, g_face_offset[face], sizeof c.face_offset); memcpy(c.texmins, l->texmins, sizeof c.texmins);
    c.width = l->texsize[0] + 1; c.samples = l->numsurfpt; c.epsilon = ON_EPSILON;
    while (c.styles < ALLSTYLES && styles[c.styles] != 255) ++c.styles;
    batch.styles.assign(styles, styles + c.styles);
    for (auto *patch = g_face_patches[face]; patch; patch = patch->next) {
        LMNativeFeedbackPatch out{}; out.first = unsigned(batch.vertices.size() / 3); out.count = patch->winding->m_NumPoints;
        out.samples = patch->samples; memcpy(out.styles, patch->totalstyle_all, sizeof out.styles);
        memcpy(out.samplelight, patch->samplelight_all, sizeof out.samplelight); memcpy(out.direct, patch->directlight_all, sizeof out.direct);
        c.capacity = std::max(c.capacity, out.count + 16);
        if (out.count) {
            const float *points = &patch->winding->m_Points[0][0]; batch.vertices.insert(batch.vertices.end(), points, points + size_t(out.count) * 3);
        }
        batch.patches.push_back(out);
    }
    c.patches = unsigned(batch.patches.size()); c.vertices = unsigned(batch.vertices.size() / 3);
}

static void lm_vhlt_filter_face(const lightinfo_t *l, const unsigned char *styles,
                               std::vector<float> &filtered) {
    LMNativeFilterBatch batch;
    auto &c = batch.config;
    c.grid_width = l->lmcachewidth; c.grid_height = l->lmcacheheight;
    c.sample_width = l->texsize[0] + 1; c.samples = l->numsurfpt;
    c.density = l->lmcache_density; c.offset = l->lmcache_offset; c.side = l->lmcache_side;
    c.blur = g_blur; c.epsilon = NORMAL_EPSILON;
    c.bleedfix = g_bleedfix; c.drawnudge = g_drawnudge;
    while (c.styles < ALLSTYLES && styles[c.styles] != 255) ++c.styles;
    if (!c.styles) throw std::runtime_error("Missing VHLT filter light styles");
    size_t points = size_t(c.grid_width) * c.grid_height;
    batch.light.resize(points * c.styles * 3);
    batch.normals.resize(points * 3); batch.wallflags.resize(points);
    for (size_t i = 0; i < points; ++i) {
        memcpy(batch.light.data() + i * c.styles * 3, l->lmcache[i], c.styles * sizeof(vec3_t));
        memcpy(batch.normals.data() + i * 3, l->lmcache_normal[i], sizeof(vec3_t));
        batch.wallflags[i] = l->lmcache_wallflags[i];
    }
    std::unique_ptr<LMNativeFeedbackBatch> feedback;
    if (!getenv("LM_AUDIT_VHLT_FILTER") && !getenv("LM_AUDIT_VHLT_FEEDBACK") && g_face_patches[l->surfnum]) {
        feedback = std::make_unique<LMNativeFeedbackBatch>(); lm_vhlt_prepare_feedback(styles, l->surfnum, l, *feedback);
    }
    lm_native_filter_samples(batch, feedback.get());
    if (feedback) {
        if (lm_vhlt_filtered_feedback.size() != unsigned(g_numfaces)) lm_vhlt_filtered_feedback.resize(g_numfaces);
        lm_vhlt_filtered_feedback[l->surfnum] = std::move(feedback);
    }
    filtered = std::move(batch.result);
}

static void lm_vhlt_feedback_face(const sample_t *const *samples, const unsigned char *styles,
                                 int face, const lightinfo_t *l, LMNativeFeedbackBatch &batch) {
    if (unsigned(face) < lm_vhlt_filtered_feedback.size() && lm_vhlt_filtered_feedback[face]) {
        batch = std::move(*lm_vhlt_filtered_feedback[face]); lm_vhlt_filtered_feedback[face].reset(); return;
    }
    auto &c = batch.config;
    memcpy(c.worldtotex, l->worldtotex, sizeof c.worldtotex); memcpy(c.texorg, l->texorg, sizeof c.texorg);
    memcpy(c.face_offset, g_face_offset[face], sizeof c.face_offset);
    memcpy(c.texmins, l->texmins, sizeof c.texmins);
    c.width = l->texsize[0] + 1; c.samples = l->numsurfpt; c.epsilon = ON_EPSILON;
    while (c.styles < ALLSTYLES && styles[c.styles] != 255) ++c.styles;
    batch.styles.assign(styles, styles + c.styles);
    batch.light.resize(size_t(c.samples) * c.styles * 3);
    for (unsigned i = 0; i < c.samples; ++i)
        for (unsigned s = 0; s < c.styles; ++s)
            memcpy(batch.light.data() + (size_t(i) * c.styles + s) * 3, samples[s][i].light, sizeof(vec3_t));
    for (auto *patch = g_face_patches[face]; patch; patch = patch->next) {
        LMNativeFeedbackPatch out{};
        out.first = unsigned(batch.vertices.size() / 3); out.count = patch->winding->m_NumPoints;
        out.samples = patch->samples; memcpy(out.styles, patch->totalstyle_all, sizeof out.styles);
        memcpy(out.samplelight, patch->samplelight_all, sizeof out.samplelight);
        memcpy(out.direct, patch->directlight_all, sizeof out.direct);
        c.capacity = std::max(c.capacity, out.count + 16);
        if (out.count) {
            const float *points = &patch->winding->m_Points[0][0];
            batch.vertices.insert(batch.vertices.end(), points, points + size_t(out.count) * 3);
        }
        batch.patches.push_back(out);
    }
    c.patches = unsigned(batch.patches.size()); c.vertices = unsigned(batch.vertices.size() / 3);
    if (c.patches) lm_native_feedback_samples(batch);
}
static void lm_vhlt_accept_feedback(const LMNativeFeedbackBatch &batch, int face, bool audit) {
    unsigned i = 0;
    for (auto *patch = g_face_patches[face]; patch; patch = patch->next, ++i) {
        const auto &out = batch.patches.at(i);
        if (audit && (memcmp(&patch->samples, &out.samples, sizeof out.samples) ||
            memcmp(patch->totalstyle_all, out.styles, sizeof out.styles) ||
            memcmp(patch->samplelight_all, out.samplelight, sizeof out.samplelight) ||
            memcmp(patch->directlight_all, out.direct, sizeof out.direct)))
            Error("VHLT CUDA patch feedback differs from CPU on face %d, patch %u", face, i);
        patch->samples = out.samples; memcpy(patch->totalstyle_all, out.styles, sizeof out.styles);
        memcpy(patch->samplelight_all, out.samplelight, sizeof out.samplelight);
        memcpy(patch->directlight_all, out.direct, sizeof out.direct);
    }
    if (i != batch.patches.size()) throw std::runtime_error("Invalid VHLT CUDA patch feedback count");
}

static void lm_vhlt_finish_face(int face, const lightinfo_t *l, const sample_t *const *samples,
                               const unsigned char *styles, LMNativeFinishBatch &batch) {
    auto &c = batch.config;
    c.samples = l->numsurfpt; c.epsilon = NORMAL_EPSILON; c.circus = g_circus;
    memcpy(c.ambient, g_ambient, sizeof c.ambient); memcpy(c.coring, g_corings, sizeof c.coring);
    memcpy(c.circus_colors, s_circuscolors, sizeof c.circus_colors);
    memcpy(c.face_center, g_face_centroids[face], sizeof c.face_center);
    c.discarded = g_maxdiscardedlight; memcpy(c.discard_position, g_maxdiscardedpos, sizeof c.discard_position);
    if (const auto *patch = g_face_patches[face]) {
        c.has_emission = 1; c.emitstyle = patch->emitstyle;
        memcpy(c.emission, patch->baselight, sizeof c.emission);
    }
    while (c.styles < ALLSTYLES && styles[c.styles] != 255) ++c.styles;
    c.capacity = std::min(unsigned(ALLSTYLES), c.styles + c.has_emission);
    memcpy(batch.styles.data(), styles, batch.styles.size());
    batch.light.resize(size_t(c.samples) * c.capacity * 3);
    for (unsigned i = 0; i < c.samples; ++i)
        for (unsigned s = 0; s < c.styles; ++s)
            memcpy(batch.light.data() + (size_t(i) * c.capacity + s) * 3, samples[s][i].light, sizeof(vec3_t));
    for (auto *patch = g_face_patches[face]; patch; patch = patch->next) {
        LMNativeFinishPatch out{};
        memcpy(out.origin, patch->origin, sizeof out.origin); memcpy(out.styles, patch->totalstyle_all, sizeof out.styles);
        memcpy(out.total, patch->totallight_all, sizeof out.total); memcpy(out.direct, patch->directlight_all, sizeof out.direct);
        memcpy(out.result.totalstyle, patch->totalstyle, sizeof out.result.totalstyle);
        memcpy(out.result.directstyle, patch->directstyle, sizeof out.result.directstyle);
        memcpy(out.result.total, patch->totallight, sizeof out.result.total);
        memcpy(out.result.direct, patch->directlight, sizeof out.result.direct);
        batch.patches.push_back(out);
    }
    c.patches = unsigned(batch.patches.size());
    lm_native_finish_samples(batch);
}
static void lm_vhlt_audit_finish_samples(const LMNativeFinishBatch &batch, int face,
                                        const sample_t *const *samples, const unsigned char *styles) {
    if (memcmp(styles, batch.result.styles, sizeof batch.result.styles))
        Error("VHLT CUDA face style admission differs on face %d", face);
    for (unsigned s = 0; s < ALLSTYLES && styles[s] != 255; ++s) {
        if (s >= batch.config.capacity) Error("VHLT CUDA face style capacity differs on face %d", face);
        for (unsigned i = 0; i < batch.config.samples; ++i) {
            const float *value = batch.light.data() + (size_t(i) * batch.config.capacity + s) * 3;
            if (memcmp(samples[s][i].light, value, sizeof(vec3_t)))
                Error("VHLT CUDA face additions differ on face %d, sample %u, style %u", face, i, unsigned(styles[s]));
        }
    }
}
static void lm_vhlt_accept_finish(const LMNativeFinishBatch &batch, int face, sample_t **samples,
                                 unsigned char *styles, bool audit) {
    auto &native = facelight[face]; auto &surface = g_dfaces[face];
    const auto &c = batch.config; const auto &out = batch.result;
    if (audit && (memcmp(styles, out.styles, sizeof out.styles) ||
        memcmp(&g_maxdiscardedlight, &out.discarded, sizeof out.discarded) ||
        memcmp(g_maxdiscardedpos, out.discard_position, sizeof out.discard_position)))
        Error("VHLT CUDA face additions or discarded-light diagnostic differs on face %d", face);
    for (unsigned dest = 0; dest < MAXLIGHTMAPS; ++dest) {
        int slot = out.slots[dest];
        if (slot < -1 || (slot >= 0 && unsigned(slot) >= c.capacity))
            throw std::runtime_error("Invalid VHLT CUDA selected sample slot");
        unsigned char style = slot < 0 ? 255 : out.styles[slot];
        if (audit && surface.styles[dest] != style)
            Error("VHLT CUDA face style selection differs on face %d, slot %u", face, dest);
        surface.styles[dest] = style;
        if (slot < 0) { if (!audit) native.samples[dest] = nullptr; continue; }
        if (!audit) {
            native.samples[dest] = static_cast<sample_t *>(malloc(size_t(c.samples) * sizeof(sample_t)));
            hlassume(native.samples[dest] != nullptr, assume_NoMemory);
            memcpy(native.samples[dest], samples[slot], size_t(c.samples) * sizeof(sample_t));
        }
        for (unsigned i = 0; i < c.samples; ++i) {
            const float *value = batch.light.data() + (size_t(i) * c.capacity + slot) * 3;
            if (audit && memcmp(native.samples[dest][i].light, value, sizeof(vec3_t)))
                Error("VHLT CUDA face additions differ on face %d, sample %u, style %u", face, i, unsigned(style));
            memcpy(native.samples[dest][i].light, value, sizeof(vec3_t));
        }
    }
    unsigned i = 0;
    for (auto *patch = g_face_patches[face]; patch; patch = patch->next, ++i) {
        const auto &result = batch.patches.at(i).result;
        if (audit && (memcmp(patch->totalstyle, result.totalstyle, sizeof result.totalstyle) ||
            memcmp(patch->directstyle, result.directstyle, sizeof result.directstyle) ||
            memcmp(patch->totallight, result.total, sizeof result.total) ||
            memcmp(patch->directlight, result.direct, sizeof result.direct)))
            Error("VHLT CUDA patch style selection differs on face %d, patch %u", face, i);
        memcpy(patch->totalstyle, result.totalstyle, sizeof result.totalstyle);
        memcpy(patch->directstyle, result.directstyle, sizeof result.directstyle);
        memcpy(patch->totallight, result.total, sizeof result.total); memcpy(patch->directlight, result.direct, sizeof result.direct);
        if (!audit) {
            free(patch->totalstyle_all); patch->totalstyle_all = nullptr;
            free(patch->samplelight_all); patch->samplelight_all = nullptr;
            free(patch->totallight_all); patch->totallight_all = nullptr;
            free(patch->directlight_all); patch->directlight_all = nullptr;
        }
    }
    if (i != batch.patches.size()) throw std::runtime_error("Invalid VHLT CUDA finished patch count");
    if (!audit) for (unsigned s = 0; s < ALLSTYLES; ++s) free(samples[s]);
    memcpy(styles, out.styles, sizeof out.styles);
    g_maxdiscardedlight = out.discarded; memcpy(g_maxdiscardedpos, out.discard_position, sizeof out.discard_position);
    if (out.overflow && !audit) {
        if (++stylewarningcount >= stylewarningnext) {
            stylewarningnext = stylewarningcount * 2;
            Warning("Too many direct light styles on a face(?,?,?)");
            Warning(" total %d warnings for too many styles", stylewarningcount);
        }
    }
}
