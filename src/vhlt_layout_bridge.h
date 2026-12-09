// Host work packs native arrays and binds allocations to CUDA's selected
// sample slots. The original arithmetic runs only under the explicit audit.
#include "gpu_scene.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#if !defined(HLRAD_AUTOCORING) || !defined(HLRAD_LOCALTRIANGULATION) || !defined(HLRAD_REDUCELIGHTMAP) || defined(ZHLT_XASH)
#error Unsupported VHLT lightmap layout configuration
#endif
static_assert(ALLSTYLES == 64 && MAXLIGHTMAPS == 4, "VHLT layout style dimensions changed");
static bool lm_vhlt_layout_reference = false;
static bool lm_vhlt_prepare_layout() {
    if (!lm_native_cuda_active() || lm_vhlt_layout_reference) return false;
    LMVhltLayoutBatch batch; auto &c = batch.config;
    c.faces = g_numfaces; c.patches = g_num_patches; c.limit = g_max_map_lightdata; c.epsilon = NORMAL_EPSILON;
    memcpy(c.coring, g_corings, sizeof c.coring); c.discarded = g_maxdiscardedlight;
    memcpy(c.discard_position, g_maxdiscardedpos, sizeof c.discard_position);
    batch.faces.resize(c.faces); batch.patches.resize(c.patches);
    for (unsigned p = 0; p < c.patches; ++p) {
        memcpy(batch.patches[p].styles, g_patches[p].totalstyle, sizeof batch.patches[p].styles);
        memcpy(batch.patches[p].light, g_patches[p].totallight, sizeof batch.patches[p].light);
    }
    for (unsigned f = 0; f < c.faces; ++f) {
        auto &out = batch.faces[f]; const auto &face = g_dfaces[f]; const auto &fl = facelight[f];
        out.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        memcpy(out.styles, face.styles, sizeof out.styles); out.offset = face.lightofs;
        memcpy(out.center, g_face_centroids[f], sizeof out.center);
        if (out.special) continue;
        out.first = unsigned(batch.light.size() / 12); out.samples = fl.numsamples;
        batch.light.resize(batch.light.size() + size_t(out.samples) * 12);
        for (unsigned slot = 0; slot < 4 && face.styles[slot] != 255; ++slot)
            for (unsigned sample = 0; sample < out.samples; ++sample)
                memcpy(batch.light.data() + (size_t(out.first + sample) * 4 + slot) * 3,
                       fl.samples[slot][sample].light, sizeof(vec3_t));
        int count = 0; const int *indices = nullptr; GetTriangulationPatches(f, &count, &indices);
        out.patch_first = unsigned(batch.indices.size()); out.patch_count = count;
        for (int i = 0; i < count; ++i) batch.indices.push_back(indices[i]);
    }
    c.indices = unsigned(batch.indices.size()); c.samples = unsigned(batch.light.size() / 12);
    lm_native_vhlt_layout(batch);
    // Clone bytes before the reference routine frees its old sample arrays.
    // A newly admitted patch style inherits style-zero geometry with zero light.
    std::vector<std::array<std::vector<sample_t>, 4>> selected(c.faces);
    for (unsigned f = 0; f < c.faces; ++f) {
        if (batch.faces[f].special) continue;
        const auto &result = batch.results.at(f); const auto &fl = facelight[f];
        for (unsigned slot = 0; slot < 4 && result.styles[slot] != 255; ++slot) {
            int source = result.slots[slot];
            if (source < -1 || source >= 4 || !fl.samples[source < 0 ? 0 : source])
                throw std::runtime_error("Invalid VHLT CUDA lightmap sample source");
            auto &samples = selected[f][slot]; samples.resize(fl.numsamples);
            memcpy(samples.data(), fl.samples[source < 0 ? 0 : source], samples.size() * sizeof(sample_t));
            if (source < 0) for (auto &sample : samples) memset(sample.light, 0, sizeof sample.light);
        }
    }
    bool audit = getenv("LM_AUDIT_VHLT_LAYOUT") != nullptr;
    if (audit) {
        lm_vhlt_layout_reference = true; PrecompLightmapOffsets(); lm_vhlt_layout_reference = false;
        if (batch.totals.bytes != unsigned(g_lightdatasize) ||
            memcmp(&batch.totals.discarded, &g_maxdiscardedlight, sizeof(float)) ||
            memcmp(batch.totals.discard_position, g_maxdiscardedpos, sizeof(vec3_t)))
            Error("VHLT CUDA lightmap size or discarded-light diagnostic differs from CPU");
    }
    for (unsigned f = 0; f < c.faces; ++f) {
        const auto &out = batch.results[f]; auto &face = g_dfaces[f]; auto &fl = facelight[f];
        if (audit && (memcmp(face.styles, out.styles, sizeof out.styles) || face.lightofs != out.offset))
            Error("VHLT CUDA lightmap styles or offset differ on face %u", f);
        if (!batch.faces[f].special) {
            if (!audit) for (unsigned slot = 0; slot < 4 && face.styles[slot] != 255; ++slot) free(fl.samples[slot]);
            for (unsigned slot = 0; slot < 4; ++slot) {
                const auto &samples = selected[f][slot];
                if (out.styles[slot] == 255) { if (!audit) fl.samples[slot] = nullptr; continue; }
                if (audit) {
                    if (!fl.samples[slot] || memcmp(fl.samples[slot], samples.data(), samples.size() * sizeof(sample_t)))
                        Error("VHLT CUDA lightmap sample binding differs on face %u, slot %u", f, slot);
                } else {
                    fl.samples[slot] = static_cast<sample_t *>(malloc(samples.size() * sizeof(sample_t)));
                    hlassume(fl.samples[slot] != nullptr, assume_NoMemory);
                    memcpy(fl.samples[slot], samples.data(), samples.size() * sizeof(sample_t));
                }
            }
        }
        memcpy(face.styles, out.styles, sizeof out.styles); face.lightofs = out.offset;
    }
    g_lightdatasize = batch.totals.bytes; g_maxdiscardedlight = batch.totals.discarded;
    memcpy(g_maxdiscardedpos, batch.totals.discard_position, sizeof(vec3_t));
    return true;
}
