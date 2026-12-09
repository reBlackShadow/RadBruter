#pragma once
#include "gpu_types.h"
#include <array>
#include <string>
#include <vector>

struct LMNativeFilterBatch {
    LMNativeFilterConfig config{};
    std::vector<float> light, normals, result;
    std::vector<unsigned> wallflags;
};

struct LMNativeFeedbackBatch {
    LMNativeFeedbackConfig config{};
    std::vector<LMNativeFeedbackPatch> patches;
    std::vector<float> vertices, light;
    std::vector<unsigned char> styles;
};

struct LMNativeFinishBatch {
    LMNativeFinishConfig config{};
    LMNativeFinishResult result{};
    std::array<unsigned char, 64> styles{};
    std::vector<LMNativeFinishPatch> patches;
    std::vector<float> light;
};

struct LMNativeComposeBatch {
    std::vector<LMNativeComposeJob> jobs;
    std::vector<float> front, back, initial, result;
};

struct LMVhltSampleBatch {
    LMVhltSampleConfig config{};
    std::vector<LMVhltSampleFace> faces;
    std::vector<float> vertices;
    std::vector<LMVhltSampleMapping> mappings;
};

struct LMVhltSmoothBatch {
    LMVhltSmoothConfig config{};
    std::vector<LMVhltSmoothFace> faces;
    std::vector<LMVhltSmoothEdge> edges;
    std::vector<float> vertices;
    std::vector<int> occurrences, neighbors;
    std::vector<unsigned> edge_offsets, visits;
};

struct LMVhltLayoutBatch {
    LMVhltLayoutConfig config{};
    LMVhltLayoutTotals totals{};
    std::vector<LMVhltLayoutFace> faces;
    std::vector<LMVhltLayoutPatch> patches;
    std::vector<unsigned> indices;
    std::vector<float> light;
    std::vector<LMVhltLayoutResult> results;
};
void lm_native_vhlt_layout(LMVhltLayoutBatch &batch);

struct LMVhltPvsBatch {
    LMVhltPvsConfig config{};
    std::vector<LMTraceNode> nodes;
    std::vector<int> offsets;
    std::vector<unsigned char> compressed, decoded;
};

struct LMVhltTrianBatch {
    LMVhltTrianConfig config{};
    LMVhltTrianTotals totals{};
    std::vector<LMVhltTrianFace> faces;
    std::vector<LMVhltTrianEdge> edges;
    std::vector<LMVhltTrianPatch> patches;
    std::vector<unsigned> indices, vertex_neighbors;
    std::vector<float> vertices;
    std::vector<LMVhltTrianFaceResult> face_results;
    std::vector<unsigned> neighbors, used;
    std::vector<LMVhltTrianWall> walls;
    std::vector<LMNativeInterpLocal> locals;
    std::vector<LMNativeInterpWedge> wedges;
    std::vector<LMNativeInterpHull> hulls;
};
#if defined(LM_VHLT)
void lm_native_export_vhlt_triangulations(LMVhltTrianBatch &batch);
void lm_native_accept_vhlt_triangulations(const LMVhltTrianBatch &batch, bool audit);
#endif
#if defined(LM_VHLT)
void lm_native_export_vhlt_pvs(LMVhltPvsBatch &batch);
void lm_native_accept_vhlt_pvs(LMVhltPvsBatch &&batch);
#endif

struct LMZhltGeometryBatch {
    LMZhltGeometryConfig config{};
    LMZhltGeometryTotals totals{};
    std::vector<LMZhltGeometryModel> models;
    std::vector<LMZhltGeometryFace> faces;
    std::vector<LMQradGeometryEdge> edges;
    std::vector<LMTraceNode> nodes;
    std::vector<int> contents;
    std::vector<unsigned> face_order, edge_offsets, occurrences;
    std::vector<LMZhltGeometryModelResult> model_results;
    std::vector<LMZhltGeometryFaceResult> face_results;
    std::vector<LMZhltGeometryEdgeResult> edge_results;
    std::vector<LMZhltGeometryPatch> patches;
    std::vector<float> vertices, winding_vertices;
    std::vector<unsigned> patch_order, face_heads, next;
};
struct LMZhltSampleBatch {
    LMZhltSampleConfig config{};
    std::string query_key;
    std::vector<LMZhltSampleFace> faces;
    std::vector<LMQradGeometryEdge> edges;
    std::vector<LMZhltGeometryEdgeResult> shared;
    std::vector<LMTraceNode> bsp, trace;
    std::vector<int> contents, leaf_offsets;
    std::vector<unsigned char> vis, pvs;
    std::vector<LMZhltOpaqueFace> opaque;
    std::vector<float> opaque_vertices;
    std::vector<LMZhltSampleMapping> mappings;
    std::vector<float> points;
    std::vector<unsigned> owners, leaves;
    std::vector<LMZhltSampleQuery> queries;
};
template <class Batch, class Visit> void lm_zhlt_sample_inputs(Batch &batch, Visit visit) {
    visit(batch.faces); visit(batch.edges); visit(batch.shared); visit(batch.bsp); visit(batch.trace);
    visit(batch.contents); visit(batch.leaf_offsets); visit(batch.vis); visit(batch.opaque); visit(batch.opaque_vertices);
}
template <class Batch, class Visit> void lm_zhlt_sample_outputs(Batch &batch, Visit visit) {
    visit(batch.mappings); visit(batch.points); visit(batch.owners); visit(batch.leaves); visit(batch.queries); visit(batch.pvs);
}
template <class Batch, class Visit> void lm_zhlt_geometry_inputs(Batch &batch, Visit visit) {
    visit(batch.models); visit(batch.faces); visit(batch.edges); visit(batch.nodes); visit(batch.contents); visit(batch.face_order);
    visit(batch.edge_offsets); visit(batch.occurrences);
}
template <class Batch, class Visit> void lm_zhlt_geometry_outputs(Batch &batch, Visit visit) {
    visit(batch.model_results); visit(batch.face_results); visit(batch.edge_results); visit(batch.patches); visit(batch.vertices);
    visit(batch.winding_vertices); visit(batch.patch_order); visit(batch.face_heads); visit(batch.next);
}
struct LMNativeCopyBatch {
    LMNativeCopyConfig config{};
    std::vector<LMNativeCopyNode> nodes;
    std::vector<LMNativeCopyFace> faces;
    std::vector<float> vertices;
    std::vector<LMNativeCopyQuery> queries;
    std::vector<unsigned char> light;
    std::vector<int> counts;
};
template <class Batch, class Visit> void lm_copy_arrays(Batch &batch, Visit visit) {
    visit(batch.nodes); visit(batch.faces); visit(batch.vertices); visit(batch.queries); visit(batch.light);
}
struct LMNativeShadowScene {
    bool sdhlt = false;
    std::vector<LMTraceNode> nodes;
    std::vector<LMNativeOpaqueNode> opaque_nodes;
    std::vector<LMNativeOpaqueFace> faces;
    std::vector<LMNativeOpaqueModel> models;
    std::vector<std::array<float, 4>> edges;
    std::vector<unsigned char> canvas;
    std::vector<LMStudioModel> studio_models;
    std::vector<LMStudioFacet> studio_facets;
    std::vector<LMStudioPlane> studio_planes;
    std::vector<LMStudioNode> studio_nodes;
    std::vector<unsigned> studio_links;
};
inline LMNativeTraceConfig lm_shadow_config(const LMNativeShadowScene &scene) {
    return {unsigned(scene.nodes.size()), unsigned(scene.opaque_nodes.size()), unsigned(scene.faces.size()),
        unsigned(scene.models.size()), unsigned(scene.edges.size()), unsigned(scene.canvas.size()),
        unsigned(scene.sdhlt), unsigned(scene.studio_models.size()), unsigned(scene.studio_facets.size()),
        unsigned(scene.studio_planes.size()), unsigned(scene.studio_nodes.size()), unsigned(scene.studio_links.size())};
}
struct LMNativeGeometryBatch {
    LMNativeGeometryConfig config{};
    LMNativeShadowScene shadow;
    std::vector<LMTraceNode> bsp;
    std::vector<int> contents;
    std::vector<LMNativePatchGeometry> patches;
    std::vector<float> vertices, sky_normals, sky_weights;
    std::vector<unsigned> sky_offsets;
    std::vector<LMNativeGeometryQuery> queries;
};
void lm_native_vhlt_patch_begin();
void lm_native_vhlt_patch_end();
void lm_native_vhlt_patch_geometry(const LMVhltPatchJob &job, LMVhltPatchSummary &summary,
                                   std::vector<LMVhltPatchResult> &patches);
void lm_native_vhlt_patch_winding(const std::vector<float> &vertices, const std::vector<float> &endpoints,
                                 const float *offset, LMVhltPatchWindingResult &result);
void lm_native_vhlt_position_map(const LMVhltSmoothFace &face, unsigned face_id,
    const std::vector<float> &vertices, LMVhltPositionMap &mapping, std::vector<LMVhltPosition> &grid);
void lm_native_export_vhlt_position_inputs(std::vector<LMVhltSmoothFace> &faces, std::vector<float> &vertices);
void lm_native_vhlt_model_windings(const std::vector<LMVhltWindingRange> &ranges,
    const std::vector<float> &vertices, const std::vector<float> &endpoints, const float *offset,
    std::vector<LMVhltPatchWindingResult> &result);
void lm_native_vhlt_patch_batch(const std::vector<LMVhltPatchJob> &jobs,
    std::vector<LMVhltPatchSummary> &summaries, std::vector<unsigned> &offsets, std::vector<LMVhltPatchResult> &patches);
struct LMNativeDirectOutput;
void lm_native_vhlt_cache_geometry(unsigned surface_width, const std::vector<LMVhltFragmentQuery> &queries,
    const std::vector<LMVhltCacheCoordinate> &coordinates, const std::vector<LMVhltSurfaceSample> &surfaces,
    std::vector<LMVhltCacheGeometrySample> &result, unsigned texture = 0, LMNativeDirectOutput *lighting = nullptr);
void lm_native_reference_vhlt_positions(int face);
struct LMVhltFragmentBatch {
    LMVhltFragmentConfig config{};
    std::vector<unsigned> edge_ranges;
    std::vector<LMVhltFragmentEdge> edges;
};
void lm_native_export_vhlt_fragment_scene(LMVhltFragmentBatch &batch);
bool lm_native_vhlt_fragment_sample(const LMVhltFragmentQuery &query, LMVhltFragmentResult &result);
bool lm_native_vhlt_fragment_samples(const std::vector<LMVhltFragmentQuery> &queries,
    std::vector<LMVhltFragmentResult> &results);
void lm_native_vhlt_parameters(const std::vector<LMVhltParameter> &input, std::vector<std::array<float, 3>> &output);
unsigned lm_native_vhlt_texlight(const LMVhltTexlightFace &face, const std::vector<float> &vertices,
    const std::vector<LMVhltTexlightCandidate> &candidates);
struct LMVhltOpaqueBatch {
    LMVhltOpaqueConfig config{};
    std::vector<LMVhltOpaqueFace> faces;
    std::vector<LMVhltOpaqueRange> nodes;
    std::vector<LMVhltOpaqueBounds> models;
    std::vector<std::array<float, 3>> points;
    std::vector<std::array<float, 4>> edges;
};
void lm_native_vhlt_opaque_geometry(LMVhltOpaqueBatch &batch);
bool lm_native_vhlt_back_position(const LMVhltBackPositionQuery &query, float *output);
void lm_native_vhlt_propagate_samples(unsigned width, unsigned height, std::vector<LMVhltSurfaceSample> &samples);
struct LMNativeTransferBatch {
    LMNativeTransferBuildConfig config{};
    LMNativeGeometryBatch geometry;
    std::vector<int> leaf_offsets;
    std::vector<unsigned char> vis, encoded;
    std::vector<unsigned> offsets, index_counts, indices;
    std::vector<LMNativeTransfer> transfers;
    std::array<unsigned long long, 2> counts{};
};
struct LMNativeDirectBatch {
    LMNativeDirectConfig config{};
    LMNativeGeometryBatch geometry;
    std::vector<LMNativeDirectLight> lights;
    std::vector<LMNativeDirectFace> faces;
    std::vector<float> cones, sun_normals, sun_weights, legacy_vertices;
    std::vector<LMZhltOpaqueFace> legacy_faces;
    std::array<double, 162 * 3> legacy_sky{};
    std::vector<unsigned char> pvs;
};
struct LMNativeLightBatch {
    LMNativeLightConfig config{};
    std::vector<LMTraceNode> nodes;
    std::vector<LMNativeLightPatch> patches;
    std::vector<LMNativeLightEntity> entities;
    std::vector<float> sky_normals, sky_weights, sun_normals, sun_weights;
    std::vector<LMNativeLightResult> lights;
    std::array<float, 64> coring{};
};
struct LMNativeReflectBatch {
    LMNativeReflectConfig config{};
    std::vector<LMNativeReflectTexture> textures;
    std::vector<unsigned char> pixels;
    std::vector<float> reflectivity;
};
template <class Batch, class Visit> void lm_light_arrays(Batch &batch, Visit visit) {
    visit(batch.nodes); visit(batch.patches); visit(batch.entities); visit(batch.sky_normals); visit(batch.sky_weights);
}
struct LMNativeDirectOutput {
    std::vector<unsigned> counts;
    std::vector<unsigned char> styles;
    std::vector<float> light;
};
void lm_native_vhlt_cache_lighting(const std::vector<LMNativeDirectQuery> &queries,
    const std::vector<unsigned char> &pvs, LMNativeDirectOutput &result);
struct LMZhltFaceLightingBatch {
    LMZhltFaceLightConfig config{};
    std::vector<LMZhltFaceLightFace> faces;
    std::vector<LMZhltFaceLightPatch> patches;
    std::vector<float> points, vertices, light;
    std::vector<unsigned> indices, weights, offsets;
    std::vector<unsigned char> styles;
    std::vector<LMZhltFaceLightValue> samples;
    std::vector<LMZhltFaceLightResult> results;
};
template <class Batch, class Visit> void lm_zhlt_face_lighting_inputs(Batch &batch, Visit visit,
                                                                   bool contributions = true) {
    visit(batch.faces); visit(batch.patches); visit(batch.points); visit(batch.vertices);
    visit(batch.indices); visit(batch.weights);
    if (contributions) { visit(batch.offsets); visit(batch.styles); visit(batch.light); }
}
inline bool lm_zhlt_batchable_styles(const std::vector<LMNativeDirectLight> &lights) {
    std::array<bool, 256> seen{};
    seen[0] = true;
    unsigned count = 1;
    for (const auto &light : lights) {
        if (light.style == 255) continue;
        if (light.style > 255) return false;
        if (!seen[light.style]) {
            seen[light.style] = true;
            if (++count > 64) return false;
        }
    }
    return true;
}
inline unsigned lm_replay_zhlt_sample(const LMNativeDirectValue &result, float *light, unsigned char *styles) {
    for (unsigned component = 0; component < 12; ++component) light[component] = 0;
    for (unsigned source = 0; source < result.count; ++source) {
        unsigned slot = 0;
        while (slot < 4 && styles[slot] != 255 && styles[slot] != result.styles[source]) ++slot;
        if (slot == 4) continue;
        styles[slot] = result.styles[source];
        for (unsigned channel = 0; channel < 3; ++channel)
            light[slot * 3 + channel] = result.light[source][channel];
    }
    unsigned count = 0;
    while (count < 4 && styles[count] != 255) ++count;
    return count;
}
struct LMNativeInterpolationBatch {
    LMNativeInterpConfig config{};
    std::vector<LMNativeSmoothFace> surfaces;
    std::vector<LMNativeSmoothEdge> edges;
    std::vector<LMNativeInterpFace> faces;
    std::vector<LMNativeInterpLocal> locals;
    std::vector<LMNativeInterpWedge> wedges;
    std::vector<LMNativeInterpHull> hulls;
    std::vector<LMNativeInterpPatch> patches;
    std::vector<unsigned> neighbors;
    std::vector<float> vertices;
    std::vector<LMNativeLightmapSample> samples;
};
struct LMZhltInterpolationBatch {
    LMZhltInterpConfig config{};
    std::vector<LMZhltInterpFace> faces;
    std::vector<LMZhltInterpPatch> patches;
    std::vector<LMZhltInterpSurface> surfaces;
    std::vector<LMZhltInterpEdge> edges;
    std::vector<unsigned> indices;
    std::vector<LMZhltInterpWall> walls;
    std::vector<unsigned> points;
    std::vector<LMNativeLightmapSample> samples;
};
template <class Batch, class Visit> void lm_zhlt_interpolation_inputs(Batch &batch, Visit visit) {
    visit(batch.faces); visit(batch.patches); visit(batch.surfaces); visit(batch.edges);
    visit(batch.indices); visit(batch.samples);
}
template <class Scene, class Visit> void lm_shadow_arrays(Scene &scene, Visit visit) {
    visit(scene.nodes); visit(scene.opaque_nodes); visit(scene.faces); visit(scene.models);
    visit(scene.edges); visit(scene.canvas);
    visit(scene.studio_models); visit(scene.studio_facets); visit(scene.studio_planes);
    visit(scene.studio_nodes); visit(scene.studio_links);
}
template <class Batch, class Visit> void lm_geometry_arrays(Batch &batch, Visit visit) {
    lm_shadow_arrays(batch.shadow, visit);
    visit(batch.bsp); visit(batch.contents); visit(batch.patches); visit(batch.vertices);
    visit(batch.sky_offsets); visit(batch.sky_normals); visit(batch.sky_weights); visit(batch.queries);
}
template <class Batch, class Visit> void lm_direct_arrays(Batch &batch, Visit visit) {
    lm_geometry_arrays(batch.geometry, visit);
    visit(batch.lights); visit(batch.faces); visit(batch.cones); visit(batch.sun_normals); visit(batch.sun_weights);
    visit(batch.legacy_faces); visit(batch.legacy_vertices); visit(batch.legacy_sky); visit(batch.pvs);
}
template <class Batch, class Visit> void lm_interpolation_arrays(Batch &batch, Visit visit) {
    visit(batch.surfaces); visit(batch.edges); visit(batch.faces); visit(batch.locals); visit(batch.wedges);
    visit(batch.hulls); visit(batch.patches); visit(batch.neighbors); visit(batch.vertices); visit(batch.samples);
}
#ifdef LM_NATIVE_WORKER
void lm_native_export_vhlt_samples(LMVhltSampleBatch &batch);
void lm_native_accept_vhlt_samples(const LMVhltSampleBatch &batch);
void lm_native_vhlt_cache_coordinates(const LMVhltSampleMapping &mapping, std::vector<LMVhltCacheCoordinate> &coordinates);
void lm_native_vhlt_smoothing(LMVhltSmoothBatch &batch);
void lm_native_filter_samples(LMNativeFilterBatch &batch, LMNativeFeedbackBatch *feedback = nullptr);
void lm_native_feedback_samples(LMNativeFeedbackBatch &batch);
void lm_native_finish_samples(LMNativeFinishBatch &batch);
#if defined(LM_ZHLT)
void lm_native_export_zhlt_geometry(LMZhltGeometryBatch &batch);
void lm_native_accept_zhlt_geometry(const LMZhltGeometryBatch &batch);
void lm_native_export_zhlt_samples(LMZhltSampleBatch &batch);
void lm_native_accept_zhlt_samples(LMZhltSampleBatch &batch);
const LMZhltSampleBatch &lm_native_zhlt_sample_data();
void lm_native_export_zhlt_face_lighting(LMZhltFaceLightingBatch &batch);
void lm_native_import_zhlt_face_lighting(const LMZhltFaceLightingBatch &batch);
void lm_native_restore_zhlt_patch_lighting(const std::vector<LMZhltFaceLightPatch> &patches);
void lm_native_audit_zhlt_face_lighting(const LMZhltFaceLightingBatch &batch);
#endif
void lm_native_export_shadow_scene(LMNativeShadowScene &scene);
void lm_native_export_direct_scene(LMNativeDirectBatch &batch);
void lm_native_export_light_inputs(LMNativeLightBatch &batch);
void lm_native_accept_lights(const LMNativeLightBatch &batch);
void lm_native_export_interpolation(LMNativeInterpolationBatch &batch);
void lm_native_export_lightmap_samples(std::vector<LMNativeLightmapSample> &samples);
void lm_native_accept_lightmap_samples(const std::vector<float> &light);
#if defined(LM_ZHLT)
void lm_native_export_zhlt_interpolation(LMZhltInterpolationBatch &batch);
void lm_native_audit_zhlt_triangulations(const LMZhltInterpolationBatch &batch);
void lm_native_export_zhlt_layout(std::vector<LMZhltLightmapLayout> &faces);
void lm_native_accept_zhlt_layout(const std::vector<LMZhltLightmapLayout> &faces, unsigned bytes, bool audit);
void lm_native_defer_zhlt_samples(const std::vector<LMZhltInterpResult> &light);
#endif
std::vector<LMNativeTraceResult> lm_native_trace_gpu(const LMNativeShadowScene &scene,
                                                    const std::vector<LMTraceRay> &rays);
#if defined(LM_SDHLT)
void lm_native_export_studio_scene(LMNativeShadowScene &scene);
void lm_native_studio_audit();
#endif
#endif
