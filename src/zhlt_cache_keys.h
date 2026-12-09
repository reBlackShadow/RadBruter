#pragma once
#include "gpu_scene.h"
#include "hash.h"
#include <cmath>

namespace lm {
namespace detail {
inline std::string zhlt_geometry_hash(const LMZhltGeometryBatch &batch, LMZhltGeometryConfig config, uint32_t tag) {
    Hash hash; hash.add(tag);
    config.cache = 0; hash.add(config);
    auto values = [&](const auto &v) { hash.add(uint64_t(v.size())); hash.add(v.data(), v.size() * sizeof(v[0])); };
    values(batch.models);
    hash.add(uint64_t(batch.faces.size()));
    for (auto face : batch.faces) {
        bool emitting = false;
        for (float value : face.emission) emitting |= double(std::fabs(value)) > .001;
        face.emission[0] = emitting ? 1.0f : 0.0f; face.emission[1] = face.emission[2] = 0;
        hash.add(face);
    }
    values(batch.edges); values(batch.nodes); values(batch.contents); values(batch.face_order);
    values(batch.edge_offsets); values(batch.occurrences);
    return hash.finish();
}
} // namespace detail
// Geometry uses emission only to choose dark/emitting subdivision. Include
// every other parsed input, including model origins, styles and shadow data.
// Current emission colors remain in the requesting worker and are never
// restored from the cached geometry.
inline std::string zhlt_geometry_key(const LMZhltGeometryBatch &batch) {
    return detail::zhlt_geometry_hash(batch, batch.config, 1);
}
// The patch layout that hlrad's transfers are built from. -smooth changes
// only the edge normals that light samples, and -extra only halves the chop
// of emitting faces, so ZHLT settings trials without texture lights share
// one transfer table.
inline std::string zhlt_transfer_layout_key(const LMZhltGeometryBatch &batch) {
    auto config = batch.config;
    config.smoothing = 0;
    bool emitting = false;
    for (const auto &face : batch.faces)
        for (float value : face.emission) emitting |= double(std::fabs(value)) > .001;
    if (!emitting) config.extra = 0;
    return detail::zhlt_geometry_hash(batch, config, 2);
}
inline std::string zhlt_samples_key(const LMZhltSampleBatch &batch) {
    Hash hash; hash.add(uint32_t(1));
    auto config = batch.config; config.cache = 0; hash.add(config);
    lm_zhlt_sample_inputs(batch, [&](const auto &v) {
        hash.add(uint64_t(v.size())); hash.add(v.data(), v.size() * sizeof(v[0]));
    });
    return hash.finish();
}
inline std::string zhlt_direct_key(const LMNativeDirectBatch &batch) {
    Hash hash; hash.add(uint32_t(1));
    auto config = batch.config; config.cache = 0; hash.add(config);
    auto values = [&](const auto &v) { hash.add(uint64_t(v.size())); hash.add(v.data(), v.size() * sizeof(v[0])); };
    lm_geometry_arrays(batch.geometry, values);
    hash.add(uint64_t(batch.lights.size()));
    for (auto light : batch.lights) {
        // Point/spot/surface colors are applied afresh after the same rounded
        // geometric ratio. Keep sky colors: the cached indirect-sun sum retains
        // its original sequence of per-direction multiplies and additions.
        if (light.type != 3) for (float &value : light.intensity) value = 0;
        hash.add(light);
    }
    values(batch.faces); values(batch.cones); values(batch.sun_normals); values(batch.sun_weights);
    values(batch.legacy_faces); values(batch.legacy_vertices); values(batch.legacy_sky); values(batch.pvs);
    return hash.finish();
}
inline std::string zhlt_interpolation_plan_key(const LMZhltInterpolationBatch &batch) {
    Hash hash; hash.add(uint32_t(1));
    auto config = batch.config; config.audit = 0; hash.add(config);
    auto values = [&](const auto &v) { hash.add(uint64_t(v.size())); hash.add(v.data(), v.size() * sizeof(v[0])); };
    values(batch.faces); values(batch.surfaces); values(batch.edges); values(batch.indices);
    hash.add(uint64_t(batch.patches.size()));
    for (const auto &patch : batch.patches) {
        hash.add(patch.origin); hash.add(patch.face); hash.add(patch.light.flags);
    }
    hash.add(uint64_t(batch.samples.size()));
    for (const auto &sample : batch.samples) { hash.add(sample.position); hash.add(sample.surface); }
    // Each replay reads current style selections and colors. Only geometric
    // branch choices and the original rounded intermediate values are retained.
    return hash.finish();
}
inline void copy_zhlt_geometry_results(const LMZhltGeometryBatch &from, LMZhltGeometryBatch &to) {
    to.totals = from.totals;
    to.model_results = from.model_results; to.face_results = from.face_results; to.edge_results = from.edge_results;
    to.patches = from.patches; to.vertices = from.vertices; to.winding_vertices = from.winding_vertices;
    to.patch_order = from.patch_order; to.face_heads = from.face_heads; to.next = from.next;
}
inline void copy_zhlt_sample_results(const LMZhltSampleBatch &from, LMZhltSampleBatch &to) {
    to.mappings = from.mappings; to.points = from.points; to.owners = from.owners;
    to.leaves = from.leaves; to.queries = from.queries; to.pvs = from.pvs;
}
} // namespace lm
