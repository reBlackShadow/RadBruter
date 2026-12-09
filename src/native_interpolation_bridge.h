// Transport the native engine's immutable local triangulations and smoothing
// data. Interpolation arithmetic and light-style lookup run on CUDA.
#undef min
#undef max
#include "gpu_scene.h"

void lm_native_export_interpolation(LMNativeInterpolationBatch &batch) {
    auto &config = batch.config;
    config.faces = g_numfaces; config.patches = g_num_patches;
    config.enabled = g_lerp_enabled != 0; config.draw = g_drawlerp;
    config.direct_scale = g_direct_scale;
    memcpy(config.coring, g_corings, sizeof config.coring);
    batch.surfaces.resize(g_numfaces); batch.faces.resize(g_numfaces); batch.patches.resize(g_num_patches);
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = g_dfaces[i]; const auto *plane = getPlaneFromFace(&face);
        auto &surface = batch.surfaces[i]; auto &out = batch.faces[i];
        memcpy(surface.normal, plane->normal, sizeof surface.normal);
        memcpy(surface.center, g_face_centroids[i], sizeof surface.center);
        memcpy(surface.offset, g_face_offset[i], sizeof surface.offset);
        surface.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        surface.first = unsigned(batch.edges.size()); surface.count = face.numedges;
        for (unsigned j = 0; j < unsigned(face.numedges); ++j) {
            int index = g_dsurfedges[face.firstedge + j];
            const auto &edge = g_dedges[abs(index)]; const auto &share = g_edgeshare[abs(index)];
            LMNativeSmoothEdge value{};
            memcpy(value.start, g_dvertexes[edge.v[index > 0 ? 0 : 1]].point, sizeof value.start);
            memcpy(value.end, g_dvertexes[edge.v[index > 0 ? 1 : 0]].point, sizeof value.end);
            memcpy(value.normal, share.interface_normal, sizeof value.normal);
            memcpy(value.vertex_normal[0], share.vertex_normal[index > 0 ? 0 : 1], sizeof value.vertex_normal[0]);
            memcpy(value.vertex_normal[1], share.vertex_normal[index > 0 ? 1 : 0], sizeof value.vertex_normal[1]);
            value.smooth = share.smooth; value.coplanar = share.coplanar;
            batch.edges.push_back(value);
        }
        const auto *triangulation = g_facetriangulations[i];
        out.locals = unsigned(batch.locals.size()); out.neighbors = unsigned(batch.neighbors.size());
        if (!triangulation) continue;
        out.neighbor_count = unsigned(triangulation->neighbors.size());
        for (int neighbor : triangulation->neighbors) batch.neighbors.push_back(neighbor);
        out.local_count = unsigned(triangulation->localtriangulations.size());
        for (const auto *local : triangulation->localtriangulations) {
            LMNativeInterpLocal record{};
            memcpy(record.plane_normal, local->plane.normal, sizeof record.plane_normal); record.plane_distance = local->plane.dist;
            memcpy(record.center, local->center, sizeof record.center); memcpy(record.normal, local->normal, sizeof record.normal);
            record.patchnum = local->patchnum;
            record.neighbors = unsigned(batch.neighbors.size()); record.neighbor_count = unsigned(local->neighborfaces.size());
            for (int neighbor : local->neighborfaces) batch.neighbors.push_back(neighbor);
            record.wedges = unsigned(batch.wedges.size()); record.wedge_count = unsigned(local->sortedwedges.size());
            for (const auto &wedge : local->sortedwedges) {
                LMNativeInterpWedge value{};
                value.shape = wedge.shape; value.leftpatchnum = wedge.leftpatchnum;
                memcpy(value.leftspot, wedge.leftspot, sizeof value.leftspot);
                memcpy(value.leftdirection, wedge.leftdirection, sizeof value.leftdirection);
                memcpy(value.wedgenormal, wedge.wedgenormal, sizeof value.wedgenormal);
                batch.wedges.push_back(value);
            }
            record.hulls = unsigned(batch.hulls.size()); record.hull_count = unsigned(local->sortedhullpoints.size());
            for (const auto &hull : local->sortedhullpoints) {
                LMNativeInterpHull value;
                memcpy(value.spot, hull.spot, sizeof value.spot); memcpy(value.direction, hull.direction, sizeof value.direction);
                batch.hulls.push_back(value);
            }
            record.vertices = unsigned(batch.vertices.size() / 3); record.vertex_count = local->winding.m_NumPoints;
            const float *points = &local->winding.m_Points[0][0];
            batch.vertices.insert(batch.vertices.end(), points, points + size_t(record.vertex_count) * 3);
            batch.locals.push_back(record);
        }
    }
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &patch = g_patches[i]; auto &out = batch.patches[i];
        memcpy(out.styles, patch.totalstyle, sizeof out.styles); memcpy(out.light, patch.totallight, sizeof out.light);
        out.flags = patch.flags;
    }
    config.edges = unsigned(batch.edges.size()); config.locals = unsigned(batch.locals.size());
    config.neighbors = unsigned(batch.neighbors.size()); config.wedges = unsigned(batch.wedges.size());
    config.hulls = unsigned(batch.hulls.size()); config.vertices = unsigned(batch.vertices.size() / 3);
}
