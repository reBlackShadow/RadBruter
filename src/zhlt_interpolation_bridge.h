#undef min
#undef max
#include "gpu_scene.h"
#include <stdexcept>
#include <string>

void lm_native_export_zhlt_interpolation(LMZhltInterpolationBatch &batch) {
    auto &config = batch.config;
    config.faces = g_numfaces; config.patches = g_num_patches;
    config.enabled = g_lerp_enabled != 0; config.bounces = g_numbounce != 0; config.direct_scale = g_direct_scale;
    config.audit = getenv("LM_AUDIT_NATIVE_INTERPOLATION") != nullptr;
    batch.faces.resize(g_numfaces); batch.patches.resize(g_num_patches); batch.surfaces.resize(g_numfaces);
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i];
        auto &surface = batch.surfaces[i]; const auto *plane = getPlaneFromFace(&face);
        memcpy(out.normal, plane->normal, sizeof out.normal); surface.distance = plane->dist;
        memcpy(surface.center, g_face_centroids[i], sizeof surface.center);
        memcpy(surface.offset, g_face_offset[i], sizeof surface.offset);
        surface.active = !(g_texinfo[face.texinfo].flags & TEX_SPECIAL) && face.styles[0] != 255;
        if (surface.active) out.floor = FloatForKey(g_face_entity[i], "_minlight");
        surface.patch_first = unsigned(batch.indices.size());
        for (const auto *patch = g_face_patches[i]; patch; patch = patch->next)
            batch.indices.push_back(unsigned(patch - g_patches));
        surface.patch_count = unsigned(batch.indices.size()) - surface.patch_first;
        surface.edge_first = unsigned(batch.edges.size()); surface.edge_count = face.numedges;
        for (unsigned j = 0; j < surface.edge_count; ++j) {
            const int index = g_dsurfedges[face.firstedge + j]; const auto &edge = g_dedges[abs(index)];
            const auto &shared = g_edgeshare[abs(index)];
            const auto *neighbor = shared.faces[index > 0 ? 1 : 0];
            LMZhltInterpEdge value{}; value.neighbor = neighbor ? int(neighbor - g_dfaces) : -1;
            value.smooth = shared.coplanar || !VectorCompare(vec3_origin, shared.interface_normal);
            for (unsigned side = 0; side < 2; ++side)
                memcpy(value.vertex[side], g_dvertexes[edge.v[side]].point, sizeof value.vertex[side]);
            batch.edges.push_back(value);
        }
    }
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &patch = g_patches[i]; auto &out = batch.patches[i];
        memcpy(out.origin, patch.origin, sizeof out.origin); out.face = patch.faceNumber;
        memcpy(out.light.light, patch.totallight, sizeof out.light.light); out.light.flags = patch.flags;
        for (unsigned s = 0; s < 4; ++s) out.light.styles[s] = static_cast<unsigned char>(patch.totalstyle[s]);
    }
    config.edges = unsigned(batch.edges.size()); config.indices = unsigned(batch.indices.size());
}

void lm_native_audit_zhlt_triangulations(const LMZhltInterpolationBatch &batch) {
    if (!batch.config.bounces) return;
    for (unsigned i = 0; i < batch.config.faces; ++i) {
        if (!batch.surfaces[i].active) continue;
        auto *triangle = CreateTriangulation(i);
        struct Release { lerpTriangulation_t *p; ~Release() { FreeTriangulation(p); } } release{triangle};
        const auto &face = batch.faces[i];
        if (face.point_count != triangle->numpoints || face.wall_count != triangle->numwalls)
            throw std::runtime_error("ZHLT CUDA triangulation counts differ at face " + std::to_string(i));
        for (unsigned j = 0; j < face.point_count; ++j)
            if (batch.points.at(size_t(face.points) + j) != unsigned(triangle->points[j] - g_patches))
                throw std::runtime_error("ZHLT CUDA triangulation point order differs at face " + std::to_string(i));
        for (unsigned j = 0; j < face.wall_count; ++j) {
            const auto &wall = batch.walls.at(size_t(face.walls) + j); const auto &expected = triangle->walls[j];
            if (memcmp(wall.normal, expected.plane.normal, sizeof wall.normal) ||
                wall.distance != expected.plane.dist || memcmp(wall.vertices, expected.vertex, sizeof wall.vertices))
                throw std::runtime_error("ZHLT CUDA interpolation wall differs at face " + std::to_string(i));
        }
    }
}
