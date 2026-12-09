// Included after VL34's private position-map declarations. This is pointer
// binding and transport; ordinary CUDA execution skips the original arithmetic.
#undef min
#undef max
#include "gpu_scene.h"
#include "compiler.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
static_assert(sizeof(matrix_t) == sizeof(float[4][3]));
static bool lm_vhlt_make_backplanes() {
    if (!lm_native_cuda_active()) return false;
    std::vector<LMVhltParameter> input(size_t(g_numplanes) * 4); std::vector<std::array<float,3>> output;
    for (int i = 0; i < g_numplanes; ++i) {
        for (unsigned c = 0; c < 3; ++c) { input[size_t(i) * 4 + c].first = g_dplanes[i].normal[c]; input[size_t(i) * 4 + c].operation = 2; }
        input[size_t(i) * 4 + 3].first = g_dplanes[i].dist; input[size_t(i) * 4 + 3].operation = 3;
    }
    lm_native_vhlt_parameters(input, output);
    for (int i = 0; i < g_numplanes; ++i) {
        for (unsigned c = 0; c < 3; ++c) {
            float value = output[size_t(i) * 4 + c][0];
            if (getenv("LM_AUDIT_VHLT_PATCHES")) {
                float expected = vec3_origin[c] - g_dplanes[i].normal[c];
                if (memcmp(&expected, &value, sizeof(float))) throw std::runtime_error("VHLT CUDA backplane normal differs");
            }
            backplanes[i].normal[c] = value;
        }
        float value = output[size_t(i) * 4 + 3][0];
        if (getenv("LM_AUDIT_VHLT_PATCHES")) {
            float expected = -g_dplanes[i].dist;
            if (memcmp(&expected, &value, sizeof(float))) throw std::runtime_error("VHLT CUDA backplane distance differs");
        }
        backplanes[i].dist = value;
    }
    return true;
}
void lm_native_export_vhlt_fragment_scene(LMVhltFragmentBatch &batch) {
    auto &c = batch.config; c.faces = g_numfaces; c.max_edges = 1; batch.edge_ranges.resize(size_t(c.faces) * 2);
    uint64_t grids = 0;
    for (unsigned f = 0; f < c.faces; ++f) {
        const auto &face = g_dfaces[f]; const auto &map = g_face_positions[f];
        if (map.valid) grids += uint64_t(map.w) * unsigned(map.h);
        if (grids > (1u << 30)) throw std::runtime_error("VHLT fragment grid count exceeds transport limit");
        batch.edge_ranges[f * 2] = unsigned(batch.edges.size()); batch.edge_ranges[f * 2 + 1] = face.numedges;
        c.max_edges = std::max(c.max_edges, unsigned(face.numedges));
        for (unsigned i = 0; i < unsigned(face.numedges); ++i) {
            int index = g_dsurfedges[face.firstedge + i]; const auto &edge = g_dedges[abs(index)]; const auto &share = g_edgeshare[abs(index)];
            unsigned side = index < 0 ? 1u : 0u; LMVhltFragmentEdge out{}; out.edge = unsigned(abs(index)); out.smooth = share.smooth;
            memcpy(out.start, g_dvertexes[edge.v[side]].point, sizeof(vec3_t));
            memcpy(out.end, g_dvertexes[edge.v[1 - side]].point, sizeof(vec3_t));
            if (share.smooth) {
                out.owner = unsigned(share.faces[side] - g_dfaces); out.other = unsigned(share.faces[1 - side] - g_dfaces);
                out.cosine = share.cos_normals_angle;
                memcpy(out.forward, share.textotex[side].v, sizeof(matrix_t)); memcpy(out.backward, share.textotex[1 - side].v, sizeof(matrix_t));
            }
            batch.edges.push_back(out);
        }
    }
    c.grids = unsigned(grids); c.edges = unsigned(batch.edges.size());
}
void lm_native_reference_vhlt_positions(int face) { FindFacePositions(face); }
void lm_native_export_vhlt_position_inputs(std::vector<LMVhltSmoothFace> &faces, std::vector<float> &vertices) {
    faces.resize(g_numfaces);
    for (int id = 0; id < g_numfaces; ++id) {
        auto &input = faces[id]; const auto &face = g_dfaces[id]; const auto *plane = getPlaneFromFace(&face);
        memcpy(input.normal, plane->normal, sizeof(vec3_t)); input.distance = plane->dist;
        memcpy(input.offset, g_face_offset[id], sizeof(vec3_t)); memcpy(input.center, g_face_centroids[id], sizeof(vec3_t));
        memcpy(input.texture, g_texinfo[face.texinfo].vecs, sizeof input.texture);
        input.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        input.first = unsigned(vertices.size() / 3); input.count = input.special ? 0 : unsigned(face.numedges);
        for (unsigned i = 0; i < input.count; ++i) {
            int index = g_dsurfedges[face.firstedge + i]; const auto &edge = g_dedges[abs(index)];
            const float *point = g_dvertexes[edge.v[index < 0 ? 1 : 0]].point;
            vertices.insert(vertices.end(), point, point + 3);
        }
    }
}
static bool lm_vhlt_position_map(int id) {
    if (!lm_native_cuda_active()) return false;
    LMVhltSmoothFace input{}; const auto &face = g_dfaces[id]; const auto *plane = getPlaneFromFace(&face);
    memcpy(input.normal, plane->normal, sizeof(vec3_t)); input.distance = plane->dist;
    memcpy(input.offset, g_face_offset[id], sizeof(vec3_t)); memcpy(input.center, g_face_centroids[id], sizeof(vec3_t));
    memcpy(input.texture, g_texinfo[face.texinfo].vecs, sizeof input.texture);
    input.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
    std::vector<float> vertices(input.special ? 0 : size_t(face.numedges) * 3);
    for (unsigned i = 0; i < vertices.size() / 3; ++i) {
        int index = g_dsurfedges[face.firstedge + i]; const auto &edge = g_dedges[abs(index)];
        memcpy(vertices.data() + size_t(i) * 3, g_dvertexes[edge.v[index < 0 ? 1 : 0]].point, sizeof(vec3_t));
    }
    LMVhltPositionMap result{}; std::vector<LMVhltPosition> grid;
    lm_native_vhlt_position_map(input, unsigned(id), vertices, result, grid);
    auto &map = g_face_positions[id];
    if (getenv("LM_AUDIT_VHLT_POSITIONS")) {
        lm_native_audit_vhlt_position_map(id);
        auto fail = [&](const char *field) {
            throw std::runtime_error("VHLT CUDA position " + std::string(field) + " differs on face " + std::to_string(id));
        };
        if (map.valid != bool(result.valid)) fail("map validity");
        if (result.valid) {
            if (map.w != result.width || map.h != result.height) fail("grid dimensions");
            if (memcmp(map.worldtotex.v, result.world_to_texture, sizeof(matrix_t)) ||
                memcmp(map.textoworld.v, result.texture_to_world, sizeof(matrix_t))) fail("matrix");
            if (memcmp(map.texplane.normal, result.texture_normal, sizeof(vec3_t)) ||
                memcmp(map.texcentroid, result.texture_center, sizeof(vec3_t)) ||
                map.faceplanewithoffset.dist != result.adjusted_distance) fail("plane or centroid");
            if (memcmp(map.start, result.start, sizeof(vec3_t)) || memcmp(map.step, result.step, sizeof(vec3_t))) fail("grid coordinates");
            auto winding = [&](const Winding *expected, const LMWinding128 &actual) {
                if (!expected || expected->m_NumPoints != actual.count ||
                    memcmp(expected->m_Points, actual.point, size_t(actual.count) * sizeof(vec3_t))) fail("winding");
            };
            winding(map.facewinding, result.winding); winding(map.facewindingwithoffset, result.world_winding);
            winding(map.texwinding, result.texture_winding);
            for (unsigned i = 0; i < grid.size(); ++i) {
                const auto &a = map.grid[i]; const auto &b = grid[i];
                if (a.valid != bool(b.flags & 1) || a.nudged != bool(b.flags & 2)) fail("grid flags");
                if (a.valid && (memcmp(&a.best_s, &b.s, sizeof(float)) || memcmp(&a.best_t, &b.t, sizeof(float)) ||
                    memcmp(a.pos, b.position, sizeof(vec3_t)))) {
                    throw std::runtime_error("VHLT CUDA position differs on face " + std::to_string(id) + ", grid " + std::to_string(i));
                }
            }
        }
        delete map.facewinding; delete map.facewindingwithoffset; delete map.texwinding; free(map.grid);
    }
    memset(&map, 0, sizeof map); map.valid = result.valid != 0; map.facenum = id;
    if (!map.valid) return true;
    memcpy(map.face_offset, input.offset, sizeof(vec3_t)); memcpy(map.face_centroid, input.center, sizeof(vec3_t));
    memcpy(map.worldtotex.v, result.world_to_texture, sizeof(matrix_t)); memcpy(map.textoworld.v, result.texture_to_world, sizeof(matrix_t));
    map.faceplane = *plane; map.faceplanewithoffset = *plane; map.faceplanewithoffset.dist = result.adjusted_distance;
    memcpy(map.texplane.normal, result.texture_normal, sizeof(vec3_t)); map.texplane.dist = 0;
    memcpy(map.texcentroid, result.texture_center, sizeof(vec3_t)); memcpy(map.start, result.start, sizeof(vec3_t));
    memcpy(map.step, result.step, sizeof(vec3_t)); map.w = result.width; map.h = result.height;
    auto make_winding = [](const LMWinding128 &value) {
        auto *w = new Winding(value.count); memcpy(w->m_Points, value.point, size_t(value.count) * sizeof(vec3_t)); return w;
    };
    map.facewinding = make_winding(result.winding); map.facewindingwithoffset = make_winding(result.world_winding);
    map.texwinding = make_winding(result.texture_winding);
    map.grid = static_cast<position_t *>(malloc(grid.size() * sizeof(position_t)));
    if (!map.grid) throw std::runtime_error("Cannot allocate VHLT position grid transport");
    for (unsigned i = 0; i < grid.size(); ++i) {
        auto &out = map.grid[i]; const auto &in = grid[i]; out.valid = (in.flags & 1) != 0; out.nudged = (in.flags & 2) != 0;
        out.best_s = in.s; out.best_t = in.t; memcpy(out.pos, in.position, sizeof(vec3_t));
    }
    return true;
}
