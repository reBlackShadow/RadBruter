// Original pointer/link ownership remains native. All edge matrices, smoothing
// decisions, angular normal accumulation and intersection tests run on CUDA.
#include "gpu_scene.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
static_assert(EQUAL_EPSILON == .004 && NORMAL_EPSILON == .00001);

static bool lm_vhlt_smoothing_reference = false;
static bool lm_vhlt_build_smoothing() {
    if (!lm_native_cuda_active() || lm_vhlt_smoothing_reference) return false;
    LMVhltSmoothBatch batch; auto &c = batch.config;
    c.faces = g_numfaces; c.edges = g_numedges; c.vertices = g_numvertexes;
    c.secondary_threshold = g_smoothing_threshold_2;
#ifdef _MSC_VER
    c.acos_mode = _get_FMA3_enable() ? 1u : 0u;
#else
    c.acos_mode = 2;
#endif
    batch.faces.resize(c.faces); batch.edges.resize(c.edges); batch.vertices.resize(size_t(c.vertices) * 3);
    std::vector<std::vector<unsigned>> visits(c.edges);
    for (unsigned i = 0; i < c.vertices; ++i) memcpy(batch.vertices.data() + size_t(i) * 3, g_dvertexes[i].point, sizeof(vec3_t));
    for (unsigned i = 0; i < c.edges; ++i) {
        auto &out = batch.edges[i]; out.vertices[0] = g_dedges[i].v[0]; out.vertices[1] = g_dedges[i].v[1];
        out.faces[0] = out.faces[1] = -1;
    }
    for (unsigned i = 0; i < c.faces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i]; const auto *plane = getPlaneFromFace(&face);
        memcpy(out.normal, plane->normal, sizeof out.normal); out.distance = plane->dist;
        memcpy(out.offset, g_face_offset[i], sizeof out.offset); memcpy(out.texture, g_texinfo[face.texinfo].vecs, sizeof out.texture);
        memcpy(out.center, g_face_centroids[i], sizeof out.center);
        unsigned texture = g_texinfo[face.texinfo].miptex; out.texture_id = texture;
        out.smooth = g_smoothvalues[texture]; memcpy(out.translucent, g_translucenttextures[texture], sizeof out.translucent);
        memcpy(out.cone, g_lightingconeinfo[texture], sizeof out.cone);
        out.plane = face.planenum; out.side = face.side; out.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        out.first = unsigned(batch.occurrences.size()); out.count = face.numedges;
        c.capacity = std::max(c.capacity, out.count * 5);
        for (unsigned j = 0; j < out.count; ++j) {
            int edge = g_dsurfedges[face.firstedge + j]; unsigned id = edge < 0 ? unsigned(-int64_t(edge)) : unsigned(edge);
            if (id >= c.edges) throw std::runtime_error("Invalid VHLT smoothing edge index");
            batch.occurrences.push_back(edge);
            if (!out.special) {
                unsigned side = edge < 0 ? 1 : 0;
                batch.edges[id].faces[side] = int(i); visits[id].push_back((i << 1) | side);
            }
        }
    }
    batch.edge_offsets.push_back(0);
    for (const auto &list : visits) {
        batch.visits.insert(batch.visits.end(), list.begin(), list.end());
        batch.edge_offsets.push_back(unsigned(batch.visits.size()));
    }
    c.visits = unsigned(batch.visits.size());
    c.capacity = std::max(c.capacity, 4u); c.occurrences = unsigned(batch.occurrences.size());
    lm_native_vhlt_smoothing(batch);
    const bool audit = getenv("LM_AUDIT_VHLT_SMOOTHING") != nullptr;
    if (audit) {
        lm_vhlt_smoothing_reference = true; PairEdges(); lm_vhlt_smoothing_reference = false;
        for (unsigned i = 0; i < c.edges; ++i) {
            const auto &actual = batch.edges[i]; const auto &expected = g_edgeshare[i];
            for (unsigned side = 0; side < 2; ++side) {
                int face = expected.faces[side] ? int(expected.faces[side] - g_dfaces) : -1;
                if (face != actual.faces[side]) Error("VHLT CUDA smoothing adjacency differs at edge %u", i);
                unsigned n = 0;
                for (auto *node = expected.vertex_facelist[side]; node; node = node->next, ++n)
                    if (n >= actual.neighbor_count[side] || int(node->face - g_dfaces) != batch.neighbors[(size_t(i)*2+side)*198+n])
                        Error("VHLT CUDA corner face-list order differs at edge %u, endpoint %u", i, side);
                if (n != actual.neighbor_count[side]) Error("VHLT CUDA corner face-list count differs at edge %u", i);
            }
            auto check_values = [&](const char *name, const float *reference, const float *value, unsigned count) {
                for (unsigned k=0;k<count;++k) if (memcmp(reference+k,value+k,sizeof(float))) {
                    unsigned ref_bits=0,bits=0;memcpy(&ref_bits,reference+k,4);memcpy(&bits,value+k,4);
                    Error("VHLT CUDA smoothing %s differs at edge %u component %u: %.9g [0x%08x] / %.9g [0x%08x]",
                        name,i,k,double(reference[k]),ref_bits,double(value[k]),bits);
                }
            };
            check_values("cosine",&expected.cos_normals_angle,&actual.cosine,1);
            check_values("interface normal",expected.interface_normal,actual.normal,3);
            check_values("vertex normal",&expected.vertex_normal[0][0],&actual.vertex_normal[0][0],6);
            check_values("texture matrix",&expected.textotex[0].v[0][0],&actual.matrices[0][0][0],24);
            if (expected.smooth != bool(actual.smooth) || expected.coplanar != bool(actual.coplanar))
                Error("VHLT CUDA smoothing flags differ at edge %u: smooth %d/%u, coplanar %d/%u", i,
                    int(expected.smooth), actual.smooth, int(expected.coplanar), actual.coplanar);
        }
        for (unsigned i = 0; i < c.edges; ++i) for (unsigned side = 0; side < 2; ++side) {
            auto *node = g_edgeshare[i].vertex_facelist[side];
            while (node) { auto *next = node->next; free(node); node = next; }
        }
    }
    memset(g_edgeshare, 0, sizeof g_edgeshare);
    for (unsigned i = 0; i < c.edges; ++i) {
        const auto &in = batch.edges[i]; auto &out = g_edgeshare[i];
        out.smooth = in.smooth != 0; out.coplanar = in.coplanar != 0; out.cos_normals_angle = in.cosine;
        memcpy(out.interface_normal, in.normal, sizeof in.normal); memcpy(out.vertex_normal, in.vertex_normal, sizeof in.vertex_normal);
        memcpy(out.textotex, in.matrices, sizeof in.matrices);
        for (unsigned side = 0; side < 2; ++side) {
            out.faces[side] = in.faces[side] < 0 ? nullptr : &g_dfaces[in.faces[side]];
            facelist_t **tail = &out.vertex_facelist[side];
            for (unsigned n = 0; n < in.neighbor_count[side]; ++n) {
                auto *node = static_cast<facelist_t *>(malloc(sizeof(facelist_t)));
                hlassume(node != nullptr, assume_NoMemory);
                node->face = &g_dfaces[batch.neighbors[(size_t(i)*2+side)*198+n]]; node->next = nullptr;
                *tail = node; tail = &node->next;
            }
        }
        if (in.diagnostics && !audit)
            Developer(DEVELOPER_LEVEL_WARNING, "PairEdges: native corner traversal diagnostic %u at edge %u\n", in.diagnostics, i);
    }
    return true;
}
