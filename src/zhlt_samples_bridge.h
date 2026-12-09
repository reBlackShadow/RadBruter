#undef min
#undef max
#include "gpu_scene.h"
#include <memory>
#include <stdexcept>
#include <string>

static std::unique_ptr<LMZhltSampleBatch> lm_zhlt_samples;
static bool lm_zhlt_sample_reference = false;

const LMZhltSampleBatch &lm_native_zhlt_sample_data() {
    if (!lm_zhlt_samples) throw std::runtime_error("ZHLT CUDA sample geometry is unavailable");
    return *lm_zhlt_samples;
}

static bool lm_zhlt_sample_vectors(lightinfo_t *info) {
    if (!lm_zhlt_samples || lm_zhlt_sample_reference) return false;
    const auto &mapping = lm_zhlt_samples->mappings.at(info->surfnum);
    memcpy(info->texorg, mapping.origin, sizeof mapping.origin);
    memcpy(info->textoworld, mapping.vectors, sizeof mapping.vectors);
    for (unsigned axis = 0; axis < 2; ++axis)
        memcpy(info->worldtotex[axis], g_texinfo[info->face->texinfo].vecs[axis], sizeof(vec3_t));
    return true;
}
static bool lm_zhlt_sample_extents(lightinfo_t *info) {
    if (!lm_zhlt_samples || lm_zhlt_sample_reference) return false;
    const auto &mapping = lm_zhlt_samples->mappings.at(info->surfnum);
    memcpy(info->exactmins, mapping.exact_mins, sizeof mapping.exact_mins);
    memcpy(info->exactmaxs, mapping.exact_maxs, sizeof mapping.exact_maxs);
    memcpy(info->texmins, mapping.mins, sizeof mapping.mins); memcpy(info->texsize, mapping.size, sizeof mapping.size);
    return true;
}
static bool lm_zhlt_sample_points(lightinfo_t *info) {
    if (!lm_zhlt_samples || lm_zhlt_sample_reference) return false;
    const auto &mapping = lm_zhlt_samples->mappings.at(info->surfnum);
    if (mapping.count > MAX_SINGLEMAP) throw std::runtime_error("Invalid ZHLT CUDA face sample count");
    info->numsurfpt = mapping.count;
    memcpy(info->surfpt, lm_zhlt_samples->points.data() + size_t(mapping.first) * 3, size_t(mapping.count) * sizeof(vec3_t));
    return true;
}
static bool lm_zhlt_sample_query(int face, int point, int s, int t, float *position, float *normal) {
    if (!lm_zhlt_samples || lm_zhlt_sample_reference) return false;
    const auto &mapping = lm_zhlt_samples->mappings.at(face);
    size_t index = mapping.query_first + (lm_zhlt_samples->config.extra ? size_t(point) * 9 + (t + 1) * 3 + s + 1 : point);
    const auto &query = lm_zhlt_samples->queries.at(index);
    if (!query.weight) throw std::runtime_error("Invalid ZHLT CUDA sample neighbor");
    memcpy(position, query.position, sizeof query.position); memcpy(normal, query.normal, sizeof query.normal);
    return true;
}
static dleaf_t *lm_zhlt_sample_leaf(int face, int point, const float *position) {
    if (!lm_zhlt_samples || lm_zhlt_sample_reference) return PointInLeaf(position);
    const auto &mapping = lm_zhlt_samples->mappings.at(face);
    unsigned leaf = lm_zhlt_samples->leaves.at(mapping.first + point);
    if (leaf >= unsigned(g_numleafs)) throw std::runtime_error("Invalid ZHLT CUDA sample leaf");
    return g_dleafs + leaf;
}
static bool lm_zhlt_sample_pvs(const dleaf_t *leaf, unsigned char *output, unsigned capacity) {
    if (!lm_zhlt_samples || lm_zhlt_sample_reference) return false;
    unsigned index = unsigned(leaf - g_dleafs), width = (lm_zhlt_samples->config.leaves + 7) / 8;
    if (index >= lm_zhlt_samples->config.leaves || width > capacity) throw std::runtime_error("Invalid ZHLT CUDA PVS lookup");
    memcpy(output, lm_zhlt_samples->pvs.data() + size_t(index) * width, width);
    return true;
}

void lm_native_export_zhlt_samples(LMZhltSampleBatch &batch) {
    auto &c = batch.config;
    c.faces = g_numfaces; c.edge_ids = g_numedges; c.nodes = g_numnodes; c.leaves = g_numleafs;
    c.world_leaves = g_dmodels[0].visleafs; c.visbytes = g_visdatasize;
    c.extra = g_extra; c.smoothing = g_smoothing_threshold; c.opaque_faces = g_opaque_face_count;
    batch.faces.resize(c.faces); batch.shared.resize(c.edge_ids); batch.bsp.resize(c.nodes); batch.contents.resize(c.leaves);
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i]; const auto *plane = getPlaneFromFace(&face);
        memcpy(out.normal, plane->normal, sizeof out.normal); out.distance = plane->dist;
        memcpy(out.offset, g_face_offset[i], sizeof out.offset); memcpy(out.center, g_face_centroids[i], sizeof out.center);
        memcpy(out.texture, g_texinfo[face.texinfo].vecs, sizeof out.texture);
        out.first = unsigned(batch.edges.size()); out.count = face.numedges; out.lightmode = g_face_lightmode[i];
        out.special = (g_texinfo[face.texinfo].flags & TEX_SPECIAL) != 0;
        out.original_grid = lm_original_grid(i, out.mins, out.size);
        for (int j = 0; j < face.numedges; ++j) {
            int index = g_dsurfedges[face.firstedge + j]; unsigned edge = index < 0 ? unsigned(-int64_t(index)) : unsigned(index);
            LMQradGeometryEdge value{}; value.index = index;
            for (unsigned side = 0; side < 2; ++side)
                memcpy(value.vertex[side], g_dvertexes[g_dedges[edge].v[side]].point, sizeof value.vertex[side]);
            batch.edges.push_back(value);
        }
    }
    for (int i = 0; i < g_numedges; ++i) {
        const auto &edge = g_edgeshare[i]; auto &out = batch.shared[i];
        for (unsigned side = 0; side < 2; ++side) out.faces[side] = edge.faces[side] ? int(edge.faces[side] - g_dfaces) : -1;
        memcpy(out.normal, edge.interface_normal, sizeof out.normal); out.cosine = edge.cos_normals_angle; out.coplanar = edge.coplanar;
    }
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = g_dnodes[i]; const auto &plane = g_dplanes[node.planenum]; auto &out = batch.bsp[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = node.children[0]; out.children[1] = node.children[1];
    }
    batch.leaf_offsets.resize(c.leaves); batch.vis.assign(g_dvisdata, g_dvisdata + g_visdatasize);
    for (int i = 0; i < g_numleafs; ++i) {
        batch.contents[i] = g_dleafs[i].contents; batch.leaf_offsets[i] = g_dleafs[i].visofs;
    }
    LMNativeShadowScene shadow; lm_native_export_shadow_scene(shadow); batch.trace = std::move(shadow.nodes);
    for (auto &node : batch.trace) node.pad = 0;
    batch.opaque.resize(g_opaque_face_count);
    for (unsigned i = 0; i < g_opaque_face_count; ++i) {
        const auto &face = g_opaque_face_list[i]; auto &out = batch.opaque[i];
        memcpy(out.normal, face.plane.normal, sizeof out.normal); out.distance = face.plane.dist;
        memcpy(out.mins, face.mins, sizeof out.mins); memcpy(out.maxs, face.maxs, sizeof out.maxs);
        memcpy(out.transparency, face.transparency_scale, sizeof out.transparency);
        out.face = face.facenum; out.transparent = face.transparency; out.count = face.winding->m_NumPoints;
        out.first = unsigned(batch.opaque_vertices.size() / 3);
        const float *points = &face.winding->m_Points[0][0];
        batch.opaque_vertices.insert(batch.opaque_vertices.end(), points, points + size_t(out.count) * 3);
    }
    c.edges = unsigned(batch.edges.size()); c.opaque_vertices = unsigned(batch.opaque_vertices.size() / 3);
}

void lm_native_accept_zhlt_samples(LMZhltSampleBatch &batch) {
    if (getenv("LM_AUDIT_ZHLT_SAMPLES")) {
        lm_zhlt_sample_reference = true;
        struct Reset { ~Reset() { lm_zhlt_sample_reference = false; } } reset;
        const unsigned pvs_width = (batch.config.leaves + 7) / 8;
        std::vector<unsigned char> expected_pvs(pvs_width);
        for (unsigned leaf = 1; leaf <= batch.config.world_leaves; ++leaf) {
            if (g_dleafs[leaf].visofs < 0 || !g_visdatasize) continue;
            DecompressVis(g_dvisdata + g_dleafs[leaf].visofs, expected_pvs.data(), pvs_width);
            if (memcmp(expected_pvs.data(), batch.pvs.data() + size_t(leaf) * pvs_width, pvs_width))
                throw std::runtime_error("ZHLT CUDA sample PVS differs from CPU at leaf " + std::to_string(leaf));
        }
        for (unsigned face = 0; face < batch.config.faces; ++face) {
            if (batch.faces[face].special) continue;
            const auto &actual = batch.mappings[face];
            lightinfo_t expected{}; expected.face = &g_dfaces[face]; expected.surfnum = face;
            const auto *plane = getPlaneFromFace(expected.face);
            memcpy(expected.facenormal, plane->normal, sizeof expected.facenormal); expected.facedist = plane->dist;
            CalcFaceVectors(&expected); CalcFaceExtents(&expected); CalcPoints(&expected);
            if (memcmp(expected.texorg, actual.origin, sizeof actual.origin) ||
                memcmp(expected.textoworld, actual.vectors, sizeof actual.vectors) ||
                memcmp(expected.exactmins, actual.exact_mins, sizeof actual.exact_mins) ||
                memcmp(expected.exactmaxs, actual.exact_maxs, sizeof actual.exact_maxs) ||
                memcmp(expected.texmins, actual.mins, sizeof actual.mins) || memcmp(expected.texsize, actual.size, sizeof actual.size) ||
                expected.numsurfpt != int(actual.count))
                throw std::runtime_error("ZHLT CUDA sampling mapping differs from CPU at face " + std::to_string(face));
            for (unsigned i = 0; i < actual.count; ++i) {
                const float *point = batch.points.data() + size_t(actual.first + i) * 3;
                if (memcmp(expected.surfpt[i], point, sizeof(vec3_t))) {
                    vec3_t center; auto *leaf = FindSurfaceMidpoint(&expected, center);
                    char message[384];
                    snprintf(message, sizeof message,
                        "ZHLT CUDA sample position differs at face %u, sample %u: %.9g %.9g %.9g / %.9g %.9g %.9g; CPU center %.9g %.9g %.9g leaf %d",
                        face, i, double(point[0]), double(point[1]), double(point[2]),
                        double(expected.surfpt[i][0]), double(expected.surfpt[i][1]), double(expected.surfpt[i][2]),
                        double(center[0]), double(center[1]), double(center[2]), leaf ? int(leaf - g_dleafs) : -1);
                    throw std::runtime_error(message);
                }
            }
            int width = expected.texsize[0] + 1, height = expected.texsize[1] + 1;
            for (unsigned i = 0; i < actual.count; ++i) {
                if (batch.leaves[actual.first + i] != unsigned(PointInLeaf(expected.surfpt[i]) - g_dleafs))
                    throw std::runtime_error("ZHLT CUDA sample leaf differs from CPU");
                for (unsigned slot = 0; slot < (batch.config.extra ? 9u : 1u); ++slot) {
                    const auto &query = batch.queries[actual.query_first + i * (batch.config.extra ? 9 : 1) + slot];
                    vec3_t position, normal;
                    if (batch.config.extra) {
                        int s = int(slot % 3) - 1, t = int(slot / 3) - 1;
                        int x = int(i % width) + s, y = int(i / width) + t;
                        if (x < 0 || y < 0 || x >= width || y >= height) {
                            if (query.weight) throw std::runtime_error("Invalid CUDA border query admitted");
                            continue;
                        }
                        int neighbor = int(i) + t * width + s;
                        VectorCopy(expected.surfpt[i], position); VectorAdd(position, expected.surfpt[i], position);
                        VectorAdd(position, expected.surfpt[neighbor], position); VectorScale(position, 1.0 / 3.0, position);
                    } else VectorCopy(expected.surfpt[i], position);
                    GetPhongNormal(face, position, normal);
                    if (memcmp(position, query.position, sizeof position) || memcmp(normal, query.normal, sizeof normal))
                        throw std::runtime_error("ZHLT CUDA sampling normal differs from CPU at face " + std::to_string(face));
                }
            }
        }
    }
    lm_zhlt_sample_inputs(batch, [](auto &values) { values = {}; });
    lm_zhlt_samples = std::make_unique<LMZhltSampleBatch>(std::move(batch));
}
