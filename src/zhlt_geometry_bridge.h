// Private legacy patch/opaque-list transport. Numerical geometry is returned
// by CUDA; this bridge parses input and binds indices to native allocations.
#undef min
#undef max
#include "gpu_scene.h"
#include <stdexcept>
#include <string>

void lm_native_export_zhlt_geometry(LMZhltGeometryBatch &batch) {
    auto &c = batch.config;
    c.models = g_nummodels; c.faces = g_numfaces; c.nodes = g_numnodes; c.leaves = g_numleafs;
    c.texscale = g_texscale; c.extra = g_extra; c.subdivide = g_subdivide; c.allow_opaques = g_allow_opaques;
    c.chop = g_chop; c.texchop = g_texchop; c.smoothing = g_smoothing_threshold; c.edge_ids = g_numedges;
    batch.models.resize(c.models); batch.faces.resize(c.faces); batch.nodes.resize(c.nodes); batch.contents.resize(c.leaves);
    auto vector_key = [](entity_t *entity, const char *name, float *out) {
        double value[3]{};
        if (sscanf(ValueForKey(entity, name), "%lf %lf %lf", &value[0], &value[1], &value[2]) != 3) return false;
        for (unsigned k = 0; k < 3; ++k) out[k] = float(value[k]);
        return true;
    };
    for (int i = 0; i < g_nummodels; ++i) {
        auto *entity = EntityForModel(i); auto &out = batch.models[i];
        vector_key(entity, "origin", out.origin);
        const char *target = ValueForKey(entity, "light_origin");
        auto *light_origin = *target ? FindTargetEntity(target) : nullptr;
        bool alternate = light_origin && vector_key(light_origin, "origin", out.light_origin);
        bool centered = vector_key(entity, "model_center", out.model_center);
        out.alternate_origin = alternate && centered;
        out.style = IntForKey(entity, "style"); out.lightmode = IntForKey(entity, "zhlt_lightflags");
        out.transparency[0] = out.transparency[1] = out.transparency[2] = 1;
        const char *shadow = ValueForKey(entity, "zhlt_customshadow");
        double values[3]{1, 1, 1}, grey = 1;
        if (*shadow && sscanf(shadow, "%lf %lf %lf", &values[0], &values[1], &values[2]) == 3) {
            memcpy(out.transparency, values, sizeof values); out.transparent = 1;
        } else if (*shadow && sscanf(shadow, "%lf", &grey) == 1) {
            for (auto &value : out.transparency) value = grey;
            out.transparent = 1;
        }
        const auto &model = g_dmodels[i];
        for (int j = 0; j < model.numfaces; ++j) {
            unsigned face = model.firstface + j;
            if (face >= c.faces || batch.faces[face].active) throw std::runtime_error("Invalid ZHLT model face ranges");
            batch.faces[face].active = 1; batch.faces[face].model = i; batch.face_order.push_back(face);
        }
    }
    std::vector<std::vector<unsigned>> by_edge(c.edge_ids);
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i]; const auto &plane = g_dplanes[face.planenum];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.distance = plane.dist;
        memcpy(out.texture, g_texinfo[face.texinfo].vecs, sizeof out.texture);
        out.plane = face.planenum; out.side = face.side; out.special = IsSpecial(&face);
        if (out.active && !out.special) BaseLightForFace(&face, out.emission);
        out.first = unsigned(batch.edges.size()); out.count = face.numedges;
        for (unsigned j = 0; j < out.count; ++j) {
            int index = g_dsurfedges[face.firstedge + j];
            unsigned edge = index < 0 ? unsigned(-int64_t(index)) : unsigned(index);
            if (edge >= unsigned(g_numedges)) throw std::runtime_error("Invalid ZHLT geometry edge");
            LMQradGeometryEdge value{}; value.index = index;
            for (unsigned side = 0; side < 2; ++side) {
                unsigned vertex = g_dedges[edge].v[side];
                if (vertex >= unsigned(g_numvertexes)) throw std::runtime_error("Invalid ZHLT geometry vertex");
                memcpy(value.vertex[side], g_dvertexes[vertex].point, sizeof value.vertex[side]);
            }
            batch.edges.push_back(value);
            by_edge[edge].push_back((unsigned(i) << 1) | (index < 0 ? 1u : 0u));
        }
    }
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = g_dnodes[i]; auto &out = batch.nodes[i];
        const auto &plane = g_dplanes[node.planenum];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = node.children[0]; out.children[1] = node.children[1];
    }
    for (int i = 0; i < g_numleafs; ++i) batch.contents[i] = g_dleafs[i].contents;
    c.edges = unsigned(batch.edges.size()); c.order = unsigned(batch.face_order.size());
    batch.edge_offsets.push_back(0);
    for (const auto &values : by_edge) {
        batch.occurrences.insert(batch.occurrences.end(), values.begin(), values.end());
        batch.edge_offsets.push_back(unsigned(batch.occurrences.size()));
    }
    c.occurrences = unsigned(batch.occurrences.size());
}

void lm_native_accept_zhlt_geometry(const LMZhltGeometryBatch &batch) {
    const auto &c = batch.config;
    std::vector<unsigned> opaque_faces;
    if (c.allow_opaques)
        for (unsigned face : batch.face_order)
            if (batch.model_results[batch.faces[face].model].lightmode & eModelLightmodeOpaque)
                opaque_faces.push_back(face);
    if (getenv("LM_AUDIT_ZHLT_GEOMETRY")) {
        MakeBackplanes(); MakePatches(); SortPatches(); PairEdges();
        if (g_num_patches != batch.totals.patches || memcmp(&totalarea, &batch.totals.area, sizeof totalarea) ||
            g_opaque_face_count != opaque_faces.size()) throw std::runtime_error("ZHLT CUDA geometry counts differ from CPU");
        for (unsigned i = 0; i < c.edge_ids; ++i) {
            const auto &expected = g_edgeshare[i]; const auto &actual = batch.edge_results[i];
            for (unsigned side = 0; side < 2; ++side) {
                int face = expected.faces[side] ? int(expected.faces[side] - g_dfaces) : -1;
                if (face != actual.faces[side]) throw std::runtime_error("ZHLT CUDA edge adjacency differs from CPU");
            }
            if (expected.coplanar != bool(actual.coplanar) || expected.cos_normals_angle != actual.cosine ||
                memcmp(expected.interface_normal, actual.normal, sizeof actual.normal))
                throw std::runtime_error("ZHLT CUDA smoothing geometry differs from CPU at edge " + std::to_string(i));
        }
        for (unsigned face = 0; face < c.faces; ++face) {
            const auto &actual = batch.face_results[face]; const auto &model = batch.model_results[batch.faces[face].model];
            unsigned head = g_face_patches[face] ? unsigned(g_face_patches[face] - g_patches) : ~0u;
            if (memcmp(g_face_centroids[face], actual.center, sizeof actual.center) || head != batch.face_heads[face] ||
                (batch.faces[face].active && (memcmp(g_face_offset[face], model.origin, sizeof model.origin) ||
                    unsigned(g_face_lightmode[face]) != model.lightmode)))
                throw std::runtime_error("ZHLT CUDA face geometry differs from CPU at face " + std::to_string(face));
        }
        for (unsigned i = 0; i < g_num_patches; ++i) {
            const auto &expected = g_patches[i]; const auto &actual = batch.patches.at(batch.patch_order.at(i));
            unsigned next = expected.next ? unsigned(expected.next - g_patches) : ~0u;
            if (expected.faceNumber != int(actual.face) || unsigned(expected.flags) != actual.flags ||
                expected.emitstyle != int(actual.style) || expected.area != actual.area || expected.scale != actual.scale ||
                expected.chop != actual.chop || next != batch.next[i] || memcmp(expected.origin, actual.origin, sizeof actual.origin) ||
                expected.winding->m_NumPoints != actual.count ||
                memcmp(expected.winding->m_Points, batch.vertices.data() + size_t(actual.first) * 3, size_t(actual.count) * sizeof(vec3_t)))
                throw std::runtime_error("ZHLT CUDA patch geometry differs from CPU at patch " + std::to_string(i));
        }
        for (unsigned i = 0; i < opaque_faces.size(); ++i) {
            unsigned face = opaque_faces[i]; const auto &actual = batch.face_results[face];
            const auto &expected = g_opaque_face_list[i]; const auto &model = batch.model_results[batch.faces[face].model];
            if (expected.facenum != face || expected.plane.dist != actual.adjusted_distance ||
                memcmp(expected.plane.normal, actual.normal, sizeof actual.normal) ||
                memcmp(expected.mins, actual.mins, sizeof actual.mins) || memcmp(expected.maxs, actual.maxs, sizeof actual.maxs) ||
                memcmp(expected.transparency_scale, model.transparency, sizeof model.transparency) ||
                expected.transparency != bool(model.transparent) || expected.winding->m_NumPoints != actual.winding_count ||
                memcmp(expected.winding->m_Points, batch.winding_vertices.data() + size_t(actual.winding_first) * 3,
                    size_t(actual.winding_count) * sizeof(vec3_t)))
                throw std::runtime_error("ZHLT CUDA opaque geometry differs from CPU at face " + std::to_string(face));
        }
        FreePatches(); FreeOpaqueFaceList();
    }
    memset(g_patches, 0, size_t(batch.totals.patches) * sizeof(patch_t));
    memset(g_face_patches, 0, sizeof g_face_patches);
    g_num_patches = batch.totals.patches; totalarea = batch.totals.area;
    memset(g_edgeshare, 0, sizeof g_edgeshare);
    for (unsigned i = 0; i < c.edge_ids; ++i) {
        const auto &input = batch.edge_results[i]; auto &out = g_edgeshare[i];
        for (unsigned side = 0; side < 2; ++side) {
            if (input.faces[side] < -1 || input.faces[side] >= int(c.faces)) throw std::runtime_error("Invalid ZHLT CUDA shared edge");
            out.faces[side] = input.faces[side] < 0 ? nullptr : g_dfaces + input.faces[side];
        }
        memcpy(out.interface_normal, input.normal, sizeof input.normal);
        out.cos_normals_angle = input.cosine; out.coplanar = input.coplanar != 0;
    }
    for (unsigned face = 0; face < c.faces; ++face) {
        const auto &input = batch.faces[face]; const auto &out = batch.face_results[face];
        const auto &model = batch.model_results[input.model];
        if (input.side) {
            // getPlaneFromFaceNumber exposes a const view of mutable backplanes.
            auto *plane = const_cast<dplane_t *>(getPlaneFromFaceNumber(face));
            memcpy(plane->normal, out.normal, sizeof out.normal); plane->dist = out.distance;
        }
        if (input.active) {
            g_face_entity[face] = EntityForModel(input.model);
            memcpy(g_face_offset[face], model.origin, sizeof model.origin);
            g_face_lightmode[face] = static_cast<eModelLightmodes>(model.lightmode);
        }
        memcpy(g_face_centroids[face], out.center, sizeof out.center);
        unsigned head = batch.face_heads[face];
        if (head != ~0u) {
            if (head >= g_num_patches) throw std::runtime_error("Invalid ZHLT CUDA face patch index");
            g_face_patches[face] = g_patches + head;
        }
    }
    for (unsigned i = 0; i < g_num_patches; ++i) {
        const auto &input = batch.patches.at(batch.patch_order.at(i)); auto &patch = g_patches[i];
        if (input.face >= c.faces || input.count > 128 || uint64_t(input.first) + input.count > batch.totals.points ||
            (batch.next[i] != ~0u && batch.next[i] >= g_num_patches)) throw std::runtime_error("Invalid ZHLT CUDA patch output");
        patch.faceNumber = input.face; patch.flags = static_cast<ePatchFlags>(input.flags);
        memcpy(patch.origin, input.origin, sizeof input.origin); patch.area = input.area; patch.scale = input.scale; patch.chop = input.chop;
        patch.winding = new Winding(input.count);
        memcpy(patch.winding->m_Points, batch.vertices.data() + size_t(input.first) * 3, size_t(input.count) * sizeof(vec3_t));
        memcpy(patch.baselight, batch.faces[input.face].emission, sizeof patch.baselight);
        for (unsigned slot = 1; slot < MAXLIGHTMAPS; ++slot) patch.totalstyle[slot] = 255;
        if (input.style) patch.emitstyle = patch.totalstyle[1] = input.style;
        patch.next = batch.next[i] == ~0u ? nullptr : g_patches + batch.next[i];
    }
    g_opaque_face_count = g_max_opaque_face_count = unsigned(opaque_faces.size());
    g_opaque_face_list = g_opaque_face_count ? static_cast<opaqueList_t *>(calloc(g_opaque_face_count, sizeof(opaqueList_t))) : nullptr;
    if (g_opaque_face_count && !g_opaque_face_list) throw std::runtime_error("Cannot allocate opaque geometry transport");
    for (unsigned i = 0; i < g_opaque_face_count; ++i) {
        unsigned face = opaque_faces[i]; const auto &input = batch.face_results[face]; auto &out = g_opaque_face_list[i];
        const auto &model = batch.model_results[batch.faces[face].model];
        out.facenum = face; memcpy(out.plane.normal, input.normal, sizeof input.normal); out.plane.dist = input.adjusted_distance;
        memcpy(out.mins, input.mins, sizeof input.mins); memcpy(out.maxs, input.maxs, sizeof input.maxs);
        memcpy(out.transparency_scale, model.transparency, sizeof model.transparency); out.transparency = model.transparent != 0;
        out.winding = new Winding(input.winding_count);
        memcpy(out.winding->m_Points, batch.winding_vertices.data() + size_t(input.winding_first) * 3, size_t(input.winding_count) * sizeof(vec3_t));
    }
}
