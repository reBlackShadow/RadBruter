// Included after the originating compiler's private trace declarations.
// This is transport only: it retains the compiler's node order, merged faces,
// edge planes, alpha-test texture data, and ordered opaque-model list.
#include "gpu_scene.h"
#undef min
#undef max
#include <map>

void lm_native_export_shadow_scene(LMNativeShadowScene &scene) {
    static_assert(sizeof(tnode_t) == sizeof(LMTraceNode));
    scene.nodes.resize(g_numnodes);
    memcpy(scene.nodes.data(), tnodes, size_t(g_numnodes) * sizeof(tnode_t));
    scene.opaque_nodes.resize(g_numnodes);
    for (int i = 0; i < g_numnodes; ++i) {
        const auto &node = opaquenodes[i];
        auto &out = scene.opaque_nodes[i];
        out.plane.type = node.type; out.plane.dist = node.dist;
        memcpy(out.plane.normal, node.normal, sizeof out.plane.normal);
        memcpy(out.plane.children, node.children, sizeof out.plane.children);
        out.first = node.firstface; out.count = node.numfaces;
    }
    scene.faces.resize(g_numfaces);
    std::map<const byte *, unsigned> textures;
    for (int i = 0; i < g_numfaces; ++i) {
        const auto &face = opaquefaces[i];
        auto &out = scene.faces[i];
        out.first = unsigned(scene.edges.size()); out.count = face.numedges;
        for (int j = 0; j < face.numedges; ++j) {
            std::array<float, 4> edge;
            memcpy(edge.data(), face.edges[j].normal, sizeof(vec3_t)); edge[3] = face.edges[j].dist;
            scene.edges.push_back(edge);
        }
        out.alpha = face.tex_alphatest;
        memcpy(out.texvec, face.tex_vecs, sizeof out.texvec);
        out.width = face.tex_width; out.height = face.tex_height;
        if (out.alpha) {
            auto found = textures.find(face.tex_canvas);
            if (found == textures.end()) {
                out.canvas = unsigned(scene.canvas.size());
                textures.emplace(face.tex_canvas, out.canvas);
                scene.canvas.insert(scene.canvas.end(), face.tex_canvas,
                                    face.tex_canvas + size_t(out.width) * out.height);
            } else out.canvas = found->second;
        }
    }
    scene.models.resize(g_opaque_face_count);
    for (unsigned i = 0; i < g_opaque_face_count; ++i) {
        const auto &entry = g_opaque_face_list[i];
        const auto &model = opaquemodels[entry.modelnum];
        auto &out = scene.models[i];
        memcpy(out.mins, model.mins, sizeof out.mins); memcpy(out.maxs, model.maxs, sizeof out.maxs);
        memcpy(out.origin, entry.origin, sizeof out.origin);
        memcpy(out.transparency, entry.transparency_scale, sizeof out.transparency);
        out.root = model.headnode; out.style = entry.style; out.transparent = entry.transparency;
        out.solid = entry.block;
    }
}
