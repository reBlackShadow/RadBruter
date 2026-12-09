// Pointer allocation, BSP topology and texture routing stay with the worker.
// Winding cleanup, ordered merges, edge planes and expanded bounds run on CUDA.
#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
static bool lm_vhlt_opaque_reference = false;
static bool lm_vhlt_make_opaque_scene() {
    if (!lm_native_cuda_active() || lm_vhlt_opaque_reference) return false;
    LMVhltOpaqueBatch batch; auto &config = batch.config;
    config.faces = g_numfaces; config.nodes = g_numnodes; config.models = g_nummodels;
    batch.faces.resize(config.faces); batch.nodes.resize(config.nodes); batch.models.resize(config.models);
    for (unsigned i = 0; i < config.faces; ++i) {
        const auto &face = g_dfaces[i]; auto &out = batch.faces[i]; const auto &plane = g_dplanes[face.planenum];
        memcpy(out.normal, plane.normal, sizeof(vec3_t)); out.distance = plane.dist; out.type = plane.type;
        out.side = face.side; out.texinfo = face.texinfo; out.source = i;
        out.alpha = g_textures[g_texinfo[face.texinfo].miptex].name[0] == '{';
        out.first = unsigned(batch.points.size()); out.count = face.numedges;
        for (unsigned p = 0; p < unsigned(face.numedges); ++p) {
            int index = g_dsurfedges[face.firstedge + p]; const auto &edge = g_dedges[abs(index)];
            std::array<float, 3> point; memcpy(point.data(), g_dvertexes[edge.v[index < 0 ? 1 : 0]].point, sizeof(vec3_t));
            batch.points.push_back(point);
        }
    }
    config.points = unsigned(batch.points.size());
    for (unsigned i = 0; i < config.nodes; ++i) {
        const auto &node = g_dnodes[i]; auto &out = batch.nodes[i]; out.first = node.firstface; out.count = node.numfaces;
        if (out.count) out.point_first = batch.faces.at(out.first).first;
        for (unsigned j = 0; j < out.count; ++j) out.point_capacity += batch.faces.at(out.first + j).count;
    }
    for (unsigned i = 0; i < config.models; ++i) {
        memcpy(batch.models[i].mins, g_dmodels[i].mins, sizeof(vec3_t)); memcpy(batch.models[i].maxs, g_dmodels[i].maxs, sizeof(vec3_t));
    }
    lm_native_vhlt_opaque_geometry(batch);
    opaquemodels = static_cast<opaquemodel_t *>(calloc(config.models, sizeof(opaquemodel_t)));
    opaquenodes = static_cast<opaquenode_t *>(calloc(config.nodes, sizeof(opaquenode_t)));
    opaquefaces = static_cast<opaqueface_t *>(calloc(config.faces, sizeof(opaqueface_t)));
    hlassume(opaquemodels && opaquenodes && opaquefaces, assume_NoMemory);
    for (unsigned i = 0; i < config.faces; ++i) {
        const auto &in = batch.faces[i]; auto &out = opaquefaces[i];
        if (in.count > config.points || uint64_t(in.first) + in.count > config.points ||
            (in.source != ~0u && in.source >= config.faces) || (in.source == ~0u && in.count))
            throw std::runtime_error("Invalid VHLT CUDA opaque face result");
        memcpy(out.plane.normal, in.normal, sizeof(vec3_t)); out.plane.dist = in.distance; out.plane.type = planetypes(in.type);
        if (in.count) {
            out.winding = new Winding(in.count); out.winding->m_NumPoints = in.count;
            memcpy(out.winding->m_Points, batch.points.data() + in.first, size_t(in.count) * sizeof(vec3_t));
            out.numedges = in.count; out.edges = static_cast<dplane_t *>(calloc(in.count, sizeof(dplane_t)));
            hlassume(out.edges != nullptr, assume_NoMemory);
            for (unsigned p = 0; p < in.count; ++p) {
                const auto &plane = batch.edges[in.first + p]; memcpy(out.edges[p].normal, plane.data(), sizeof(vec3_t)); out.edges[p].dist = plane[3];
            }
        }
        // A cleared tail from MergeOpaqueFaces has no texture fields.
        if (in.source == ~0u) continue;
        out.texinfo = in.texinfo; const auto &info = g_texinfo[out.texinfo]; const auto &texture = g_textures[info.miptex];
        memcpy(out.tex_vecs, info.vecs, sizeof out.tex_vecs); out.tex_alphatest = in.alpha;
        out.tex_width = texture.width; out.tex_height = texture.height; out.tex_canvas = texture.canvas;
    }
    for (unsigned i = 0; i < config.nodes; ++i) {
        const auto &node = g_dnodes[i]; const auto &plane = g_dplanes[node.planenum]; auto &out = opaquenodes[i];
        out.type = planetypes(plane.type); memcpy(out.normal, plane.normal, sizeof(vec3_t)); out.dist = plane.dist;
        out.children[0] = node.children[0]; out.children[1] = node.children[1]; out.firstface = node.firstface; out.numfaces = batch.nodes[i].count;
    }
    for (unsigned i = 0; i < config.models; ++i) {
        opaquemodels[i].headnode = g_dmodels[i].headnode[0];
        memcpy(opaquemodels[i].mins, batch.models[i].mins, sizeof(vec3_t)); memcpy(opaquemodels[i].maxs, batch.models[i].maxs, sizeof(vec3_t));
    }
    if (getenv("LM_AUDIT_VHLT_PATCHES")) {
        auto *gpu_faces = opaquefaces; auto *gpu_nodes = opaquenodes; auto *gpu_models = opaquemodels;
        struct Reference {
            opaqueface_t *faces; opaquenode_t *nodes; opaquemodel_t *models;
            ~Reference() { DeleteOpaqueNodes(); opaquefaces = faces; opaquenodes = nodes; opaquemodels = models; lm_vhlt_opaque_reference = false; }
        } reference{gpu_faces, gpu_nodes, gpu_models};
        lm_vhlt_opaque_reference = true; CreateOpaqueNodes();
        for (unsigned i = 0; i < config.faces; ++i) {
            const auto &cpu = opaquefaces[i]; const auto &gpu = gpu_faces[i];
            if (memcmp(&cpu.plane, &gpu.plane, sizeof(dplane_t)) || cpu.numedges != gpu.numedges ||
                bool(cpu.winding) != bool(gpu.winding) || cpu.texinfo != gpu.texinfo || cpu.tex_alphatest != gpu.tex_alphatest ||
                cpu.tex_width != gpu.tex_width || cpu.tex_height != gpu.tex_height || cpu.tex_canvas != gpu.tex_canvas ||
                memcmp(cpu.tex_vecs, gpu.tex_vecs, sizeof cpu.tex_vecs))
                throw std::runtime_error("VHLT CUDA opaque face metadata differs at face " + std::to_string(i));
            if (cpu.winding && (cpu.winding->m_NumPoints != gpu.winding->m_NumPoints ||
                memcmp(cpu.winding->m_Points, gpu.winding->m_Points, size_t(cpu.winding->m_NumPoints) * sizeof(vec3_t))))
                throw std::runtime_error("VHLT CUDA opaque merged winding differs at face " + std::to_string(i));
            if (cpu.numedges && memcmp(cpu.edges, gpu.edges, size_t(cpu.numedges) * sizeof(dplane_t)))
                throw std::runtime_error("VHLT CUDA opaque edge planes differ at face " + std::to_string(i));
        }
        if (memcmp(opaquenodes, gpu_nodes, size_t(config.nodes) * sizeof(opaquenode_t)) ||
            memcmp(opaquemodels, gpu_models, size_t(config.models) * sizeof(opaquemodel_t)))
            throw std::runtime_error("VHLT CUDA opaque nodes or model bounds differ");
    }
    return true;
}
