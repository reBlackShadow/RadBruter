// Transport SDHLT's prepared model meshes to CUDA without changing their
// facet order, plane tests, tree membership, material flags or texture pixels.
#include "gpu_scene.h"
#undef min
#undef max
#include <map>

static void lm_append_studio_mesh(LMNativeShadowScene &scene, const mmesh_t *mesh,
                                  const areanode_t *root, const void *extradata) {
    scene.sdhlt = true;
    std::map<const byte *, unsigned> textures;
        if (!mesh) return;
        LMStudioModel model{};
        memcpy(model.mins, mesh->mins, sizeof model.mins); memcpy(model.maxs, mesh->maxs, sizeof model.maxs);
        model.first = unsigned(scene.studio_facets.size()); model.count = mesh->numfacets;
        model.mode = mesh->trace_mode; model.root = -1;
        for (unsigned j = 0; j < mesh->numfacets; ++j) {
            const auto &facet = mesh->facets[j];
            LMStudioFacet out{};
            static_assert(sizeof facet.triangle == sizeof out.triangle);
            memcpy(out.triangle, facet.triangle, sizeof out.triangle);
            memcpy(out.mins, facet.mins, sizeof out.mins); memcpy(out.maxs, facet.maxs, sizeof out.maxs);
            memcpy(out.edge1, facet.edge1, sizeof out.edge1); memcpy(out.edge2, facet.edge2, sizeof out.edge2);
            out.first = unsigned(scene.studio_planes.size()); out.count = facet.numplanes;
            for (unsigned k = 0; k < facet.numplanes; ++k) {
                const auto &plane = mesh->planes[facet.indices[k]];
                LMStudioPlane p{};
                memcpy(p.normal, plane.normal, sizeof p.normal); p.distance = plane.dist;
                p.type = plane.type; p.signbits = plane.signbits;
                scene.studio_planes.push_back(p);
            }
            if (facet.texture && facet.texture->index) {
                if (facet.texture->flags & STUDIO_NF_ADDITIVE) out.texture = 2;
                else if (facet.texture->flags & STUDIO_NF_TRANSPARENT) {
                    out.texture = 1;
                    out.width = facet.texture->width; out.height = facet.texture->height;
                    const byte *pixels = static_cast<const byte *>(extradata) + facet.texture->index;
                    auto found = textures.find(pixels);
                    if (found == textures.end()) {
                        out.canvas = unsigned(scene.canvas.size()); textures.emplace(pixels, out.canvas);
                        scene.canvas.insert(scene.canvas.end(), pixels, pixels + size_t(out.width) * out.height);
                    } else out.canvas = found->second;
                }
            }
            scene.studio_facets.push_back(out);
        }
        if (root) {
            auto append_node = [&](auto &&self, const areanode_t *node) -> int {
                int index = int(scene.studio_nodes.size());
                scene.studio_nodes.emplace_back();
                LMStudioNode out{};
                out.axis = node->axis; out.distance = node->dist;
                out.first = unsigned(scene.studio_links.size());
                for (auto *link = node->facets.next; link != &node->facets; link = link->next) {
                    const auto *facet = reinterpret_cast<const mfacet_t *>(
                        reinterpret_cast<const byte *>(link) - offsetof(mfacet_t, area));
                    scene.studio_links.push_back(model.first + unsigned(facet - mesh->facets));
                }
                out.count = unsigned(scene.studio_links.size()) - out.first;
                out.children[0] = out.children[1] = -1;
                if (node->axis != -1) {
                    out.children[0] = self(self, node->children[0]);
                    out.children[1] = self(self, node->children[1]);
                }
                scene.studio_nodes[index] = out;
                return index;
            };
            model.root = append_node(append_node, root);
        }
        scene.studio_models.push_back(model);
}
void lm_native_export_studio_scene(LMNativeShadowScene &scene) {
    scene.sdhlt = true;
    for (int i = 0; i < num_models; ++i)
        lm_append_studio_mesh(scene, models[i].mesh.GetMesh(), models[i].mesh.GetHeadNode(), models[i].extradata);
}

// Exercise the actual CPU TraceMesh implementation against the device port,
// including its fast-mode arithmetic, tree traversal and alpha/additive flags.
void lm_native_studio_audit() {
    mmesh_t mesh{};
    mfacet_t facet{};
    mplane_t planes[6]{};
    unsigned indices[6]{0, 1, 2, 3, 4, 5};
    mstudiotexture_t texture{};
    byte pixels[32]{};
    pixels[17] = pixels[18] = 255;
    texture.width = texture.height = 2; texture.index = 16;
    facet.texture = &texture;
    const float triangle[3][5]{{0, -32, -32, 0, 0}, {0, 32, -32, 1, 0}, {0, 0, 32, .5f, 1}};
    memcpy(facet.triangle, triangle, sizeof triangle);
    VectorSubtract(facet.triangle[1].point, facet.triangle[0].point, facet.edge1);
    VectorSubtract(facet.triangle[2].point, facet.triangle[0].point, facet.edge2);
    facet.mins[0] = -.05f; facet.maxs[0] = .05f;
    facet.mins[1] = facet.mins[2] = -32; facet.maxs[1] = facet.maxs[2] = 32;
    memcpy(mesh.mins, facet.mins, sizeof mesh.mins); memcpy(mesh.maxs, facet.maxs, sizeof mesh.maxs);
    mesh.facets = &facet; mesh.numfacets = 1; mesh.planes = planes; mesh.numplanes = 6;
    facet.numplanes = 6; facet.indices = indices;
    for (unsigned i = 0; i < 6; ++i) {
        unsigned axis = i / 2; bool negative = i % 2 != 0;
        planes[i].normal[axis] = negative ? -1.0f : 1.0f;
        planes[i].dist = negative ? -facet.mins[axis] : facet.maxs[axis];
        planes[i].type = negative ? 3 : axis; planes[i].signbits = negative ? 1u << axis : 0;
    }
    std::vector<LMTraceRay> rays(512);
    for (unsigned i = 0; i < rays.size(); ++i) {
        auto &ray = rays[i];
        ray.start[0] = i % 7 == 0 ? -.25f : -64.0f; ray.stop[0] = i % 5 == 0 ? -.01f : 64.0f;
        ray.start[1] = ray.stop[1] = (int(i % 37) - 18) * 2.0f;
        ray.start[2] = ray.stop[2] = (int(i * 13 % 41) - 20) * 2.0f;
        if (i % 11 == 0) { ray.start[0] = ray.stop[0] = .01f; ray.stop[1] += 40; }
    }
    for (unsigned tree = 0; tree < 3; ++tree) {
        areanode_t nodes[3]{};
        for (auto &node : nodes) { node.axis = -1; node.facets.prev = node.facets.next = &node.facets; }
        unsigned linked = tree == 2 ? 1 : 0;
        auto *head = &nodes[linked].facets;
        head->next = head->prev = &facet.area; facet.area.prev = facet.area.next = head;
        if (tree == 2) { nodes[0].axis = 1; nodes[0].children[0] = &nodes[1]; nodes[0].children[1] = &nodes[2]; }
        for (int mode = 0; mode < 3; ++mode) for (unsigned material = 0; material < 3; ++material) {
            mesh.trace_mode = mode;
            texture.flags = material == 1 ? STUDIO_NF_TRANSPARENT : material == 2 ? STUDIO_NF_ADDITIVE : 0;
            LMNativeShadowScene scene;
            scene.nodes.resize(1);
            scene.nodes[0].children[0] = scene.nodes[0].children[1] = CONTENTS_EMPTY;
            lm_append_studio_mesh(scene, &mesh, tree ? nodes : nullptr, pixels);
            const auto results = lm_native_trace_gpu(scene, rays);
            for (unsigned i = 0; i < rays.size(); ++i) {
                TraceMesh reference;
                reference.SetTraceModExtradata(pixels); reference.SetTraceMesh(&mesh, tree ? nodes : nullptr);
                reference.SetupTrace(rays[i].start, vec3_origin, vec3_origin, rays[i].stop);
                bool expected = reference.DoTrace();
                if (results[i].opaque != unsigned(expected))
                    Error("CUDA studio tracing differs at mode %d, material %u, tree %u, ray %u", mode, material, tree, i);
            }
        }
    }
}
