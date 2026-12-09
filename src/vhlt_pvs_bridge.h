#include "gpu_scene.h"
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#if !defined(ZHLT_DecompressVis_FIX) || !defined(HLRAD_VIS_FIX)
#error Unsupported VHLT visibility configuration
#endif
static std::unique_ptr<LMVhltPvsBatch> lm_vhlt_pvs_scene;
static std::unordered_map<int, unsigned> lm_vhlt_pvs_rows;
void lm_native_export_vhlt_pvs(LMVhltPvsBatch &batch) {
    auto &c = batch.config;
    c.nodes = g_numnodes; c.leaves = g_numleafs; c.world_leaves = g_dmodels[0].visleafs; c.bytes = g_visdatasize;
    batch.nodes.resize(c.nodes); batch.offsets.resize(c.leaves);
    for (unsigned i = 0; i < c.nodes; ++i) {
        const auto &node = g_dnodes[i]; const auto &plane = g_dplanes[node.planenum]; auto &out = batch.nodes[i];
        memcpy(out.normal, plane.normal, sizeof out.normal); out.dist = plane.dist; out.type = plane.type;
        out.children[0] = node.children[0]; out.children[1] = node.children[1];
    }
    for (unsigned i = 0; i < c.leaves; ++i) batch.offsets[i] = g_dleafs[i].visofs;
    batch.compressed.assign(g_dvisdata, g_dvisdata + c.bytes);
}
void lm_native_accept_vhlt_pvs(LMVhltPvsBatch &&batch) {
    unsigned width = (batch.config.world_leaves + 7) / 8;
    if (batch.decoded.size() != size_t(batch.config.leaves) * width)
        throw std::runtime_error("Invalid VHLT CUDA decoded visibility size");
    if (getenv("LM_AUDIT_VHLT_PVS") && batch.config.bytes) {
        std::vector<unsigned char> reference(width);
        for (unsigned leaf = 0; leaf < batch.config.leaves; ++leaf) {
            int offset = batch.offsets[leaf];
            if (offset < 0) memset(reference.data(), 0, reference.size());
            else DecompressVis(g_dvisdata + offset, reference.data(), unsigned(reference.size()));
            if (memcmp(reference.data(), batch.decoded.data() + size_t(leaf) * width, width))
                Error("VHLT CUDA decoded visibility differs on leaf %u", leaf);
        }
    }
    lm_vhlt_pvs_rows.clear();
    for (unsigned leaf = 0; leaf < batch.config.leaves; ++leaf)
        if (batch.offsets[leaf] >= 0) lm_vhlt_pvs_rows.emplace(batch.offsets[leaf], leaf);
    batch.nodes.clear(); batch.compressed.clear();
    lm_vhlt_pvs_scene = std::make_unique<LMVhltPvsBatch>(std::move(batch));
}
static dleaf_t *lm_vhlt_classify_leaf(const float *position) {
    unsigned leaf = 0;
    if (!lm_native_vhlt_leaf(position, leaf)) return PointInLeaf(position);
    if (leaf >= unsigned(g_numleafs)) throw std::runtime_error("Invalid VHLT CUDA BSP leaf");
    if (getenv("LM_AUDIT_VHLT_PVS") && PointInLeaf(position) != g_dleafs + leaf)
        Error("VHLT CUDA BSP leaf differs from CPU");
    return g_dleafs + leaf;
}
static void lm_vhlt_decompress_vis(const byte *source, byte *dest, unsigned length) {
    if (!lm_native_cuda_active()) { DecompressVis(source, dest, length); return; }
    if (!lm_vhlt_pvs_scene) throw std::runtime_error("VHLT CUDA visibility scene is not prepared");
    auto offset = source - g_dvisdata;
    auto row = lm_vhlt_pvs_rows.find(int(offset));
    unsigned width = (lm_vhlt_pvs_scene->config.world_leaves + 7) / 8;
    if (offset < 0 || offset >= g_visdatasize || row == lm_vhlt_pvs_rows.end() || length < width)
        throw std::runtime_error("Invalid VHLT CUDA visibility row request");
    memcpy(dest, lm_vhlt_pvs_scene->decoded.data() + size_t(row->second) * width, width);
}
