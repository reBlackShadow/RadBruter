extern "C" __global__ void decompress_vhlt_pvs(const int *offsets, const unsigned char *compressed,
    LMVhltPvsConfig c, unsigned char *output, unsigned *errors) {
    unsigned leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= c.leaves) return;
    unsigned width = (c.world_leaves + 7) / 8;
    unsigned char *row = output + size_t(leaf) * width;
    int source = offsets[leaf];
    if (!c.bytes || source < 0) {
        unsigned char value = c.bytes ? 0 : 255;
        for (unsigned i = 0; i < width; ++i) row[i] = value;
        return;
    }
    unsigned i = 0;
    while (i < width) {
        if (unsigned(source) >= c.bytes) { atomicOr(errors, 1u); return; }
        unsigned value = compressed[source++];
        if (value) { row[i++] = (unsigned char)value; continue; }
        if (unsigned(source) >= c.bytes) { atomicOr(errors, 1u); return; }
        unsigned count = compressed[source++];
        if (!count) { atomicOr(errors, 1u); return; }
        while (count-- && i < width) row[i++] = 0;
    }
}
__device__ unsigned classify_vhlt_leaf_point(const LMTraceNode *nodes, LMVhltPvsConfig c,
    const float *position, unsigned *errors) {
    int node = 0; unsigned visits = 0;
    while (node >= 0) {
        if (unsigned(node) >= c.nodes || ++visits > c.nodes) { atomicOr(errors, 2u); return 0; }
        const auto &plane = nodes[node];
        // PointInLeaf uses the full ordered float dot even for axial planes.
        float distance = __fsub_rn(direct_dot(position, plane.normal), plane.dist);
        node = plane.children[distance >= 0.f ? 0 : 1];
    }
    unsigned leaf = unsigned(-node - 1);
    if (leaf >= c.leaves) { atomicOr(errors, 2u); return 0; }
    return leaf;
}
extern "C" __global__ void classify_vhlt_leaves(const LMTraceNode *nodes, LMVhltPvsConfig c,
    const float *positions, unsigned count, unsigned *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    output[id] = classify_vhlt_leaf_point(nodes, c, positions + size_t(id) * 3, errors);
}
