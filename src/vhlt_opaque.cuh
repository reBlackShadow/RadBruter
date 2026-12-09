// VL34 opaque-face construction retains the original per-node merge order.
// Disjoint BSP face ranges own disjoint vertex/scratch ranges.
namespace vhlt_opaque {
__device__ bool same_point(const float *a, const float *b) {
    for (unsigned c = 0; c < 3; ++c)
        if (fabs((double)__fsub_rn(a[c], b[c])) > .004) return false;
    return true;
}
__device__ bool merge(const LMVhltOpaqueFace &face, const LMVhltOpaqueFace &other,
    const float *points, float *output, unsigned &count) {
    if (!face.count || !other.count || fabs((double)__fsub_rn(other.distance, face.distance)) > .04) return false;
    for (unsigned c = 0; c < 3; ++c)
        if (fabs((double)__fsub_rn(other.normal[c], face.normal[c])) > .00001) return false;
    if ((face.alpha || other.alpha) && face.texinfo != other.texinfo) return false;
    unsigned i, j = 0;
    const float *a = points + size_t(face.first) * 3, *b = points + size_t(other.first) * 3;
    for (i = 0; i < face.count; ++i) {
        for (j = 0; j < other.count; ++j)
            if (same_point(a + size_t(i) * 3, b + size_t((j + 1) % other.count) * 3) &&
                same_point(a + size_t((i + 1) % face.count) * 3, b + size_t(j) * 3)) break;
        if (j != other.count) break;
    }
    if (i == face.count) return false;
    const float *pA = a + size_t((i + face.count - 1) % face.count) * 3;
    const float *pB = a + size_t(i) * 3, *pD = a + size_t((i + 2) % face.count) * 3;
    const float *p2A = b + size_t((j + other.count - 1) % other.count) * 3;
    const float *p2B = b + size_t(j) * 3, *p2D = b + size_t((j + 2) % other.count) * 3;
    float edge[3], normal[3];
    for (unsigned c = 0; c < 3; ++c) edge[c] = __fsub_rn(p2D[c], pA[c]);
    native_cross(face.normal, edge, normal);
    if (!native_normalize(normal)) return false;
    float distance = direct_dot(pA, normal), side = __fsub_rn(direct_dot(pB, normal), distance);
    if ((double)side < -.04) return false;
    unsigned side1 = (double)side > .04;
    for (unsigned c = 0; c < 3; ++c) edge[c] = __fsub_rn(pD[c], p2A[c]);
    native_cross(face.normal, edge, normal);
    if (!native_normalize(normal)) return false;
    distance = direct_dot(p2A, normal); side = __fsub_rn(direct_dot(p2B, normal), distance);
    if ((double)side < -.04) return false;
    unsigned side2 = (double)side > .04;
    count = 0;
    for (unsigned k = (i + 2) % face.count; k != i; k = (k + 1) % face.count) {
        for (unsigned c = 0; c < 3; ++c) output[size_t(count) * 3 + c] = a[size_t(k) * 3 + c];
        ++count;
    }
    if (side1) { for (unsigned c = 0; c < 3; ++c) output[size_t(count) * 3 + c] = pB[c]; ++count; }
    for (unsigned k = (j + 2) % other.count; k != j; k = (k + 1) % other.count) {
        for (unsigned c = 0; c < 3; ++c) output[size_t(count) * 3 + c] = b[size_t(k) * 3 + c];
        ++count;
    }
    if (side2) { for (unsigned c = 0; c < 3; ++c) output[size_t(count) * 3 + c] = p2B[c]; ++count; }
    count = vhlt_positions::clean_raw(output, count); if (count < 3) count = 0;
    return true;
}
}
extern "C" __global__ void prepare_vhlt_opaque_faces(LMVhltOpaqueFace *faces, unsigned count, float *points) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    auto &face = faces[id];
    if (face.side) { for (unsigned c = 0; c < 3; ++c) face.normal[c] = -face.normal[c]; face.distance = -face.distance; }
    face.count = vhlt_positions::clean_raw(points + size_t(face.first) * 3, face.count);
    if (face.count < 3) face.count = 0;
}
extern "C" __global__ void merge_vhlt_opaque_faces(LMVhltOpaqueFace *faces, LMVhltOpaqueRange *nodes,
    unsigned count, float *points, float *merge_scratch, float *pack_scratch, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    auto &node = nodes[id]; float *merged = merge_scratch + size_t(node.point_first) * 3;
    for (unsigned i = 0; i < node.count; ++i) {
        for (unsigned j = 0; j < i; ++j) {
            auto &face = faces[node.first + i]; auto &other = faces[node.first + j]; unsigned merged_count;
            if (!vhlt_opaque::merge(face, other, points, merged, merged_count)) continue;
            face.count = merged_count; other.count = 0;
            unsigned cursor = node.point_first;
            for (unsigned k = 0; k < node.count; ++k) {
                auto &current = faces[node.first + k];
                const float *source = k == i ? merged : points + size_t(current.first) * 3;
                if ((unsigned long long)(cursor - node.point_first) + current.count > node.point_capacity) { atomicOr(errors, 1u); return; }
                for (unsigned p = 0; p < current.count; ++p)
                    for (unsigned c = 0; c < 3; ++c) pack_scratch[size_t(cursor + p) * 3 + c] = source[size_t(p) * 3 + c];
                current.first = cursor; cursor += current.count;
            }
            for (unsigned p = node.point_first; p < cursor; ++p)
                for (unsigned c = 0; c < 3; ++c) points[size_t(p) * 3 + c] = pack_scratch[size_t(p) * 3 + c];
            j = ~0u;
        }
    }
    unsigned kept = 0;
    for (unsigned i = 0; i < node.count; ++i) if (faces[node.first + i].count) faces[node.first + kept++] = faces[node.first + i];
    for (unsigned i = kept; i < node.count; ++i) { faces[node.first + i] = LMVhltOpaqueFace{}; faces[node.first + i].source = ~0u; }
    node.count = kept;
}
extern "C" __global__ void finish_vhlt_opaque_edges(const LMVhltOpaqueFace *faces, unsigned count,
    const float *points, float *edges) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    const auto &face = faces[id];
    for (unsigned p = 0; p < face.count; ++p) {
        const float *a = points + size_t(face.first + p) * 3;
        const float *b = points + size_t(face.first + (p + 1) % face.count) * 3;
        float delta[3], *out = edges + size_t(face.first + p) * 4;
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(b[c], a[c]);
        native_cross(face.normal, delta, out);
        out[3] = native_normalize(out) ? direct_dot(out, a) : -1.f;
    }
}
extern "C" __global__ void expand_vhlt_opaque_bounds(LMVhltOpaqueBounds *models, unsigned count) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    for (unsigned c = 0; c < 3; ++c) {
        models[id].mins[c] = __fsub_rn(models[id].mins[c], 1.f);
        models[id].maxs[c] = __fadd_rn(models[id].maxs[c], 1.f);
    }
}
