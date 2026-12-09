__device__ int qrad_sample_leaf(const LMTraceNode *nodes, unsigned count, const float *point, unsigned *errors) {
    int node = 0; unsigned visits = 0;
    while (node >= 0) {
        if ((unsigned)node >= count || ++visits > count) { atomicOr(errors, 1u); return 0; }
        const auto &plane = nodes[node];
        float distance = __fsub_rn(direct_dot(point, plane.normal), plane.dist);
        node = plane.children[distance > 0 ? 0 : 1];
    }
    return -node - 1;
}
extern "C" __global__ void prepare_qrad_sample_mappings(const LMQradGeometryFace *faces,
    const LMQradGeometryEdge *edges, const LMQradGeometryFaceResult *geometry,
    const LMQradSampleGrid *grids, LMQradSampleConfig config, LMQradSampleMapping *mappings, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.faces) return;
    LMQradSampleMapping out{};
    if (grids[i].special) { mappings[i] = out; return; }
    const auto &face = faces[i]; const auto &plane = geometry[i];
    float normal[3];
    native_cross(face.texture[1], face.texture[0], normal); qrad_normalize(normal);
    float distance_scale = direct_dot(normal, plane.normal);
    if (distance_scale == 0) { atomicOr(errors, 2u); return; }
    if (distance_scale < 0) {
        distance_scale = -distance_scale;
        for (unsigned c = 0; c < 3; ++c) normal[c] = __fsub_rn(0.0f, normal[c]);
    }
    distance_scale = __fdiv_rn(1.0f, distance_scale);
    for (unsigned t = 0; t < 2; ++t) {
        float length = __double2float_rn(native_interp_length(face.texture[t]));
        float distance = __fmul_rn(direct_dot(face.texture[t], plane.normal), distance_scale);
        float reciprocal = __fdiv_rn(1.0f, length);
        float scale = __fmul_rn(reciprocal, reciprocal);
        for (unsigned c = 0; c < 3; ++c)
            out.vectors[t][c] = __fmul_rn(__fadd_rn(face.texture[t][c], __fmul_rn(-distance, normal[c])), scale);
    }
    for (unsigned c = 0; c < 3; ++c)
        out.origin[c] = __fsub_rn(__fmul_rn(-face.texture[0][3], out.vectors[0][c]), __fmul_rn(face.texture[1][3], out.vectors[1][c]));
    float distance = __fsub_rn(__fsub_rn(direct_dot(out.origin, plane.normal), plane.distance), 1.0f);
    distance = __fmul_rn(distance, distance_scale);
    for (unsigned c = 0; c < 3; ++c) out.origin[c] = __fadd_rn(out.origin[c], __fmul_rn(-distance, normal[c]));
    float mins[2]{999999, 999999}, maxs[2]{-99999, -99999};
    for (unsigned edge = 0; edge < face.count; ++edge) {
        const auto &value = edges[face.first + edge];
        const float *vertex = value.vertex[value.index < 0 ? 1 : 0];
        for (unsigned t = 0; t < 2; ++t) {
            float coordinate = __fadd_rn(direct_dot(vertex, face.texture[t]), face.texture[t][3]);
            if (coordinate < mins[t]) mins[t] = coordinate;
            if (coordinate > maxs[t]) maxs[t] = coordinate;
        }
    }
    int sizes[2];
    for (unsigned t = 0; t < 2; ++t) {
        out.middle[t] = __fdiv_rn(__fadd_rn(maxs[t], mins[t]), 2.0f);
        float first = floorf(__fdiv_rn(mins[t], 16.0f)), last = ceilf(__fdiv_rn(maxs[t], 16.0f));
        int minimum = grids[i].valid ? grids[i].mins[t] : (int)first;
        sizes[t] = grids[i].valid ? grids[i].size[t] : (int)__fsub_rn(last, first);
        if (sizes[t] < 0 || sizes[t] > 17) { atomicOr(errors, 4u); return; }
        out.start[t] = __fmul_rn((float)minimum, 16.0f);
    }
    out.width = sizes[0] + 1; out.height = sizes[1] + 1;
    out.count = out.width * out.height;
    out.queries = config.extra ? (3 * out.width - 2) * (3 * out.height - 2) : out.count;
    mappings[i] = out;
}
extern "C" __global__ void prefix_qrad_sample_mappings(LMQradSampleMapping *mappings,
    unsigned faces, unsigned *totals, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned groups = 0, queries = 0;
    for (unsigned i = 0; i < faces; ++i) {
        auto &face = mappings[i];
        face.first = groups; face.query_first = queries;
        groups += face.count; queries += face.queries;
        if (groups > (1u << 20) || queries > (1u << 24)) { atomicOr(errors, 8u); return; }
    }
    totals[0] = groups; totals[1] = queries;
}
__device__ unsigned qrad_neighbor_prefix(unsigned dimension, unsigned count) {
    return 3 * count - (count ? 1 : 0) - (count == dimension ? 1 : 0);
}
extern "C" __global__ void place_qrad_samples(const LMQradGeometryFace *faces,
    const LMQradSampleMapping *mappings, const LMTraceNode *nodes, const int *leaf_offsets,
    LMQradSampleConfig config, LMQradDirectGroup *groups, unsigned *errors) {
    unsigned face = blockIdx.x;
    const auto &mapping = mappings[face];
    for (unsigned i = threadIdx.x; i < mapping.count; i += blockDim.x) {
        unsigned s = i % mapping.width, t = i / mapping.width;
        float u = __fadd_rn(mapping.start[0], (float)(s * 16)), v = __fadd_rn(mapping.start[1], (float)(t * 16));
        LMQradDirectGroup result{};
        int leaf = 0;
        for (unsigned attempt = 0; attempt < 64; ++attempt) {
            for (unsigned c = 0; c < 3; ++c) {
                result.position[c] = __fadd_rn(__fadd_rn(mapping.origin[c], __fmul_rn(mapping.vectors[0][c], u)), __fmul_rn(mapping.vectors[1][c], v));
                result.position[c] = __fadd_rn(result.position[c], faces[face].offset[c]);
            }
            leaf = qrad_sample_leaf(nodes, config.nodes, result.position, errors);
            if (leaf) break;
            float &coordinate = attempt & 1 ? u : v;
            float middle = mapping.middle[attempt & 1 ? 0 : 1];
            if (coordinate > middle) { coordinate = __fsub_rn(coordinate, 8.0f); if (coordinate < middle) coordinate = middle; }
            else { coordinate = __fadd_rn(coordinate, 8.0f); if (coordinate > middle) coordinate = middle; }
        }
        if (leaf < 0 || (unsigned)leaf >= config.leaves || (config.visbytes && leaf_offsets[leaf] < 0)) { atomicOr(errors, 16u); continue; }
        result.face = face; result.membership = config.visbytes ? leaf : -1;
        if (config.extra) {
            unsigned width = qrad_neighbor_prefix(mapping.width, mapping.width);
            unsigned height = qrad_neighbor_prefix(mapping.height, t + 1) - qrad_neighbor_prefix(mapping.height, t);
            result.first = mapping.query_first + qrad_neighbor_prefix(mapping.height, t) * width + height * qrad_neighbor_prefix(mapping.width, s);
            result.count = height * (qrad_neighbor_prefix(mapping.width, s + 1) - qrad_neighbor_prefix(mapping.width, s));
        } else { result.first = mapping.query_first + i; result.count = 1; }
        groups[mapping.first + i] = result;
    }
}
__device__ void qrad_phong_normal(const LMQradGeometryFace &face, const LMQradGeometryEdge *edges,
    const LMQradGeometryEdgeResult *shared, const LMQradGeometryFaceResult &geometry,
    int preceding, float smoothing, const float *point, float *normal) {
    for (unsigned c = 0; c < 3; ++c) normal[c] = geometry.normal[c];
    if (smoothing == 0) return;
    for (unsigned j = 0; j < face.count; ++j) {
        const auto &edge = edges[face.first + j];
        int previous = j ? edges[face.first + j - 1].index : preceding;
        int next = edges[face.first + (j + 1) % face.count].index;
        const auto &a = shared[edge.index < 0 ? -edge.index : edge.index];
        const auto &b = shared[previous < 0 ? -previous : previous];
        const auto &c = shared[next < 0 ? -next : next];
        bool zero_a = a.normal[0] == 0 && a.normal[1] == 0 && a.normal[2] == 0;
        bool zero_b = b.normal[0] == 0 && b.normal[1] == 0 && b.normal[2] == 0;
        bool zero_c = c.normal[0] == 0 && c.normal[1] == 0 && c.normal[2] == 0;
        if ((a.coplanar && b.coplanar && c.coplanar) || (zero_a && zero_b && zero_c)) continue;
        float v1[3], v2[3], spot[3];
        for (unsigned k = 0; k < 3; ++k) {
            v1[k] = __fsub_rn(edge.vertex[edge.index > 0 ? 0 : 1][k], geometry.center[k]);
            v2[k] = __fsub_rn(edge.vertex[edge.index > 0 ? 1 : 0][k], geometry.center[k]);
            spot[k] = __fsub_rn(point[k], geometry.center[k]);
        }
        float aa = direct_dot(v1, v1), bb = direct_dot(v2, v2), ab = direct_dot(v1, v2);
        float x = __fdiv_rn(__fsub_rn(__fmul_rn(bb, direct_dot(v1, spot)), __fmul_rn(ab, direct_dot(spot, v2))),
                             __fsub_rn(__fmul_rn(aa, bb), __fmul_rn(ab, ab)));
        float y = __fdiv_rn(__fsub_rn(direct_dot(spot, v2), __fmul_rn(x, ab)), bb);
        if (x >= 0 && y >= 0) {
            float n1[3], n2[3];
            for (unsigned k = 0; k < 3; ++k) { n1[k] = __fadd_rn(a.normal[k], b.normal[k]); n2[k] = __fadd_rn(a.normal[k], c.normal[k]); }
            if (n1[0] == 0 && n1[1] == 0 && n1[2] == 0) for (unsigned k = 0; k < 3; ++k) n1[k] = geometry.normal[k];
            if (n2[0] == 0 && n2[1] == 0 && n2[2] == 0) for (unsigned k = 0; k < 3; ++k) n2[k] = geometry.normal[k];
            qrad_normalize(n1); qrad_normalize(n2);
            double weight = __dadd_rn(__dadd_rn(1.0, -(double)x), -(double)y);
            for (unsigned k = 0; k < 3; ++k) {
                normal[k] = __double2float_rn(__dmul_rn((double)geometry.normal[k], weight));
                normal[k] = __fadd_rn(normal[k], __fmul_rn(n1[k], x)); normal[k] = __fadd_rn(normal[k], __fmul_rn(n2[k], y));
            }
            qrad_normalize(normal); return;
        }
    }
}
extern "C" __global__ void build_qrad_sample_queries(const LMQradGeometryFace *faces,
    const LMQradGeometryEdge *edges, const LMQradGeometryFaceResult *geometry,
    const LMQradGeometryEdgeResult *shared, const LMQradSampleGrid *grids,
    const LMQradSampleMapping *mappings, LMQradSampleConfig config,
    LMQradDirectGroup *groups, LMQradDirectSample *queries) {
    unsigned face = blockIdx.x; const auto &mapping = mappings[face];
    for (unsigned i = threadIdx.x; i < mapping.count; i += blockDim.x) {
        auto &group = groups[mapping.first + i];
        unsigned cursor = group.first;
        for (int t = config.extra ? -1 : 0; t <= (config.extra ? 1 : 0); ++t)
            for (int s = config.extra ? -1 : 0; s <= (config.extra ? 1 : 0); ++s) {
                int x = int(i % mapping.width) + s, y = int(i / mapping.width) + t;
                if (x < 0 || x >= mapping.width || y < 0 || y >= mapping.height) continue;
                LMQradDirectSample query{};
                query.face = face; query.leaf = group.membership;
                query.weight = config.extra ? (!s && !t ? 16 : !s || !t ? 9 : 5) : 1;
                for (unsigned c = 0; c < 3; ++c) {
                    float point = group.position[c];
                    if (config.extra) {
                        point = __fadd_rn(point, point);
                        point = __fadd_rn(point, groups[mapping.first + y * mapping.width + x].position[c]);
                        point = __double2float_rn(__dmul_rn((double)point, 1.0 / 3.0));
                    }
                    query.position[c] = point;
                }
                qrad_phong_normal(faces[face], edges, shared, geometry[face], grids[face].previous_edge,
                                   config.smoothing, query.position, query.normal);
                queries[cursor++] = query;
            }
        group.membership = -1;
    }
}
