// Legacy face sampling, retaining texture-vector rounding and nudge ordering.
namespace zhlt_samples {
__device__ void position(const LMZhltSampleFace &face, const LMZhltSampleMapping &mapping,
                        float s, float t, float *out) {
    for (unsigned c = 0; c < 3; ++c) {
        out[c] = __fadd_rn(__fadd_rn(mapping.origin[c], __fmul_rn(mapping.vectors[0][c], s)),
                          __fmul_rn(mapping.vectors[1][c], t));
        out[c] = __fadd_rn(out[c], face.offset[c]);
    }
}
__device__ int hunt(const zhlt_geometry::World &world, const LMZhltSampleFace &face,
                   float *point, unsigned *errors, unsigned size = 11, float spacing = .1f) {
    return zhlt_geometry::hunt_leaf(world, point, face.normal, face.distance, face.offset, .5f, errors, size, spacing);
}
__device__ bool usable(const zhlt_geometry::World &world, int leaf) {
    return leaf > 0 && world.contents[leaf] != -2 && world.contents[leaf] != -6;
}
__device__ int midpoint(const zhlt_geometry::World &world, const LMZhltSampleFace &face,
                       const LMZhltSampleMapping &mapping, float *out, unsigned *errors) {
    int width = mapping.size[0] + 1, height = mapping.size[1] + 1;
    float start_s = __fmul_rn((float)mapping.mins[0], 16.0f);
    float start_t = __fmul_rn((float)mapping.mins[1], 16.0f);
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        unsigned count = 0; int last = -1; float sum[3]{};
        for (int t = 0; t < height; ++t) for (int s = 0; s < width; ++s) {
            float u = __fadd_rn(start_s, (float)(s * 16)), v = __fadd_rn(start_t, (float)(t * 16));
            position(face, mapping, u, v, out);
            int leaf = attempt ? hunt(world, face, out, errors) : zhlt_geometry::leaf(world, out, errors);
            // The source's second pass compares a possibly-null hunt result
            // with leaf zero. Failed hunts (-1) are therefore included.
            if (attempt ? leaf != 0 : usable(world, leaf)) {
                last = leaf; ++count;
                for (unsigned c = 0; c < 3; ++c) sum[c] = __fadd_rn(sum[c], out[c]);
            }
        }
        if (count > 1) {
            float scale = __double2float_rn(__ddiv_rn(1.0, (double)count));
            for (unsigned c = 0; c < 3; ++c) out[c] = __fmul_rn(sum[c], scale);
            int leaf = hunt(world, face, out, errors);
            if (leaf >= 0) return leaf;
        } else if (count == 1) {
            for (unsigned c = 0; c < 3; ++c) out[c] = sum[c];
            return last;
        }
    }
    position(face, mapping, mapping.middle[0], mapping.middle[1], out);
    int leaf = zhlt_geometry::leaf(world, out, errors);
    if (usable(world, leaf)) return leaf;
    return hunt(world, face, out, errors);
}
__device__ bool nudge(const zhlt_geometry::World &world, const LMZhltSampleFace &face,
                     const LMZhltSampleMapping &mapping, float &s, float &t, float delta,
                     float *out, unsigned *errors) {
    float half_width = __double2float_rn(__ddiv_rn((double)mapping.size[0], 2.0));
    float half_height = __double2float_rn(__ddiv_rn((double)mapping.size[1], 2.0));
    float next_s = s > half_width ? __fsub_rn(s, delta) : __fadd_rn(s, delta);
    position(face, mapping, next_s, t, out);
    if (hunt(world, face, out, errors) >= 0) { s = next_s; return true; }
    float next_t = t > half_height ? __fsub_rn(t, delta) : __fadd_rn(t, delta);
    position(face, mapping, s, next_t, out);
    if (hunt(world, face, out, errors) >= 0) { t = next_t; return true; }
    return false;
}
__device__ void phong(const LMZhltSampleFace &face, const LMQradGeometryEdge *edges,
                     const LMZhltGeometryEdgeResult *shared, float smoothing, const float *point, float *normal) {
    for (unsigned c = 0; c < 3; ++c) normal[c] = face.normal[c];
    if (!(smoothing > 0)) return;
    for (unsigned i = 0; i < face.count; ++i) {
        const auto &edge = edges[face.first + i];
        int before = edges[face.first + (i ? i - 1 : face.count - 1)].index;
        int after = edges[face.first + (i + 1 == face.count ? 0 : i + 1)].index;
        const auto &current = shared[edge.index < 0 ? -edge.index : edge.index];
        const auto &previous = shared[before < 0 ? -before : before];
        const auto &next = shared[after < 0 ? -after : after];
        if ((current.coplanar && previous.coplanar && next.coplanar) ||
            (zhlt_geometry::zero(current.normal) && zhlt_geometry::zero(previous.normal) && zhlt_geometry::zero(next.normal))) continue;
        float a[3], b[3], spot[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(__fadd_rn(edge.vertex[edge.index > 0 ? 0 : 1][c], face.offset[c]), face.center[c]);
            b[c] = __fsub_rn(__fadd_rn(edge.vertex[edge.index > 0 ? 1 : 0][c], face.offset[c]), face.center[c]);
            spot[c] = __fsub_rn(point[c], face.center[c]);
        }
        float aa = direct_dot(a, a), bb = direct_dot(b, b), ab = direct_dot(a, b);
        float x = __fdiv_rn(__fsub_rn(__fmul_rn(bb, direct_dot(a, spot)), __fmul_rn(ab, direct_dot(spot, b))),
                            __fsub_rn(__fmul_rn(aa, bb), __fmul_rn(ab, ab)));
        float y = __fdiv_rn(__fsub_rn(direct_dot(spot, b), __fmul_rn(x, ab)), bb);
        if (!(x >= 0 && y >= 0)) continue;
        float n1[3], n2[3];
        for (unsigned c = 0; c < 3; ++c) {
            n1[c] = __fadd_rn(current.normal[c], previous.normal[c]);
            n2[c] = __fadd_rn(current.normal[c], next.normal[c]);
        }
        if (zhlt_geometry::zero(n1)) for (unsigned c = 0; c < 3; ++c) n1[c] = face.normal[c];
        if (zhlt_geometry::zero(n2)) for (unsigned c = 0; c < 3; ++c) n2[c] = face.normal[c];
        native_normalize(n1); native_normalize(n2);
        double middle = __dadd_rn(__dadd_rn(1.0, -(double)x), -(double)y);
        for (unsigned c = 0; c < 3; ++c) {
            normal[c] = __double2float_rn(__dmul_rn((double)face.normal[c], middle));
            normal[c] = __fadd_rn(normal[c], __fmul_rn(n1[c], x));
            normal[c] = __fadd_rn(normal[c], __fmul_rn(n2[c], y));
        }
        native_normalize(normal); break;
    }
}
} // namespace zhlt_samples

extern "C" __global__ void prepare_zhlt_sample_mappings(const LMZhltSampleFace *faces,
    const LMQradGeometryEdge *edges, LMZhltSampleConfig config, LMZhltSampleMapping *mappings, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.faces) return;
    const auto &face = faces[i]; LMZhltSampleMapping out{};
    if (face.special) { mappings[i] = out; return; }
    float normal[3]; native_cross(face.texture[1], face.texture[0], normal); native_normalize(normal);
    float scale = direct_dot(normal, face.normal);
    if (!scale) { atomicOr(errors, 1u); return; }
    if (scale < 0) {
        scale = -scale;
        for (unsigned c = 0; c < 3; ++c) normal[c] = __fsub_rn(0.0f, normal[c]);
    }
    scale = __double2float_rn(__ddiv_rn(1.0, (double)scale));
    for (unsigned t = 0; t < 2; ++t) {
        float length = __double2float_rn(native_interp_length(face.texture[t]));
        float distance = __fmul_rn(direct_dot(face.texture[t], face.normal), scale);
        float reciprocal = __fdiv_rn(1.0f, length), squared = __fmul_rn(reciprocal, reciprocal);
        for (unsigned c = 0; c < 3; ++c)
            out.vectors[t][c] = __fmul_rn(__fadd_rn(face.texture[t][c], __fmul_rn(-distance, normal[c])), squared);
        out.exact_mins[t] = 999999; out.exact_maxs[t] = -99999;
    }
    for (unsigned c = 0; c < 3; ++c)
        out.origin[c] = __fsub_rn(__fmul_rn(-face.texture[0][3], out.vectors[0][c]), __fmul_rn(face.texture[1][3], out.vectors[1][c]));
    float distance = __double2float_rn(__dadd_rn((double)__fsub_rn(direct_dot(out.origin, face.normal), face.distance), -.5));
    distance = __fmul_rn(distance, scale);
    for (unsigned c = 0; c < 3; ++c) out.origin[c] = __fadd_rn(out.origin[c], __fmul_rn(-distance, normal[c]));
    for (unsigned j = 0; j < face.count; ++j) {
        const auto &edge = edges[face.first + j];
        const float *point = edge.vertex[edge.index < 0 ? 1 : 0];
        for (unsigned t = 0; t < 2; ++t) {
            float value = __fadd_rn(direct_dot(point, face.texture[t]), face.texture[t][3]);
            if (value < out.exact_mins[t]) out.exact_mins[t] = value;
            if (value > out.exact_maxs[t]) out.exact_maxs[t] = value;
        }
    }
    for (unsigned t = 0; t < 2; ++t) {
        out.middle[t] = __fdiv_rn(__fadd_rn(out.exact_maxs[t], out.exact_mins[t]), 2.0f);
        out.mins[t] = face.original_grid ? face.mins[t] : __double2int_rd(__ddiv_rn((double)out.exact_mins[t], 16.0));
        out.size[t] = face.original_grid ? face.size[t] : __double2int_ru(__ddiv_rn((double)out.exact_maxs[t], 16.0)) - out.mins[t];
        if (out.size[t] < 0 || out.size[t] > 16) { atomicOr(errors, 2u); return; }
    }
    out.count = (out.size[0] + 1) * (out.size[1] + 1);
    out.queries = config.extra ? out.count * 9 : out.count;
    mappings[i] = out;
}

extern "C" __global__ void prefix_zhlt_sample_mappings(LMZhltSampleMapping *mappings,
    unsigned count, unsigned *totals, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned points = 0, queries = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto &mapping = mappings[i]; mapping.first = points; mapping.query_first = queries;
        if (mapping.count > (1u << 24) - points || mapping.queries > (1u << 28) - queries) {
            atomicOr(errors, 4u); return;
        }
        points += mapping.count; queries += mapping.queries;
    }
    totals[0] = points; totals[1] = queries;
}
extern "C" __global__ void prepare_zhlt_sample_centers(const LMZhltSampleFace *faces,
    const LMZhltSampleMapping *mappings, const LMTraceNode *bsp, const int *contents,
    LMZhltSampleConfig config, LMZhltSampleCenter *centers, unsigned *owners, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= config.faces || !mappings[id].count) return;
    const auto &mapping = mappings[id];
    zhlt_geometry::World world{bsp, contents, config.nodes, config.leaves};
    centers[id].leaf = zhlt_samples::midpoint(world, faces[id], mapping, centers[id].point, errors);
    for (unsigned i = 0; i < mapping.count; ++i) owners[mapping.first + i] = id;
}
extern "C" __global__ void place_zhlt_sample_points(const LMZhltSampleFace *faces,
    const LMZhltSampleMapping *mappings, const LMTraceNode *bsp, const int *contents,
    const LMTraceNode *trace, const LMZhltOpaqueFace *opaque, const float *opaque_vertices,
    LMZhltSampleConfig config, const LMZhltSampleCenter *centers, unsigned count,
    float *points, unsigned *owners, unsigned *leaves, unsigned *flags, unsigned *errors) {
    unsigned point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index >= count) return;
    unsigned id = owners[point_index];
    const auto &face = faces[id]; const auto &mapping = mappings[id];
    if (!mapping.count) return;
    zhlt_geometry::World world{bsp, contents, config.nodes, config.leaves};
    float middle[3]; int middle_leaf = centers[id].leaf;
    for (unsigned c = 0; c < 3; ++c) middle[c] = centers[id].point[c];
    unsigned width = mapping.size[0] + 1, height = mapping.size[1] + 1;
    unsigned divisor = width > height ? width : height;
    if (divisor < 4) divisor = 4;
    // Each thread performs the original two passes for one point. Retain the
    // first pass's continue branches and the local midpoint used for tracing.
    for (unsigned i = point_index - mapping.first; i < point_index - mapping.first + 1; ++i) {
        unsigned at = mapping.first + i; float *point = points + size_t(at) * 3;
        owners[at] = id; flags[at] = 0;
        float s = __double2float_rn(__dadd_rn((double)(mapping.mins[0] * 16), (double)((i % width) * 16)));
        float t = __double2float_rn(__dadd_rn((double)(mapping.mins[1] * 16), (double)((i / width) * 16)));
        float original_s = s, original_t = t;
        zhlt_samples::position(face, mapping, s, t, point);
        if (zhlt_samples::hunt(world, face, point, errors) < 0) {
            bool moved = false;
            const float deltas[4]{float(16.0 / 3.0), float(-16.0 / 3.0), float(16.0 * (2.0 / 3.0)), float(-16.0 * (2.0 / 3.0))};
            for (float delta : deltas)
                if (zhlt_samples::nudge(world, face, mapping, s, t, delta, point, errors)) { moved = true; break; }
            if (moved) flags[at] = 5;
            else if (face.lightmode & 1u) {
                zhlt_samples::position(face, mapping, s, t, point);
                if (zhlt_samples::nudge(world, face, mapping, s, t, 16.0f, point, errors) ||
                    zhlt_samples::nudge(world, face, mapping, s, t, -16.0f, point, errors)) flags[at] = 6;
                else zhlt_samples::position(face, mapping, original_s, original_t, point);
                continue;
            }
        }
        if (!(face.lightmode & 1u)) {
            float step_s = __fdiv_rn(__fsub_rn(mapping.middle[0], s), (float)divisor);
            float step_t = __fdiv_rn(__fsub_rn(mapping.middle[1], t), (float)divisor);
            bool success = false;
            for (unsigned attempt = 0; attempt < divisor + 1; ++attempt) {
                if (middle_leaf >= 0) {
                    zhlt_samples::position(face, mapping, s, t, point);
                    if (zhlt_samples::hunt(world, face, point, errors) >= 0) {
                        int visible = trace_visibility(trace, config.nodes, middle, point);
                        if (visible == 2) { atomicOr(errors, 8u); return; }
                        if (visible) {
                            int blocked = -1; float transparency[3];
                            if (face.lightmode & 4u)
                                blocked = zhlt_opaque_segment(opaque, config.opaque_faces, opaque_vertices, middle, point, transparency);
                            if (blocked < 0 || blocked == (int)id) {
                                flags[at] = attempt ? 4 : 3; success = true; break;
                            }
                        }
                    }
                } else if (zhlt_samples::usable(world, zhlt_geometry::leaf(world, point, errors))) {
                    flags[at] = 3; success = true; break;
                }
                s = __fadd_rn(s, step_s); t = __fadd_rn(t, step_t);
            }
            if (!success) {
                zhlt_samples::position(face, mapping, original_s, original_t, point); flags[at] = 0;
            }
        }
    }
    for (unsigned i = point_index - mapping.first; i < point_index - mapping.first + 1; ++i) {
        unsigned at = mapping.first + i; float *point = points + size_t(at) * 3;
        if (!flags[at] && (zhlt_samples::hunt(world, face, point, errors) >= 0 ||
                          zhlt_samples::hunt(world, face, point, errors, 101, .5f) >= 0)) flags[at] = 1;
        leaves[at] = zhlt_geometry::leaf(world, point, errors);
    }
    // The source's last neighbor pass checks the CURRENT dark flag >= 3
    // inside a flag == 0 branch, so it never changes a sample position.
}
extern "C" __global__ void prepare_zhlt_sample_queries(const LMZhltSampleFace *faces,
    const LMZhltSampleMapping *mappings, const LMQradGeometryEdge *edges, const LMZhltGeometryEdgeResult *shared,
    const float *points, const unsigned *owners, const unsigned *leaves, LMZhltSampleConfig config,
    unsigned first, unsigned count, LMZhltSampleQuery *queries) {
    unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= count) return;
    unsigned index = first + task, point = config.extra ? index / 9 : index;
    unsigned id = owners[point]; const auto &face = faces[id]; const auto &mapping = mappings[id];
    LMZhltSampleQuery out{}; out.point = point; out.neighbor = point; out.leaf = leaves[point];
    const float *base = points + size_t(point) * 3;
    if (config.extra) {
        int width = mapping.size[0] + 1, height = mapping.size[1] + 1;
        int x = int((point - mapping.first) % width) + int(index % 3) - 1;
        int y = int((point - mapping.first) / width) + int((index % 9) / 3) - 1;
        if (x < 0 || y < 0 || x >= width || y >= height) { queries[task] = out; return; }
        out.neighbor = mapping.first + unsigned(y * width + x);
        const float *other = points + size_t(out.neighbor) * 3;
        for (unsigned c = 0; c < 3; ++c)
            out.position[c] = __double2float_rn(__dmul_rn((double)__fadd_rn(__fadd_rn(base[c], base[c]), other[c]), 1.0 / 3.0));
        const unsigned weights[9]{5, 9, 5, 9, 16, 9, 5, 9, 5}; out.weight = weights[index % 9];
    } else {
        for (unsigned c = 0; c < 3; ++c) out.position[c] = base[c];
        out.weight = 1;
    }
    zhlt_samples::phong(face, edges, shared, config.smoothing, out.position, out.normal);
    queries[task] = out;
}
