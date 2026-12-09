// QRAD's winding cleanup and depth-first subdivision, with each face processed
// independently. A prefix pass restores the original global patch numbering.
using QradPolygon = LMWinding128;
using QradSubdivision = LMQradSubdivision;
__device__ void qrad_geometry_error(LMQradGeometryError *errors, unsigned face, unsigned code, unsigned points) {
    atomicOr(&errors->flags, code);
    if (atomicCAS(&errors->face, ~0u, face) == ~0u) {
        errors->code = code;
        errors->points = points;
    }
}
__device__ float qrad_normalize(float *v) {
    double length = native_interp_length(v);
    if (length) for (unsigned c = 0; c < 3; ++c) v[c] = __double2float_rn(__ddiv_rn((double)v[c], length));
    return __double2float_rn(length);
}
__device__ void qrad_polygon_bounds(const QradPolygon &polygon, float *mins, float *maxs) {
    for (unsigned c = 0; c < 3; ++c) { mins[c] = 99999; maxs[c] = -99999; }
    for (unsigned i = 0; i < polygon.count; ++i) for (unsigned c = 0; c < 3; ++c) {
        float value = polygon.point[i][c];
        if (value < mins[c]) mins[c] = value;
        if (value > maxs[c]) maxs[c] = value;
    }
}
__device__ float qrad_polygon_area(const QradPolygon &polygon) {
    float total = 0;
    for (unsigned i = 2; i < polygon.count; ++i) {
        float a[3], b[3], cross[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(polygon.point[i - 1][c], polygon.point[0][c]);
            b[c] = __fsub_rn(polygon.point[i][c], polygon.point[0][c]);
        }
        native_cross(a, b, cross);
        total = __double2float_rn(__dadd_rn((double)total, __dmul_rn(.5, native_interp_length(cross))));
    }
    return total;
}
__device__ void qrad_polygon_center(const QradPolygon &polygon, float *center) {
    center[0] = center[1] = center[2] = 0;
    for (unsigned i = 0; i < polygon.count; ++i)
        for (unsigned c = 0; c < 3; ++c) center[c] = __fadd_rn(polygon.point[i][c], center[c]);
    float scale = __double2float_rn(__ddiv_rn(1.0, (double)polygon.count));
    for (unsigned c = 0; c < 3; ++c) center[c] = __fmul_rn(center[c], scale);
}
__device__ bool qrad_polygon_split(const QradPolygon &input, unsigned axis, float distance,
                                  QradPolygon &front, QradPolygon &back) {
    float distances[129], normal[3]{}; int sides[129]; unsigned counts[3]{};
    normal[axis] = 1;
    for (unsigned i = 0; i < input.count; ++i) {
        distances[i] = __fsub_rn(direct_dot(input.point[i], normal), distance);
        sides[i] = (double)distances[i] > .01 ? 0 : (double)distances[i] < -.01 ? 1 : 2;
        ++counts[sides[i]];
    }
    if (!counts[0] || !counts[1]) return false;
    distances[input.count] = distances[0]; sides[input.count] = sides[0]; front.count = back.count = 0;
    for (unsigned i = 0; i < input.count; ++i) {
        const auto *a = input.point[i], *b = input.point[(i + 1) % input.count];
        if (sides[i] == 2 || sides[i] == 0) {
            if (front.count == 128) return false;
            for (unsigned c = 0; c < 3; ++c) front.point[front.count][c] = a[c];
            ++front.count;
        }
        if (sides[i] == 2 || sides[i] == 1) {
            if (back.count == 128) return false;
            for (unsigned c = 0; c < 3; ++c) back.point[back.count][c] = a[c];
            ++back.count;
        }
        if (sides[i] == 2 || sides[i + 1] == 2 || sides[i] == sides[i + 1]) continue;
        if (front.count == 128 || back.count == 128) return false;
        float fraction = __fdiv_rn(distances[i], __fsub_rn(distances[i], distances[i + 1]));
        for (unsigned c = 0; c < 3; ++c) {
            float value = c == axis ? distance : __fadd_rn(a[c], __fmul_rn(fraction, __fsub_rn(b[c], a[c])));
            front.point[front.count][c] = back.point[back.count][c] = value;
        }
        ++front.count; ++back.count;
    }
    return front.count >= 2 && back.count >= 2;
}
__device__ __forceinline__ void qrad_geometry_face(const LMQradGeometryFace &face,
    const LMQradGeometryEdge *edges, unsigned id, LMQradGeometryConfig config, bool generate,
    LMQradGeometryFaceResult &meta, LMQradGeometryPatch *patches, float *vertices,
    QradSubdivision *stack, LMQradGeometryError *errors) {
    for (unsigned c = 0; c < 3; ++c) meta.normal[c] = face.side ? __fsub_rn(0.0f, face.normal[c]) : face.normal[c];
    meta.distance = face.side ? -face.distance : face.distance;
    if (!face.active || face.sky) { meta.patches = meta.points = 0; return; }
    if (face.count < 3 || face.count > 128) { qrad_geometry_error(errors, id, 1u, face.count); return; }
    QradSubdivision current;
    current.polygon.count = 0; current.id = 0; current.adjust = 0;
    float scale[2]{1, 1}, face_mins[3], face_maxs[3];
    meta.center[0] = meta.center[1] = meta.center[2] = 0;
    for (unsigned i = 0; i < face.count; ++i) {
        const auto &edge = edges[face.first + i];
        const auto &previous = edges[face.first + (i + face.count - 1) % face.count];
        const auto &next = edges[face.first + (i + 1) % face.count];
        const float *a = edge.vertex[edge.index < 0 ? 1 : 0];
        const float *b = next.vertex[next.index < 0 ? 1 : 0];
        const float *p = previous.vertex[previous.index < 0 ? 1 : 0];
        float v1[3], v2[3];
        for (unsigned c = 0; c < 3; ++c) {
            v1[c] = __fsub_rn(b[c], a[c]); v2[c] = __fsub_rn(a[c], p[c]);
            meta.center[c] = __fadd_rn(edge.vertex[edge.index > 0 ? 0 : 1][c], meta.center[c]);
            meta.center[c] = __fadd_rn(edge.vertex[edge.index > 0 ? 1 : 0][c], meta.center[c]);
        }
        qrad_normalize(v1); qrad_normalize(v2);
        if ((double)direct_dot(v1, v2) < 1.0 - .01) {
            for (unsigned c = 0; c < 3; ++c)
                current.polygon.point[current.polygon.count][c] = __fadd_rn(a[c], face.offset[c]);
            ++current.polygon.count;
        }
    }
    // QRAD keeps zero-area, two-point windings after RemoveColinearPoints.
    // Stock maps contain narrow triangles that collapse this way. Retain their
    // patches and ClipWinding subdivision exactly as the CPU compiler does.
    if (current.polygon.count < 2) { qrad_geometry_error(errors, id, 32u, current.polygon.count); return; }
    double reciprocal = __ddiv_rn(1.0, (double)(face.count * 2));
    for (unsigned c = 0; c < 3; ++c) meta.center[c] = __double2float_rn(__dmul_rn((double)meta.center[c], reciprocal));
    if (config.texscale) for (unsigned t = 0; t < 2; ++t) {
        scale[t] = 0;
        for (unsigned c = 0; c < 3; ++c) scale[t] = __fadd_rn(scale[t], __fmul_rn(face.texture[t][c], face.texture[t][c]));
        scale[t] = __double2float_rn(__dsqrt_rn((double)scale[t]));
    }
    int divisor = (int)__fdiv_rn(__fadd_rn(scale[0], scale[1]), 2.0f);
    current.chop = __fdiv_rn(config.maxchop, (float)divisor);
    if (face.emission[0] != 0 || face.emission[1] != 0 || face.emission[2] != 0)
        current.chop = config.extra ? __fdiv_rn(config.minchop, 2.0f) : config.minchop;
    qrad_polygon_bounds(current.polygon, face_mins, face_maxs);
    meta.area = qrad_polygon_area(current.polygon);
    unsigned pending = 0, created = 1, points = 0, previous_patch = ~0u;
    for (;;) {
        float mins[3], maxs[3], size[3];
        qrad_polygon_bounds(current.polygon, mins, maxs);
        for (unsigned c = 0; c < 3; ++c) size[c] = __fsub_rn(maxs[c], mins[c]);
        if (current.adjust && size[0] < current.chop && size[1] < current.chop && size[2] < current.chop)
            for (unsigned c = 0; c < 3; ++c)
                if ((face_maxs[c] == maxs[c] || face_mins[c] == mins[c]) && size[c] > config.minchop) {
                    float half = __fdiv_rn(current.chop, 2.0f);
                    current.chop = config.minchop > half ? config.minchop : half;
                    break;
                }
        unsigned axis = 0; float widest = -1; bool split = false;
        for (unsigned c = 0; c < 3; ++c) {
            if (size[c] > widest) { axis = c; widest = size[c]; }
            if (size[c] > current.chop || ((face_maxs[c] == maxs[c] || face_mins[c] == mins[c]) && size[c] > config.minchop)) split = true;
        }
        if (split) {
            if (created >= 65536 || pending >= 64) { qrad_geometry_error(errors, id, 2u, current.polygon.count); return; }
            QradPolygon front, back;
            float middle = __fmul_rn(__fadd_rn(mins[axis], maxs[axis]), .5f);
            if (!qrad_polygon_split(current.polygon, axis, middle, front, back)) {
                qrad_geometry_error(errors, id, 4u, current.polygon.count); return;
            }
            auto &saved = stack[pending++];
            saved.polygon = back; saved.id = created++; saved.chop = current.chop; saved.adjust = 1;
            current.polygon = front; current.adjust = 1;
            continue;
        }
        if (generate) {
            unsigned index = current.id ? meta.extra + current.id - 1 : meta.root;
            LMQradGeometryPatch out{};
            out.face = id; out.next = ~0u; out.first = meta.vertices + points; out.count = current.polygon.count;
            out.chop = current.chop; out.area = qrad_polygon_area(current.polygon);
            qrad_polygon_center(current.polygon, out.origin);
            for (unsigned c = 0; c < 3; ++c) {
                out.mins[c] = mins[c]; out.maxs[c] = maxs[c]; out.face_mins[c] = face_mins[c]; out.face_maxs[c] = face_maxs[c];
                out.normal[c] = meta.normal[c]; out.origin[c] = __fadd_rn(out.origin[c], meta.normal[c]);
            }
            if (!current.id) { out.scale[0] = scale[0]; out.scale[1] = scale[1]; }
            patches[index] = out;
            if (previous_patch != ~0u) patches[previous_patch].next = index;
            previous_patch = index;
            for (unsigned i = 0; i < current.polygon.count; ++i)
                for (unsigned c = 0; c < 3; ++c) vertices[(unsigned long long)(out.first + i) * 3 + c] = current.polygon.point[i][c];
        }
        points += current.polygon.count;
        if (!pending) break;
        current = stack[--pending];
    }
    if (generate && (created != meta.patches || points != meta.points)) {
        qrad_geometry_error(errors, id, 8u, current.polygon.count); return;
    }
    meta.patches = created; meta.points = points;
}
extern "C" __global__ void build_qrad_patch_geometry(const LMQradGeometryFace *faces,
    const LMQradGeometryEdge *edges, LMQradGeometryConfig config, unsigned first, unsigned count,
    unsigned generate, LMQradGeometryFaceResult *metadata, LMQradGeometryPatch *patches, float *vertices,
    QradSubdivision *stacks, LMQradGeometryError *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned face = first + i;
    qrad_geometry_face(faces[face], edges, face, config, generate != 0, metadata[face], patches, vertices,
                       stacks + (unsigned long long)i * 64, errors);
}
extern "C" __global__ void prefix_qrad_patch_geometry(const unsigned *order, LMQradGeometryConfig config,
    LMQradGeometryFaceResult *metadata, LMQradGeometryTotals *totals, LMQradGeometryError *errors) {
    if (blockIdx.x || threadIdx.x) return;
    LMQradGeometryTotals result{};
    for (unsigned i = 0; i < config.order; ++i) {
        auto &face = metadata[order[i]];
        face.root = face.patches ? result.roots++ : ~0u;
    }
    result.patches = result.roots;
    for (unsigned i = 0; i < config.order; ++i) {
        auto &face = metadata[order[i]];
        if (!face.patches) continue;
        face.extra = result.patches; result.patches += face.patches - 1;
        face.vertices = result.vertices; result.vertices += face.points;
        result.area = __fadd_rn(result.area, face.area);
        if (result.patches > 65536) {
            qrad_geometry_error(errors, order[i], 16u, result.patches); return;
        }
        if (result.vertices > (1u << 24)) {
            qrad_geometry_error(errors, order[i], 64u, result.vertices); return;
        }
    }
    *totals = result;
}
extern "C" __global__ void pair_qrad_edges(const LMQradGeometryFace *faces,
    const LMQradGeometryFaceResult *metadata, const unsigned *offsets, const unsigned *occurrences,
    LMQradGeometryConfig config, LMQradGeometryEdgeResult *output) {
    unsigned edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= config.edge_ids) return;
    LMQradGeometryEdgeResult result{};
    result.faces[0] = result.faces[1] = -1;
    for (unsigned i = offsets[edge]; i < offsets[edge + 1]; ++i) {
        unsigned occurrence = occurrences[i], side = occurrence & 1, face = occurrence >> 1;
        result.faces[side] = (int)face;
        if (result.faces[0] < 0 || result.faces[1] < 0) continue;
        const auto &a = faces[result.faces[0]], &b = faces[result.faces[1]];
        if (a.plane == b.plane) result.coplanar = 1;
        else if (config.smoothing > 0) {
            const float *n1 = metadata[result.faces[0]].normal, *n2 = metadata[result.faces[1]].normal;
            if ((double)direct_dot(n1, n2) >= (double)config.smoothing) {
                for (unsigned c = 0; c < 3; ++c) result.normal[c] = __fadd_rn(n1[c], n2[c]);
                qrad_normalize(result.normal);
            }
        }
    }
    output[edge] = result;
}
