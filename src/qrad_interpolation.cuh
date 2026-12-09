struct QradTriangulation {
    unsigned point_count, edge_count, triangle_count, capacity;
    const float *normal, *origins;
    unsigned *points, *stack, *edge_lookup;
    LMQradTriEdge *edges;
    LMQradTriTriangle *triangles;
    unsigned *errors;
};
__device__ const float *qrad_tri_point(const QradTriangulation &t, unsigned point) {
    return t.origins + (unsigned long long)t.points[point] * 3;
}
__device__ unsigned qrad_edge_slot(const QradTriangulation &t, unsigned a, unsigned b) {
    unsigned mask = t.capacity * 16 - 1;
    unsigned slot = (a * 0x9e3779b1u ^ b * 0x85ebca6bu) & mask;
    while (t.edge_lookup[slot]) {
        const auto &edge = t.edges[t.edge_lookup[slot] - 1];
        if (edge.p0 == a && edge.p1 == b) break;
        slot = (slot + 1) & mask;
    }
    return slot;
}
__device__ unsigned qrad_find_edge(QradTriangulation &t, unsigned a, unsigned b) {
    unsigned slot = qrad_edge_slot(t, a, b);
    if (t.edge_lookup[slot]) return t.edge_lookup[slot] - 1;
    if (t.edge_count + 2 > t.capacity * 6) { atomicOr(t.errors, 1u); return ~0u; }
    const float *p0 = qrad_tri_point(t, a), *p1 = qrad_tri_point(t, b);
    float direction[3];
    for (unsigned c = 0; c < 3; ++c) direction[c] = __fsub_rn(p1[c], p0[c]);
    qrad_normalize(direction);
    LMQradTriEdge edge{};
    edge.p0 = a; edge.p1 = b; edge.triangle = -1;
    native_cross(direction, t.normal, edge.normal); edge.distance = direct_dot(p0, edge.normal);
    unsigned first = t.edge_count;
    t.edges[t.edge_count++] = edge;
    t.edge_lookup[slot] = first + 1;
    edge.p0 = b; edge.p1 = a; edge.distance = -edge.distance;
    for (unsigned c = 0; c < 3; ++c) edge.normal[c] = __fsub_rn(0.0f, edge.normal[c]);
    t.edges[t.edge_count++] = edge;
    t.edge_lookup[qrad_edge_slot(t, b, a)] = first + 2;
    return first;
}
__device__ bool qrad_build_triangles(QradTriangulation &t) {
    if (t.point_count < 2) return true;
    float nearest = 9999; unsigned a = ~0u, b = ~0u;
    for (unsigned i = 0; i < t.point_count; ++i)
        for (unsigned j = i + 1; j < t.point_count; ++j) {
            float delta[3]; const float *p0 = qrad_tri_point(t, i), *p1 = qrad_tri_point(t, j);
            for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(p1[c], p0[c]);
            float distance = native_length(delta);
            if (distance < nearest) { nearest = distance; a = i; b = j; }
        }
    if (a == ~0u) { atomicOr(t.errors, 2u); return false; }
    unsigned first = qrad_find_edge(t, a, b);
    unsigned pending = 0;
    t.stack[pending++] = first + 1; t.stack[pending++] = first;
    while (pending) {
        unsigned index = t.stack[--pending];
        if (index >= t.edge_count) { atomicOr(t.errors, 512u); return false; }
        const auto edge = t.edges[index];
        if (edge.triangle >= 0) continue;
        const float *p0 = qrad_tri_point(t, edge.p0), *p1 = qrad_tri_point(t, edge.p1);
        float best = 1.1f; unsigned selected = ~0u;
        for (unsigned i = 0; i < t.point_count; ++i) {
            const float *point = qrad_tri_point(t, i);
            if (__fsub_rn(direct_dot(point, edge.normal), edge.distance) < 0) continue;
            float a[3], b[3];
            for (unsigned c = 0; c < 3; ++c) { a[c] = __fsub_rn(p0[c], point[c]); b[c] = __fsub_rn(p1[c], point[c]); }
            if (!qrad_normalize(a) || !qrad_normalize(b)) continue;
            float angle = direct_dot(a, b);
            if (angle < best) { best = angle; selected = i; }
        }
        if (best >= 1) continue;
        if (selected == ~0u) { atomicOr(t.errors, 256u); return false; }
        if (t.triangle_count >= t.capacity * 2 || pending + 2 > t.capacity * 4) { atomicOr(t.errors, 4u); return false; }
        unsigned e1 = qrad_find_edge(t, edge.p1, selected), e2 = qrad_find_edge(t, selected, edge.p0);
        if (e1 == ~0u || e2 == ~0u) return false;
        unsigned triangle = t.triangle_count++;
        t.triangles[triangle] = {{index, e1, e2}};
        t.edges[index].triangle = t.edges[e1].triangle = t.edges[e2].triangle = (int)triangle;
        // Both reverse edges already exist, so deferring the second visit does
        // not change allocation order relative to QRAD's recursive traversal.
        t.stack[pending++] = e2 ^ 1u; t.stack[pending++] = e1 ^ 1u;
    }
    return true;
}
// Parallelize only the candidate searches. Lane zero still allocates edges,
// adds triangles and walks the stack in QRAD's original order. Equal rounded
// distances/angles select the first candidate from the serial traversal.
__device__ bool qrad_build_triangles_warp(QradTriangulation &t, unsigned lane) {
    float nearest = 9999; unsigned a = ~0u, b = ~0u;
    for (unsigned i = lane; i < t.point_count; i += 32)
        for (unsigned j = i + 1; j < t.point_count; ++j) {
            float delta[3]; const float *p0 = qrad_tri_point(t, i), *p1 = qrad_tri_point(t, j);
            for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(p1[c], p0[c]);
            float distance = native_length(delta);
            if (distance < nearest) { nearest = distance; a = i; b = j; }
        }
    for (unsigned step = 16; step; step >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, nearest, step);
        unsigned x = __shfl_down_sync(0xffffffffu, a, step), y = __shfl_down_sync(0xffffffffu, b, step);
        if (lane + step < 32 && (other < nearest ||
            (other == nearest && (x < a || (x == a && y < b))))) { nearest = other; a = x; b = y; }
    }
    a = __shfl_sync(0xffffffffu, a, 0); b = __shfl_sync(0xffffffffu, b, 0);
    if (a == ~0u) { if (!lane) atomicOr(t.errors, 2u); return false; }
    unsigned pending = 0;
    if (!lane) {
        unsigned first = qrad_find_edge(t, a, b);
        t.stack[pending++] = first + 1; t.stack[pending++] = first;
    }
    __syncwarp();
    pending = __shfl_sync(0xffffffffu, pending, 0);
    while (pending) {
        unsigned index = t.stack[--pending];
        if (index >= t.edge_count) { if (!lane) atomicOr(t.errors, 512u); return false; }
        const auto edge = t.edges[index];
        if (edge.triangle >= 0) continue;
        const float *p0 = qrad_tri_point(t, edge.p0), *p1 = qrad_tri_point(t, edge.p1);
        float best = 1.1f; unsigned selected = ~0u;
        for (unsigned i = lane; i < t.point_count; i += 32) {
            const float *point = qrad_tri_point(t, i);
            if (__fsub_rn(direct_dot(point, edge.normal), edge.distance) < 0) continue;
            float x[3], y[3];
            for (unsigned c = 0; c < 3; ++c) { x[c] = __fsub_rn(p0[c], point[c]); y[c] = __fsub_rn(p1[c], point[c]); }
            if (!qrad_normalize(x) || !qrad_normalize(y)) continue;
            float angle = direct_dot(x, y);
            if (angle < best) { best = angle; selected = i; }
        }
        for (unsigned step = 16; step; step >>= 1) {
            float other = __shfl_down_sync(0xffffffffu, best, step);
            unsigned candidate = __shfl_down_sync(0xffffffffu, selected, step);
            if (lane + step < 32 && (other < best || (other == best && candidate < selected))) {
                best = other; selected = candidate;
            }
        }
        best = __shfl_sync(0xffffffffu, best, 0); selected = __shfl_sync(0xffffffffu, selected, 0);
        if (best >= 1) continue;
        if (selected == ~0u) { if (!lane) atomicOr(t.errors, 256u); return false; }
        if (t.triangle_count >= t.capacity * 2 || pending + 2 > t.capacity * 4) {
            if (!lane) atomicOr(t.errors, 4u); return false;
        }
        unsigned failed = 0;
        if (!lane) {
            unsigned e1 = qrad_find_edge(t, edge.p1, selected), e2 = qrad_find_edge(t, selected, edge.p0);
            failed = e1 == ~0u || e2 == ~0u;
            if (!failed) {
                unsigned triangle = t.triangle_count++;
                t.triangles[triangle] = {{index, e1, e2}};
                t.edges[index].triangle = t.edges[e1].triangle = t.edges[e2].triangle = (int)triangle;
                t.stack[pending++] = e2 ^ 1u; t.stack[pending++] = e1 ^ 1u;
            }
        }
        __syncwarp();
        if (__shfl_sync(0xffffffffu, failed, 0)) return false;
        pending = __shfl_sync(0xffffffffu, pending, 0);
    }
    return true;
}
__device__ bool qrad_point_in_triangle(const QradTriangulation &t, unsigned triangle, const float *point) {
    for (unsigned i = 0; i < 3; ++i) {
        const auto &edge = t.edges[t.triangles[triangle].edges[i]];
        if (__fsub_rn(direct_dot(edge.normal, point), edge.distance) < 0) return false;
    }
    return true;
}
__device__ LMIndirectSample qrad_triangle_plan(const QradTriangulation &t, unsigned triangle, const float *point) {
    const auto &a = t.edges[t.triangles[triangle].edges[0]], &b = t.edges[t.triangles[triangle].edges[1]],
               &c = t.edges[t.triangles[triangle].edges[2]];
    LMIndirectSample plan{};
    plan.kind = 2; plan.patch[0] = t.points[a.p0]; plan.patch[1] = t.points[b.p0]; plan.patch[2] = t.points[c.p0];
    plan.x = __fsub_rn(direct_dot(point, a.normal), a.distance);
    plan.y = __fsub_rn(direct_dot(point, c.normal), c.distance);
    plan.y1 = __fsub_rn(direct_dot(qrad_tri_point(t, b.p0), c.normal), c.distance);
    plan.x2 = __fsub_rn(direct_dot(qrad_tri_point(t, c.p0), a.normal), a.distance);
    return plan;
}
__device__ LMIndirectSample qrad_sample_plan(const QradTriangulation &t, const float *point, int &last) {
    LMIndirectSample plan{};
    if (!t.point_count) return plan;
    if (t.point_count == 1) { plan.kind = 1; plan.patch[0] = t.points[0]; return plan; }
    if (last >= 0 && qrad_point_in_triangle(t, last, point)) return qrad_triangle_plan(t, last, point);
    for (unsigned i = 0; i < t.triangle_count; ++i) {
        if ((int)i == last || !qrad_point_in_triangle(t, i, point)) continue;
        last = (int)i; return qrad_triangle_plan(t, i, point);
    }
    for (unsigned i = 0; i < t.edge_count; ++i) {
        const auto &edge = t.edges[i];
        if (edge.triangle >= 0 || __fsub_rn(direct_dot(point, edge.normal), edge.distance) < 0) continue;
        const float *a = qrad_tri_point(t, edge.p0), *b = qrad_tri_point(t, edge.p1);
        float direction[3], delta[3];
        for (unsigned c = 0; c < 3; ++c) { direction[c] = __fsub_rn(b[c], a[c]); delta[c] = __fsub_rn(point[c], a[c]); }
        qrad_normalize(direction);
        float distance = direct_dot(delta, direction);
        if (distance < 0 || distance > 1) continue;
        plan.kind = 3; plan.patch[0] = t.points[edge.p0]; plan.patch[1] = t.points[edge.p1]; plan.x = distance;
        return plan;
    }
    float nearest = 99999;
    for (unsigned i = 0; i < t.point_count; ++i) {
        const float *source = qrad_tri_point(t, i); float delta[3];
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(point[c], source[c]);
        float distance = native_length(delta);
        if (distance < nearest) { nearest = distance; plan.kind = 1; plan.patch[0] = t.points[i]; }
    }
    if (!plan.kind) atomicOr(t.errors, 8u);
    return plan;
}
__device__ void qrad_collect_plan_points(QradTriangulation &t, unsigned face,
    const LMQradGeometryFace *faces, const LMQradGeometryEdge *face_edges,
    const LMQradGeometryEdgeResult *shared, const unsigned *roots, const unsigned *next,
    LMQradPlanConfig config) {
    for (unsigned group = 0; group <= faces[face].count; ++group) {
        unsigned owner = face;
        if (group) {
            int edge = face_edges[faces[face].first + group - 1].index;
            const auto &info = shared[edge < 0 ? -edge : edge];
            if (!info.coplanar && info.normal[0] == 0 && info.normal[1] == 0 && info.normal[2] == 0) continue;
            int neighbor = info.faces[edge > 0 ? 1 : 0];
            if (neighbor < 0 || (unsigned)neighbor >= config.faces) { *t.errors = 16u; return; }
            owner = (unsigned)neighbor;
        }
        unsigned visited = 0;
        for (unsigned patch = roots[owner]; patch != ~0u; patch = next[patch]) {
            if (patch >= config.patches) { *t.errors = 32u; return; }
            if (++visited > config.patches) { *t.errors = 64u; return; }
            if (t.point_count >= t.capacity) { *t.errors = 128u; return; }
            t.points[t.point_count++] = patch;
        }
    }
}
extern "C" __global__ void build_qrad_interpolation_plans(const LMQradGeometryFace *faces,
    const LMQradGeometryEdge *face_edges, const LMQradGeometryEdgeResult *shared,
    const unsigned *roots, const unsigned *next, const float *origins, const unsigned *offsets,
    const float *positions, LMQradPlanConfig config, unsigned first, unsigned count, unsigned capacity,
    unsigned *points, LMQradTriEdge *edges, LMQradTriTriangle *triangles, unsigned *stacks, unsigned *lookups,
    LMIndirectSample *plans, unsigned *errors) {
    unsigned slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (slot >= count) return;
    unsigned face = first + slot;
    if (!lane) errors[face] = 0;
    if (offsets[face] == offsets[face + 1]) return;
    __shared__ QradTriangulation work[4]; // four complete warps per block
    auto &t = work[threadIdx.x / 32];
    if (!lane) {
        t = {};
        t.normal = faces[face].normal; t.origins = origins; t.errors = errors + face;
        t.capacity = capacity;
        t.points = points + (unsigned long long)slot * capacity;
        t.edges = edges + (unsigned long long)slot * capacity * 6;
        t.triangles = triangles + (unsigned long long)slot * capacity * 2;
        t.stack = stacks + (unsigned long long)slot * capacity * 4;
        t.edge_lookup = lookups + (unsigned long long)slot * capacity * 16;
        qrad_collect_plan_points(t, face, faces, face_edges, shared, roots, next, config);
    }
    __syncwarp();
    if (errors[face]) return;
    // Capacities are powers of two; fewer than six edges per point keep this
    // table below half full. Lookup never changes edge allocation/traversal.
    for (unsigned i = lane; i < capacity * 16; i += 32) t.edge_lookup[i] = 0;
    __syncwarp();
    if (t.point_count <= 32) {
        if (!lane) qrad_build_triangles(t);
        __syncwarp();
        if (errors[face]) return;
    } else {
        if (!qrad_build_triangles_warp(t, lane)) return;
    }
    if (lane) return;
    int last = -1;
    for (unsigned i = offsets[face]; i < offsets[face + 1]; ++i)
        plans[i] = qrad_sample_plan(t, positions + (unsigned long long)i * 3, last);
}
