// CUDA port of SDHLT's TraceMesh algorithms (original mesh tracer:
// Copyright (C) 2012 Uncle Mike, GPL-3.0-or-later).
__device__ bool studio_bounds_intersect(const float *a_min, const float *a_max,
                                       const float *b_min, const float *b_max) {
    for (unsigned c = 0; c < 3; ++c)
        if (a_min[c] > b_max[c] || a_max[c] < b_min[c]) return false;
    return true;
}
__device__ float studio_min(float a, float b) { return a < b ? a : b; }
__device__ float studio_max(float a, float b) { return a > b ? a : b; }
__device__ bool studio_box(const LMStudioFacet &facet, const float *start, const float *direction) {
    float inverse[3], a[3], b[3];
    for (unsigned c = 0; c < 3; ++c) {
        // The original fast mode divides direction by one and performs these
        // in-place cross products. Retain its actual arithmetic and aliasing.
        inverse[c] = __fdiv_rn(direction[c], 1.0f);
        a[c] = __fsub_rn(facet.mins[c], start[c]); b[c] = __fsub_rn(facet.maxs[c], start[c]);
    }
    for (unsigned c = 0; c < 3; ++c) {
        unsigned x = (c + 1) % 3, y = (c + 2) % 3;
        a[c] = __fsub_rn(__fmul_rn(a[x], inverse[y]), __fmul_rn(a[y], inverse[x]));
    }
    for (unsigned c = 0; c < 3; ++c) {
        unsigned x = (c + 1) % 3, y = (c + 2) % 3;
        b[c] = __fsub_rn(__fmul_rn(b[x], inverse[y]), __fmul_rn(b[y], inverse[x]));
    }
    float near = studio_max(studio_min(a[0], b[0]), studio_max(studio_min(a[1], b[1]), studio_min(a[2], b[2])));
    float far = studio_min(studio_max(a[0], b[0]), studio_min(studio_max(a[1], b[1]), studio_max(a[2], b[2])));
    return far >= 0.0f && far >= near;
}
__device__ bool studio_triangle(const LMStudioFacet &facet, const unsigned char *canvas,
    const float *start, const float *direction, float distance) {
    float tvec[3], pvec[3], qvec[3];
    native_cross(direction, facet.edge2, pvec);
    float determinant = direct_dot(facet.edge1, pvec);
    if (fabsf(determinant) < .25f) return false;
    float inverse = __fdiv_rn(1.0f, determinant);
    for (unsigned c = 0; c < 3; ++c) tvec[c] = __fsub_rn(start[c], facet.triangle[0][c]);
    float u = __fmul_rn(direct_dot(tvec, pvec), inverse);
    if (u < -.01f || u > __fadd_rn(1.0f, .01f)) return false;
    native_cross(tvec, facet.edge1, qvec);
    float v = __fmul_rn(direct_dot(direction, qvec), inverse);
    if (v < -.01f || __fadd_rn(u, v) > __fadd_rn(1.0f, .01f)) return false;
    float depth = __fmul_rn(direct_dot(facet.edge2, qvec), inverse);
    if (depth <= 1.5f || depth >= distance) return false;
    if (!facet.texture) return true;
    if (facet.texture == 2) return false;
    if (u < -.0001f || u > __fadd_rn(1.0f, .0001f) ||
        v < -.0001f || __fadd_rn(u, v) > __fadd_rn(1.0f, .0001f)) return false;
    float w = __fsub_rn(1.0f, __fadd_rn(u, v));
    float s = __fadd_rn(__fadd_rn(__fmul_rn(w, facet.triangle[0][3]), __fmul_rn(u, facet.triangle[1][3])),
                         __fmul_rn(v, facet.triangle[2][3]));
    float t = __fadd_rn(__fadd_rn(__fmul_rn(w, facet.triangle[0][4]), __fmul_rn(u, facet.triangle[1][4])),
                         __fmul_rn(v, facet.triangle[2][4]));
    s = __fsub_rn(s, floorf(s)); t = __fsub_rn(t, floorf(t));
    int x = (int)__fmul_rn(s, (float)facet.width), y = (int)__fmul_rn(t, (float)facet.height);
    if (x < 0) x = 0; if (y < 0) y = 0;
    if (x > (int)facet.width - 1) x = (int)facet.width - 1;
    if (y > (int)facet.height - 1) y = (int)facet.height - 1;
    return canvas[(unsigned long long)facet.canvas + (unsigned long long)(unsigned)y * facet.width + (unsigned)x] != 255;
}
__device__ bool studio_facet(const LMStudioFacet &facet, const LMStudioPlane *planes,
                             const float *start, const float *end) {
    if (!facet.count) return false;
    float enter = -1.0f, leave = 1.0f;
    bool outside = false;
    float a[3], b[3];
    for (unsigned c = 0; c < 3; ++c) { a[c] = __fadd_rn(start[c], 0.0f); b[c] = __fadd_rn(end[c], 0.0f); }
    for (unsigned i = 0; i < facet.count; ++i) {
        const auto &plane = planes[facet.first + i];
        float d1 = 0, d2 = 0;
        if (plane.type < 3) {
            d1 = __fsub_rn(a[plane.type], plane.distance); d2 = __fsub_rn(b[plane.type], plane.distance);
        } else if (plane.signbits < 8) {
            d1 = __fsub_rn(direct_dot(plane.normal, a), plane.distance);
            d2 = __fsub_rn(direct_dot(plane.normal, b), plane.distance);
        }
        if (d1 > 0) outside = true;
        if (d1 > 0 && d2 >= d1) return false;
        if (d1 <= 0 && d2 <= 0) continue;
        float reciprocal = __fdiv_rn(1.0f, __fsub_rn(d1, d2));
        float fraction = __fmul_rn(d1, reciprocal);
        if (reciprocal > 0) { if (fraction > enter) enter = fraction; }
        else if (reciprocal < 0) { if (fraction < leave) leave = fraction; }
    }
    if (!outside) return true;
    return __fsub_rn(enter, 1.0f / 32.0f) <= leave && enter > -1.0f && enter < 1.0f;
}
__device__ bool studio_test_facet(const LMStudioDeviceScene &scene, unsigned index, int mode,
    const float *mins, const float *maxs, const float *start, const float *end,
    const float *direction, float distance) {
    const auto &facet = scene.facets[index];
    if (!studio_bounds_intersect(mins, maxs, facet.mins, facet.maxs)) return false;
    if (mode == 0) return studio_box(facet, start, direction);
    if (mode == 1) return studio_triangle(facet, scene.canvas, start, direction, distance);
    if (mode == 2) return studio_facet(facet, scene.planes, start, end);
    return false;
}
__device__ bool native_studio_segment(const LMStudioDeviceScene &scene, const float *start,
                                      const float *end, unsigned *errors) {
    if (!scene.model_count) return false;
    float outer_min[3], outer_max[3], mins[3], maxs[3], direction[3];
    for (unsigned c = 0; c < 3; ++c) {
        outer_min[c] = __fsub_rn(__fadd_rn(end[c] > start[c] ? start[c] : end[c], 0.0f), 1.0f);
        outer_max[c] = __fadd_rn(__fadd_rn(end[c] > start[c] ? end[c] : start[c], 0.0f), 1.0f);
        mins[c] = 999999.0f; maxs[c] = -999999.0f;
        float a = __fadd_rn(start[c], 0.0f), b = __fadd_rn(end[c], 0.0f);
        if (a < mins[c]) mins[c] = a; if (a > maxs[c]) maxs[c] = a;
        if (b < mins[c]) mins[c] = b; if (b > maxs[c]) maxs[c] = b;
        mins[c] = __fsub_rn(mins[c], 1.0f); maxs[c] = __fadd_rn(maxs[c], 1.0f);
        direction[c] = __fsub_rn(end[c], start[c]);
    }
    float distance = native_normalize(direction);
    for (unsigned i = 0; i < scene.model_count; ++i) {
        const auto &model = scene.models[i];
        if (!studio_bounds_intersect(outer_min, outer_max, model.mins, model.maxs) ||
            !studio_bounds_intersect(mins, maxs, model.mins, model.maxs)) continue;
        int mode = scene.mode_override >= 0 ? scene.mode_override : model.mode;
        if (model.root < 0) {
            for (unsigned j = 0; j < model.count; ++j)
                if (studio_test_facet(scene, model.first + j, mode, mins, maxs, start, end, direction, distance)) return true;
            continue;
        }
        int stack[64]; unsigned pending = 1, visits = 0;
        stack[0] = model.root;
        while (pending) {
            int index = stack[--pending];
            if (index < 0 || (unsigned)index >= scene.node_count || ++visits > scene.node_count) {
                atomicOr(errors, 2048u); return true;
            }
            const auto &node = scene.nodes[index];
            for (unsigned j = 0; j < node.count; ++j)
                if (studio_test_facet(scene, scene.links[node.first + j], mode, mins, maxs, start, end, direction, distance)) return true;
            if (node.axis < 0) continue;
            if (pending + 2 > 64) { atomicOr(errors, 2048u); return true; }
            if (mins[node.axis] < node.distance) stack[pending++] = node.children[1];
            if (maxs[node.axis] > node.distance) stack[pending++] = node.children[0];
        }
    }
    return false;
}
