__device__ void native_phong_normal(const LMNativeSmoothFace *faces, const LMNativeSmoothEdge *edges,
                                    unsigned surface, const float *position, float *normal) {
    const auto &face = faces[surface];
    for (unsigned c = 0; c < 3; ++c) normal[c] = face.normal[c];
    float spot[3];
    for (unsigned c = 0; c < 3; ++c) spot[c] = __fsub_rn(position[c], face.center[c]);
    for (unsigned i = 0; i < face.count; ++i) {
        const auto &edge = edges[face.first + i];
        const auto &previous = edges[face.first + (i + face.count - 1) % face.count];
        const auto &next = edges[face.first + (i + 1) % face.count];
        if ((!edge.smooth || edge.coplanar) && (!previous.smooth || previous.coplanar) && (!next.smooth || next.coplanar)) continue;
        float p1[3], p2[3], middle[3];
        for (unsigned c = 0; c < 3; ++c) {
            p1[c] = __fadd_rn(edge.start[c], face.offset[c]); p2[c] = __fadd_rn(edge.end[c], face.offset[c]);
            middle[c] = __double2float_rn(__dmul_rn((double)__fadd_rn(p1[c], p2[c]), .5));
        }
        for (unsigned half = 0; half < 2; ++half) {
            float a[3], b[3];
            for (unsigned c = 0; c < 3; ++c) {
                a[c] = __fsub_rn(half ? p2[c] : p1[c], face.center[c]);
                b[c] = __fsub_rn(middle[c], face.center[c]);
            }
            float aa = direct_dot(a, a), bb = direct_dot(b, b), ab = direct_dot(a, b);
            float x = __fdiv_rn(__fsub_rn(__fmul_rn(bb, direct_dot(a, spot)), __fmul_rn(ab, direct_dot(spot, b))),
                                 __fsub_rn(__fmul_rn(aa, bb), __fmul_rn(ab, ab)));
            float y = __fdiv_rn(__fsub_rn(direct_dot(spot, b), __fmul_rn(x, ab)), bb);
            if ((double)x >= -.01 && (double)y >= -.01) {
                const float *n1 = edge.smooth ? edge.vertex_normal[half] :
                    !half && previous.smooth ? previous.vertex_normal[1] :
                    half && next.smooth ? next.vertex_normal[0] : face.normal;
                const float *n2 = edge.smooth ? edge.normal : face.normal;
                double center_weight = __dadd_rn(__dadd_rn(1.0, -(double)x), -(double)y);
                for (unsigned c = 0; c < 3; ++c) {
                    normal[c] = __double2float_rn(__dmul_rn((double)face.normal[c], center_weight));
                    normal[c] = __fadd_rn(normal[c], __fmul_rn(n1[c], x));
                    normal[c] = __fadd_rn(normal[c], __fmul_rn(n2[c], y));
                }
                native_normalize(normal);
                // The original breaks the half-edge loop, then continues with
                // later edges; this matters at overlapping sector boundaries.
                break;
            }
        }
    }
}
__device__ double native_interp_length(const float *v) {
    return __dsqrt_rn(__dadd_rn(__dadd_rn((double)__fmul_rn(v[0], v[0]), (double)__fmul_rn(v[1], v[1])),
                                (double)__fmul_rn(v[2], v[2])));
}
__device__ native_interp::localtriangulation_t native_interp_view(const LMNativeInterpDeviceScene &scene,
                                                                 const LMNativeInterpLocal &local) {
    native_interp::localtriangulation_t result;
    for (unsigned c = 0; c < 3; ++c) result.normal[c] = local.normal[c];
    result.patchnum = local.patchnum;
    result.sortedwedges = {scene.wedges + local.wedges, local.wedge_count};
    result.sortedhullpoints = {scene.hulls + local.hulls, local.hull_count};
    return result;
}
__device__ bool native_adapted_spot(const LMNativeInterpDeviceScene &scene, const LMNativeInterpLocal &local,
    const LMNativeLightmapSample &sample, const float *phong, float *spot) {
    bool neighbor = false;
    for (unsigned i = 0; i < local.neighbor_count; ++i)
        if (scene.neighbors[local.neighbors + i] == (unsigned)sample.surface) { neighbor = true; break; }
    if (!neighbor) return false;
    float surface[3], middle[3], delta[3];
    for (unsigned c = 0; c < 3; ++c) surface[c] = __fsub_rn(sample.position[c], local.center[c]);
    float dot = direct_dot(surface, local.normal);
    for (unsigned c = 0; c < 3; ++c) spot[c] = __fadd_rn(surface[c], __fmul_rn(-dot, local.normal[c]));
    dot = direct_dot(spot, phong);
    float fraction = (double)fabsf(dot) > .04 ? __fdiv_rn(direct_dot(surface, phong), dot) : 0;
    fraction = fmaxf(0, fminf(1, fraction));
    for (unsigned c = 0; c < 3; ++c) {
        middle[c] = __fmul_rn(spot[c], fraction); delta[c] = __fsub_rn(surface[c], middle[c]);
    }
    float distance = __double2float_rn(native_interp_length(spot));
    float unfolded = __double2float_rn(__dadd_rn(native_interp_length(middle), native_interp_length(delta)));
    if ((double)distance > .04 && (double)fabsf(__fsub_rn(unfolded, distance)) > .04) {
        float scale = __fdiv_rn(unfolded, distance);
        for (unsigned c = 0; c < 3; ++c) spot[c] = __fmul_rn(spot[c], scale);
    }
    return true;
}
__device__ float native_outside_weight(const LMNativeInterpDeviceScene &scene, int patch, float weight) {
    return scene.patches[patch].flags == 1 ? __double2float_rn(__dmul_rn((double)weight, .01)) : weight;
}
__device__ void native_interp_add(const LMNativeInterpDeviceScene &scene, int patch, int style,
                                 float weight, float total, float *out) {
    const auto &source = scene.patches[patch];
    for (unsigned s = 0; s < 4 && source.styles[s] != 255; ++s)
        if (source.styles[s] == style) {
            float scale = __fdiv_rn(weight, total);
            for (unsigned c = 0; c < 3; ++c) out[c] = __fadd_rn(out[c], __fmul_rn(scale, source.light[s][c]));
            return;
        }
}
__device__ float native_interp_scan(const LMNativeInterpDeviceScene &scene, const LMNativeLightmapSample &sample,
    const float *phong, bool weighted, float normalization, float *out, bool &biased, unsigned *errors) {
    const auto &face = scene.faces[sample.surface];
    float total = 0;
    for (unsigned i = 0; i < face.neighbor_count; ++i) {
        const auto &other = scene.faces[scene.neighbors[face.neighbors + i]];
        for (unsigned j = 0; j < other.local_count; ++j) {
            const auto &local = scene.locals[other.locals + j];
            float spot[3], weight;
            if (!native_adapted_spot(scene, local, sample, phong, spot)) continue;
            auto view = native_interp_view(scene, local);
            if (!native_interp::CalcWeight(&view, spot, &weight)) continue;
            native_interp::interpolation_t interpolation{}; interpolation.errors = errors;
            native_interp::CalcInterpolation(&view, spot, &interpolation);
            biased |= interpolation.isbiased;
            for (unsigned p = 0; p < interpolation.points.size(); ++p) {
                const auto &point = interpolation.points[p];
                float contribution = weighted ? __fmul_rn(point.weight, weight) : point.weight;
                contribution = native_outside_weight(scene, point.patchnum, contribution);
                total = __fadd_rn(total, contribution);
                if (normalization > 0) native_interp_add(scene, point.patchnum, sample.style, contribution, normalization, out);
            }
        }
    }
    return total;
}
__device__ void native_snap_interp_winding(const LMNativeInterpDeviceScene &scene,
    const LMNativeInterpLocal &local, float *point) {
    const float *vertices = scene.vertices + (unsigned long long)local.vertices * 3;
    bool inside = true;
    for (unsigned i = 0; i < local.vertex_count; ++i) {
        const float *a = vertices + i * 3, *b = vertices + ((i + 1) % local.vertex_count) * 3;
        float delta[3], normal[3];
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(b[c], a[c]);
        native_cross(delta, local.plane_normal, normal);
        float distance = __fsub_rn(direct_dot(point, normal), direct_dot(a, normal));
        if (distance < 0) {
            inside = false;
            native_cross(local.plane_normal, normal, delta);
            float dot = direct_dot(delta, point), first = direct_dot(delta, a), last = direct_dot(delta, b);
            if (first < dot && dot < last) {
                distance = __fdiv_rn(distance, direct_dot(normal, normal));
                for (unsigned c = 0; c < 3; ++c) point[c] = __fadd_rn(point[c], __fmul_rn(-distance, normal[c]));
                return;
            }
        }
    }
    if (inside) return;
    float best[3], best_distance = 0;
    for (unsigned i = 0; i < local.vertex_count; ++i) {
        const float *vertex = vertices + i * 3;
        float delta[3];
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(vertex[c], point[c]);
        float distance = __fdiv_rn(direct_dot(delta, local.plane_normal), direct_dot(local.plane_normal, local.plane_normal));
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fadd_rn(delta[c], __fmul_rn(-distance, local.plane_normal[c]));
        float dot = direct_dot(delta, delta);
        if (!i || dot < best_distance) {
            for (unsigned c = 0; c < 3; ++c) best[c] = __fadd_rn(point[c], delta[c]);
            best_distance = dot;
        }
    }
    for (unsigned c = 0; c < 3; ++c) point[c] = best[c];
}
__device__ void native_interpolate(const LMNativeInterpDeviceScene &scene, const LMNativeLightmapSample &sample,
                                  float *out, unsigned *errors) {
    out[0] = out[1] = out[2] = 0;
    bool biased = false;
    float phong[3], total = 0;
    native_phong_normal(scene.surfaces, scene.edges, sample.surface, sample.position, phong);
    if (scene.config.enabled) total = native_interp_scan(scene, sample, phong, true, 0, out, biased, errors);
    if (total > 0) {
        native_interp_scan(scene, sample, phong, true, total, out, biased, errors);
        if (scene.config.draw) { out[0] = out[1] = 100; out[2] = biased ? 0 : 100; }
        return;
    }
    biased = false;
    if (scene.config.enabled) total = native_interp_scan(scene, sample, phong, false, 0, out, biased, errors);
    if (total > 0) {
        native_interp_scan(scene, sample, phong, false, total, out, biased, errors);
        if (scene.config.draw) { out[0] = 100; out[1] = 0; out[2] = biased ? 0 : 100; }
        return;
    }
    const auto &face = scene.faces[sample.surface];
    int best = -1; float best_distance = 0;
    for (unsigned i = 0; i < face.local_count; ++i) {
        const auto &local = scene.locals[face.locals + i];
        float point[3], delta[3];
        for (unsigned c = 0; c < 3; ++c) point[c] = sample.position[c];
        native_snap_interp_winding(scene, local, point);
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(point[c], sample.position[c]);
        float distance = __double2float_rn(native_interp_length(delta));
        if (best < 0 || (double)distance < (double)best_distance - .04) { best = (int)(face.locals + i); best_distance = distance; }
    }
    if (best < 0) return;
    const auto &local = scene.locals[best];
    float spot[3];
    for (unsigned c = 0; c < 3; ++c) spot[c] = __fsub_rn(sample.position[c], local.center[c]);
    float dot = direct_dot(spot, local.normal);
    for (unsigned c = 0; c < 3; ++c) spot[c] = __fadd_rn(spot[c], __fmul_rn(-dot, local.normal[c]));
    auto view = native_interp_view(scene, local);
    native_interp::interpolation_t interpolation{}; interpolation.errors = errors;
    native_interp::CalcInterpolation(&view, spot, &interpolation);
    total = 0;
    for (unsigned i = 0; i < interpolation.points.size(); ++i) {
        auto &point = interpolation.points[i];
        point.weight = native_outside_weight(scene, point.patchnum, point.weight);
        total = __fadd_rn(total, point.weight);
    }
    if (total > 0) for (unsigned i = 0; i < interpolation.points.size(); ++i) {
        const auto &point = interpolation.points[i];
        native_interp_add(scene, point.patchnum, sample.style, point.weight, total, out);
    }
    if (scene.config.draw) { out[0] = 0; out[1] = 100; out[2] = interpolation.isbiased ? 0 : 100; }
}
extern "C" __global__ void calculate_native_interpolation(LMNativeInterpDeviceScene scene,
    const LMNativeLightmapSample *samples, unsigned count, float *output, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto &sample = samples[i];
    float result[3];
    for (unsigned c = 0; c < 3; ++c) result[c] = __fmul_rn(sample.light[c], scene.config.direct_scale);
    if (sample.surface >= 0 && (unsigned)sample.surface < scene.config.faces && !scene.surfaces[sample.surface].special) {
        float indirect[3], sum[3];
        native_interpolate(scene, sample, indirect, errors);
        for (unsigned c = 0; c < 3; ++c) sum[c] = __fadd_rn(result[c], indirect[c]);
        if (native_peak(sum) >= scene.config.coring[sample.style])
            for (unsigned c = 0; c < 3; ++c) result[c] = sum[c];
    }
    for (unsigned c = 0; c < 3; ++c) {
        if (!isfinite(result[c])) atomicOr(errors, 8192u);
        output[(unsigned long long)i * 3 + c] = result[c];
    }
}
