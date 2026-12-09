// Device geometry shared by VHLT and SDHLT. Appended to kernels.cu by both
// build systems, after the common tracing and explicitly rounded arithmetic.
__device__ float native_normalize(float *v) {
    double length = __dsqrt_rn((double)direct_dot(v, v));
    if (length < .00001) { v[0] = v[1] = v[2] = 0; return 0; }
    for (unsigned c = 0; c < 3; ++c) v[c] = __double2float_rn(__ddiv_rn((double)v[c], length));
    return __double2float_rn(length);
}
__device__ float native_length(const float *v) {
    double squared = 0;
    for (unsigned c = 0; c < 3; ++c) squared = __dadd_rn(squared, (double)__fmul_rn(v[c], v[c]));
    return __double2float_rn(__dsqrt_rn(squared));
}
__device__ void native_cross(const float *a, const float *b, float *out) {
    for (unsigned c = 0; c < 3; ++c) {
        unsigned x = (c + 1) % 3, y = (c + 2) % 3;
        out[c] = __fsub_rn(__fmul_rn(a[x], b[y]), __fmul_rn(a[y], b[x]));
    }
}
__device__ int native_worst_leaf(const LMTraceNode *bsp, unsigned nodes, const int *contents,
                                unsigned leaves, const float *point, unsigned *errors) {
    struct Frame { int node, phase, first; } stack[256];
    int top = 0, result = 0;
    stack[0] = {0, 0, 0};
    bool returning = false;
    unsigned visits = 0;
    while (top >= 0) {
        auto &frame = stack[top];
        if (returning) {
            if (frame.phase == 1) {
                frame.first = result; frame.phase = 2;
                stack[++top] = {bsp[frame.node].children[1], 0, 0};
                returning = false;
            } else {
                int first = frame.first;
                if (!first || contents[first] == -2) result = first;
                else if (!result || contents[result] == -2) {}
                else if (contents[first] == -6) result = first;
                else if (contents[result] == -6) {}
                else result = contents[first] == contents[result] ? first : 0;
                --top;
            }
            continue;
        }
        if (frame.node < 0) {
            result = -frame.node - 1;
            if ((unsigned)result >= leaves) { atomicOr(errors, 256u); return 0; }
            --top; returning = true; continue;
        }
        if ((unsigned)frame.node >= nodes || ++visits > nodes * 4 + 64) { atomicOr(errors, 256u); return 0; }
        const auto &node = bsp[frame.node];
        float distance = __fsub_rn(direct_dot(point, node.normal), node.dist);
        if ((double)distance > .12) { frame.node = node.children[0]; continue; }
        if ((double)distance < -.12) { frame.node = node.children[1]; continue; }
        if (top + 1 >= 256) { atomicOr(errors, 256u); return 0; }
        frame.phase = 1;
        stack[++top] = {node.children[0], 0, 0};
    }
    return result;
}
__device__ bool native_opaque_point(const LMNativeOpaqueModel *models,
    const LMNativeOpaqueNode *nodes, const LMNativeOpaqueFace *faces, const float *edges,
    const unsigned char *canvas, const int *contents, unsigned leaves, LMNativeTraceConfig config,
    const float *point, unsigned *errors) {
    for (unsigned i = 0; i < config.models; ++i) {
        const auto &model = models[i];
        float p[3]; bool outside = false;
        for (unsigned c = 0; c < 3; ++c) {
            p[c] = __fsub_rn(point[c], model.origin[c]);
            outside |= p[c] > model.maxs[c] || p[c] < model.mins[c];
        }
        if (outside) continue;
        int stack[256]; unsigned pending = 1, visits = 0;
        stack[0] = model.root;
        while (pending) {
            int id = stack[--pending];
            for (;;) {
                if (id < 0) {
                    unsigned leaf = (unsigned)(-id - 1);
                    if (leaf >= leaves) { atomicOr(errors, 256u); return true; }
                    if (model.solid && contents[leaf] == -2) return true;
                    break;
                }
                if ((unsigned)id >= config.opaque_nodes || ++visits > config.opaque_nodes * 4 + 64) {
                    atomicOr(errors, 256u); return true;
                }
                const auto &node = nodes[id];
                float distance = node.plane.type >= 0 && node.plane.type < 3 ?
                    __fsub_rn(p[node.plane.type], node.plane.dist) :
                    __fsub_rn(direct_dot(p, node.plane.normal), node.plane.dist);
                if ((double)distance > .12) { id = node.plane.children[0]; continue; }
                if ((double)distance < -.12) { id = node.plane.children[1]; continue; }
                for (unsigned j = 0; j < node.count; ++j)
                    if (native_opaque_face(faces[node.first + j], edges, canvas, p)) return true;
                if (pending >= 256) { atomicOr(errors, 256u); return true; }
                stack[pending++] = node.plane.children[1]; id = node.plane.children[0];
            }
        }
    }
    return false;
}
__device__ bool native_hunt(float *point, const LMQradTransferPatch &plane, unsigned size, float scale,
    float offset, const LMTraceNode *bsp, unsigned nodes, const int *contents, unsigned leaves,
    const LMNativeOpaqueModel *models, const LMNativeOpaqueNode *opaque_nodes,
    const LMNativeOpaqueFace *faces, const float *edges, const unsigned char *canvas,
    LMNativeTraceConfig config, unsigned *errors) {
    float original[3], best[3], current[3], scales[3]{0, -scale, scale};
    for (unsigned c = 0; c < 3; ++c) original[c] = best[c] = point[c];
    float best_distance = 99999999.0f;
    bool found = false;
    float distance = __fadd_rn(plane.distance, direct_dot(plane.normal, plane.offset));
    for (unsigned a = 0; a < size; ++a) {
        for (unsigned x = 0; x < 3; ++x) {
            current[0] = __fadd_rn(original[0], __fmul_rn(scales[x], (float)a));
            for (unsigned y = 0; y < 3; ++y) {
                current[1] = __fadd_rn(original[1], __fmul_rn(scales[y], (float)a));
                for (unsigned z = 0; z < 3; ++z) {
                    if (!a && (x || y || z)) continue;
                    current[2] = __fadd_rn(original[2], __fmul_rn(scales[z], (float)a));
                    float snap = -__fsub_rn(__fsub_rn(direct_dot(current, plane.normal), distance), offset);
                    float delta[3];
                    for (unsigned c = 0; c < 3; ++c) {
                        current[c] = __fadd_rn(current[c], __fmul_rn(snap, plane.normal[c]));
                        delta[c] = __fsub_rn(current[c], original[c]);
                    }
                    float d = direct_dot(delta, delta);
                    if (native_opaque_point(models, opaque_nodes, faces, edges, canvas, contents, leaves,
                                            config, current, errors)) continue;
                    if (d < best_distance) {
                        int leaf = native_worst_leaf(bsp, nodes, contents, leaves, current, errors);
                        if (leaf && contents[leaf] != -2 && contents[leaf] != -6) {
                            if (!x && !y && !z) {
                                for (unsigned c = 0; c < 3; ++c) point[c] = current[c];
                                return true;
                            }
                            best_distance = d; found = true;
                            for (unsigned c = 0; c < 3; ++c) best[c] = current[c];
                        }
                    }
                }
            }
        }
        if (found) break;
    }
    if (found) for (unsigned c = 0; c < 3; ++c) point[c] = best[c];
    return found;
}

__device__ unsigned native_clip_winding(const float *input, unsigned count, const float *normal,
                                        float distance, float output[132][3], unsigned *errors) {
    if (count > 128) { atomicOr(errors, 512u); return 0; }
    float distances[129]; int sides[129];
    unsigned front = 0, back = 0;
    for (unsigned i = 0; i < count; ++i) {
        distances[i] = __fsub_rn(direct_dot(input + i * 3, normal), distance);
        sides[i] = distances[i] > .04f ? 0 : distances[i] < -.04f ? 1 : 2;
        front += sides[i] == 0; back += sides[i] == 1;
    }
    if (!front) return 0;
    if (!back) {
        for (unsigned i = 0; i < count; ++i)
            for (unsigned c = 0; c < 3; ++c) output[i][c] = input[i * 3 + c];
        return count;
    }
    distances[count] = distances[0]; sides[count] = sides[0];
    unsigned size = 0;
    for (unsigned i = 0; i < count; ++i) {
        const float *a = input + i * 3, *b = input + ((i + 1) % count) * 3;
        if (sides[i] == 2 || sides[i] == 0) {
            if (size >= 132) { atomicOr(errors, 512u); return 0; }
            for (unsigned c = 0; c < 3; ++c) output[size][c] = a[c];
            ++size;
            if (sides[i] == 2) continue;
        }
        if (sides[i + 1] == 2 || sides[i + 1] == sides[i]) continue;
        if (size >= 132) { atomicOr(errors, 512u); return 0; }
        float fraction = __fdiv_rn(distances[i], __fsub_rn(distances[i], distances[i + 1]));
        for (unsigned c = 0; c < 3; ++c)
            output[size][c] = normal[c] == 1 ? distance : normal[c] == -1 ? -distance :
                __fadd_rn(a[c], __fmul_rn(fraction, __fsub_rn(b[c], a[c])));
        ++size;
    }
    // Winding::RemoveColinearPoints restarts at zero after every deletion.
    for (unsigned i = 0; i < size;) {
        float a[3], b[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(output[i][c], output[(i + size - 1) % size][c]);
            b[c] = __fsub_rn(output[(i + 1) % size][c], output[i][c]);
        }
        float ab = direct_dot(a, b), aa = direct_dot(a, a), bb = direct_dot(b, b);
        float epsilon2 = __fmul_rn(.04f, .04f);
        float threshold = __fsub_rn(__fmul_rn(aa, bb),
            __fmul_rn(epsilon2, __fadd_rn(__fadd_rn(aa, bb), epsilon2)));
        if (__fmul_rn(ab, ab) >= threshold) {
            --size;
            for (unsigned j = i; j < size; ++j)
                for (unsigned c = 0; c < 3; ++c) output[j][c] = output[j + 1][c];
            i = 0;
        } else ++i;
    }
    return size;
}
__device__ void native_alternate_origin(const float *position, const float *normal,
    const LMNativePatchGeometry &patch, const float *vertices, float *origin,
    const LMTraceNode *bsp, unsigned nodes, const int *contents, unsigned leaves,
    const LMNativeOpaqueModel *models, const LMNativeOpaqueNode *opaque_nodes,
    const LMNativeOpaqueFace *faces, const float *edges, const unsigned char *canvas,
    LMNativeTraceConfig config, unsigned *errors) {
    for (unsigned c = 0; c < 3; ++c) origin[c] = patch.plane.origin[c];
    const float *input = vertices + (unsigned long long)patch.first * 3;
    float distance = direct_dot(position, normal);
    bool front = false, back = false;
    for (unsigned i = 0; i < patch.count; ++i) {
        float d = __fsub_rn(direct_dot(input + i * 3, normal), distance);
        front |= d > .04f; back |= d < -.04f;
    }
    if (!front || !back) return;
    float clipped[132][3];
    unsigned count = native_clip_winding(input, patch.count, normal, distance, clipped, errors);
    if (!count) return;
    float center[3]{}, point[3], best[3], best_distance = -1;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned c = 0; c < 3; ++c) center[c] = __fadd_rn(clipped[i][c], center[c]);
    float reciprocal = __double2float_rn(__ddiv_rn(1.0, (double)count));
    for (unsigned c = 0; c < 3; ++c) {
        center[c] = __fmul_rn(center[c], reciprocal);
        point[c] = __double2float_rn(__dadd_rn((double)center[c], __dmul_rn(.5, (double)patch.plane.normal[c])));
    }
    bool found = native_hunt(point, patch.plane, 2, 1.0f, .5f, bsp, nodes, contents, leaves,
        models, opaque_nodes, faces, edges, canvas, config, errors);
    if (found) {
        for (unsigned c = 0; c < 3; ++c) origin[c] = point[c];
        return;
    }
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned c = 0; c < 3; ++c) {
            point[c] = __fadd_rn(__fadd_rn(clipped[i][c], clipped[(i + 1) % count][c]), center[c]);
            point[c] = __double2float_rn(__dmul_rn((double)point[c], 1.0 / 3.0));
            point[c] = __double2float_rn(__dadd_rn((double)point[c], __dmul_rn(.5, (double)patch.plane.normal[c])));
        }
        if (!native_hunt(point, patch.plane, 1, 0.0f, .5f, bsp, nodes, contents, leaves,
                         models, opaque_nodes, faces, edges, canvas, config, errors)) continue;
        float delta[3];
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(point[c], center[c]);
        float d = native_length(delta);
        if (!found || d < best_distance) {
            found = true; best_distance = d;
            for (unsigned c = 0; c < 3; ++c) best[c] = point[c];
        }
    }
    if (found) for (unsigned c = 0; c < 3; ++c) origin[c] = best[c];
}
__device__ float native_sight_area(const float *position, const float *normal,
    const LMNativePatchGeometry &patch, const float *vertices, const unsigned *sky_offsets,
    const float *sky_normals, const float *sky_weights, float power, float scale, unsigned *errors,
    const float *emitter_normal = nullptr, float stopdot = 0, float stopdot2 = 0) {
    if (patch.count > 128) { atomicOr(errors, 512u); return 0; }
    float edges[128][3];
    const float *input = vertices + (unsigned long long)patch.first * 3;
    bool invalid = false;
    for (unsigned i = 0; i < patch.count; ++i) {
        float a[3], b[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(input[i * 3 + c], position[c]);
            b[c] = __fsub_rn(input[((i + 1) % patch.count) * 3 + c], position[c]);
        }
        native_cross(a, b, edges[i]);
        if (!native_normalize(edges[i])) invalid = true;
    }
    float area = 0;
    if (!invalid) {
        for (unsigned i = sky_offsets[patch.skylevel]; i < sky_offsets[patch.skylevel + 1]; ++i) {
            const float *direction = sky_normals + (unsigned long long)i * 3;
            float dot = direct_dot(direction, normal);
            if (dot <= 0) continue;
            bool inside = true;
            for (unsigned j = 0; j < patch.count; ++j)
                if (direct_dot(direction, edges[j]) <= 0) { inside = false; break; }
            if (!inside) continue;
            if (power != 1.0f) dot = native_float_pow(dot, power);
            if (emitter_normal) {
                float facing = -direct_dot(direction, emitter_normal);
                if ((double)facing <= (double)stopdot2 + .00001) dot = 0;
                else if (facing < stopdot)
                    dot = __fdiv_rn(__fmul_rn(dot, __fsub_rn(facing, stopdot2)), __fsub_rn(stopdot, stopdot2));
            }
            area = __fadd_rn(area, __fmul_rn(dot, sky_weights[i]));
        }
        area = __double2float_rn(__dmul_rn((double)__fmul_rn(area, 4.0f), 3.14159265358979323846));
    }
    return __fmul_rn(area, scale);
}
extern "C" __global__ void calculate_native_geometry(const LMTraceNode *bsp, const int *contents,
    const LMNativeOpaqueModel *models, const LMNativeOpaqueNode *opaque_nodes,
    const LMNativeOpaqueFace *faces, const float *edges, const unsigned char *canvas,
    const LMNativePatchGeometry *patches, const float *vertices, const unsigned *sky_offsets,
    const float *sky_normals, const float *sky_weights, LMNativeGeometryConfig config,
    const LMNativeGeometryQuery *queries, unsigned count, LMNativeGeometryResult *results, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto &query = queries[i];
    const auto &patch = patches[query.patch];
    LMNativeGeometryResult result;
    native_alternate_origin(query.position, query.normal, patch, vertices, result.origin,
        bsp, config.trace.nodes, contents, config.leaves, models, opaque_nodes, faces, edges, canvas, config.trace, errors);
    result.sight_area = native_sight_area(query.position, query.normal, patch, vertices,
        sky_offsets, sky_normals, sky_weights, query.power, query.scale, errors);
    results[i] = result;
}
