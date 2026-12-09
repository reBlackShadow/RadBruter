// VL34 patch geometry. Clip ordering, float versus double expressions, the
// two grid passes, and the original hunt candidate order are all deliberate.
namespace vhlt_patch {
using Polygon = LMWinding128;
__device__ void copy(Polygon &out, const Polygon &in) {
    out.count = in.count;
    for (unsigned i = 0; i < in.count; ++i)
        for (unsigned k = 0; k < 3; ++k) out.point[i][k] = in.point[i][k];
}
__device__ double length(const float *v) {
    double sum = __dadd_rn((double)__fmul_rn(v[0], v[0]), (double)__fmul_rn(v[1], v[1]));
    return __dsqrt_rn(__dadd_rn(sum, (double)__fmul_rn(v[2], v[2])));
}
__device__ void center(const Polygon &p, float *out) {
    for (unsigned k = 0; k < 3; ++k) out[k] = 0;
    if (!p.count) return;
    for (unsigned i = 0; i < p.count; ++i)
        for (unsigned k = 0; k < 3; ++k) out[k] = __fadd_rn(out[k], p.point[i][k]);
    float scale = __double2float_rn(__ddiv_rn(1.0, (double)p.count));
    for (unsigned k = 0; k < 3; ++k) out[k] = __fmul_rn(out[k], scale);
}
__device__ float area(const Polygon &p) {
    float total = 0;
    for (unsigned i = 2; i < p.count; ++i) {
        float a[3], b[3], cross[3];
        for (unsigned k = 0; k < 3; ++k) {
            a[k] = __fsub_rn(p.point[i - 1][k], p.point[0][k]);
            b[k] = __fsub_rn(p.point[i][k], p.point[0][k]);
        }
        native_cross(a, b, cross);
        total = __double2float_rn(__dadd_rn((double)total, __dmul_rn(.5, length(cross))));
    }
    return total;
}
__device__ void clean(Polygon &p) {
    for (unsigned i = 0; i < p.count;) {
        float a[3], b[3];
        for (unsigned k = 0; k < 3; ++k) {
            a[k] = __fsub_rn(p.point[i][k], p.point[(i + p.count - 1) % p.count][k]);
            b[k] = __fsub_rn(p.point[(i + 1) % p.count][k], p.point[i][k]);
        }
        float ab = direct_dot(a, b), aa = direct_dot(a, a), bb = direct_dot(b, b);
        float epsilon2 = __fmul_rn(.04f, .04f);
        float threshold = __fsub_rn(__fmul_rn(aa, bb),
            __fmul_rn(epsilon2, __fadd_rn(__fadd_rn(aa, bb), epsilon2)));
        if (__fmul_rn(ab, ab) >= threshold) {
            --p.count;
            for (unsigned j = i; j < p.count; ++j)
                for (unsigned k = 0; k < 3; ++k) p.point[j][k] = p.point[j + 1][k];
            i = 0;
        } else ++i;
    }
}
__device__ void append(Polygon &p, const float *point, unsigned *errors) {
    if (p.count == 128) { atomicOr(errors, 1u); return; }
    for (unsigned k = 0; k < 3; ++k) p.point[p.count][k] = point[k];
    ++p.count;
}
__device__ void split(const Polygon &in, const float *normal, float distance,
                      Polygon &front, Polygon &back, unsigned *errors) {
    float distances[129]; unsigned sides[129], fronts = 0, backs = 0;
    front.count = back.count = 0;
    for (unsigned i = 0; i < in.count; ++i) {
        float d = __fsub_rn(direct_dot(in.point[i], normal), distance);
        distances[i] = d; sides[i] = d > .04f ? 0u : d < -.04f ? 1u : 2u;
        fronts += sides[i] == 0; backs += sides[i] == 1;
    }
    if (!fronts) { copy(back, in); return; }
    if (!backs) { copy(front, in); return; }
    distances[in.count] = distances[0]; sides[in.count] = sides[0];
    for (unsigned i = 0; i < in.count; ++i) {
        const float *a = in.point[i], *b = in.point[(i + 1) % in.count];
        if (sides[i] == 2) { append(front, a, errors); append(back, a, errors); continue; }
        append(sides[i] ? back : front, a, errors);
        if (sides[i + 1] == 2 || sides[i + 1] == sides[i]) continue;
        float fraction = __fdiv_rn(distances[i], __fsub_rn(distances[i], distances[i + 1])), point[3];
        for (unsigned k = 0; k < 3; ++k)
            point[k] = normal[k] == 1 ? distance : normal[k] == -1 ? -distance :
                __fadd_rn(a[k], __fmul_rn(fraction, __fsub_rn(b[k], a[k])));
        append(front, point, errors); append(back, point, errors);
    }
    clean(front); clean(back);
}
__device__ bool on_plane(const Polygon &p, const float *normal, float distance, float epsilon) {
    for (unsigned i = 0; i < p.count; ++i) {
        float d = __fsub_rn(direct_dot(p.point[i], normal), distance);
        if (d < -epsilon || d > epsilon) return false;
    }
    return true;
}
__device__ void ma(const float *a, double value, const float *b, float *out) {
    for (unsigned k = 0; k < 3; ++k)
        out[k] = __double2float_rn(__dadd_rn((double)a[k], __dmul_rn(value, (double)b[k])));
}
__device__ bool hunt(float *point, const LMQradTransferPatch &plane, float scale,
                     LMNativeTransferDeviceScene world, unsigned *errors) {
    return native_hunt(point, plane, 4, scale, .5f, world.bsp, world.config.geometry.trace.nodes,
        world.contents, world.config.geometry.leaves, world.models, world.opaque_nodes, world.faces,
        world.edges, world.canvas, world.config.geometry.trace, errors);
}
__device__ unsigned leaf(const float *point, LMNativeTransferDeviceScene world, unsigned *errors) {
    int node = 0; unsigned visits = 0;
    while (node >= 0) {
        if (unsigned(node) >= world.config.geometry.trace.nodes || ++visits > world.config.geometry.trace.nodes) {
            atomicOr(errors, 2u); return 0;
        }
        const auto &plane = world.bsp[node];
        float distance = __fsub_rn(direct_dot(point, plane.normal), plane.dist);
        node = plane.children[distance >= 0 ? 0 : 1];
    }
    unsigned result = unsigned(-node - 1);
    if (result >= world.config.geometry.leaves) { atomicOr(errors, 2u); return 0; }
    return result;
}
__device__ void finish(const Polygon &p, const LMQradTransferPatch &plane,
                       LMNativeTransferDeviceScene world, LMVhltPatchConfig c,
                       LMVhltPatchResult &out, unsigned *errors) {
    out.area = area(p); float midpoint[3]; center(p, midpoint);
    bool found = false; float best_distance = -1, best[3], point[3];
    unsigned tested = 0, accepted = 0;
    for (unsigned i = 0; i <= p.count; ++i) {
        if (!i) ma(midpoint, .5, plane.normal, point);
        else {
            for (unsigned k = 0; k < 3; ++k) {
                float sum = __fadd_rn(p.point[i - 1][k], p.point[i % p.count][k]);
                sum = __fadd_rn(sum, midpoint[k]);
                point[k] = __double2float_rn(__dmul_rn((double)sum, 1.0 / 3.0));
            }
            ma(point, .5, plane.normal, point);
        }
        ++tested;
        if (hunt(point, plane, .2f, world, errors) || hunt(point, plane, .8f, world, errors)) {
            ++accepted; float delta[3];
            for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(point[k], midpoint[k]);
            float distance = __double2float_rn(length(delta));
            if (!found || distance < best_distance) {
                found = true; best_distance = distance;
                for (unsigned k = 0; k < 3; ++k) best[k] = point[k];
            }
        }
    }
    out.exposure = __fdiv_rn((float)accepted, (float)tested); out.flags = found ? 0 : 1;
    if (found) for (unsigned k = 0; k < 3; ++k) out.origin[k] = best[k];
    else ma(midpoint, .5, plane.normal, out.origin);
    float radius = .04f;
    for (unsigned i = 0; i < p.count; ++i) {
        float delta[3];
        for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(p.point[i][k], out.origin[k]);
        float distance = __double2float_rn(length(delta));
        if (distance > radius) radius = distance;
    }
    unsigned sky = 5; float size = .8f;
    for (unsigned i = 0; i < 3; ++i) {
        if (!(out.area < __fmul_rn(__fmul_rn(size, radius), radius))) break;
        if (i == 2) radius = __double2float_rn(__dsqrt_rn((double)__fdiv_rn(out.area, size)));
        else { ++sky; size = __fmul_rn(size, .25f); }
    }
    out.sky_level = sky; out.emitter_range = c.no_emitter_range ? 0.f :
        __double2float_rn(__dmul_rn(4.0, (double)radius));
    out.leaf = leaf(out.origin, world, errors);
}
} // namespace vhlt_patch

__device__ void build_vhlt_patch_face_impl(const LMVhltPatchJob *input, LMVhltPatchConfig c,
    LMWinding128 *strips, LMVhltPatchResult *patches, LMVhltPatchSummary *output, unsigned *errors) {
    using namespace vhlt_patch;
    const auto &job = *input; LMVhltPatchSummary out{}; Polygon remaining; copy(remaining, job.winding);
    if (job.raw_winding) {
        clean(remaining);
        for (unsigned i = 0; i < remaining.count; ++i)
            for (unsigned k = 0; k < 3; ++k) remaining.point[i][k] = __fadd_rn(remaining.point[i][k], job.plane.offset[k]);
    }
    if (remaining.count < 3) { out.total_area = job.previous_area; *output = out; return; }
    out.area = area(remaining); out.style = job.style; out.bounce_style = job.bounce_style == 0 ? -1 : job.bounce_style;
    out.total_area = __fadd_rn(job.previous_area, out.area);
    for (unsigned k = 0; k < 3; ++k) {
        float sum = 0;
        if (!job.prepared_center)
            for (unsigned i = 0; i < job.edges * 2; ++i) sum = __fadd_rn(job.endpoints[i][k], sum);
        out.center[k] = job.prepared_center ? job.center[k] :
            __fadd_rn(__double2float_rn(__dmul_rn((double)sum, 1.0 / (job.edges * 2))), job.plane.offset[k]);
        double light = job.emission[k];
        if (job.has_custom_light) {
            light = job.light_values == 1 ? job.custom_light[0] : job.light_values >= 3 ? job.custom_light[k] : 0.0;
            if (job.light_values == 4) light = __dmul_rn(light, __ddiv_rn(job.custom_light[3], 255.0));
            if (!(light > 0)) light = 0;
        }
        out.emission[k] = __double2float_rn(light);
        float reflectivity = job.reflectivity[k];
        if (job.has_texture_color) {
            float color = __double2float_rn(floor(__dadd_rn((double)job.texture_color[k], .001)));
            if ((double)color < -.001 || (double)color > 255.001) atomicOr(errors, 4u);
            float base = __double2float_rn(__dmul_rn((double)color, 1.0 / 255.0));
            reflectivity = native_float_pow(base, c.reflect_gamma);
            reflectivity = __fmul_rn(reflectivity, c.reflect_scale);
        }
        out.reflectivity[k] = reflectivity;
    }
    float opacity = job.world ? 1.f : 0.f;
    // The worker records the original opaque-list match, including the stored
    // transparency vector. It is a material input, not a host-computed opacity.
    if (!job.world && job.opaque != ~0u) {
        opacity = 1.f;
        if (job.opaque & 1u) {
            float average = __fdiv_rn(__fadd_rn(__fadd_rn(job.transparency[0], job.transparency[1]), job.transparency[2]), 3.f);
            opacity = __double2float_rn(__dadd_rn(1.0, -(double)average));
            opacity = opacity > 1 ? 1.f : opacity < 0 ? 0.f : opacity;
        }
        if ((job.opaque & 2u) && job.bounce_style == -1) opacity = 0;
    } else if (!job.world && job.bounce_style != -1) opacity = 1;
    if (job.hidden) opacity = 0;
    for (unsigned k = 0; k < 3; ++k) out.bounce_reflectivity[k] = __fmul_rn(out.reflectivity[k], opacity);
    float value = __fdiv_rn(direct_dot(out.emission, out.reflectivity), 3.f);
    if (job.has_emission_scale) value = __fmul_rn(value, job.emission_scale);
    out.emit_mode = value > 0 && !(value < c.threshold);
    if (job.fast == 1) out.emit_mode = 0;
    if (job.fast == 2) out.emit_mode = 1;
    out.scale = 1;
    if (c.texscale) {
        float scale[2];
        for (unsigned axis = 0; axis < 2; ++axis) {
            float dot = direct_dot(job.plane.normal, job.texture[axis]), projected[3];
            for (unsigned k = 0; k < 3; ++k)
                projected[k] = __fadd_rn(job.texture[axis][k], __fmul_rn(-dot, job.plane.normal[k]));
            double magnitude = length(projected);
            scale[axis] = __double2float_rn(__ddiv_rn(1.0, magnitude > .00001 ? magnitude : .00001));
        }
        out.scale = __double2float_rn(__dsqrt_rn((double)__fmul_rn(scale[0], scale[1])));
    }
    out.chop = job.has_custom_chop ? (job.custom_chop < 1 ? 1.f : job.custom_chop) :
        __fmul_rn(__fmul_rn(out.emit_mode ? c.texchop : c.chop, out.scale), job.chop_scale);
    out.translucent = 0;
    for (unsigned k = 0; k < 3; ++k) if ((double)fabsf(job.translucent[k]) > .004) out.translucent = 1;
    float mins[3] = {1.e9f,1.e9f,1.e9f}, maxs[3] = {-1.e9f,-1.e9f,-1.e9f}, delta[3];
    for (unsigned i = 0; i < remaining.count; ++i) for (unsigned k = 0; k < 3; ++k) {
        if (remaining.point[i][k] < mins[k]) mins[k] = remaining.point[i][k];
        if (remaining.point[i][k] > maxs[k]) maxs[k] = remaining.point[i][k];
    }
    for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(maxs[k], mins[k]);
    bool divide = c.subdivide && __double2float_rn(length(delta)) > out.chop && out.area >= 1.0f;
    float normals[2][3], steps[2], starts[2]; unsigned sizes[2] = {1,1};
    if (divide) for (unsigned axis = 0; axis < 2; ++axis) {
        float dot = direct_dot(job.plane.normal, job.texture[!axis]);
        for (unsigned k = 0; k < 3; ++k)
            normals[axis][k] = __fadd_rn(job.texture[!axis][k], __fmul_rn(-dot, job.plane.normal[k]));
        native_normalize(normals[axis]);
        float lo = 80000.f, hi = -80000.f;
        for (unsigned i = 0; i < remaining.count; ++i) {
            float value = direct_dot(remaining.point[i], normals[axis]);
            lo = lo < value ? lo : value; hi = hi > value ? hi : value;
        }
        float step = out.chop < 1 ? 1.f : out.chop;
        float span = __fsub_rn(hi, lo);
        int size = int(ceil((double)__fdiv_rn(__fsub_rn(span, __fmul_rn(2.f, .6f)), step)));
        if (size < 1) size = 1;
        if (size > 64) { size = 64; step = __fdiv_rn(span, 64.f); }
        sizes[axis] = unsigned(size); steps[axis] = step;
        starts[axis] = __double2float_rn(__dadd_rn(__ddiv_rn((double)__fadd_rn(lo, hi), 2.0),
            -__dmul_rn(__ddiv_rn((double)size, 2.0), (double)step)));
    }
    unsigned strip_count = 0; Polygon front, back;
    for (unsigned i = 1; i < sizes[0]; ++i) {
        float distance = __fadd_rn(starts[0], __fmul_rn((float)i, steps[0]));
        split(remaining, normals[0], distance, front, back, errors);
        if (!front.count || on_plane(front, normals[0], distance, .6f)) break;
        if (!back.count || on_plane(back, normals[0], distance, .6f)) continue;
        copy(strips[strip_count++], back); copy(remaining, front);
    }
    copy(strips[strip_count++], remaining);
    unsigned count = 0;
    for (unsigned strip = 0; strip < strip_count; ++strip) {
        copy(remaining, strips[strip]);
        for (unsigned i = 1; i < sizes[1]; ++i) {
            float distance = __fadd_rn(starts[1], __fmul_rn((float)i, steps[1]));
            split(remaining, normals[1], distance, front, back, errors);
            if (!front.count || on_plane(front, normals[1], distance, .6f)) break;
            if (!back.count || on_plane(back, normals[1], distance, .6f)) continue;
            if (count >= 4096) { atomicOr(errors, 8u); return; }
            copy(patches[count++].winding, back); copy(remaining, front);
        }
        if (count >= 4096) { atomicOr(errors, 8u); return; }
        copy(patches[count++].winding, remaining);
    }
    out.patches = count; *output = out;
}
extern "C" __global__ void build_vhlt_patch_face(const LMVhltPatchJob *input, LMVhltPatchConfig c,
    LMWinding128 *strips, LMVhltPatchResult *patches, LMVhltPatchSummary *output, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    build_vhlt_patch_face_impl(input, c, strips, patches, output, errors);
}
extern "C" __global__ void build_vhlt_patch_faces(const LMVhltPatchJob *input, unsigned count, LMVhltPatchConfig c,
    LMWinding128 *strips, LMVhltPatchResult *patches, LMVhltPatchSummary *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    build_vhlt_patch_face_impl(input + id, c, strips + (unsigned long long)id * 64,
        patches + (unsigned long long)id * 4096, output + id, errors);
}
extern "C" __global__ void accumulate_vhlt_patch_areas(const LMVhltPatchJob *jobs,
    LMVhltPatchSummary *summaries, unsigned count) {
    if (blockIdx.x || threadIdx.x || !count) return;
    float total = jobs[0].previous_area;
    for (unsigned i = 0; i < count; ++i) {
        if (summaries[i].patches) total = __fadd_rn(total, summaries[i].area);
        summaries[i].total_area = total;
    }
}
extern "C" __global__ void finish_vhlt_patch_faces(const LMVhltPatchJob *jobs, unsigned faces,
    const unsigned *offsets, LMVhltPatchConfig c, LMNativeTransferDeviceScene world,
    unsigned count, const LMVhltPatchResult *workspace, LMVhltPatchResult *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    unsigned low = 0, high = faces;
    while (low < high) {
        unsigned middle = low + (high - low) / 2;
        if (id >= offsets[middle + 1]) low = middle + 1; else high = middle;
    }
    if (low >= faces) { atomicOr(errors, 32u); return; }
    const auto &patch = workspace[(unsigned long long)low * 4096 + id - offsets[low]];
    vhlt_patch::copy(output[id].winding, patch.winding);
    vhlt_patch::finish(patch.winding, jobs[low].plane, world, c, output[id], errors);
}
extern "C" __global__ void finish_vhlt_patch_geometry(const LMVhltPatchJob *input, LMVhltPatchConfig c,
    LMNativeTransferDeviceScene world, unsigned count, LMVhltPatchResult *patches, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    vhlt_patch::finish(patches[id].winding, input->plane, world, c, patches[id], errors);
}
__device__ void prepare_vhlt_patch_winding_impl(float *points, const float *endpoints,
    unsigned count, const float *offset, LMVhltPatchWindingResult *output, unsigned *errors) {
    LMVhltPatchWindingResult result{};
    for (unsigned k = 0; k < 3; ++k) {
        float sum = 0;
        for (unsigned i = 0; i < count * 2; ++i) sum = __fadd_rn(endpoints[size_t(i) * 3 + k], sum);
        result.center[k] = __fadd_rn(__double2float_rn(__dmul_rn((double)sum, 1.0 / (count * 2))), offset[k]);
    }
    // The BSP may contain more raw edges than its cleaned native winding.
    // Match the constructor's restart-after-deletion order before translation.
    for (unsigned i = 0; i < count;) {
        float a[3], b[3];
        for (unsigned k = 0; k < 3; ++k) {
            a[k] = __fsub_rn(points[size_t(i) * 3 + k], points[size_t((i + count - 1) % count) * 3 + k]);
            b[k] = __fsub_rn(points[size_t((i + 1) % count) * 3 + k], points[size_t(i) * 3 + k]);
        }
        float ab = direct_dot(a, b), aa = direct_dot(a, a), bb = direct_dot(b, b), eps2 = __fmul_rn(.04f, .04f);
        float threshold = __fsub_rn(__fmul_rn(aa, bb), __fmul_rn(eps2, __fadd_rn(__fadd_rn(aa, bb), eps2)));
        if (__fmul_rn(ab, ab) >= threshold) {
            --count;
            for (unsigned j = i; j < count; ++j)
                for (unsigned k = 0; k < 3; ++k) points[size_t(j) * 3 + k] = points[size_t(j + 1) * 3 + k];
            i = 0;
        } else ++i;
    }
    if (count > 128) { atomicOr(errors, 16u); return; }
    result.winding.count = count;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned k = 0; k < 3; ++k) result.winding.point[i][k] = __fadd_rn(points[size_t(i) * 3 + k], offset[k]);
    *output = result;
}
extern "C" __global__ void prepare_vhlt_patch_winding(float *points, const float *endpoints,
    unsigned count, const float *offset, LMVhltPatchWindingResult *output, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    prepare_vhlt_patch_winding_impl(points, endpoints, count, offset, output, errors);
}
extern "C" __global__ void prepare_vhlt_model_windings(float *points, const float *endpoints,
    const LMVhltWindingRange *ranges, unsigned count, const float *offset, LMVhltPatchWindingResult *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    const auto &range = ranges[id];
    if (!range.count) { output[id] = LMVhltPatchWindingResult{}; return; }
    prepare_vhlt_patch_winding_impl(points + (unsigned long long)range.first * 3,
        endpoints + (unsigned long long)range.first * 6, range.count, offset, output + id, errors);
}
