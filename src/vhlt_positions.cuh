// VL34 position-map construction. Fragment growth and nearest-position lookup
// consume these same grids; the grid keeps the original retry and nudge order.
namespace vhlt_positions {
using Matrix = vhlt_smoothing::Matrix;
using Polygon = LMWinding128;
struct Zone { unsigned count; float point[132][3]; };
template<class Destination, class Source> __device__ void copy_polygon(Destination &out, const Source &in) {
    out.count = in.count;
    for (unsigned i = 0; i < in.count; ++i) for (unsigned c = 0; c < 3; ++c) out.point[i][c] = in.point[i][c];
}
__device__ void zone_center(const Zone &zone, float *out) {
    for (unsigned c = 0; c < 3; ++c) out[c] = 0;
    for (unsigned i = 0; i < zone.count; ++i)
        for (unsigned c = 0; c < 3; ++c) out[c] = __fadd_rn(zone.point[i][c], out[c]);
    float scale = zone.count ? __double2float_rn(__ddiv_rn(1.0, (double)zone.count)) : 0.f;
    for (unsigned c = 0; c < 3; ++c) out[c] = __fmul_rn(out[c], scale);
}
__device__ Matrix matrix(const float data[4][3]) {
    Matrix out;
    for (unsigned i = 0; i < 4; ++i) for (unsigned c = 0; c < 3; ++c) out.v[i][c] = data[i][c];
    return out;
}
__device__ unsigned clean_raw(float *points, unsigned count) {
    for (unsigned i = 0; i < count;) {
        float a[3], b[3];
        for (unsigned c = 0; c < 3; ++c) {
            a[c] = __fsub_rn(points[size_t(i) * 3 + c], points[size_t((i + count - 1) % count) * 3 + c]);
            b[c] = __fsub_rn(points[size_t((i + 1) % count) * 3 + c], points[size_t(i) * 3 + c]);
        }
        float ab = direct_dot(a, b), aa = direct_dot(a, a), bb = direct_dot(b, b), e = __fmul_rn(.04f, .04f);
        float limit = __fsub_rn(__fmul_rn(aa, bb), __fmul_rn(e, __fadd_rn(__fadd_rn(aa, bb), e)));
        if (__fmul_rn(ab, ab) >= limit) {
            --count;
            for (unsigned j = i; j < count; ++j)
                for (unsigned c = 0; c < 3; ++c) points[size_t(j) * 3 + c] = points[size_t(j + 1) * 3 + c];
            i = 0;
        } else ++i;
    }
    return count;
}
__device__ bool valid_position(const LMVhltPositionMap &map, const float *texture_position,
    LMNativeTransferDeviceScene world, const LMNativeSmoothFace *normal_faces,
    const LMNativeSmoothEdge *normal_edges, float *output, unsigned *errors) {
    float point[3], normal[3];
    vhlt_smoothing::apply(matrix(map.texture_to_world), texture_position, point);
    for (unsigned c = 0; c < 3; ++c) point[c] = __fadd_rn(point[c], map.face.offset[c]);
    native_phong_normal(normal_faces, normal_edges, map.face_id, point, normal);
    vhlt_patch::ma(point, .5, normal, point);
    float offset = __fsub_rn(direct_dot(point, map.face.normal), map.adjusted_distance);
    LMQradTransferPatch plane{}; plane.distance = map.adjusted_distance;
    for (unsigned c = 0; c < 3; ++c) plane.normal[c] = map.face.normal[c];
    auto hunt = [&](float *position) {
        return native_hunt(position, plane, 2, .2f, offset, world.bsp, world.config.geometry.trace.nodes,
            world.contents, world.config.geometry.leaves, world.models, world.opaque_nodes, world.faces,
            world.edges, world.canvas, world.config.geometry.trace, errors);
    };
    if (!hunt(point)) return false;
    if (!vhlt_trian::in_winding(&map.world_winding.point[0][0], map.world_winding.count,
                                map.face.normal, point, .8f, true)) {
        float test[3], planes[128 * 4], first[132 * 3], second[132 * 3];
        for (unsigned c = 0; c < 3; ++c) test[c] = point[c];
        vhlt_trian::snap_noedge(&map.world_winding.point[0][0], map.world_winding.count, map.face.normal,
                               test, planes, first, second, 132, errors);
        if (!hunt(test)) return false;
        float sky[3], transparency[3]; int style;
        for (unsigned c = 0; c < 3; ++c) sky[c] = test[c];
        if (native_world_trace(world.nodes, world.config.geometry.trace.nodes, point, test, sky, errors) != -1) return false;
        if (native_opaque_segment(world.models, world.opaque_nodes, world.faces, world.edges, world.canvas,
            point, test, world.config.geometry.trace, transparency, style, errors, &world.studio) || style != -1) return false;
    }
    for (unsigned c = 0; c < 3; ++c) output[c] = point[c];
    return true;
}
__device__ unsigned clip(const Zone &in, const float *normal, float distance, Zone &out, unsigned *errors) {
    out.count = vhlt_trian::clip(&in.point[0][0], in.count, normal, distance, &out.point[0][0], 132, errors);
    return out.count;
}
} // namespace vhlt_positions

__device__ void prepare_vhlt_position_impl(LMVhltSmoothFace face, unsigned face_id,
    float *raw, unsigned count, unsigned fast, LMVhltPositionMap *output, unsigned *errors) {
    using namespace vhlt_positions;
    LMVhltPositionMap out{}; out.face = face; out.face_id = face_id; out.fast = fast;
    if (face.special) { *output = out; return; }
    count = clean_raw(raw, count);
    if (count > 128) { atomicOr(errors, 1u); return; }
    out.winding.count = out.world_winding.count = out.texture_winding.count = count;
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned c = 0; c < 3; ++c) {
            out.winding.point[i][c] = raw[size_t(i) * 3 + c];
            out.world_winding.point[i][c] = __fadd_rn(out.winding.point[i][c], face.offset[c]);
        }
    }
    Matrix forward = vhlt_smoothing::world_to_texture(face), inverse;
    if (!vhlt_smoothing::inverse(forward, inverse)) { *output = out; return; }
    for (unsigned i = 0; i < 4; ++i) for (unsigned c = 0; c < 3; ++c) {
        out.world_to_texture[i][c] = forward.v[i][c]; out.texture_to_world[i][c] = inverse.v[i][c];
    }
    for (unsigned i = 0; i < count; ++i) {
        vhlt_smoothing::apply(forward, out.winding.point[i], out.texture_winding.point[i]);
        out.texture_winding.point[i][2] = 0;
    }
    vhlt_patch::clean(out.texture_winding);
    if (!out.texture_winding.count) { *output = out; return; }
    out.texture_normal[2] = vhlt_smoothing::sign(forward) < 0 ? -1.f : 1.f;
    out.adjusted_distance = __fadd_rn(face.distance, direct_dot(face.offset, face.normal));
    float local_center[3];
    for (unsigned c = 0; c < 3; ++c) local_center[c] = __fsub_rn(face.center[c], face.offset[c]);
    vhlt_smoothing::apply(forward, local_center, out.texture_center); out.texture_center[2] = 0;
    out.step[0] = out.step[1] = __fdiv_rn(16.f, fast ? 1.f : 3.f); out.step[2] = 1;
    int sizes[2];
    for (unsigned axis = 0; axis < 2; ++axis) {
        float lo = out.texture_winding.point[0][axis], hi = lo;
        for (unsigned i = 1; i < out.texture_winding.count; ++i) {
            float v = out.texture_winding.point[i][axis]; if (v < lo) lo = v; if (v > hi) hi = v;
        }
        double minimum = floor(__dsub_rn(__dadd_rn((double)__fdiv_rn(lo, out.step[axis]), .5), .04));
        double maximum = ceil(__dadd_rn(__dsub_rn((double)__fdiv_rn(hi, out.step[axis]), .5), .04));
        if (minimum < -2147483647.0 || maximum > 2147483647.0 || maximum - minimum > 99999999) {
            *output = out; return;
        }
        sizes[axis] = int(maximum) - int(minimum) + 1;
        out.start[axis] = __double2float_rn(__dmul_rn(__dsub_rn(minimum, .5), (double)out.step[axis]));
    }
    if (sizes[0] <= 0 || sizes[1] <= 0 || (double)sizes[0] * sizes[1] > 99999999) { *output = out; return; }
    out.valid = 1; out.width = unsigned(sizes[0]); out.height = unsigned(sizes[1]); *output = out;
}
extern "C" __global__ void prepare_vhlt_position_map(LMVhltSmoothFace face, unsigned face_id,
    float *raw, unsigned count, unsigned fast, LMVhltPositionMap *output, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    prepare_vhlt_position_impl(face, face_id, raw, count, fast, output, errors);
}
extern "C" __global__ void prepare_vhlt_position_maps(const LMVhltSmoothFace *faces, unsigned count,
    float *raw, unsigned fast, LMVhltPositionMap *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    const auto &face = faces[id];
    prepare_vhlt_position_impl(face, id, raw + (unsigned long long)face.first * 3, face.count, fast, output + id, errors);
}
__device__ LMVhltPosition calculate_vhlt_position(const LMVhltPositionMap &map, unsigned index,
    LMNativeTransferDeviceScene world, const LMNativeSmoothFace *normal_faces,
    const LMNativeSmoothEdge *normal_edges, unsigned *errors) {
    using namespace vhlt_positions;
    unsigned s = index % map.width, t = index / map.width;
    LMVhltPosition result{}; result.flags = 2;
    float lower[2], upper[2], origin[3]; const unsigned lattice[2] = {s, t};
    for (unsigned axis = 0; axis < 2; ++axis) {
        lower[axis] = __fadd_rn(map.start[axis], __fmul_rn((float)lattice[axis], map.step[axis]));
        upper[axis] = __fadd_rn(map.start[axis], __fmul_rn((float)(lattice[axis] + 1), map.step[axis]));
        origin[axis] = __double2float_rn(__dadd_rn((double)map.start[axis],
            __dmul_rn(__dadd_rn((double)lattice[axis], .5), (double)map.step[axis])));
    }
    origin[2] = 0;
    Zone zone, temporary; copy_polygon(zone, map.texture_winding);
    const float normals[4][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    const float distances[4] = {lower[0], -upper[0], lower[1], -upper[1]};
    for (unsigned i = 0; i < 4 && zone.count; ++i) {
        clip(zone, normals[i], distances[i], temporary, errors); copy_polygon(zone, temporary);
    }
    if (!zone.count) return result;
    const float nudges[12][2] = {{.1f,0},{-.1f,0},{0,.1f},{0,-.1f},{.3f,0},{-.3f,0},{0,.3f},{0,-.3f},
                                 {.3f,.3f},{-.3f,.3f},{-.3f,-.3f},{.3f,-.3f}};
    unsigned retries = map.fast ? 2 : 14;
    for (unsigned retry = 0; retry < retries; ++retry) {
        float point[3];
        if (retry == 1) zone_center(zone, point);
        else {
            for (unsigned c = 0; c < 3; ++c) point[c] = origin[c];
            if (retry >= 2) for (unsigned c = 0; c < 2; ++c)
                point[c] = __fadd_rn(__fmul_rn(nudges[retry - 2][c], map.step[c]), origin[c]);
            vhlt_trian::snap(&zone.point[0][0], zone.count, map.texture_normal, point);
        }
        if (!valid_position(map, point, world, normal_faces, normal_edges, result.position, errors)) continue;
        result.flags = retry ? 3u : 1u; result.s = point[0]; result.t = point[1]; break;
    }
    return result;
}
extern "C" __global__ void calculate_vhlt_positions(const LMVhltPositionMap *map_pointer,
    LMNativeTransferDeviceScene world, const LMNativeSmoothFace *normal_faces,
    const LMNativeSmoothEdge *normal_edges, unsigned first, unsigned count,
    LMVhltPosition *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    output[id] = calculate_vhlt_position(*map_pointer, first + id, world, normal_faces, normal_edges, errors);
}
extern "C" __global__ void calculate_vhlt_position_maps(const LMVhltPositionMap *maps, const unsigned *offsets,
    unsigned faces, LMNativeTransferDeviceScene world, const LMNativeSmoothFace *normal_faces,
    const LMNativeSmoothEdge *normal_edges, unsigned first, unsigned count, LMVhltPosition *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    unsigned index = first + id, low = 0, high = faces;
    while (low < high) {
        unsigned middle = low + (high - low) / 2;
        if (index >= offsets[middle + 1]) low = middle + 1; else high = middle;
    }
    if (low >= faces) { atomicOr(errors, 4u); return; }
    output[id] = calculate_vhlt_position(maps[low], index - offsets[low], world, normal_faces, normal_edges, errors);
}
