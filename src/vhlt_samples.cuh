// VL34 uses rounded float expressions for exact texture extents and separate
// double expressions for the legacy lightmap grid. Keep both conventions.
extern "C" __global__ void prepare_vhlt_sample_mappings(const LMVhltSampleFace *faces,
    const float *vertices, LMVhltSampleConfig c, LMVhltSampleMapping *mappings) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= c.faces) return;
    const auto &face = faces[id]; LMVhltSampleMapping out{};
    if (face.special) { mappings[id] = out; return; }
    float texture_normal[3]; native_cross(face.texture[1], face.texture[0], texture_normal);
    native_normalize(texture_normal);
    float distance_scale = direct_dot(texture_normal, face.normal);
    if (!distance_scale) { out.error = 1; mappings[id] = out; return; }
    if (distance_scale < 0) {
        distance_scale = -distance_scale;
        for (unsigned k = 0; k < 3; ++k) texture_normal[k] = __fsub_rn(0.f, texture_normal[k]);
    }
    distance_scale = __double2float_rn(__ddiv_rn(1.0, (double)distance_scale));
    for (unsigned axis = 0; axis < 2; ++axis) {
        for (unsigned k = 0; k < 3; ++k) out.worldtotex[axis][k] = face.texture[axis][k];
        native_cross(face.texture[!axis], face.normal, out.textoworld[axis]);
        float length = direct_dot(out.textoworld[axis], out.worldtotex[axis]);
        if (!length) { out.error = 1; mappings[id] = out; return; }
        float scale = __fdiv_rn(1.f, length);
        for (unsigned k = 0; k < 3; ++k) out.textoworld[axis][k] = __fmul_rn(out.textoworld[axis][k], scale);
    }
    for (unsigned k = 0; k < 3; ++k)
        out.origin[k] = __fsub_rn(__fmul_rn(-face.texture[0][3], out.textoworld[0][k]),
                                 __fmul_rn(face.texture[1][3], out.textoworld[1][k]));
    float distance = __fmul_rn(__fsub_rn(direct_dot(out.origin, face.normal), face.distance), distance_scale);
    for (unsigned k = 0; k < 3; ++k) {
        out.origin[k] = __fadd_rn(out.origin[k], __fmul_rn(-distance, texture_normal[k]));
        out.normal[k] = texture_normal[k];
    }
    float canonical_min[2] = {999999,999999}, canonical_max[2] = {-99999,-99999};
    for (unsigned axis = 0; axis < 2; ++axis) { out.exact_mins[axis] = 99999999.f; out.exact_maxs[axis] = -99999999.f; }
    for (unsigned i = 0; i < face.count; ++i) {
        const float *point = vertices + size_t(face.first + i) * 3;
        for (unsigned axis = 0; axis < 2; ++axis) {
            float value = __fadd_rn(direct_dot(point, face.texture[axis]), face.texture[axis][3]);
            if (value < out.exact_mins[axis]) out.exact_mins[axis] = value;
            if (value > out.exact_maxs[axis]) out.exact_maxs[axis] = value;
            double exact = __dmul_rn((double)point[0], (double)face.canonical_texture[axis][0]);
            exact = __dadd_rn(exact, __dmul_rn((double)point[1], (double)face.canonical_texture[axis][1]));
            exact = __dadd_rn(exact, __dmul_rn((double)point[2], (double)face.canonical_texture[axis][2]));
            value = __double2float_rn(__dadd_rn(exact, (double)face.canonical_texture[axis][3]));
            if (value < canonical_min[axis]) canonical_min[axis] = value;
            if (value > canonical_max[axis]) canonical_max[axis] = value;
        }
    }
    for (unsigned axis = 0; axis < 2; ++axis) {
        double minimum = floor((double)__fdiv_rn(canonical_min[axis], 16.f));
        double maximum = ceil((double)__fdiv_rn(canonical_max[axis], 16.f));
        if (minimum < -134217728.0 || maximum > 134217727.0) out.error |= 2;
        out.mins[axis] = face.original_grid ? face.mins[axis] : (int)minimum;
        out.size[axis] = face.original_grid ? face.size[axis] : (int)maximum - out.mins[axis];
        if (out.size[axis] < 0 || (unsigned)out.size[axis] > c.max_extent) out.error |= 2;
    }
    out.density = c.extra && !c.fastmode ? 3 : 1;
    double half = __dadd_rn(__dmul_rn(__dmul_rn(.5, (double)c.blur), (double)out.density), -.5);
    double side = ceil(__dmul_rn(half, __dadd_rn(1.0, -.00001)));
    if (side < 0 || side > 65536) out.error |= 4;
    out.side = out.offset = (unsigned)side;
    out.width = unsigned(out.size[0]) * out.density + 1 + 2 * out.side;
    out.height = unsigned(out.size[1]) * out.density + 1 + 2 * out.side;
    mappings[id] = out;
}
__device__ LMVhltCacheCoordinate vhlt_cache_coordinate(LMVhltSampleMapping m, unsigned i) {
    LMVhltCacheCoordinate out{};
    out.s = __fdiv_rn((float)(int(i % m.width) - int(m.offset)), (float)m.density);
    out.t = __fdiv_rn((float)(int(i / m.width) - int(m.offset)), (float)m.density);
    out.s_vec = __fadd_rn((float)(m.mins[0] * 16), __fmul_rn(out.s, 16.f));
    out.t_vec = __fadd_rn((float)(m.mins[1] * 16), __fmul_rn(out.t, 16.f));
    float coordinate[2] = {out.s,out.t};
    double reach = __ddiv_rn(__dadd_rn((double)m.side, .5), (double)m.density);
    for (unsigned axis = 0; axis < 2; ++axis) {
        int nearest = (int)floor(__dadd_rn((double)coordinate[axis], .5));
        out.nearest[axis] = nearest < 0 ? 0 : nearest > m.size[axis] ? m.size[axis] : nearest;
        double lower = ceil(__dadd_rn((double)coordinate[axis], -reach));
        double upper = floor(__dadd_rn((double)coordinate[axis], reach));
        out.square[0][axis] = __double2float_rn(__dadd_rn(__dadd_rn((double)(m.mins[axis] * 16), __dmul_rn(lower,16.0)),-16.0));
        out.square[1][axis] = __double2float_rn(__dadd_rn(__dadd_rn((double)(m.mins[axis] * 16), __dmul_rn(upper,16.0)),16.0));
    }
    return out;
}
extern "C" __global__ void build_vhlt_cache_coordinates(LMVhltSampleMapping m, unsigned first,
    unsigned count, LMVhltCacheCoordinate *output) {
    unsigned local = blockIdx.x * blockDim.x + threadIdx.x; if (local >= count) return;
    output[local] = vhlt_cache_coordinate(m, first + local);
}
extern "C" __global__ void build_vhlt_coordinate_batches(const LMVhltCoordinateJob *jobs, unsigned count,
    unsigned long long points, LMVhltCacheCoordinate *output) {
    unsigned long long id = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; if (id >= points) return;
    unsigned low = 0, high = count;
    while (low < high) {
        unsigned middle = low + (high - low) / 2;
        if (id >= jobs[middle].first + (unsigned long long)jobs[middle].mapping.width * jobs[middle].mapping.height) low = middle + 1;
        else high = middle;
    }
    output[id] = vhlt_cache_coordinate(jobs[low].mapping, (unsigned)(id - jobs[low].first));
}
