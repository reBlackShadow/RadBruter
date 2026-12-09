// Native material configuration expressions. Parsing and definition routing
// stay in the reader; mixed float/double arithmetic follows the pinned source.
extern "C" __global__ void convert_vhlt_parameters(const LMVhltParameter *input, unsigned count, float *output) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    const auto &value = input[id]; float *result = output + size_t(id) * 3;
    result[0] = result[1] = result[2] = 0;
    if (value.operation == 0) {
        double angle = __dmul_rn(value.first, 3.14159265358979323846 / 180.0);
        result[0] = __double2float_rn(cos(angle));
    } else if (value.operation == 1) {
        float power = __double2float_rn(value.first);
        float scale = __double2float_rn(__ddiv_rn((double)__fadd_rn(1.f, power), 2.0));
        result[0] = power; result[1] = __double2float_rn(__dmul_rn(value.second, (double)scale));
    } else if (value.operation == 2) {
        result[0] = __fsub_rn(0.f, __double2float_rn(value.first));
    } else if (value.operation == 3) {
        result[0] = -__double2float_rn(value.first);
    } else if (value.operation == 4) {
        result[0] = __fsub_rn(__double2float_rn(value.first), __double2float_rn(value.second));
    } else if (value.operation == 5) {
        result[0] = __fmul_rn(__double2float_rn(value.first), 128.f);
    }
}

extern "C" __global__ void select_vhlt_texlight(LMVhltTexlightFace face, float *raw, unsigned points,
    const LMVhltTexlightCandidate *candidates, unsigned count, unsigned *selected) {
    if (blockIdx.x || threadIdx.x) return;
    points = vhlt_positions::clean_raw(raw, points);
    float center[3] = {0, 0, 0};
    for (unsigned i = 0; i < points; ++i)
        for (unsigned c = 0; c < 3; ++c) center[c] = __fadd_rn(raw[size_t(i) * 3 + c], center[c]);
    if (points) {
        float scale = __double2float_rn(__ddiv_rn(1.0, (double)points));
        for (unsigned c = 0; c < 3; ++c) center[c] = __fmul_rn(center[c], scale);
    }
    for (unsigned c = 0; c < 3; ++c) center[c] = __fadd_rn(center[c], face.offset[c]);
    unsigned found = ~0u; float best = -1;
    for (unsigned i = 0; i < count; ++i) {
        const auto &candidate = candidates[i]; float delta[3];
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(candidate.origin[c], center[c]);
        float distance = __double2float_rn(vhlt_patch::length(delta));
        if ((candidate.flags & 1) && distance > candidate.range) continue;
        if ((candidate.flags & 2) && fabs((double)direct_dot(delta, face.normal)) > (double)candidate.plane_range) continue;
        if (best >= 0 && distance > best) continue;
        found = i; best = distance;
    }
    *selected = found;
}
