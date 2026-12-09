// Complete ZHLT face processing after direct-query evaluation. Each face owns
// its patches, so keeping its original sample/query/patch order needs no atomics.
// The uncommon >64-style scene is evaluated on-device in face order. Keeping
// four face slots resident reproduces admission without an unbounded query buffer.
extern "C" __global__ void evaluate_zhlt_wide_faces(LMNativeDirectDeviceScene scene,
    const LMNativeDirectQuery *queries, const LMNativeDirectFaceRange *ranges, unsigned count,
    unsigned char *face_styles, LMNativeDirectValue *values, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const auto &range = ranges[id];
    unsigned char styles[4];
    for (unsigned s = 0; s < 4; ++s) styles[s] = face_styles[range.face * 4 + s];
    if (styles[0] == 255) styles[0] = 0;
    scene.config.face_batch = 0;
    for (unsigned q = range.first; q < range.first + range.count; ++q) {
        const auto &query = queries[q];
        LMNativeDirectValue result{};
        for (unsigned s = 0; s < 64; ++s) result.styles[s] = s < 4 ? styles[s] : 255;
        const auto *pvs = scene.pvs_table + (unsigned long long)query.pvs_row * scene.config.pvs_stride;
        int sky = -1;
        for (unsigned i = 0; i < scene.config.lights; ++i) {
            const auto &light = scene.lights[i];
            if (!zhlt_light_visible(scene, light, pvs)) continue;
            if (light.type == 3) { if (sky >= 0) continue; sky = (int)i; }
            float added[3]{};
            if (zhlt_direct_light(scene, query, light, added, errors)) legacy_direct_add(result, light.style, added, 4);
        }
        if (sky >= 0 && scene.config.indirect_sun != 0)
            zhlt_indirect_sun(scene, query, scene.lights[sky], result, errors);
        while (result.count < 4 && result.styles[result.count] != 255) ++result.count;
        for (unsigned s = 0; s < result.count; ++s) for (unsigned c = 0; c < 3; ++c)
            if (!isfinite(result.light[s][c])) atomicOr(errors, 1u);
        for (unsigned s = 0; s < 4; ++s) styles[s] = result.styles[s];
        values[q] = result;
    }
    for (unsigned s = 0; s < 4; ++s) face_styles[range.face * 4 + s] = styles[s];
}
extern "C" __global__ void zhlt_face_patch_bounds(const LMZhltFaceLightPatch *patches,
    const float *vertices, unsigned count, float *bounds) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const auto &patch = patches[id];
    for (unsigned c = 0; c < 3; ++c) {
        float low = vertices[patch.first * 3 + c], high = low;
        for (unsigned j = 1; j < patch.count; ++j) {
            float value = vertices[(patch.first + j) * 3 + c];
            if (value < low) low = value;
            if (value > high) high = value;
        }
        bounds[id * 6 + c] = low; bounds[id * 6 + 3 + c] = high;
    }
}
__device__ unsigned zhlt_face_style(unsigned char *styles, unsigned style) {
    unsigned slot = 0;
    while (slot < 4 && styles[slot] != 255 && styles[slot] != style) ++slot;
    if (slot < 4) styles[slot] = (unsigned char)style;
    return slot;
}
extern "C" __global__ void finish_zhlt_facelights(LMZhltFaceLightConfig config,
    const LMZhltFaceLightFace *faces, LMZhltFaceLightPatch *patches, const float *points,
    const float *bounds, const unsigned *indices, const unsigned *weights, const unsigned *offsets,
    const unsigned char *styles, const float *light, LMZhltFaceLightValue *output,
    LMZhltFaceLightResult *results, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= config.faces) return;
    const auto &face = faces[id];
    LMZhltFaceLightResult result{};
    for (unsigned s = 0; s < 4; ++s) result.styles[s] = 255;
    if (face.special) { results[id] = result; return; }
    result.styles[0] = 0;
    unsigned taps = config.extra ? 9 : 1;
    float transmission = __double2float_rn(__dsub_rn(1.0, (double)face.transparency));
    if (transmission < 0) transmission = 0;
    if (transmission > 1) transmission = 1;
    for (unsigned sample = 0; sample < face.count; ++sample) {
        LMZhltFaceLightValue value{};
        unsigned total_weight = 0;
        for (unsigned tap = 0; tap < taps; ++tap) {
            unsigned query = face.query_first + sample * taps + tap;
            unsigned weight = weights[query];
            if (!weight) continue;
            float added[4][3]{};
            for (unsigned j = offsets[query]; j < offsets[query + 1]; ++j) {
                unsigned slot = zhlt_face_style(result.styles, styles[j]);
                if (slot == 4) { result.warnings |= 1; continue; }
                for (unsigned c = 0; c < 3; ++c) added[slot][c] = light[j * 3 + c];
            }
            for (unsigned slot = 0; slot < 4 && result.styles[slot] != 255; ++slot)
                for (unsigned c = 0; c < 3; ++c)
                    value.light[slot][c] = config.extra
                        ? __fadd_rn(value.light[slot][c], __fmul_rn(added[slot][c], (float)weight))
                        : added[slot][c];
            total_weight += weight;
        }
        if (!total_weight) { atomicOr(errors, 1u); return; }
        for (unsigned slot = 0; slot < 4 && result.styles[slot] != 255; ++slot) {
            for (unsigned c = 0; c < 3; ++c) {
                if (config.extra) value.light[slot][c] = __double2float_rn(__dmul_rn(
                    (double)value.light[slot][c], __ddiv_rn(1.0, (double)total_weight)));
                if (face.transparency != 0) value.light[slot][c] = __fmul_rn(value.light[slot][c], transmission);
            }
            if (!config.bounces) continue;
            const float *position = points + (face.first + sample) * 3;
            for (unsigned j = 0; j < face.patch_count; ++j) {
                unsigned index = indices[face.patch_first + j];
                bool inside = true;
                for (unsigned c = 0; c < 3; ++c)
                    if (bounds[index * 6 + c] > __fadd_rn(position[c], 16.0f) ||
                        bounds[index * 6 + 3 + c] < __fsub_rn(position[c], 16.0f)) inside = false;
                if (!inside) continue;
                auto &patch = patches[index];
                unsigned patch_slot = 0;
                while (patch_slot < 4 && patch.styles[patch_slot] != 255 && patch.styles[patch_slot] != result.styles[slot]) ++patch_slot;
                if (patch_slot == 4) { result.warnings |= 2; continue; }
                patch.styles[patch_slot] = result.styles[slot];
                ++patch.samples[patch_slot];
                for (unsigned c = 0; c < 3; ++c)
                    patch.samplelight[patch_slot][c] = __fadd_rn(patch.samplelight[patch_slot][c], value.light[slot][c]);
            }
        }
        output[face.first + sample] = value;
    }
    if (config.bounces) for (unsigned j = 0; j < face.patch_count; ++j) {
        auto &patch = patches[indices[face.patch_first + j]];
        for (unsigned slot = 0; slot < 4 && patch.styles[slot] != 255; ++slot) {
            if (!patch.samples[slot]) continue;
            float reciprocal = __fdiv_rn(1.0f, (float)patch.samples[slot]);
            for (unsigned c = 0; c < 3; ++c) {
                float value = __fmul_rn(patch.samplelight[slot][c], reciprocal);
                patch.total[slot][c] = __fadd_rn(patch.total[slot][c], value);
                patch.direct[slot][c] = __fadd_rn(patch.direct[slot][c], value);
            }
        }
    }
    if (config.ambient[0] || config.ambient[1] || config.ambient[2]) {
        for (unsigned slot = 0; slot < 4 && result.styles[slot] != 255; ++slot) if (!result.styles[slot]) {
            for (unsigned i = 0; i < face.count; ++i) for (unsigned c = 0; c < 3; ++c)
                output[face.first + i].light[slot][c] = __fadd_rn(output[face.first + i].light[slot][c], config.ambient[c]);
            break;
        }
    }
    if (config.circus) {
        unsigned amount = 7;
        while (amount > 1 && face.count && face.count % amount == 0) --amount;
        if (amount < 2) amount = 7;
        const float colors[7][3] = {{100000,100000,100000},{100000,0,0},{0,100000,0},
            {0,0,100000},{0,100000,100000},{100000,0,100000},{100000,100000,0}};
        for (unsigned slot = 0; slot < 4 && result.styles[slot] != 255; ++slot) if (!result.styles[slot]) {
            for (unsigned i = 0; i < face.count; ++i) {
                auto &value = output[face.first + i];
                if (value.light[slot][0] || value.light[slot][1] || value.light[slot][2]) continue;
                for (unsigned c = 0; c < 3; ++c) value.light[slot][c] = __fadd_rn(value.light[slot][c], colors[i % amount][c]);
            }
            break;
        }
    }
    for (unsigned i = 0; i < face.count; ++i) for (unsigned c = 0; c < 3; ++c)
        output[face.first + i].before_emission[c] = output[face.first + i].light[0][c];
    if (face.patch_count) {
        const auto &patch = patches[indices[face.patch_first]];
        unsigned slot = zhlt_face_style(result.styles, (unsigned)patch.emitstyle);
        if (slot == 4) result.warnings |= 4;
        else for (unsigned i = 0; i < face.count; ++i) for (unsigned c = 0; c < 3; ++c)
            output[face.first + i].light[slot][c] = __fadd_rn(output[face.first + i].light[slot][c], patch.baselight[c]);
    }
    for (unsigned i = 0; i < face.count; ++i) for (unsigned slot = 0; slot < 4; ++slot)
        for (unsigned c = 0; c < 3; ++c) if (!isfinite(output[face.first + i].light[slot][c])) atomicOr(errors, 2u);
    results[id] = result;
}
