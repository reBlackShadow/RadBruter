// Tiled native transfer construction. The modern engines normalize each edge
// independently, so rows can be compacted on CUDA without a dense whole-map
// visibility matrix or repeated CPU visibility/weighting passes.
__device__ float native_patch_distance(const LMNativePatchGeometry &patch) {
    return __fadd_rn(patch.plane.distance, direct_dot(patch.plane.offset, patch.plane.normal));
}
__device__ void transfer_alternate_origin(const LMNativeTransferDeviceScene &scene,
    const float *position, const float *normal, const LMNativePatchGeometry &patch,
    float *origin, unsigned *errors) {
    const auto &c = scene.config.geometry;
    native_alternate_origin(position, normal, patch, scene.vertices, origin,
        scene.bsp, c.trace.nodes, scene.contents, c.leaves, scene.models, scene.opaque_nodes,
        scene.faces, scene.edges, scene.canvas, c.trace, errors);
}
__device__ bool native_transfer_segment(const LMNativeTransferDeviceScene &scene,
    const float *start, const float *end, float *attenuation, int &style,
    unsigned *errors, unsigned long long *counts) {
    float skyhit[3];
    atomicAdd(counts + 1, 1ull);
    if (native_world_trace(scene.nodes, scene.config.geometry.trace.nodes, start, end, skyhit, errors) != -1)
        return false;
    if (native_opaque_segment(scene.models, scene.opaque_nodes, scene.faces, scene.edges, scene.canvas,
                              start, end, scene.config.geometry.trace, attenuation, style, errors, &scene.studio)) return false;
    return true;
}
__device__ bool native_transfer_visible(const LMNativeTransferDeviceScene &scene,
    unsigned receiver, unsigned emitter, float *attenuation, int &style,
    unsigned *errors, unsigned long long *counts) {
    unsigned a = receiver, b = emitter;
    if (scene.config.method != 2 && a > b) { unsigned t = a; a = b; b = t; }
    const auto &from = scene.patches[a], &to = scene.patches[b];
    if (scene.config.method != 2) {
        if (from.plane.face >= to.plane.face || !from.leaf || from.leaf > scene.config.world_leaves ||
            !to.leaf || to.leaf >= scene.config.geometry.leaves) return false;
        if (scene.config.visbytes && scene.leaf_offsets[from.leaf] < 0) return false;
        unsigned bit = to.leaf - 1, width = (scene.config.geometry.leaves + 7) / 8;
        if (!(scene.pvs[(unsigned long long)from.leaf * width + (bit >> 3)] & (1u << (bit & 7)))) return false;
    }
    float distance1 = native_patch_distance(from), distance2 = native_patch_distance(to);
    if ((double)direct_dot(from.plane.origin, to.plane.normal) <= (double)distance2 + .04 - (double)from.emitter_range)
        return false;
    float delta[3], start[3], end[3];
    for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(from.plane.origin[c], to.plane.origin[c]);
    float distance = native_length(delta);
    if ((double)distance < (double)to.emitter_range - .04)
        transfer_alternate_origin(scene, from.plane.origin, from.plane.normal, to, end, errors);
    else for (unsigned c = 0; c < 3; ++c) end[c] = to.plane.origin[c];
    if ((double)direct_dot(end, from.plane.normal) <= (double)distance1 + .04) return false;
    if ((double)distance < (double)from.emitter_range - .04)
        transfer_alternate_origin(scene, to.plane.origin, to.plane.normal, from, start, errors);
    else for (unsigned c = 0; c < 3; ++c) start[c] = from.plane.origin[c];
    if ((double)direct_dot(start, to.plane.normal) <= (double)distance2 + .04) return false;
    if (!native_transfer_segment(scene, start, end, attenuation, style, errors, counts)) return false;
    bool white = true;
    for (unsigned c = 0; c < 3; ++c)
        if ((double)fabsf(__fsub_rn(attenuation[c], 1.0f)) > .001) white = false;
    if (!scene.config.shadows || (scene.config.method != 2 && white))
        attenuation[0] = attenuation[1] = attenuation[2] = 1.0f;
    return true;
}
__device__ bool native_back_visible(const LMNativeTransferDeviceScene &scene,
    const LMNativePatchGeometry &emitter, const float *position, const float *normal,
    float *attenuation, int &style, unsigned *errors, unsigned long long *counts) {
    if ((double)direct_dot(position, emitter.plane.normal) <= (double)native_patch_distance(emitter) + .04)
        return false;
    float delta[3], end[3];
    for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(position[c], emitter.plane.origin[c]);
    if ((double)native_length(delta) < (double)emitter.emitter_range - .04)
        transfer_alternate_origin(scene, position, normal, emitter, end, errors);
    else for (unsigned c = 0; c < 3; ++c) end[c] = emitter.plane.origin[c];
    if ((double)direct_dot(end, normal) <= (double)direct_dot(position, normal) + .04) return false;
    if (!native_transfer_segment(scene, position, end, attenuation, style, errors, counts)) return false;
    if (!scene.config.shadows) attenuation[0] = attenuation[1] = attenuation[2] = 1.0f;
    return true;
}
__device__ LMNativeTransfer native_transfer_pair(const LMNativeTransferDeviceScene &scene,
    unsigned receiver, unsigned emitter, unsigned *errors, unsigned long long *counts) {
    LMNativeTransfer result{};
    result.source = ~0u; result.style = -1;
    if (receiver == emitter) return result;
    const auto &from = scene.patches[receiver], &to = scene.patches[emitter];
    float attenuation[3]{1.0f, 1.0f, 1.0f}, position[3], normal[3];
    int style = -1;
    bool back = false;
    for (unsigned c = 0; c < 3; ++c) { position[c] = from.plane.origin[c]; normal[c] = from.plane.normal[c]; }
    if (!native_transfer_visible(scene, receiver, emitter, attenuation, style, errors, counts)) {
        if (!from.back) return result;
        double depth = -__dadd_rn((double)scene.config.translucent_depth, 1.0);
        for (unsigned c = 0; c < 3; ++c) {
            position[c] = __double2float_rn(__dadd_rn((double)from.plane.origin[c], __dmul_rn(depth, (double)from.plane.normal[c])));
            normal[c] = __fsub_rn(0.0f, from.plane.normal[c]);
        }
        if (!native_back_visible(scene, to, position, normal, attenuation, style, errors, counts)) return result;
        back = true;
    }
    float delta[3];
    for (unsigned c = 0; c < 3; ++c) {
        delta[c] = __fsub_rn(to.plane.origin[c], position[c]);
        delta[c] = __double2float_rn(__dadd_rn((double)delta[c], __dmul_rn(-.5, (double)to.plane.normal[c])));
    }
    float distance = native_normalize(delta);
    float dot1 = direct_dot(delta, normal), dot2 = -direct_dot(delta, to.plane.normal);
    bool behind = (double)dot1 <= .00001;
    if ((double)__fmul_rn(dot2, distance) <= .04) return result;
    if (!behind && (from.lighting_power != 1 || from.lighting_scale != 1))
        dot1 = __fmul_rn(from.lighting_scale, native_float_pow(dot1, from.lighting_power));
    float form = __fdiv_rn(__fmul_rn(dot1, dot2), __fmul_rn(distance, distance));
    if (__fmul_rn(form, to.plane.area) > .8f) form = __fdiv_rn(.8f, to.plane.area);
    if ((double)distance < (double)to.emitter_range - .04) {
        if (behind) form = 0;
        float area = native_sight_area(position, normal, to, scene.vertices, scene.sky_offsets,
            scene.sky_normals, scene.sky_weights, from.lighting_power, from.lighting_scale, errors);
        float fraction = __fmul_rn(__fsub_rn(__fdiv_rn(distance, to.emitter_range), .5f), 2.0f);
        fraction = fmaxf(0, fminf(1, fraction));
        form = __fadd_rn(__fmul_rn(fraction, form), __fmul_rn(__fsub_rn(1.0f, fraction), __fdiv_rn(area, to.plane.area)));
    } else if (behind) return result;
    form = __fmul_rn(form, to.exposure);
    float transfer[3];
    if (scene.config.rgb) {
        if (form <= 0) return result;
        for (unsigned c = 0; c < 3; ++c) {
            transfer[c] = __fmul_rn(form, attenuation[c]);
            if (from.back) transfer[c] = __fmul_rn(back ? from.translucent[c] : __fsub_rn(1.0f, from.translucent[c]), transfer[c]);
            transfer[c] = __fmul_rn(transfer[c], to.plane.area);
        }
    } else {
        float average = __fdiv_rn(__fadd_rn(__fadd_rn(attenuation[0], attenuation[1]), attenuation[2]), 3.0f);
        float value = __fmul_rn(form, average);
        if (from.back) {
            float amount = __fdiv_rn(__fadd_rn(__fadd_rn(from.translucent[0], from.translucent[1]), from.translucent[2]), 3.0f);
            value = __fmul_rn(value, back ? amount : __fsub_rn(1.0f, amount));
        }
        value = __fmul_rn(value, to.plane.area);
        if (value <= 0) return result;
        transfer[0] = transfer[1] = transfer[2] = value;
    }
    result.source = emitter; result.style = style;
    const float normalization = (float)(1.0 / 3.14159265358979323846);
    for (unsigned c = 0; c < 3; ++c) {
        result.weight[c] = __fmul_rn(transfer[c], normalization);
        if (!isfinite(result.weight[c])) atomicOr(errors, 1024u);
    }
    return result;
}
extern "C" __global__ void build_native_transfer_tile(LMNativeTransferDeviceScene scene,
    unsigned first_row, unsigned rows, LMNativeTransfer *dense, unsigned *errors, unsigned long long *counts) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned patches = scene.config.geometry.patches;
    if (i >= (unsigned long long)rows * patches) return;
    dense[i] = native_transfer_pair(scene, first_row + (unsigned)(i / patches), (unsigned)(i % patches), errors, counts);
}
extern "C" __global__ void count_native_transfer_tile(const LMNativeTransfer *dense,
    unsigned patches, unsigned rows, unsigned *counts) {
    unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned row = thread / 32, lane = thread & 31;
    if (row >= rows) return;
    unsigned count = 0;
    for (unsigned first = 0; first < patches; first += 32) {
        unsigned j = first + lane;
        bool accepted = j < patches && dense[(unsigned long long)row * patches + j].source != ~0u;
        count += __popc(__ballot_sync(0xffffffffu, accepted));
    }
    if (!lane) counts[row] = count;
}
extern "C" __global__ void compact_native_transfer_tile(const LMNativeTransfer *dense,
    unsigned patches, unsigned rows, const unsigned *offsets, LMNativeTransfer *output) {
    unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned row = thread / 32, lane = thread & 31;
    if (row >= rows) return;
    unsigned cursor = offsets[row];
    for (unsigned first = 0; first < patches; first += 32) {
        unsigned j = first + lane;
        bool accepted = j < patches && dense[(unsigned long long)row * patches + j].source != ~0u;
        unsigned mask = __ballot_sync(0xffffffffu, accepted);
        if (accepted) output[cursor + __popc(mask & ((1u << lane) - 1))] = dense[(unsigned long long)row * patches + j];
        cursor += __popc(mask);
    }
}
extern "C" __global__ void encode_native_transfers(LMNativeTransfer *transfers, unsigned count,
    unsigned rgb, unsigned codec, unsigned stride, unsigned char *encoded) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned words[4]{};
    auto &entry = transfers[i];
    if (rgb) {
        native_codec::vector_compress((native_codec::vector_type)codec, words, entry.weight, entry.weight + 1, entry.weight + 2);
        native_codec::vector_decompress((native_codec::vector_type)codec, words, entry.weight, entry.weight + 1, entry.weight + 2);
    } else {
        native_codec::float_compress((native_codec::float_type)codec, words, entry.weight);
        native_codec::float_decompress((native_codec::float_type)codec, words, entry.weight);
        entry.weight[1] = entry.weight[2] = entry.weight[0];
    }
    const auto *bytes = (const unsigned char *)words;
    for (unsigned b = 0; b < stride; ++b) encoded[(unsigned long long)i * stride + b] = bytes[b];
}
