extern "C" __global__ void prepare_native_copy_extents(const LMNativeCopyFace *faces, const float *vertices,
                                                       LMNativeCopyConfig config, LMNativeCopyExtent *extents,
                                                       unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.faces)
        return;
    const auto &face = faces[i];
    if (face.sky || face.light_offset < 0)
        return;
    if (face.original_grid) {
        for (unsigned t = 0; t < 2; ++t) {
            extents[i].mins[t] = face.grid_mins[t] * 16;
            extents[i].size[t] = face.grid_size[t] * 16;
        }
        return;
    }
    float mins[2]{999999, 999999}, maxs[2]{-99999, -99999};
    for (unsigned v = 0; v < face.count; ++v) {
        const float *point = vertices + (face.first + v) * 3;
        for (unsigned t = 0; t < 2; ++t) {
            const float *axis = face.extent_texture[t];
            double coordinate = __dadd_rn(__dmul_rn((double)point[0], (double)axis[0]),
                                          __dmul_rn((double)point[1], (double)axis[1]));
            coordinate = __dadd_rn(coordinate, __dmul_rn((double)point[2], (double)axis[2]));
            float value = __double2float_rn(__dadd_rn(coordinate, (double)axis[3]));
            if (value < mins[t])
                mins[t] = value;
            if (value > maxs[t])
                maxs[t] = value;
        }
    }
    for (unsigned t = 0; t < 2; ++t) {
        float low = floorf(__fdiv_rn(mins[t], 16.0f)), high = ceilf(__fdiv_rn(maxs[t], 16.0f));
        if (!isfinite(low) || !isfinite(high) || low < -134217720.0f || high > 134217720.0f || high < low ||
            (double)high - (double)low > 134217727.0) {
            atomicOr(errors, 1u);
            return;
        }
        extents[i].mins[t] = (int)low * 16;
        extents[i].size[t] = ((int)high - (int)low) * 16;
    }
}

extern "C" __global__ void
find_native_copy_samples(const LMNativeCopyNode *nodes, const LMNativeCopyFace *faces,
                         const LMNativeCopyExtent *extents, const LMNativeCopyQuery *queries,
                         LMNativeCopyConfig config, unsigned first, unsigned count, LMNativeCopyStack *stacks,
                         LMNativeCopySample *samples, unsigned *errors) {
    unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= count)
        return;
    unsigned index = first + task;
    const float *origin = index & 1 ? queries[index / 2].to : queries[index / 2].from;
    float start[3], end[3];
    for (unsigned c = 0; c < 3; ++c)
        start[c] = end[c] = origin[c];
    end[2] = __fsub_rn(end[2], 2048.0f);
    auto *stack = stacks + size_t(task) * config.nodes;
    unsigned depth = 0, visits = 0;
    int node = 0;
    LMNativeCopySample result{-1, 0, 0};
    for (;;) {
        while (node >= 0) {
            if ((unsigned)node >= config.nodes || ++visits > config.nodes) {
                atomicOr(errors, 2u);
                return;
            }
            const auto &entry = nodes[node];
            float front = __fsub_rn(direct_dot(start, entry.plane.normal), entry.plane.dist);
            float back = __fsub_rn(direct_dot(end, entry.plane.normal), entry.plane.dist);
            int side = front < 0;
            if ((back < 0) == side) {
                node = entry.plane.children[side];
                continue;
            }
            if (depth >= config.nodes) {
                atomicOr(errors, 4u);
                return;
            }
            float fraction = __fdiv_rn(front, __fsub_rn(front, back));
            auto &pending = stack[depth++];
            pending.node = node;
            pending.side = side;
            for (unsigned c = 0; c < 3; ++c) {
                pending.end[c] = end[c];
                pending.middle[c] = __fadd_rn(start[c], __fmul_rn(__fsub_rn(end[c], start[c]), fraction));
                end[c] = pending.middle[c];
            }
            node = entry.plane.children[side];
        }
        if (!depth)
            break;
        const auto pending = stack[--depth];
        const auto &entry = nodes[pending.node];
        for (unsigned f = 0; f < entry.count; ++f) {
            unsigned face_index = entry.first + f;
            const auto &face = faces[face_index];
            if (face.sky || face.light_offset < 0)
                continue;
            int coordinate[2];
            bool inside = true;
            for (unsigned t = 0; t < 2; ++t) {
                float value = __fadd_rn(direct_dot(pending.middle, face.texture[t]), face.texture[t][3]);
                coordinate[t] = (int)value - extents[face_index].mins[t];
                if (coordinate[t] < 0 || coordinate[t] > extents[face_index].size[t])
                    inside = false;
            }
            if (!inside)
                continue;
            int width = extents[face_index].size[0] / 16 + 1;
            result = {(int)face_index, (coordinate[0] >> 4) + width * (coordinate[1] >> 4),
                      width * (extents[face_index].size[1] / 16 + 1)};
            samples[index] = result;
            return;
        }
        node = entry.plane.children[!pending.side];
        for (unsigned c = 0; c < 3; ++c) {
            start[c] = pending.middle[c];
            end[c] = pending.end[c];
        }
    }
    samples[index] = result;
}

extern "C" __global__ void apply_native_copy_light(const LMNativeCopyFace *faces,
                                                   const LMNativeCopySample *samples,
                                                   LMNativeCopyConfig config, unsigned char *light,
                                                   int *counts, unsigned *errors) {
    if (blockIdx.x || threadIdx.x)
        return;
    // Entity order matters when a destination becomes a later copy's source.
    for (unsigned i = 0; i < config.queries; ++i) {
        const auto &from = samples[i * 2], &to = samples[i * 2 + 1];
        counts[i] = from.face < 0 ? -1 : to.face < 0 ? 0 : 1;
        if (from.face < 0 || to.face < 0)
            continue;
        const auto &source = faces[from.face], &destination = faces[to.face];
        for (unsigned d = 0; d < 4 && destination.styles[d] != 255; ++d)
            for (unsigned s = 0; s < 4 && source.styles[s] != 255; ++s) {
                if (destination.styles[d] != source.styles[s])
                    continue;
                unsigned long long source_at =
                    (unsigned)source.light_offset +
                    ((unsigned long long)from.sample + (unsigned long long)from.size * s) * 3;
                unsigned long long destination_at =
                    (unsigned)destination.light_offset +
                    ((unsigned long long)to.sample + (unsigned long long)to.size * d) * 3;
                if (source_at + 3 > config.bytes || destination_at + 3 > config.bytes) {
                    atomicOr(errors, 8u);
                    return;
                }
                for (unsigned c = 0; c < 3; ++c)
                    light[destination_at + c] = light[source_at + c];
                break;
            }
    }
}
