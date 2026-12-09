// Explicit GPU copies keep working sets in VRAM while retaining the mapped
// staging transport needed by hosts where driver byte-copy roundtrips fail.
extern "C" __global__ void copy_buffer(const unsigned char *source, unsigned char *destination,
                                      unsigned long long size) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if (((unsigned long long)source | (unsigned long long)destination) & (alignof(uint4) - 1)) {
        for (unsigned long long i = index; i < size; i += stride) destination[i] = source[i];
        return;
    }
    unsigned long long vectors = size / sizeof(uint4);
    for (unsigned long long i = index; i < vectors; i += stride)
        ((uint4 *)destination)[i] = ((const uint4 *)source)[i];
    for (unsigned long long i = vectors * sizeof(uint4) + index; i < size; i += stride)
        destination[i] = source[i];
}
extern "C" __global__ void fill_buffer(unsigned char *destination, unsigned long long size,
                                      unsigned int value) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long vectors = size / sizeof(uint4);
    unsigned int word = value * 0x01010101u;
    uint4 packed{word, word, word, word};
    for (unsigned long long i = index; i < vectors; i += stride)
        ((uint4 *)destination)[i] = packed;
    for (unsigned long long i = vectors * sizeof(uint4) + index; i < size; i += stride)
        destination[i] = (unsigned char)value;
}

// Preserve QRAD's transfer order and separately rounded float operations.
// Each thread computes one receiving patch/channel; no unordered reductions.
extern "C" __global__ void gather_light(const unsigned int *offsets, const unsigned int *transfers,
                                        const float *emission, float *result, unsigned int patches) {
    unsigned int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= patches * 3)
        return;
    unsigned int patch = channel / 3;
    unsigned int c = channel % 3;
    float sum = 0;
    for (unsigned int i = offsets[patch]; i < offsets[patch + 1]; ++i) {
        unsigned int transfer = transfers[i];
        unsigned int source = transfer & 65535u;
        float weight = float(transfer >> 16);
        sum = __fadd_rn(sum, __fmul_rn(emission[source * 3 + c], weight));
    }
    result[channel] = sum;
}

extern "C" __global__ void initialize_qrad_bounces(const LMQradBouncePatch *patches,
                                                   float *emission, unsigned count, double scale) {
    unsigned component = blockIdx.x * blockDim.x + threadIdx.x;
    if (component < count * 3)
        emission[component] = __double2float_rn(
            __dmul_rn((double)patches[component / 3].total[component % 3], scale));
}
extern "C" __global__ void collect_qrad_bounce(LMQradBouncePatch *patches, const float *added,
                                              float *emission, unsigned count, double scale, unsigned last) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    auto &patch = patches[row];
    bool subtract = last && (patch.direct[0] != 0 || patch.direct[1] != 0 || patch.direct[2] != 0);
    for (unsigned c = 0; c < 3; ++c) {
        unsigned index = row * 3 + c;
        if (patch.sky) {
            emission[index] = 0;
        } else {
            patch.total[c] = __fadd_rn(patch.total[c], added[index]);
            emission[index] = __double2float_rn(__dmul_rn((double)added[index], scale));
        }
        if (subtract)
            patch.total[c] = __fsub_rn(patch.total[c], patch.direct[c]);
    }
}

// Each receiving patch retains the upstream source/slot addition order.
extern "C" __global__ void gather_native(const unsigned int *offsets, const LMNativeTransfer *transfers,
                                         const LMNativePatch *patches, float *result, unsigned int count,
                                         unsigned int mode, unsigned int bounce_dynamic) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const LMNativePatch &dest = patches[row];
    float sums[64][3] = {};
    if (mode)
        for (unsigned int s = 0; s < 4 && dest.totalstyle[s] != 255; ++s)
            for (int c = 0; c < 3; ++c)
                sums[dest.totalstyle[s]][c] = __fadd_rn(sums[dest.totalstyle[s]][c], dest.total[s][c]);
    for (unsigned int i = offsets[row]; i < offsets[row + 1]; ++i) {
        const LMNativeTransfer &t = transfers[i];
        const LMNativePatch &source = patches[t.source];
        for (unsigned int pass = mode ? 0 : 1; pass < 2; ++pass) {
            const unsigned char *styles = pass ? source.totalstyle : source.directstyle;
            for (unsigned int s = 0; s < 4 && styles[s] != 255; ++s) {
                if (!mode && !bounce_dynamic && s)
                    break;
                int style = styles[s];
                if (mode) {
                    if (source.bouncestyle != -1) {
                        if (style != 0 && style != source.bouncestyle)
                            continue;
                        style = source.bouncestyle;
                    }
                    if (t.style != -1) {
                        if (style != 0 && style != t.style)
                            continue;
                        style = t.style;
                    }
                } else {
                    unsigned int slot = 0;
                    while (slot < 4 && dest.totalstyle[slot] != style)
                        ++slot;
                    if (slot == 4)
                        continue;
                    style = slot;
                }
                float value[3];
                for (int c = 0; c < 3; ++c) {
                    value[c] = __fmul_rn(pass ? source.emission[s][c] : source.direct[s][c], t.weight[c]);
                    if (mode)
                        value[c] = __fmul_rn(value[c], source.reflectivity[c]);
                }
                if (isfinite(value[0]) && isfinite(value[1]) && isfinite(value[2]))
                    for (int c = 0; c < 3; ++c)
                        sums[style][c] = __fadd_rn(sums[style][c], value[c]);
            }
        }
    }
    unsigned int styles = mode ? 64 : 4;
    for (unsigned int s = 0; s < styles; ++s)
        for (int c = 0; c < 3; ++c)
            result[(row * styles + s) * 3 + c] = sums[s][c];
}

extern "C" __global__ void initialize_native_bounces(LMNativePatch *patches, unsigned count,
                                                     unsigned mode, double transfer_scale,
                                                     unsigned *style_state) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    auto &p = patches[row];
    if (!mode && (p.totalstyle[0] != 0 || p.totalstyle[1] != 255))
        atomicOr(style_state, 2u);
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned c = 0; c < 3; ++c)
            p.emission[s][c] = p.totalstyle[s] == 255 ? 0.0f : mode ? p.total[s][c]
                : __double2float_rn(__dmul_rn((double)p.total[s][c], transfer_scale));
}
// Independent receiving channels keep their exact transfer/pass/style order.
// The complete RGB finite check still precedes each channel's native addition.
template<bool SingleStyle>
__device__ void gather_modern_native_channel(const unsigned *offsets, const LMNativeTransfer *transfers,
    const LMNativePatch *patches, float *result, unsigned count) {
    unsigned task = blockIdx.x * blockDim.x + threadIdx.x; if (task >= count * 3) return;
    unsigned row = task / 3, channel = task % 3; const auto &dest = patches[row]; float sums[SingleStyle ? 1 : 64]{};
    for (unsigned s = 0; s < 4 && dest.totalstyle[s] != 255; ++s)
        sums[SingleStyle ? 0 : dest.totalstyle[s]] = __fadd_rn(sums[SingleStyle ? 0 : dest.totalstyle[s]], dest.total[s][channel]);
    for (unsigned i = offsets[row]; i < offsets[row + 1]; ++i) {
        const auto &transfer = transfers[i]; const auto &source = patches[transfer.source];
        for (unsigned pass = 0; pass < 2; ++pass) {
            const unsigned char *styles = pass ? source.totalstyle : source.directstyle;
            for (unsigned s = 0; s < 4 && styles[s] != 255; ++s) {
                int style = styles[s];
                if (source.bouncestyle != -1) {
                    if (style != 0 && style != source.bouncestyle) continue; style = source.bouncestyle;
                }
                if (transfer.style != -1) {
                    if (style != 0 && style != transfer.style) continue; style = transfer.style;
                }
                float value[3];
                for (unsigned c = 0; c < 3; ++c) {
                    value[c] = __fmul_rn(pass ? source.emission[s][c] : source.direct[s][c], transfer.weight[c]);
                    value[c] = __fmul_rn(value[c], source.reflectivity[c]);
                }
                if (isfinite(value[0]) && isfinite(value[1]) && isfinite(value[2]))
                    sums[SingleStyle ? 0 : style] = __fadd_rn(sums[SingleStyle ? 0 : style], value[channel]);
            }
        }
    }
    for (unsigned s = 0; s < 64; ++s) {
        if constexpr (SingleStyle) result[(row * 64 + s) * 3 + channel] = s ? 0.0f : sums[0];
        else result[(row * 64 + s) * 3 + channel] = sums[s];
    }
}
extern "C" __global__ void gather_modern_native_channels(const unsigned *offsets, const LMNativeTransfer *transfers,
    const LMNativePatch *patches, float *result, unsigned count, unsigned single_style) {
    if (single_style) gather_modern_native_channel<true>(offsets, transfers, patches, result, count);
    else gather_modern_native_channel<false>(offsets, transfers, patches, result, count);
}
extern "C" __global__ void reset_native_style_changes(unsigned *state) {
    if (!blockIdx.x && !threadIdx.x)
        *state &= 2u;
}

// Most ZHLT passes already have fixed style slots. Check that on the GPU so
// only passes introducing styles need the original ordered style propagation.
extern "C" __global__ void detect_native_style_changes(const unsigned *offsets,
                                                       const LMNativeTransfer *transfers,
                                                       const LMNativePatch *patches, unsigned count,
                                                       unsigned dynamic, unsigned *changed) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count || !(*changed & 2u))
        return;
    unsigned occupied = 0;
    while (occupied < 4 && patches[row].totalstyle[occupied] != 255) ++occupied;
    if (occupied == 4) return;
    for (unsigned i = offsets[row]; i < offsets[row + 1]; ++i) {
        const auto &source = patches[transfers[i].source];
        for (unsigned s = 0; s < 4 && source.totalstyle[s] != 255; ++s) {
            if (!dynamic && s)
                break;
            unsigned dest = 0;
            while (dest < 4 && patches[row].totalstyle[dest] != source.totalstyle[s])
                ++dest;
            if (dest == 4) {
                atomicOr(changed, 1u);
                return;
            }
        }
    }
}
extern "C" __global__ void resolve_native_styles(const unsigned *offsets,
                                                const LMNativeTransfer *transfers,
                                                LMNativePatch *patches, unsigned count,
                                                unsigned dynamic, const unsigned *changed) {
    if (blockIdx.x || !(*changed & 1u))
        return;
    // Match the uncached reference's ascending patch/transfer/style order.
    // Newly introduced source slots emit zero until the next bounce.
    // No propagation step can introduce a style absent from this union.
    // Finished rows need no more scans: their slots already contain every
    // possible style, or all four slots are occupied. Keep source order for
    // every row that can still acquire a style.
    // One warp advances through rows in reference order. Its lanes find each
    // style's first transfer/slot occurrence in parallel; integer minima are
    // order-independent, while admission still follows those exact ordinals.
    constexpr unsigned mask = 0xffffffffu;
    unsigned lane = threadIdx.x;
    __shared__ unsigned all_styles[8], first[256];
    if (lane < 8) all_styles[lane] = 0;
    __syncwarp(mask);
    for (unsigned row = lane; row < count; row += 32)
        for (unsigned s = 0; s < 4 && patches[row].totalstyle[s] != 255; ++s) {
            unsigned style = patches[row].totalstyle[s];
            atomicOr(&all_styles[style / 32], 1u << (style % 32));
        }
    __syncwarp(mask);
    for (unsigned row = 0; row < count; ++row) {
        unsigned missing[8], slots = 0;
        for (unsigned i = 0; i < 8; ++i) missing[i] = all_styles[i];
        for (; slots < 4 && patches[row].totalstyle[slots] != 255; ++slots) {
            unsigned style = patches[row].totalstyle[slots];
            missing[style / 32] &= ~(1u << (style % 32));
        }
        unsigned remaining = 0;
        for (unsigned i = 0; i < 8; ++i) remaining |= missing[i];
        if (slots == 4 || !remaining) continue;
        for (unsigned style = lane; style < 256; style += 32) first[style] = ~0u;
        __syncwarp(mask);
        unsigned begin = offsets[row];
        for (unsigned i = begin + lane; i < offsets[row + 1]; i += 32) {
            const auto &source = patches[transfers[i].source];
            for (unsigned s = 0; s < 4 && source.totalstyle[s] != 255; ++s) {
                if (!dynamic && s)
                    break;
                unsigned style = source.totalstyle[s];
                if (missing[style / 32] & (1u << (style % 32)))
                    atomicMin(&first[style], (i - begin) * 4 + s);
            }
        }
        __syncwarp(mask);
        while (slots < 4) {
            unsigned long long earliest = ~0ull;
            for (unsigned style = lane; style < 255; style += 32)
                if (first[style] != ~0u) {
                    unsigned long long ordinal = ((unsigned long long)first[style] << 8) | style;
                    if (ordinal < earliest) earliest = ordinal;
                }
            for (unsigned step = 16; step; step >>= 1) {
                auto other = __shfl_down_sync(mask, earliest, step);
                if (other < earliest) earliest = other;
            }
            earliest = __shfl_sync(mask, earliest, 0);
            if (earliest == ~0ull) break;
            unsigned style = (unsigned)(earliest & 255);
            if (!lane) { patches[row].totalstyle[slots] = (unsigned char)style; first[style] = ~0u; }
            ++slots;
            __syncwarp(mask);
        }
        __syncwarp(mask);
    }
}
extern "C" __global__ void collect_native_bounce(LMNativePatch *patches, const float *sums,
                                                unsigned count, unsigned mode,
                                                double epsilon, double transfer_scale, unsigned last) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    auto &p = patches[row];
    if (!mode) {
        for (unsigned s = 0; s < 4 && p.totalstyle[s] != 255; ++s)
            for (unsigned c = 0; c < 3; ++c) {
                float added = sums[(row * 4 + s) * 3 + c];
                p.total[s][c] = __fadd_rn(p.total[s][c], added);
                p.emission[s][c] = __double2float_rn(__dmul_rn((double)added, transfer_scale));
                if (last)
                    p.total[s][c] = __fsub_rn(p.total[s][c], p.direct[s][c]);
            }
        return;
    }
    float peaks[64];
    for (unsigned s = 0; s < 64; ++s) {
        const float *value = sums + (row * 64 + s) * 3;
        peaks[s] = fmaxf(value[0], fmaxf(value[1], value[2]));
    }
    unsigned char styles[4];
    float base[4][3]{};
    for (unsigned slot = 0; slot < 4; ++slot) {
        unsigned selected = slot ? 255 : 0;
        if (slot) {
            float best = 0;
            for (unsigned s = 1; s < 64; ++s)
                if ((double)peaks[s] > __dadd_rn((double)best, epsilon)) {
                    best = peaks[s];
                    selected = s;
                }
        }
        styles[slot] = (unsigned char)selected;
        if (selected != 255) {
            peaks[selected] = 0;
            for (unsigned old = 0; old < 4 && p.totalstyle[old] != 255; ++old)
                if (p.totalstyle[old] == selected) {
                    for (unsigned c = 0; c < 3; ++c)
                        base[slot][c] = p.total[old][c];
                    break;
                }
        }
    }
    for (unsigned slot = 0; slot < 4; ++slot) {
        p.totalstyle[slot] = styles[slot];
        if (styles[slot] != 255)
            for (unsigned c = 0; c < 3; ++c) {
                p.emission[slot][c] = sums[(row * 64 + styles[slot]) * 3 + c];
                p.total[slot][c] = last ? p.emission[slot][c] : base[slot][c];
            }
    }
}

// Return only certified float-rounding decisions. Boundary cases go back to
// QRAD's x87 reference tracer, rather than accepting a different shadow edge.
__device__ float stable_float(double value, double error, bool &certain) {
    float lo = __double2float_rn(__dadd_rn(value, -error));
    float hi = __double2float_rn(__dadd_rn(value, error));
    if (lo != hi)
        certain = false;
    return __double2float_rn(value);
}

__device__ int trace_visibility(const LMTraceNode *nodes, unsigned node_count, const float *start,
                                const float *end, int root = 0, int target = -1) {
    struct Segment {
        int node;
        float a[3], b[3];
    } stack[256];
    int pending = 1;
    stack[0].node = root;
    for (int c = 0; c < 3; ++c) {
        stack[0].a[c] = start[c];
        stack[0].b[c] = end[c];
    }
    unsigned visits = 0;
    while (pending) {
        Segment s = stack[--pending];
        for (;;) {
            if (++visits > node_count * 4 + 64)
                return 2;
            if (s.node == -2 || s.node == -6)
                return s.node == target ? 1 : 0;
            if (s.node < 0)
                break;
            if ((unsigned)s.node >= node_count)
                return 2;
            const LMTraceNode &node = nodes[s.node];
            float front, back;
            bool certain = true;
            if (node.type >= 0 && node.type < 3) {
                front = __double2float_rn(__dadd_rn((double)s.a[node.type], -double(node.dist)));
                back = __double2float_rn(__dadd_rn((double)s.b[node.type], -double(node.dist)));
            } else {
#ifdef LM_WINDOWS_ARITHMETIC
                // Match the individual float operations in MSVC's x64 C engine.
                front = __fsub_rn(__fadd_rn(__fadd_rn(__fmul_rn(s.a[0], node.normal[0]),
                    __fmul_rn(s.a[1], node.normal[1])), __fmul_rn(s.a[2], node.normal[2])), node.dist);
                back = __fsub_rn(__fadd_rn(__fadd_rn(__fmul_rn(s.b[0], node.normal[0]),
                    __fmul_rn(s.b[1], node.normal[1])), __fmul_rn(s.b[2], node.normal[2])), node.dist);
#else
                double f = -double(node.dist), b = f, magnitude = fabs(f);
                for (int c = 0; c < 3; ++c) {
                    f = __dadd_rn(f, __dmul_rn((double)s.a[c], node.normal[c]));
                    b = __dadd_rn(b, __dmul_rn((double)s.b[c], node.normal[c]));
                    magnitude +=
                        fabs((double)s.a[c] * node.normal[c]) + fabs((double)s.b[c] * node.normal[c]);
                }
                front = stable_float(f, magnitude * 2e-15 + 1e-30, certain);
                back = stable_float(b, magnitude * 2e-15 + 1e-30, certain);
#endif
            }
            if (!certain)
                return 2;
            if (front >= -0.01 && back >= -0.01) {
                s.node = node.children[0];
                continue;
            }
            if (front < 0.01 && back < 0.01) {
                s.node = node.children[1];
                continue;
            }
            int side = front < 0;
#ifdef LM_WINDOWS_ARITHMETIC
            float frac = __fdiv_rn(front, __fsub_rn(front, back));
#else
            double fraction = __ddiv_rn((double)front, __dadd_rn((double)front, -double(back)));
            float frac = stable_float(fraction, fabs(fraction) * 2e-15, certain);
#endif
            float mid[3];
            for (int c = 0; c < 3; ++c) {
#ifdef LM_WINDOWS_ARITHMETIC
                mid[c] = __fadd_rn(s.a[c], __fmul_rn(__fsub_rn(s.b[c], s.a[c]), frac));
#else
                if (s.a[c] == s.b[c])
                    mid[c] = s.a[c];
                else {
                    double product = __dmul_rn(__dadd_rn((double)s.b[c], -double(s.a[c])), frac);
                    double value = __dadd_rn((double)s.a[c], product);
                    mid[c] = stable_float(value, (fabs(product) + fabs((double)s.a[c])) * 2e-15, certain);
                }
#endif
            }
            if (!certain || pending >= 256)
                return 2;
            Segment &far = stack[pending++];
            far.node = node.children[!side];
            for (int c = 0; c < 3; ++c) {
                far.a[c] = mid[c];
                far.b[c] = s.b[c];
                s.b[c] = mid[c];
            }
            s.node = node.children[side];
        }
    }
    return target == -1 ? 1 : 0;
}

// VHLT/SDHLT trace both children near a coplanar edge. A solid hit wins over
// sky there; a liquid-content transition also blocks light. Explicit return
// frames preserve that order and the original sky-hit position without CPU
// recursion or a geometric epsilon shortcut.
__device__ int native_world_trace(const LMTraceNode *nodes, unsigned node_count,
                                  const float *start, const float *end, float *skyhit,
                                  unsigned *errors) {
    struct Frame { int node, phase, first; float a[3], b[3], middle[3]; } stack[256];
    int top = 0, result = -1, content = 0;
    stack[0].node = 0; stack[0].phase = 0;
    for (unsigned c = 0; c < 3; ++c) { stack[0].a[c] = start[c]; stack[0].b[c] = end[c]; }
    bool returning = false;
    unsigned long long visits = 0;
    while (top >= 0) {
        auto &frame = stack[top];
        if (returning) {
            if (frame.phase == 1) {
                if (result == -2) { --top; continue; }
                frame.first = result;
                frame.phase = 2;
                auto &child = stack[++top];
                child.node = nodes[frame.node].children[1]; child.phase = 0;
                for (unsigned c = 0; c < 3; ++c) { child.a[c] = frame.a[c]; child.b[c] = frame.b[c]; }
                returning = false;
            } else if (frame.phase == 2) {
                result = result == -2 ? -2 : (result == -6 || frame.first == -6) ? -6 : -1;
                --top;
            } else if (frame.phase == 3) {
                if (result != -1) { --top; continue; }
                // Tail-call the second half; frame.first stores its child.
                frame.node = frame.first; frame.phase = 0;
                for (unsigned c = 0; c < 3; ++c) frame.a[c] = frame.middle[c];
                returning = false;
            } else { atomicOr(errors, 64u); return -2; }
            continue;
        }
        if (++visits > (unsigned long long)node_count * 4 + 64) { atomicOr(errors, 64u); return -2; }
        if (frame.node < 0) {
            if (frame.node == content) result = -1;
            else if (frame.node == -2) result = -2;
            else if (frame.node == -6) {
                for (unsigned c = 0; c < 3; ++c) skyhit[c] = frame.a[c];
                result = -6;
            } else if (content) result = -2;
            else { content = frame.node; result = -1; }
            --top; returning = true;
            continue;
        }
        if ((unsigned)frame.node >= node_count) { atomicOr(errors, 64u); return -2; }
        const auto &node = nodes[frame.node];
        float front, back;
        if (node.type >= 0 && node.type < 3) {
            front = __fsub_rn(frame.a[node.type], node.dist);
            back = __fsub_rn(frame.b[node.type], node.dist);
        } else {
            front = __fsub_rn(__fadd_rn(__fadd_rn(__fmul_rn(frame.a[0], node.normal[0]),
                __fmul_rn(frame.a[1], node.normal[1])), __fmul_rn(frame.a[2], node.normal[2])), node.dist);
            back = __fsub_rn(__fadd_rn(__fadd_rn(__fmul_rn(frame.b[0], node.normal[0]),
                __fmul_rn(frame.b[1], node.normal[1])), __fmul_rn(frame.b[2], node.normal[2])), node.dist);
        }
        if ((double)front > .02 && (double)back > .02) { frame.node = node.children[0]; continue; }
        if ((double)front < -.02 && (double)back < -.02) { frame.node = node.children[1]; continue; }
        if (top + 1 >= 256) { atomicOr(errors, 64u); return -2; }
        auto &child = stack[top + 1];
        child.phase = 0;
        if ((double)fabsf(front) <= .04 && (double)fabsf(back) <= .04) {
            frame.phase = 1;
            child.node = node.children[0];
            for (unsigned c = 0; c < 3; ++c) { child.a[c] = frame.a[c]; child.b[c] = frame.b[c]; }
        } else {
            float difference = __fsub_rn(front, back);
            unsigned side = difference < 0;
            float fraction = __fdiv_rn(front, difference);
            if (fraction < 0) fraction = 0;
            if (fraction > 1) fraction = 1;
            frame.phase = 3; frame.first = node.children[!side];
            child.node = node.children[side];
            for (unsigned c = 0; c < 3; ++c) {
                frame.middle[c] = __fadd_rn(frame.a[c], __fmul_rn(__fsub_rn(frame.b[c], frame.a[c]), fraction));
                child.a[c] = frame.a[c]; child.b[c] = frame.middle[c];
            }
        }
        ++top;
    }
    return result;
}

extern "C" __global__ void decompress_direct_pvs(const int *offsets, const unsigned char *compressed,
                                                unsigned leaves, unsigned world_leaves, unsigned bytes, unsigned char *pvs,
                                                unsigned *errors) {
    unsigned leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= leaves)
        return;
    unsigned width = (leaves + 7) / 8;
    unsigned useful = (world_leaves + 7) / 8;
    unsigned char *out = pvs + (unsigned long long)leaf * width;
    if (bytes && leaf > world_leaves) {
        for (unsigned i = 0; i < width; ++i) out[i] = 0;
        return;
    }
    int source = offsets[leaf];
    if (!bytes || source < 0) {
        for (unsigned i = 0; i < width; ++i) out[i] = 255;
        return;
    }
    unsigned i = 0;
    while (i < useful) {
        if ((unsigned)source >= bytes) { atomicOr(errors, 1u); return; }
        unsigned value = compressed[source++];
        if (value) { out[i++] = (unsigned char)value; continue; }
        if ((unsigned)source >= bytes) { atomicOr(errors, 1u); return; }
        unsigned run = compressed[source++];
        if (!run) { atomicOr(errors, 1u); return; }
        while (run-- && i < useful) out[i++] = 0;
    }
    while (i < width) out[i++] = 0;
}
__device__ float direct_dot(const float *a, const float *b) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a[0], b[0]), __fmul_rn(a[1], b[1])), __fmul_rn(a[2], b[2]));
}

__device__ unsigned long long qrad_vis_bit(unsigned a, unsigned b, unsigned rows) {
    if (a > b) { unsigned t = a; a = b; b = t; }
    return (unsigned long long)a * rows - (unsigned long long)a * (a + 1) / 2 + b;
}
__device__ bool native_opaque_face(const LMNativeOpaqueFace &face, const float *edges,
                                  const unsigned char *canvas, const float *point) {
    if (!face.count) return false;
    for (unsigned i = 0; i < face.count; ++i) {
        const float *edge = edges + (face.first + i) * 4;
        if ((double)__fsub_rn(direct_dot(point, edge), edge[3]) > .04) return false;
    }
    if (face.alpha) {
        double x = (double)__fadd_rn(direct_dot(point, face.texvec[0]), face.texvec[0][3]);
        double y = (double)__fadd_rn(direct_dot(point, face.texvec[1]), face.texvec[1][3]);
        x = floor(x - (double)face.width * floor(x / face.width));
        y = floor(y - (double)face.height * floor(y / face.height));
        x = x > face.width - 1 ? face.width - 1 : x < 0 ? 0 : x;
        y = y > face.height - 1 ? face.height - 1 : y < 0 ? 0 : y;
        if (canvas[(unsigned long long)face.canvas + (unsigned long long)(unsigned)y * face.width + (unsigned)x] == 255)
            return false;
    }
    return true;
}
__device__ bool native_opaque_model(const LMNativeOpaqueModel &model,
    const LMNativeOpaqueNode *nodes, const LMNativeOpaqueFace *faces, const float *edges,
    const unsigned char *canvas, const float *start, const float *end,
    LMNativeTraceConfig config, unsigned *errors) {
    struct Segment { int node; float a[3], b[3]; } stack[256];
    Segment initial;
    initial.node = model.root;
    for (unsigned c = 0; c < 3; ++c) {
        initial.a[c] = __fsub_rn(start[c], model.origin[c]);
        initial.b[c] = __fsub_rn(end[c], model.origin[c]);
    }
    for (unsigned axis = 0; axis < 3; ++axis) {
        for (unsigned side = 0; side < 2; ++side) {
            float front = side ? __fsub_rn(model.mins[axis], initial.a[axis]) : __fsub_rn(initial.a[axis], model.maxs[axis]);
            float back = side ? __fsub_rn(model.mins[axis], initial.b[axis]) : __fsub_rn(initial.b[axis], model.maxs[axis]);
            if ((double)front >= -.04 && (double)back >= -.04) return false;
            if ((double)front > .04 || (double)back > .04) {
                float fraction = __fdiv_rn(front, __fsub_rn(front, back));
                float *point = front > back ? initial.a : initial.b;
                for (unsigned c = 0; c < 3; ++c)
                    point[c] = __fadd_rn(initial.a[c], __fmul_rn(__fsub_rn(initial.b[c], initial.a[c]), fraction));
            }
        }
    }
    unsigned pending = 1;
    stack[0] = initial;
    unsigned long long visits = 0;
    while (pending) {
        auto ray = stack[--pending];
        while (ray.node >= 0) {
            if ((unsigned)ray.node >= config.opaque_nodes || ++visits > (unsigned long long)config.opaque_nodes * 4 + 64) {
                atomicOr(errors, 128u); return true;
            }
            const auto &node = nodes[ray.node];
            float front, back;
            if (node.plane.type >= 0 && node.plane.type < 3) {
                front = __fsub_rn(ray.a[node.plane.type], node.plane.dist);
                back = __fsub_rn(ray.b[node.plane.type], node.plane.dist);
            } else {
                front = __fsub_rn(direct_dot(ray.a, node.plane.normal), node.plane.dist);
                back = __fsub_rn(direct_dot(ray.b, node.plane.normal), node.plane.dist);
            }
            if ((double)front > .02 && (double)back > .02) { ray.node = node.plane.children[0]; continue; }
            if ((double)front < -.02 && (double)back < -.02) { ray.node = node.plane.children[1]; continue; }
            if (pending >= 256) { atomicOr(errors, 128u); return true; }
            if ((double)fabsf(front) <= .04 && (double)fabsf(back) <= .04) {
                stack[pending] = ray; stack[pending++].node = node.plane.children[1];
                ray.node = node.plane.children[0];
                continue;
            }
            float difference = __fsub_rn(front, back);
            unsigned side = difference < 0;
            float fraction = __fdiv_rn(front, difference);
            if (fraction < 0) fraction = 0;
            if (fraction > 1) fraction = 1;
            float middle[3];
            for (unsigned c = 0; c < 3; ++c)
                middle[c] = __fadd_rn(ray.a[c], __fmul_rn(__fsub_rn(ray.b[c], ray.a[c]), fraction));
            for (unsigned i = 0; i < node.count; ++i)
                if (native_opaque_face(faces[node.first + i], edges, canvas, middle)) return true;
            auto &far = stack[pending++];
            far.node = node.plane.children[!side];
            for (unsigned c = 0; c < 3; ++c) {
                far.a[c] = middle[c]; far.b[c] = ray.b[c]; ray.b[c] = middle[c];
            }
            ray.node = node.plane.children[side];
        }
    }
    return false;
}
__device__ bool native_studio_segment(const LMStudioDeviceScene &scene, const float *start,
                                      const float *end, unsigned *errors);
__device__ bool native_opaque_segment(const LMNativeOpaqueModel *models,
    const LMNativeOpaqueNode *nodes, const LMNativeOpaqueFace *faces, const float *edges,
    const unsigned char *canvas, const float *start, const float *end,
    LMNativeTraceConfig config, float *attenuation, int &style, unsigned *errors,
    const LMStudioDeviceScene *studio = nullptr) {
    attenuation[0] = attenuation[1] = attenuation[2] = 1.0f; style = -1;
    for (unsigned i = 0; i < config.models; ++i) {
        const auto &model = models[i];
        if (!native_opaque_model(model, nodes, faces, edges, canvas, start, end, config, errors)) continue;
        if (model.transparent) {
            for (unsigned c = 0; c < 3; ++c) attenuation[c] = __fmul_rn(attenuation[c], model.transparency[c]);
            continue;
        }
        if (model.style != -1 && (style == -1 || style == model.style)) { style = model.style; continue; }
        attenuation[0] = attenuation[1] = attenuation[2] = 0.0f; style = -1;
        return true;
    }
    if (config.sdhlt) {
        if (studio && native_studio_segment(*studio, start, end, errors)) {
            attenuation[0] = attenuation[1] = attenuation[2] = 0.0f; style = -1;
            return true;
        }
        if ((double)attenuation[0] < .01 && (double)attenuation[1] < .01 && (double)attenuation[2] < .01)
            return true;
    }
    return false;
}
extern "C" __global__ void trace_native_rays(const LMTraceNode *nodes, const LMNativeOpaqueNode *opaque_nodes,
    const LMNativeOpaqueFace *faces, const LMNativeOpaqueModel *models, const float *edges,
    const unsigned char *canvas, LMNativeTraceConfig config, LMStudioDeviceScene studio, const LMTraceRay *rays, unsigned count,
    LMNativeTraceResult *results, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto &ray = rays[i];
    LMNativeTraceResult result{};
    for (unsigned c = 0; c < 3; ++c) result.skyhit[c] = ray.stop[c];
    result.contents = native_world_trace(nodes, config.nodes, ray.start, ray.stop, result.skyhit, errors);
    result.opaque = native_opaque_segment(models, opaque_nodes, faces, edges, canvas,
        ray.start, ray.stop, config, result.transparency, result.style, errors, &studio);
    results[i] = result;
}
__device__ bool qrad_visible(const unsigned char *matrix, unsigned a, unsigned b, unsigned rows) {
    unsigned long long bit = qrad_vis_bit(a, b, rows);
    return (matrix[bit >> 3] & (1u << (bit & 7))) != 0;
}
extern "C" __global__ void prepare_qrad_transfer_rows(const LMTraceNode *bsp,
    const LMQradTransferPatch *patches, const unsigned *face_offsets, const unsigned *face_leaves,
    LMQradTransferConfig config, unsigned native, LMQradTransferRow *rows, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.patches) return;
    const auto &p = patches[i];
    LMQradTransferRow row{};
    row.distance = __fadd_rn(p.distance, direct_dot(p.offset, p.normal));
    int node = 0;
    unsigned visits = 0;
    while (node >= 0) {
        if ((unsigned)node >= config.nodes || ++visits > config.nodes) {
            atomicOr(errors, 1u); return;
        }
        const auto &plane = bsp[node];
        float distance = __fsub_rn(direct_dot(p.origin, plane.normal), plane.dist);
        node = plane.children[(native ? distance >= 0 : distance > 0) ? 0 : 1];
    }
    row.leaf = -node - 1;
    if ((unsigned)row.leaf >= config.leaves) { atomicOr(errors, 1u); return; }
    if (row.leaf > 0)
        for (unsigned j = face_offsets[p.face]; j < face_offsets[p.face + 1]; ++j)
            if (face_leaves[j] == (unsigned)row.leaf) { row.eligible = 1; break; }
    rows[i] = row;
}
extern "C" __global__ void build_qrad_visibility(const LMTraceNode *nodes,
    const LMQradTransferPatch *patches, const LMQradTransferRow *rows,
    const unsigned *face_offsets, const unsigned *face_leaves, const unsigned char *pvs,
    const int *mapping, const unsigned char *previous, LMQradTransferConfig config,
    unsigned *matrix, unsigned *errors, unsigned long long *counts) {
    unsigned a = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= config.patches || b >= config.patches || b <= a || !rows[a].eligible) return;
    const auto &from = patches[a];
    const auto &to = patches[b];
    if ((double)direct_dot(from.origin, to.normal) <= (double)rows[b].distance + 1.01 ||
        (double)direct_dot(to.origin, from.normal) <= (double)rows[a].distance + 1.01) return;
    bool included = to.face >= config.first_brush_face;
    const auto *visible_leaves = pvs + (unsigned long long)rows[a].leaf * ((config.leaves + 7) / 8);
    for (unsigned j = face_offsets[to.face]; !included && j < face_offsets[to.face + 1]; ++j) {
        unsigned leaf = face_leaves[j];
        if (leaf && (visible_leaves[(leaf - 1) >> 3] & (1u << ((leaf - 1) & 7)))) included = true;
    }
    if (!included) return;
    int visible;
    if (config.previous_rows && mapping[a] >= 0 && mapping[b] >= 0) {
        visible = qrad_visible(previous, (unsigned)mapping[a], (unsigned)mapping[b], config.previous_rows);
        atomicAdd(counts, 1ull);
    } else {
        visible = trace_visibility(nodes, config.nodes, from.origin, to.origin);
        atomicAdd(counts + 1, 1ull);
        if (visible == 2) { atomicOr(errors, 2u); return; }
    }
    if (visible) {
        unsigned long long bit = qrad_vis_bit(a, b, config.patches);
        atomicOr(matrix + (bit >> 5), 1u << (bit & 31));
    }
}
__device__ float qrad_transfer_weight(const LMQradTransferPatch &from,
                                       const LMQradTransferPatch &to, float &send, unsigned *errors) {
    float delta[3];
    double squared = 0;
    for (unsigned c = 0; c < 3; ++c) {
        delta[c] = __fsub_rn(to.origin[c], from.origin[c]);
        squared = __dadd_rn(squared, (double)__fmul_rn(delta[c], delta[c]));
    }
    double length = __dsqrt_rn(squared);
    if (length)
        for (unsigned c = 0; c < 3; ++c)
            delta[c] = __double2float_rn(__ddiv_rn((double)delta[c], length));
    float distance = __double2float_rn(length);
    float scale = from.sky ? 1.0f : direct_dot(delta, from.normal);
    scale = __fmul_rn(scale, -direct_dot(delta, to.normal));
    float trans = __fdiv_rn(scale, __fmul_rn(distance, distance));
    if (!isfinite(trans) || (double)trans < -0.01) { atomicOr(errors, 4u); send = 0; return 0; }
    send = __fmul_rn(trans, to.area);
    if (send > .4f) { trans = __fdiv_rn(.4f, to.area); send = .4f; }
    trans = __fmul_rn(__fmul_rn(trans, from.area), 16384.0f);
    if (trans >= 65536.0f) trans = 65535.0f;
    return trans;
}
extern "C" __global__ void count_qrad_transfers(const LMQradTransferPatch *patches,
    const unsigned char *matrix, unsigned rows, unsigned *counts, float *totals, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned count = 0;
    float total = 0;
    for (unsigned j = 0; j < rows; ++j) {
        if (!qrad_visible(matrix, row, j, rows)) continue;
        float send;
        float trans = qrad_transfer_weight(patches[row], patches[j], send, errors);
        total = __fadd_rn(total, send);
        if (trans != 0.0f) ++count;
    }
    counts[row] = count;
    totals[row] = count ? __fdiv_rn(.5f, total) : 0.0f;
}
extern "C" __global__ void prefix_qrad_transfers(const unsigned *counts, unsigned rows,
                                                  unsigned *offsets, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned long long count = 0;
    offsets[0] = 0;
    for (unsigned i = 0; i < rows; ++i) {
        count += counts[i];
        if (count > (1u << 28)) { atomicOr(errors, 8u); return; }
        offsets[i + 1] = (unsigned)count;
    }
}
extern "C" __global__ void write_qrad_transfers(const LMQradTransferPatch *patches,
    const unsigned char *matrix, unsigned rows, const unsigned *offsets, const float *totals,
    unsigned *transfers, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned cursor = offsets[row];
    for (unsigned j = 0; j < rows; ++j) {
        if (!qrad_visible(matrix, row, j, rows)) continue;
        float send;
        float trans = qrad_transfer_weight(patches[row], patches[j], send, errors);
        if (trans == 0.0f) continue;
        unsigned short raw = (unsigned short)(int)trans;
        unsigned short normalized = (unsigned short)(int)__fmul_rn((float)raw, totals[row]);
        transfers[cursor++] = j | ((unsigned)normalized << 16);
    }
    if (cursor != offsets[row + 1]) atomicOr(errors, 16u);
}
extern "C" __global__ void swap_qrad_transfers(const unsigned *offsets, unsigned rows,
    const unsigned *transfers, unsigned *incoming, unsigned *errors) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (unsigned i = offsets[row]; i < offsets[row + 1]; ++i) {
        unsigned other = transfers[i] & 65535u;
        incoming[i] = transfers[i];
        if (other == row) continue;
        // Preserve the reference's empty-row exception. Non-empty unmatched
        // rows are invalid; do not loop forever as the legacy search can.
        if (offsets[other] == offsets[other + 1]) continue;
        unsigned low = offsets[other], high = offsets[other + 1];
        while (low < high) {
            unsigned mid = low + (high - low) / 2;
            if ((transfers[mid] & 65535u) < row) low = mid + 1;
            else high = mid;
        }
        if (low == offsets[other + 1] || (transfers[low] & 65535u) != row) {
            if (other < row) atomicOr(errors, 32u);
            continue;
        }
        unsigned a = transfers[i], b = transfers[low];
        incoming[i] = (a & 65535u) | (b & 0xffff0000u);
    }
}
__device__ bool zhlt_opaque_hit(const LMZhltOpaqueFace &face, const float *vertices,
                               const float *start, const float *end) {
    float line[3], near = -999999999.0f, far = 999999999.0f;
    for (unsigned c = 0; c < 3; ++c) line[c] = __fsub_rn(end[c], start[c]);
    for (unsigned c = 0; c < 3; ++c) {
        if ((double)fabsf(line[c]) < .001) {
            if ((double)start[c] < (double)face.mins[c] - .001 ||
                (double)start[c] > (double)face.maxs[c] + .001) return false;
            continue;
        }
        float a = __fdiv_rn(__fsub_rn(face.mins[c], start[c]), line[c]);
        float b = __fdiv_rn(__fsub_rn(face.maxs[c], start[c]), line[c]);
        if (a > b) { float t = a; a = b; b = t; }
        if (a > near) near = a;
        if (b < far) far = b;
        if (near > far || far < 0) return false;
    }
    float denominator = direct_dot(face.normal, line);
    if (denominator == 0.0f) return false;
    float relative[3], point[3];
    for (unsigned c = 0; c < 3; ++c)
        relative[c] = __fsub_rn(__fmul_rn(face.normal[c], face.distance), start[c]);
    float fraction = __fdiv_rn(direct_dot(face.normal, relative), denominator);
    if (fraction < 0 || fraction > 1) return false;
    for (unsigned c = 0; c < 3; ++c)
        point[c] = __fadd_rn(start[c], __fmul_rn(fraction, line[c]));
    for (unsigned j = 0; j < face.count; ++j) {
        const float *a = vertices + (face.first + (j + 1) % face.count) * 3;
        const float *b = vertices + (face.first + j) * 3;
        float edge[3], relative[3], cross[3];
        for (unsigned c = 0; c < 3; ++c) {
            edge[c] = __fsub_rn(a[c], b[c]); relative[c] = __fsub_rn(a[c], point[c]);
        }
        for (unsigned c = 0; c < 3; ++c) {
            unsigned x = (c + 1) % 3, y = (c + 2) % 3;
            cross[c] = __fsub_rn(__fmul_rn(edge[x], relative[y]), __fmul_rn(edge[y], relative[x]));
        }
        if (direct_dot(cross, face.normal) < 0) return false;
    }
    return true;
}
__device__ int zhlt_opaque_segment(const LMZhltOpaqueFace *faces, unsigned count, const float *vertices,
                                  const float *start, const float *end, float *attenuation) {
    attenuation[0] = attenuation[1] = attenuation[2] = 1.0f;
    int blocked = -1;
    for (unsigned i = 0; i < count; ++i) {
        const auto &face = faces[i];
        if (!zhlt_opaque_hit(face, vertices, start, end)) continue;
        if (face.transparent)
            for (unsigned c = 0; c < 3; ++c)
                attenuation[c] = __fmul_rn(attenuation[c], face.transparency[c]);
        else blocked = face.face;
    }
    if (blocked < 0 && (double)fabsf(attenuation[0]) <= .001 &&
        (double)fabsf(attenuation[1]) <= .001 && (double)fabsf(attenuation[2]) <= .001)
        attenuation[0] = attenuation[1] = attenuation[2] = 0.0f;
    return blocked;
}
extern "C" __global__ void build_zhlt_visibility(const LMTraceNode *nodes,
    const LMQradTransferPatch *patches, const LMQradTransferRow *rows,
    const unsigned *face_offsets, const unsigned *face_leaves, const unsigned char *pvs,
    LMQradTransferConfig config, LMZhltTransferConfig native, const LMZhltOpaqueFace *opaque,
    const float *vertices, unsigned *matrix, unsigned *errors, unsigned long long *counts) {
    unsigned a = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= config.patches || b >= config.patches || b <= a ||
        (native.method != 2 && !rows[a].eligible)) return;
    const auto &from = patches[a]; const auto &to = patches[b];
    if ((double)direct_dot(from.origin, to.normal) <= (double)rows[b].distance + 1.01 ||
        (double)direct_dot(to.origin, from.normal) <= (double)rows[a].distance + 1.01) return;
    bool included = native.method == 2 || to.face >= config.first_brush_face;
    const auto *visible = pvs + (unsigned long long)rows[a].leaf * ((config.leaves + 7) / 8);
    for (unsigned j = face_offsets[to.face]; !included && j < face_offsets[to.face + 1]; ++j) {
        unsigned leaf = face_leaves[j];
        if (leaf && (visible[(leaf - 1) >> 3] & (1u << ((leaf - 1) & 7)))) included = true;
    }
    if (!included) return;
    float attenuation[3];
    int blocked = zhlt_opaque_segment(opaque, native.opaque_faces, vertices, from.origin, to.origin, attenuation);
    if (blocked >= 0 && blocked != (int)to.face) return;
    int hit = trace_visibility(nodes, config.nodes, from.origin, to.origin);
    atomicAdd(counts + 1, 1ull);
    if (hit == 2) { atomicOr(errors, 2u); return; }
    if (hit) {
        unsigned long long bit = qrad_vis_bit(a, b, config.patches);
        atomicOr(matrix + (bit >> 5), 1u << (bit & 31));
    }
}
extern "C" __global__ void count_zhlt_transfers(const unsigned char *matrix, unsigned rows, unsigned *counts) {
    unsigned lane = threadIdx.x & 31;
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    unsigned count = 0;
    for (unsigned first = 0; first < rows; first += 32) {
        unsigned j = first + lane;
        bool present = j < rows && j != row && qrad_visible(matrix, row, j, rows);
        count += __popc(__ballot_sync(0xffffffffu, present));
    }
    if (!lane) counts[row] = count;
}
extern "C" __global__ void write_zhlt_transfers(const LMQradTransferPatch *patches,
    const unsigned char *matrix, unsigned rows, const unsigned *offsets, LMZhltTransferConfig config,
    const LMZhltOpaqueFace *opaque, const float *vertices, LMNativeTransfer *transfers, unsigned *errors) {
    unsigned lane = threadIdx.x & 31;
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    unsigned cursor = offsets[row];
    float total = 0;
    const auto &from = patches[row];
    for (unsigned first = 0; first < rows; first += 32) {
        unsigned j = first + lane;
        bool present = j < rows && j != row && qrad_visible(matrix, row, j, rows);
        unsigned mask = __ballot_sync(0xffffffffu, present);
        float summands[3]{};
        bool accumulates = false;
        if (present) {
            const auto &to = patches[j];
            float delta[3], attenuation[3]{1.0f, 1.0f, 1.0f};
            for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(to.origin[c], from.origin[c]);
            // ZHLT sums squared components in float before its double sqrt.
            double length = __dsqrt_rn((double)direct_dot(delta, delta));
            if (length < .00001) delta[0] = delta[1] = delta[2] = 0;
            else for (unsigned c = 0; c < 3; ++c)
                delta[c] = __double2float_rn(__ddiv_rn((double)delta[c], length));
            float distance = length < .00001 ? 0 : __double2float_rn(length);
            float form = __fdiv_rn(__fmul_rn(direct_dot(delta, from.normal), -direct_dot(delta, to.normal)),
                                   __fmul_rn(distance, distance));
            if (config.shadows) {
                unsigned a = row < j ? row : j, b = row < j ? j : row;
                zhlt_opaque_segment(opaque, config.opaque_faces, vertices, patches[a].origin, patches[b].origin, attenuation);
                // Original-matrix ZHLT stores only values that compare equal to
                // white. Preserve that upstream rule; sparse/no-matrix retain RGB.
                bool white = true;
                for (unsigned c = 0; c < 3; ++c)
                    if ((double)fabsf(__fsub_rn(attenuation[c], 1.0f)) > .001) white = false;
                if ((config.method == 0 && !white) || (config.method == 1 && white))
                    attenuation[0] = attenuation[1] = attenuation[2] = 1.0f;
            }
            LMNativeTransfer entry{};
            entry.source = j; entry.style = -1;
            float trans[3];
            if (config.rgb) {
                for (unsigned c = 0; c < 3; ++c) trans[c] = __fmul_rn(form, attenuation[c]);
            } else {
                float average = __fdiv_rn(__fadd_rn(__fadd_rn(attenuation[0], attenuation[1]), attenuation[2]), 3.0f);
                trans[0] = trans[1] = trans[2] = __fmul_rn(form, average);
            }
            float average = __fdiv_rn(__fadd_rn(__fadd_rn(trans[0], trans[1]), trans[2]), 3.0f);
            if ((config.rgb ? average : trans[0]) >= 0) {
                accumulates = true;
                for (unsigned c = 0; c < (config.rgb ? 3u : 1u); ++c) {
                    float send = __fmul_rn(trans[c], to.area);
                    if (send > .4f) { trans[c] = __fdiv_rn(.4f, to.area); send = .4f; }
                    summands[c] = config.rgb ? __fdiv_rn(send, 3.0f) : send;
                    trans[c] = config.rgb ? __fmul_rn(trans[c], __fmul_rn(from.area, 16383.0f)) :
                        __fmul_rn(__fmul_rn(trans[c], from.area), 16383.0f);
                    if (trans[c] >= 65532.0f) trans[c] = 65532.0f;
                }
                for (unsigned c = 0; c < 3; ++c) entry.weight[c] = trans[config.rgb ? c : 0];
            }
            transfers[cursor + __popc(mask & ((1u << lane) - 1u))] = entry;
        }
        // Geometric terms are independent. The row total is not: fold source
        // indices and RGB channels in exactly the compiler's serial order.
        unsigned remaining = __ballot_sync(0xffffffffu, accumulates);
        while (remaining) {
            unsigned source_lane = __ffs(remaining) - 1;
            for (unsigned c = 0; c < (config.rgb ? 3u : 1u); ++c) {
                float term = __shfl_sync(0xffffffffu, summands[c], source_lane);
                if (!lane) total = __fadd_rn(total, term);
            }
            remaining &= remaining - 1;
        }
        cursor += __popc(mask);
    }
    if (cursor != offsets[row + 1]) { if (!lane) atomicOr(errors, 16u); return; }
    if (cursor == offsets[row]) return;
    __syncwarp();
    float normalization = lane ? 0.0f : __double2float_rn(__ddiv_rn(.5, (double)total));
    normalization = __shfl_sync(0xffffffffu, normalization, 0);
    for (unsigned i = offsets[row] + lane; i < cursor; i += 32)
        for (unsigned c = 0; c < 3; ++c) {
            float raw = transfers[i].weight[c];
            // ZHLT's RGB transfer storage is 48 bit: both assignments truncate.
            if (config.rgb) raw = (float)(unsigned short)(int)raw;
            float value = __fmul_rn(raw, normalization);
            if (config.rgb) value = (float)(unsigned short)(int)value;
            if (!isfinite(value)) { atomicOr(errors, 4u); value = 0; }
            transfers[i].weight[c] = value;
        }
}
extern "C" __global__ void swap_zhlt_transfers(const unsigned *offsets, unsigned rows,
    const LMNativeTransfer *outgoing, LMNativeTransfer *incoming, unsigned *errors) {
    unsigned lane = threadIdx.x & 31;
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    for (unsigned i = offsets[row] + lane; i < offsets[row + 1]; i += 32) {
        auto value = outgoing[i];
        unsigned other = value.source;
        unsigned low = offsets[other], high = offsets[other + 1];
        while (low < high) {
            unsigned mid = low + (high - low) / 2;
            if (outgoing[mid].source < row) low = mid + 1;
            else high = mid;
        }
        if (low == offsets[other + 1] || outgoing[low].source != row) {
            atomicOr(errors, 32u); continue;
        }
        for (unsigned c = 0; c < 3; ++c) value.weight[c] = outgoing[low].weight[c];
        incoming[i] = value;
    }
}
extern "C" __global__ void compress_zhlt_indices(const unsigned *offsets, unsigned rows,
    const LMNativeTransfer *transfers, unsigned *counts, unsigned *indices) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned out = offsets[row], end = offsets[row + 1];
    for (unsigned i = offsets[row]; i < end;) {
        unsigned first = transfers[i].source, run = 0;
        while (i + run + 1 < end && run < 4095 && transfers[i + run + 1].source == first + run + 1) ++run;
        indices[out++] = (first << 12) | run;
        i += run + 1;
    }
    counts[row] = out - offsets[row];
}
extern "C" __global__ void pack_zhlt_transfer_weights(const LMNativeTransfer *transfers, unsigned count,
    unsigned rows, unsigned rgb, unsigned char *output, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= count) return;
    const auto &entry = transfers[i];
    if (entry.source >= rows) { atomicOr(errors, 64u); return; }
    if (rgb) {
        auto *packed = reinterpret_cast<unsigned short *>(output);
        for (unsigned c = 0; c < 3; ++c) {
            float value = entry.weight[c];
            if (!isfinite(value) || value < 0 || value > 65535 || value != (float)(unsigned short)(int)value) {
                atomicOr(errors, 64u); return;
            }
            packed[(unsigned long long)i * 3 + c] = (unsigned short)(int)value;
        }
    } else reinterpret_cast<float *>(output)[i] = entry.weight[0];
}
extern "C" __global__ void pack_zhlt_transfer_indices(const unsigned *offsets, const unsigned *packed_offsets,
    const unsigned *counts, unsigned rows, const unsigned *indices, unsigned *output) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x; if (row >= rows) return;
    for (unsigned i = 0; i < counts[row]; ++i) output[packed_offsets[row] + i] = indices[offsets[row] + i];
}
__device__ void direct_accumulate(const float *value, int style, bool diffuse, float coring,
                                  unsigned point, unsigned light, unsigned face, bool voting,
                                  unsigned long long *votes, const unsigned char *face_styles,
                                  LMQradDirectResult &result) {
    if (style < 0 || style >= 255 ||
        fmaxf(value[0], fmaxf(value[1], value[2])) <= (diffuse ? 0.0f : style ? coring : 0.0f))
        return;
    if (voting) {
        if (style)
            atomicMin(votes + (unsigned long long)face * 256 + style,
                      ((unsigned long long)point << 32) | light);
        return;
    }
    for (unsigned slot = 0; slot < 4 && face_styles[face * 4 + slot] != 255; ++slot)
        if (face_styles[face * 4 + slot] == style) {
            for (unsigned c = 0; c < 3; ++c)
                result.light[slot][c] = __fadd_rn(result.light[slot][c], value[c]);
            return;
        }
}
extern "C" __global__ void choose_direct_styles(const unsigned long long *votes, unsigned faces,
                                                unsigned styled, unsigned char *styles) {
    unsigned face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faces)
        return;
    styles[face * 4] = 0;
    for (unsigned slot = 1; slot < 4; ++slot) {
        unsigned best = 255;
        unsigned long long first = ~0ull;
        if (styled)
            for (unsigned style = 1; style < 255; ++style) {
                bool used = false;
                for (unsigned prior = 1; prior < slot; ++prior)
                    used |= styles[face * 4 + prior] == style;
                unsigned long long ordinal = votes[(unsigned long long)face * 256 + style];
                if (!used && ordinal < first) { first = ordinal; best = style; }
            }
        styles[face * 4 + slot] = (unsigned char)best;
    }
}
// PVS membership is constant across color probes. Keep each leaf's surviving
// lights in their original order so skipping rejected lights changes no sums.
extern "C" __global__ void build_direct_light_lists(const LMQradDirectLight *lights,
                                                    unsigned light_count, const unsigned char *pvs,
                                                    unsigned leaves, unsigned *offsets,
                                                    unsigned *indices, unsigned writing) {
    unsigned leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= leaves) return;
    const unsigned char *visible = pvs + (unsigned long long)leaf * ((leaves + 7) / 8);
    unsigned count = 0, first = writing ? offsets[leaf] : 0;
    for (unsigned i = 0; i < light_count; ++i) {
        unsigned bit = lights[i].leaf - 1;
        if (!(visible[bit >> 3] & (1u << (bit & 7)))) continue;
        if (writing) indices[first + count] = i;
        ++count;
    }
    if (!writing) offsets[leaf] = count;
}
extern "C" __global__ void calculate_direct_light(const LMTraceNode *nodes,
                                                  const LMQradDirectLight *lights, unsigned light_count,
                                                  const LMQradDirectSample *samples, unsigned count,
                                                  const unsigned char *pvs, const float *sky_directions,
                                                  LMQradDirectConfig config, unsigned voting,
                                                  unsigned long long *votes, const unsigned char *styles,
                                                  LMQradDirectResult *results, unsigned *errors,
                                                  LMQradDirectCacheRow *cache_rows, LMQradDirectWeight *cache_weights,
                                                  unsigned cache_slots, unsigned cache_mode,
                                                  unsigned long long *cached_pairs,
                                                  const unsigned *visible_offsets,
                                                  const unsigned *visible_indices,
                                                  const unsigned *sample_indices) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned query_mask = __ballot_sync(0xffffffffu, index < count);
    if (index >= count)
        return;
    unsigned point = sample_indices ? sample_indices[index] : index;
    const auto &sample = samples[point];
    LMQradDirectResult result{};
    int sky = -1;
    LMQradDirectCacheRow cached{}; cached.sky = -1;
    unsigned hits = 0, first = 0;
    bool incomplete = false;
    const bool building = cache_mode == 1 || cache_mode == 3;
    if (cache_mode == 1) {
        cached.offset = cache_rows[point].offset;
        cached.capacity = cache_rows[point].capacity;
    }
    if (cache_mode == 2) {
        cached = cache_rows[point]; first = cached.tail; sky = cached.sky;
        for (unsigned i = 0; i < cached.count; ++i) {
            const auto &weight = cache_weights[cached.offset + i];
            const auto &light = lights[weight.light]; float added[3];
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(light.intensity[c], weight.ratio);
            direct_accumulate(added, light.style, false, config.coring, point, weight.light, sample.face,
                              false, votes, styles, result);
        }
        unsigned long long skipped = first;
        unsigned mask = query_mask, lane = threadIdx.x & 31;
        for (unsigned step = 16; step; step >>= 1) {
            auto other = __shfl_down_sync(mask, skipped, step);
            if (lane + step < 32 && index + step < count) skipped += other;
        }
        if (!lane) atomicAdd(cached_pairs, skipped);
    }
    unsigned width = (config.leaves + 7) / 8;
    unsigned begin = first, end = light_count;
    const bool listed = visible_offsets && sample.leaf >= 0;
    if (listed) {
        begin = visible_offsets[sample.leaf]; end = visible_offsets[sample.leaf + 1];
        if (first >= light_count) begin = end;
        else if (first) {
            // Cache tails use original light indices, not compact list indices.
            unsigned high = end;
            while (begin < high) {
                unsigned mid = begin + (high - begin) / 2;
                if (visible_indices[mid] < first) begin = mid + 1;
                else high = mid;
            }
        }
    }
    for (unsigned entry = begin; entry < end; ++entry) {
        unsigned i = listed ? visible_indices[entry] : entry;
        const auto &light = lights[i];
        unsigned leaf_bit = light.leaf - 1;
        if (!listed && sample.leaf >= 0 &&
            !(pvs[(unsigned long long)sample.leaf * width + (leaf_bit >> 3)] & (1u << (leaf_bit & 7))))
            continue;
        float added[3], weight;
        if (light.type == 3) {
            if (sky >= 0) continue;
            sky = (int)i;
            if (voting && !light.style) continue;
            float dot = -direct_dot(sample.normal, light.normal);
            if ((double)dot <= 0.001) continue;
            float end[3];
            for (unsigned c = 0; c < 3; ++c)
                end[c] = __fadd_rn(sample.position[c], __fmul_rn(light.normal[c], -10000.0f));
            int visible = trace_visibility(nodes, config.nodes, sample.position, end, 0, -6);
            if (visible == 2) { atomicOr(errors, 2u); continue; }
            if (!visible) continue;
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(light.intensity[c], dot);
            weight = dot;
        } else {
            if (voting && !light.style) continue;
            float delta[3];
            double squared = 0;
            for (unsigned c = 0; c < 3; ++c) {
                delta[c] = __fsub_rn(light.origin[c], sample.position[c]);
                squared = __dadd_rn(squared, (double)__fmul_rn(delta[c], delta[c]));
            }
            double length = __dsqrt_rn(squared);
            if (length)
                for (unsigned c = 0; c < 3; ++c)
                    delta[c] = __double2float_rn(__ddiv_rn((double)delta[c], length));
            float distance = fmaxf(1.0f, __double2float_rn(length));
            float dot = direct_dot(delta, sample.normal);
            if ((double)dot <= 0.001) continue;
            float ratio;
            if (light.type == 1) {
                ratio = __fdiv_rn(dot, __fmul_rn(distance, distance));
            } else {
                float facing = -direct_dot(delta, light.normal);
                if (light.type == 0 && (double)facing <= 0.001) continue;
                if (light.type == 2 && facing <= light.stopdot2) continue;
                ratio = __fdiv_rn(__fmul_rn(dot, facing), __fmul_rn(distance, distance));
                if (light.type == 2 && facing <= light.stopdot)
                    ratio = __fmul_rn(ratio, __fdiv_rn(__fsub_rn(facing, light.stopdot2),
                                                       __fsub_rn(light.stopdot, light.stopdot2)));
            }
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(light.intensity[c], ratio);
            bool discarded = fmaxf(added[0], fmaxf(added[1], added[2])) <= (light.style ? config.coring : 0.0f);
            if (!building && discarded)
                continue;
            int visible = trace_visibility(nodes, config.nodes, sample.position, light.origin);
            if (visible == 2) {
                if (building && discarded) incomplete = true;
                else atomicOr(errors, 2u);
                continue;
            }
            if (!visible) continue;
            weight = ratio;
        }
        if (building && !incomplete) {
            if (cache_mode == 1 && hits < cached.capacity) {
                cache_weights[cached.offset + hits] = {i, weight};
                cached.count = hits + 1; cached.tail = i + 1; cached.sky = sky;
            }
            ++hits;
        }
        direct_accumulate(added, light.style, false, config.coring, point, i, sample.face,
                          voting != 0, votes, styles, result);
    }
    if (sky >= 0 && config.indirect_sun != 0.0f && (!voting || lights[sky].style)) {
        const auto &light = lights[sky];
        float intensity[3], total[3]{};
        if (cache_mode == 2) {
            for (unsigned c = 0; c < 3; ++c) total[c] = cached.sun[c];
        } else {
            float scale = __fdiv_rn(config.indirect_sun, 324.0f);
            for (unsigned c = 0; c < 3; ++c) intensity[c] = __fmul_rn(light.intensity[c], scale);
            for (unsigned i = 0; i < 162; ++i) {
                const float *direction = sky_directions + i * 3;
                float dot = -direct_dot(sample.normal, direction);
                if ((double)dot <= 0.001) continue;
                float end[3];
                for (unsigned c = 0; c < 3; ++c)
                    end[c] = __fadd_rn(sample.position[c], __fmul_rn(direction[c], -10000.0f));
                int visible = trace_visibility(nodes, config.nodes, sample.position, end, 0, -6);
                if (visible == 2) { atomicOr(errors, 2u); continue; }
                if (!visible) continue;
                for (unsigned c = 0; c < 3; ++c)
                    total[c] = __fadd_rn(total[c], __fmul_rn(intensity[c], dot));
            }
        }
        if (cache_mode == 1) for (unsigned c = 0; c < 3; ++c) cached.sun[c] = total[c];
        direct_accumulate(total, light.style, true, config.coring, point, light_count,
                          sample.face, voting != 0, votes, styles, result);
    }
    if (building) {
        // Store a bounded prefix. Dense rows continue tracing the remaining
        // lights on replay; sparse rows need no more visibility work at all.
        if (cache_mode == 3) cached.count = incomplete ? 0 : hits;
        else if (hits <= cached.capacity && !incomplete) { cached.tail = light_count; cached.sky = sky; }
        cache_rows[point] = cached;
    }
    if (!voting) results[point] = result;
}
// Complete cache rows need only the original ordered multiplies and additions.
// Keeping this kernel separate avoids the tracer's stack/register requirements.
extern "C" __global__ void replay_direct_light(const LMQradDirectLight *lights, unsigned light_count,
    const LMQradDirectSample *samples, unsigned count, LMQradDirectConfig config,
    const unsigned char *styles, const LMQradDirectCacheRow *rows,
    const LMQradDirectWeight *weights, LMQradDirectResult *results, unsigned long long *cached_pairs) {
    unsigned point = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned mask = __ballot_sync(0xffffffffu, point < count);
    if (point >= count) return;
    const auto &cached = rows[point];
    const bool complete = cached.tail == light_count;
    unsigned long long skipped = complete ? light_count : 0;
    unsigned lane = threadIdx.x & 31;
    for (unsigned step = 16; step; step >>= 1) {
        auto other = __shfl_down_sync(mask, skipped, step);
        if (lane + step < 32 && point + step < count) skipped += other;
    }
    if (!lane) atomicAdd(cached_pairs, skipped);
    if (!complete) return;
    const auto &sample = samples[point];
    LMQradDirectResult result{};
    for (unsigned i = 0; i < cached.count; ++i) {
        const auto &weight = weights[cached.offset + i];
        const auto &light = lights[weight.light];
        float added[3];
        for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(light.intensity[c], weight.ratio);
        direct_accumulate(added, light.style, false, config.coring, point, weight.light,
                          sample.face, false, nullptr, styles, result);
    }
    if (cached.sky >= 0 && config.indirect_sun != 0.0f) {
        const auto &light = lights[cached.sky];
        direct_accumulate(cached.sun, light.style, true, config.coring, point, light_count,
                          sample.face, false, nullptr, styles, result);
    }
    results[point] = result;
}
extern "C" __global__ void combine_direct_samples(const LMQradDirectSample *queries,
                                                  const LMQradDirectResult *query_light,
                                                  const LMQradDirectGroup *groups, unsigned count,
                                                  LMQradDirectResult *raw, unsigned char *membership) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const auto &group = groups[index];
    LMQradDirectResult sum{};
    unsigned total_weight = 0;
    for (unsigned i = group.first; i < group.first + group.count; ++i) {
        total_weight += queries[i].weight;
        for (unsigned s = 0; s < 4; ++s)
            for (unsigned c = 0; c < 3; ++c)
                sum.light[s][c] = __fadd_rn(sum.light[s][c],
                    __fmul_rn(query_light[i].light[s][c], (float)queries[i].weight));
    }
    double scale = __ddiv_rn(1.0, (double)total_weight);
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned c = 0; c < 3; ++c)
            sum.light[s][c] = __double2float_rn(__dmul_rn((double)sum.light[s][c], scale));
    raw[index] = sum;
    float mean = __fdiv_rn(__fadd_rn(__fadd_rn(sum.light[0][0], sum.light[0][1]), sum.light[0][2]), 3.0f);
    membership[index] = group.membership >= 0 ? (unsigned char)group.membership : mean >= 1.0f;
}
extern "C" __global__ void collect_direct_patches(LMQradDirectPatch *patches, unsigned count,
                                                  const unsigned *face_offsets,
                                                  const LMQradDirectGroup *groups,
                                                  const LMQradDirectResult *raw,
                                                  const unsigned char *membership) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    auto &patch = patches[index];
    for (unsigned i = face_offsets[patch.face]; i < face_offsets[patch.face + 1]; ++i) {
        if (!membership[i]) continue;
        bool inside = true;
        for (unsigned c = 0; c < 3; ++c)
            inside &= patch.mins[c] <= __fadd_rn(groups[i].position[c], 16.0f) &&
                      patch.maxs[c] >= __fsub_rn(groups[i].position[c], 16.0f);
        if (!inside) continue;
        ++patch.samples;
        for (unsigned c = 0; c < 3; ++c)
            patch.samplelight[c] = __fadd_rn(patch.samplelight[c], raw[i].light[0][c]);
    }
    if (patch.samples) {
        float scale = __fdiv_rn(1.0f, (float)patch.samples);
        for (unsigned c = 0; c < 3; ++c) {
            float value = __fmul_rn(patch.samplelight[c], scale);
            patch.total[c] = __fadd_rn(patch.total[c], value);
            patch.direct[c] = __fadd_rn(patch.direct[c], value);
        }
    }
}
extern "C" __global__ void finish_direct_samples(const LMQradDirectGroup *groups, unsigned count,
                                                 const float *baselight, LMQradDirectConfig config,
                                                 LMQradDirectResult *light, LMQradDirectBaseResult *base) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const auto &group = groups[index];
    bool ambient = config.ambient[0] != 0 || config.ambient[1] != 0 || config.ambient[2] != 0;
    for (unsigned c = 0; c < 3; ++c) {
        if (ambient)
            light[index].light[0][c] = __fadd_rn(light[index].light[0][c], config.ambient[c]);
        light[index].light[0][c] = __fadd_rn(light[index].light[0][c], baselight[group.face * 3 + c]);
        if (base) base[index].light[0][c] = light[index].light[0][c];
    }
}

extern "C" __global__ void trace_rays(const LMTraceNode *nodes, unsigned node_count, const LMTraceRay *rays,
                                      unsigned count, unsigned char *result) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        result[i] = trace_visibility(nodes, node_count, rays[i].start, rays[i].stop, rays[i].node);
}

// Native color encoding runs all styles of one luxel in their original order.
// No CPU encoding pass is needed after this kernel.
extern "C" __global__ void encode_lightmaps(const LMEncodeSample *samples, unsigned count,
                                           LMEncodeConfig config, void *results, unsigned compact, const unsigned *jitter_ordinals) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    LMEncodeSample sample{};
    if (compact == 2) {
        const auto &base = ((const LMQradEncodeBaseSample *)samples)[index];
        for (unsigned c = 0; c < 3; ++c) {
            sample.light[0][c] = base.light[0][c]; sample.indirect[c] = base.indirect[c];
        }
        sample.floor = base.floor; sample.styles = 1;
    } else sample = samples[index];
    const float minimum = config.qrad ? __fmul_rn(sample.floor, 128.0f) : sample.floor;
    LMEncodeResult out{};
    float basic[3]{};
    int encoded_basic[3]{};
    for (unsigned style = 0; style < sample.styles; ++style) {
        float value[3];
        for (unsigned c = 0; c < 3; ++c) {
            float raw = sample.light[style][c];
            if (config.zhlt_local) {
                raw = __fadd_rn(raw, sample.light[1][c]);
                raw = __fmul_rn(raw, config.direct_scale);
                raw = __fadd_rn(raw, sample.indirect[c]);
            }
            if (config.qrad) {
                raw = __fmul_rn(raw, 2.0f);
                if (!style)
                    raw = __fadd_rn(raw, sample.indirect[c]);
            }
            if (config.additive_styles) {
                raw = fmaxf(0.0f, raw);
                if (!style)
                    basic[c] = raw;
                else
                    raw = __fadd_rn(raw, basic[c]);
            }
            out.raw[style][c] = raw;
            value[c] = fmaxf(minimum, __fmul_rn(raw, config.scale[c]));
        }
        float peak = fmaxf(value[0], fmaxf(value[1], value[2]));
        if (config.preclip >= 0 && peak > config.preclip) {
            float scale = __fdiv_rn(config.preclip, peak);
            for (unsigned c = 0; c < 3; ++c)
                value[c] = config.qrad ? __fdiv_rn(__fmul_rn(value[c], config.preclip), peak)
                                       : __fmul_rn(value[c], scale);
        }
        for (unsigned c = 0; c < 3; ++c)
            if (config.gamma[c] != 1.0f) {
                float base = __fdiv_rn(value[c], 256.0f);
                float corrected = config.qrad ? __double2float_rn(pow((double)base, (double)config.gamma[c])) : native_float_pow(base, config.gamma[c]);
                value[c] = __fmul_rn(corrected, 256.0f);
            }
        if (config.jitter_groups && !config.jitter_mode) apply_encoding_jitter(value, config, jitter_ordinals[(unsigned long long)index * 4 + style]);
        peak = fmaxf(value[0], fmaxf(value[1], value[2]));
        if (config.postclip >= 0 && peak > config.postclip) {
            if (!config.draw_overload) {
                float scale = __fdiv_rn(config.postclip, peak);
                for (unsigned c = 0; c < 3; ++c)
                    value[c] = __fmul_rn(value[c], scale);
            }
        } else if (config.draw_overload) {
            for (unsigned c = 0; c < 3; ++c)
                value[c] = __double2float_rn(__dmul_rn((double)value[c], 0.1));
        }
        int encoded_value[3];
        for (unsigned c = 0; c < 3; ++c) {
            value[c] = fmaxf(value[c], config.minimum);
            int encoded;
            if (config.additive_styles) {
                encoded = max(0, (int)floor(__dadd_rn((double)value[c], 0.5)));
                if (!style)
                    encoded_basic[c] = encoded;
                else
                    encoded -= encoded_basic[c];
            } else {
                encoded = (int)value[c];
            }
            encoded_value[c] = encoded;
        }
        if (!style && config.jitter_groups && config.jitter_mode)
            apply_vhlt_encoding_jitter(encoded_value, config, jitter_ordinals[(unsigned long long)index * 4], jitter_ordinals + (unsigned long long)index * 4);
        for (unsigned c = 0; c < 3; ++c)
            out.bytes[style][c] = (unsigned char)min(255, max(0, encoded_value[c]));
    }
    if (compact == 2) {
        auto &bytes = ((LMQradEncodeBaseBytes *)results)[index];
        for (unsigned c = 0; c < 3; ++c) bytes.bytes[0][c] = out.bytes[0][c];
    } else if (compact) {
        auto &bytes = ((LMEncodeBytes *)results)[index];
        for (unsigned s = 0; s < 4; ++s) for (unsigned c = 0; c < 3; ++c)
            bytes.bytes[s][c] = out.bytes[s][c];
    } else ((LMEncodeResult *)results)[index] = out;
}

// One thread per final lightmap sample. Geometry decisions come from QRAD's
// freshly built triangulation; rounding-ambiguous arithmetic returns to the CPU.
extern "C" __global__ void interpolate_light(const LMIndirectSample *plans, unsigned count,
                                            const float *light, LMIndirectResult *result) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const LMIndirectSample &p = plans[i];
    LMIndirectResult out{};
    bool certain = true;
    if (p.kind)
        for (int c = 0; c < 3; ++c) {
            float base = light[p.patch[0] * 3 + c], value = base;
            if (p.kind == 3) {
#ifdef LM_WINDOWS_ARITHMETIC
                value = __fadd_rn(base, __fmul_rn(p.x, __fsub_rn(light[p.patch[1] * 3 + c], base)));
#else
                double delta = __dadd_rn((double)light[p.patch[1] * 3 + c], -double(base));
                double term = __dmul_rn(p.x, delta);
                value = stable_float(__dadd_rn(base, term), (fabs((double)base) + fabs(term)) * 4e-15,
                                     certain);
#endif
            } else if (p.kind == 2) {
                float d1 = __fsub_rn(light[p.patch[1] * 3 + c], base);
                float d2 = __fsub_rn(light[p.patch[2] * 3 + c], base);
                if (fabs((double)p.x2) >= 0.01) {
#ifdef LM_WINDOWS_ARITHMETIC
                    value = __fadd_rn(value, __fdiv_rn(__fmul_rn(p.x, d2), p.x2));
#else
                    double term = __ddiv_rn(__dmul_rn(p.x, d2), p.x2);
                    value = stable_float(__dadd_rn(value, term),
                                         (fabs((double)value) + fabs(term)) * 4e-15, certain);
#endif
                }
                if (fabs((double)p.y1) >= 0.01) {
#ifdef LM_WINDOWS_ARITHMETIC
                    value = __fadd_rn(value, __fdiv_rn(__fmul_rn(p.y, d1), p.y1));
#else
                    double term = __ddiv_rn(__dmul_rn(p.y, d1), p.y1);
                    value = stable_float(__dadd_rn(value, term),
                                         (fabs((double)value) + fabs(term)) * 4e-15, certain);
#endif
                }
            }
            if (!isfinite(value))
                certain = false;
            out.light[c] = value;
        }
    out.uncertain = !certain;
    result[i] = out;
}
