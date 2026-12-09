extern "C" __global__ void merge_zhlt_lightmap_styles(LMZhltLightmapLayout *faces, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= count) return;
    auto &face = faces[i]; face.warnings = 0;
    if (face.special || !face.has_patch) return;
    for (unsigned j = 0; j < 4 && face.patch_styles[j] != 255; ++j) {
        unsigned s = 0;
        while (s < 4 && face.styles[s] != 255 && face.styles[s] != face.patch_styles[j]) ++s;
        if (s == 4) ++face.warnings;
        else if (face.styles[s] == 255) face.styles[s] = (unsigned char)face.patch_styles[j];
    }
}
extern "C" __global__ void prefix_zhlt_lightmap_layout(LMZhltLightmapLayout *faces, unsigned count,
    unsigned limit, unsigned *size, unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned long long bytes = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto &face = faces[i]; if (face.special) continue;
        unsigned styles = 0; while (styles < 4 && face.styles[styles] != 255) ++styles;
        if (!styles) continue;
        face.offset = (int)bytes; bytes += (unsigned long long)face.samples * 3 * styles;
        if (bytes > limit) { atomicOr(errors, 1u); return; }
    }
    *size = (unsigned)bytes;
}
__device__ bool zhlt_interpolation_wall(const LMZhltInterpFace *faces, const LMZhltInterpSurface *surfaces,
                                      unsigned face, const LMZhltInterpEdge &edge) {
    return edge.neighbor >= 0 && !edge.smooth &&
        direct_dot(faces[edge.neighbor].normal, surfaces[face].center) >= surfaces[edge.neighbor].distance;
}
extern "C" __global__ void count_zhlt_triangulations(LMZhltInterpConfig config, LMZhltInterpFace *faces,
    const LMZhltInterpSurface *surfaces, const LMZhltInterpEdge *edges, const LMZhltInterpPatch *patches,
    const unsigned *indices, unsigned *errors) {
    unsigned face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= config.faces) return;
    auto &out = faces[face]; const auto &surface = surfaces[face];
    out.points = out.point_count = out.walls = out.wall_count = 0;
    if (!config.bounces || !surface.active) return;
    unsigned long long points = 0;
    for (unsigned i = 0; i < surface.patch_count; ++i)
        if (!(patches[indices[surface.patch_first + i]].light.flags & 1)) ++points;
    for (unsigned i = 0; i < surface.edge_count; ++i) {
        const auto &edge = edges[surface.edge_first + i];
        if (zhlt_interpolation_wall(faces, surfaces, face, edge)) ++out.wall_count;
        if (!edge.smooth) continue;
        if (edge.neighbor < 0) { atomicOr(errors, 1u); continue; }
        const auto &neighbor = surfaces[edge.neighbor];
        for (unsigned j = 0; j < neighbor.patch_count; ++j)
            if (!(patches[indices[neighbor.patch_first + j]].light.flags & 1)) ++points;
    }
    if (points > 0xffffffffull) atomicOr(errors, 2u);
    else out.point_count = (unsigned)points;
}
extern "C" __global__ void prefix_zhlt_triangulations(LMZhltInterpConfig *config, LMZhltInterpFace *faces,
                                                       unsigned *errors) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned long long points = 0, walls = 0; unsigned maximum = 0;
    for (unsigned i = 0; i < config->faces; ++i) {
        auto &face = faces[i]; face.points = (unsigned)points; face.walls = (unsigned)walls;
        points += face.point_count; walls += face.wall_count;
        if (face.point_count > maximum) maximum = face.point_count;
    }
    if (points > (1u << 26) || walls > (1u << 24)) { atomicOr(errors, 4u); return; }
    config->points = (unsigned)points; config->walls = (unsigned)walls; config->max_points = maximum;
}
extern "C" __global__ void build_zhlt_triangulations(LMZhltInterpConfig config, const LMZhltInterpFace *faces,
    const LMZhltInterpSurface *surfaces, const LMZhltInterpEdge *edges, const LMZhltInterpPatch *patches,
    const unsigned *indices, unsigned *points, LMZhltInterpWall *walls, unsigned *errors) {
    unsigned face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= config.faces || !config.bounces || !surfaces[face].active) return;
    const auto &out = faces[face]; const auto &surface = surfaces[face];
    unsigned point = out.points, wall_index = out.walls;
    for (unsigned i = 0; i < surface.patch_count; ++i) {
        unsigned patch = indices[surface.patch_first + i];
        if (!(patches[patch].light.flags & 1)) points[point++] = patch;
    }
    for (unsigned i = 0; i < surface.edge_count; ++i) {
        const auto &edge = edges[surface.edge_first + i];
        if (!zhlt_interpolation_wall(faces, surfaces, face, edge)) continue;
        auto &wall = walls[wall_index++]; float p0[3], delta1[3], delta2[3];
        for (unsigned c = 0; c < 3; ++c) {
            float delta = __double2float_rn(__dmul_rn((double)out.normal[c], 10000.0));
            p0[c] = __fadd_rn(edge.vertex[0][c], surface.offset[c]);
            float p1 = __fadd_rn(edge.vertex[1][c], surface.offset[c]);
            wall.vertices[0][c] = __fadd_rn(p0[c], delta);
            wall.vertices[1][c] = __fadd_rn(p1, delta);
            wall.vertices[2][c] = __fsub_rn(p1, delta);
            wall.vertices[3][c] = __fsub_rn(p0[c], delta);
            delta1[c] = __fsub_rn(wall.vertices[2][c], wall.vertices[1][c]);
            delta2[c] = __fsub_rn(wall.vertices[0][c], wall.vertices[1][c]);
        }
        native_cross(delta1, delta2, wall.normal); native_normalize(wall.normal);
        wall.distance = direct_dot(wall.normal, p0);
    }
    // Preserve repeated neighboring faces and their linked-list patch order.
    for (unsigned i = 0; i < surface.edge_count; ++i) {
        const auto &edge = edges[surface.edge_first + i];
        if (!edge.smooth || edge.neighbor < 0) continue;
        const auto &neighbor = surfaces[edge.neighbor];
        for (unsigned j = 0; j < neighbor.patch_count; ++j) {
            unsigned patch = indices[neighbor.patch_first + j];
            if (!(patches[patch].light.flags & 1)) points[point++] = patch;
        }
    }
    if (point != out.points + out.point_count || wall_index != out.walls + out.wall_count) atomicOr(errors, 8u);
}
__device__ void zhlt_swap_distance(LMZhltDistance *values, int a, int b) {
    LMZhltDistance value = values[a]; values[a] = values[b]; values[b] = value;
}
__device__ void zhlt_sort_distances(LMZhltDistance *values, LMZhltDistance *temporary, unsigned count) {
#ifdef LM_WINDOWS_ARITHMETIC
    // Match the native x64 runtime's median-of-three partitions, equal-key
    // grouping and small-range maximum selection. Equal distances affect
    // which three patches the legacy interpolator chooses.
    int begin[64], end[64], pending = 0;
    if (count < 2) return;
    begin[pending] = 0; end[pending++] = (int)count - 1;
    while (pending) {
        int first = begin[--pending], last = end[pending];
        for (;;) {
            int size = last - first + 1;
            if (size <= 8) {
                for (int tail = last; tail > first; --tail) {
                    int largest = first;
                    for (int i = first + 1; i <= tail; ++i)
                        if (values[i].distance > values[largest].distance) largest = i;
                    zhlt_swap_distance(values, largest, tail);
                }
                break;
            }
            int pivot = first + size / 2;
            if (values[first].distance > values[pivot].distance) zhlt_swap_distance(values, first, pivot);
            if (values[first].distance > values[last].distance) zhlt_swap_distance(values, first, last);
            if (values[pivot].distance > values[last].distance) zhlt_swap_distance(values, pivot, last);
            int left = first, right = last;
            for (;;) {
                if (pivot > left) {
                    ++left;
                    while (left < pivot && values[left].distance <= values[pivot].distance) ++left;
                }
                if (pivot <= left) {
                    ++left;
                    while (left <= last && values[left].distance <= values[pivot].distance) ++left;
                }
                --right;
                while (right > pivot && values[right].distance > values[pivot].distance) --right;
                if (right < left) break;
                zhlt_swap_distance(values, left, right);
                if (pivot == right) pivot = left;
            }
            ++right;
            if (pivot < right) {
                --right;
                while (right > pivot && values[right].distance == values[pivot].distance) --right;
            }
            if (pivot >= right) {
                --right;
                while (right > first && values[right].distance == values[pivot].distance) --right;
            }
            if (right - first >= last - left) {
                if (first < right) { begin[pending] = first; end[pending++] = right; }
                if (left >= last) break;
                first = left;
            } else {
                if (left < last) { begin[pending] = left; end[pending++] = last; }
                if (first >= right) break;
                last = right;
            }
        }
    }
#else
    // The native Linux runtime normally uses a stable merge for these records.
    for (unsigned width = 1; width < count; width *= 2) {
        for (unsigned first = 0; first < count; first += width * 2) {
            unsigned middle = first + width < count ? first + width : count;
            unsigned last = first + width * 2 < count ? first + width * 2 : count;
            unsigned a = first, b = middle;
            for (unsigned i = first; i < last; ++i)
                temporary[i] = a < middle && (b == last || values[a].distance <= values[b].distance) ? values[a++] : values[b++];
        }
        for (unsigned i = 0; i < count; ++i) values[i] = temporary[i];
    }
#endif
}
__device__ void zhlt_patch_light(const LMZhltInterpPatch &patch, int style, float *light) {
    for (unsigned s = 0; s < 4 && patch.light.styles[s] != 255; ++s)
        if (patch.light.styles[s] == style) {
            for (unsigned c = 0; c < 3; ++c) light[c] = patch.light.light[s][c];
            return;
        }
    light[0] = light[1] = light[2] = 0;
}
__device__ bool zhlt_point_edge(const float *point, const float *a, const float *b, const float *normal) {
    float edge[3], relative[3], cross[3];
    for (unsigned c = 0; c < 3; ++c) { edge[c] = __fsub_rn(a[c], b[c]); relative[c] = __fsub_rn(a[c], point[c]); }
    native_cross(edge, relative, cross);
    return direct_dot(cross, normal) >= 0;
}
__device__ bool zhlt_segment_plane(const float *normal, float distance, const float *a, const float *b, float *point) {
    float line[3], relative[3];
    for (unsigned c = 0; c < 3; ++c) line[c] = __fsub_rn(b[c], a[c]);
    float denominator = direct_dot(normal, line);
    if (denominator == 0) return false;
    for (unsigned c = 0; c < 3; ++c) relative[c] = __fsub_rn(__fmul_rn(normal[c], distance), a[c]);
    float fraction = __fdiv_rn(direct_dot(normal, relative), denominator);
    if (fraction < 0 || fraction > 1) return false;
    for (unsigned c = 0; c < 3; ++c) point[c] = __fadd_rn(a[c], __fmul_rn(fraction, line[c]));
    return true;
}
__device__ void zhlt_triangle_plane(const float *a, const float *b, const float *c, float *normal, float &distance) {
    float x[3], y[3];
    for (unsigned k = 0; k < 3; ++k) { x[k] = __fsub_rn(c[k], b[k]); y[k] = __fsub_rn(a[k], b[k]); }
    native_cross(x, y, normal); native_normalize(normal); distance = direct_dot(normal, a);
}
__device__ bool zhlt_line_wall(const LMZhltInterpWall *walls, unsigned count, const float *a, const float *b) {
    for (unsigned i = 0; i < count; ++i) {
        const auto &wall = walls[i]; float point[3];
        if (!zhlt_segment_plane(wall.normal, wall.distance, a, b, point)) continue;
        bool inside = true;
        for (unsigned j = 0; j < 4; ++j)
            if (!zhlt_point_edge(point, wall.vertices[j], wall.vertices[(j + 1) % 4], wall.normal)) { inside = false; break; }
        if (inside) return true;
    }
    return false;
}
__device__ bool zhlt_triangle_wall(const LMZhltInterpWall *walls, unsigned count,
    const float *a, const float *b, const float *c, const float *normal, float distance) {
    for (unsigned i = 0; i < count; ++i) {
        float point[3];
        if (zhlt_segment_plane(normal, distance, walls[i].vertices[0], walls[i].vertices[3], point) &&
            zhlt_point_edge(point, a, b, normal) && zhlt_point_edge(point, b, c, normal) && zhlt_point_edge(point, c, a, normal)) return true;
    }
    return zhlt_line_wall(walls, count, a, b) || zhlt_line_wall(walls, count, a, c) || zhlt_line_wall(walls, count, b, c);
}
__device__ void zhlt_lerp_triangle(const LMZhltInterpFace &face, const LMZhltInterpPatch &a,
    const LMZhltInterpPatch &b, const LMZhltInterpPatch &c, const float *point, int style, float *out) {
    float base[3], second[3], third[3], delta[3], n1[3], n2[3];
    zhlt_patch_light(a, style, base); zhlt_patch_light(b, style, second); zhlt_patch_light(c, style, third);
    for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(a.origin[k], b.origin[k]);
    native_normalize(delta); native_cross(delta, face.normal, n1); float d1 = direct_dot(a.origin, n1);
    for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(a.origin[k], c.origin[k]);
    native_normalize(delta); native_cross(delta, face.normal, n2); float d2 = direct_dot(a.origin, n2);
    float x = __fsub_rn(direct_dot(point, n1), d1), y = __fsub_rn(direct_dot(point, n2), d2);
    float y1 = __fsub_rn(direct_dot(b.origin, n2), d2), x2 = __fsub_rn(direct_dot(c.origin, n1), d1);
    for (unsigned k = 0; k < 3; ++k) out[k] = base[k];
    if ((double)fabsf(x2) >= .01)
        for (unsigned k = 0; k < 3; ++k) out[k] = __fadd_rn(out[k], __fdiv_rn(__fmul_rn(x, __fsub_rn(third[k], base[k])), x2));
    if ((double)fabsf(y1) >= .01)
        for (unsigned k = 0; k < 3; ++k) out[k] = __fadd_rn(out[k], __fdiv_rn(__fmul_rn(y, __fsub_rn(second[k], base[k])), y1));
}
__device__ bool zhlt_lerp_edge(const LMZhltInterpFace &face, const LMZhltInterpWall *walls,
    const LMZhltInterpPatch &a, const LMZhltInterpPatch &b, const LMZhltInterpPatch &c,
    const float *point, int style, float *out) {
    float from[3];
    for (unsigned k = 0; k < 3; ++k) from[k] = __fsub_rn(point[k], a.origin[k]);
    native_normalize(from);
    for (unsigned edge = 0; edge < 2; ++edge) {
        const auto &other = edge ? c : b;
        if (zhlt_line_wall(walls, face.wall_count, a.origin, other.origin)) continue;
        float delta[3];
        for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(other.origin[k], a.origin[k]);
        native_normalize(delta);
        if ((double)direct_dot(from, delta) < .01) continue;
        for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(point[k], a.origin[k]);
        float first = native_length(delta);
        for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(point[k], other.origin[k]);
        float second = native_length(delta), total = __fadd_rn(first, second);
        float l1[3], l2[3]; zhlt_patch_light(a, style, l1);
        // ZHLT's nearest/second edge uses the first patch for both terms.
        zhlt_patch_light(edge ? other : a, style, l2);
        for (unsigned k = 0; k < 3; ++k)
            out[k] = __fdiv_rn(__fadd_rn(__fmul_rn(l1[k], second), __fmul_rn(l2[k], first)), total);
        return true;
    }
    return false;
}
extern "C" __global__ void calculate_zhlt_interpolation(const LMZhltInterpFace *faces,
    const LMZhltInterpPatch *patches, const LMZhltInterpWall *walls, const unsigned *indices,
    LMZhltInterpConfig config, const LMNativeLightmapSample *samples, unsigned count,
    LMZhltDistance *scratch, LMZhltInterpResult *output) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const auto &sample = samples[row]; const auto &face = faces[sample.surface];
    LMZhltInterpResult result{};
    for (unsigned c = 0; c < 3; ++c) result.light[c] = __fmul_rn(sample.light[c], config.direct_scale);
    result.floor = __fmul_rn(face.floor, 128.0f);
    if (config.bounces && face.point_count) {
        auto *ordered = scratch + (unsigned long long)row * config.max_points * 2;
        for (unsigned i = 0; i < face.point_count; ++i) {
            const auto &patch = patches[indices[face.points + i]];
            float delta[3];
            for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(patch.origin[c], sample.position[c]);
            ordered[i] = {native_length(delta), i};
        }
        zhlt_sort_distances(ordered, ordered + config.max_points, face.point_count);
        float point[3], light[3]; bool interpolated = false;
        for (unsigned c = 0; c < 3; ++c) point[c] = sample.position[c];
        if (face.point_count > 3 && config.enabled) {
            const auto &a = patches[indices[face.points + ordered[0].patch]];
            const auto &b = patches[indices[face.points + ordered[1].patch]];
            const auto &c = patches[indices[face.points + ordered[2].patch]];
            float normal[3], distance;
            zhlt_triangle_plane(a.origin, b.origin, c.origin, normal, distance);
            float shift = __fsub_rn(__fadd_rn(distance, 0.0f), direct_dot(point, normal));
            for (unsigned k = 0; k < 3; ++k) point[k] = __fadd_rn(point[k], __fmul_rn(shift, normal[k]));
            if (zhlt_point_edge(point, a.origin, b.origin, normal) && zhlt_point_edge(point, b.origin, c.origin, normal) && zhlt_point_edge(point, c.origin, a.origin, normal)) {
                if (!zhlt_triangle_wall(walls + face.walls, face.wall_count, a.origin, b.origin, c.origin, normal, distance)) {
                    zhlt_lerp_triangle(face, a, b, c, point, sample.style, light); interpolated = true;
                }
            } else interpolated = zhlt_lerp_edge(face, walls + face.walls, a, b, c, point, sample.style, light);
        }
        if (!interpolated) {
            unsigned nearest = indices[face.points + ordered[0].patch];
            for (unsigned i = 0; i < face.point_count; ++i) {
                unsigned index = indices[face.points + ordered[i].patch];
                if (patches[index].face == (unsigned)sample.surface) { nearest = index; break; }
            }
            zhlt_patch_light(patches[nearest], sample.style, light);
        }
        if (isfinite(light[0]) && isfinite(light[1]) && isfinite(light[2]))
            for (unsigned c = 0; c < 3; ++c) {
                result.indirect[c] = light[c];
                result.light[c] = __fadd_rn(result.light[c], light[c]);
            }
    }
    output[row] = result;
}
extern "C" __global__ void build_zhlt_interpolation_plans(const LMZhltInterpFace *faces,
    const LMZhltInterpPatch *patches, const LMZhltInterpWall *walls, const unsigned *indices,
    LMZhltInterpConfig config, const LMNativeLightmapSample *samples, unsigned count,
    LMZhltDistance *scratch, LMZhltInterpPlan *output) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const auto &sample = samples[row]; const auto &face = faces[sample.surface];
    LMZhltInterpPlan plan{};
    if (!config.bounces || !face.point_count) { output[row] = plan; return; }
    auto *ordered = scratch + (unsigned long long)row * config.max_points * 2;
    for (unsigned i = 0; i < face.point_count; ++i) {
        const auto &patch = patches[indices[face.points + i]];
        float delta[3];
        for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(patch.origin[k], sample.position[k]);
        ordered[i] = {native_length(delta), i};
    }
    zhlt_sort_distances(ordered, ordered + config.max_points, face.point_count);
    float point[3];
    for (unsigned k = 0; k < 3; ++k) point[k] = sample.position[k];
    if (face.point_count > 3 && config.enabled) {
        for (unsigned i = 0; i < 3; ++i) plan.patches[i] = indices[face.points + ordered[i].patch];
        const auto &a = patches[plan.patches[0]], &b = patches[plan.patches[1]], &c = patches[plan.patches[2]];
        float normal[3], distance;
        zhlt_triangle_plane(a.origin, b.origin, c.origin, normal, distance);
        float shift = __fsub_rn(__fadd_rn(distance, 0.0f), direct_dot(point, normal));
        for (unsigned k = 0; k < 3; ++k) point[k] = __fadd_rn(point[k], __fmul_rn(shift, normal[k]));
        if (zhlt_point_edge(point, a.origin, b.origin, normal) && zhlt_point_edge(point, b.origin, c.origin, normal) &&
            zhlt_point_edge(point, c.origin, a.origin, normal)) {
            if (!zhlt_triangle_wall(walls + face.walls, face.wall_count, a.origin, b.origin, c.origin, normal, distance)) {
                float delta[3], n1[3], n2[3];
                for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(a.origin[k], b.origin[k]);
                native_normalize(delta); native_cross(delta, face.normal, n1); float d1 = direct_dot(a.origin, n1);
                for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(a.origin[k], c.origin[k]);
                native_normalize(delta); native_cross(delta, face.normal, n2); float d2 = direct_dot(a.origin, n2);
                plan.factors[0] = __fsub_rn(direct_dot(point, n1), d1);
                plan.factors[1] = __fsub_rn(direct_dot(c.origin, n1), d1);
                plan.factors[2] = __fsub_rn(direct_dot(point, n2), d2);
                plan.factors[3] = __fsub_rn(direct_dot(b.origin, n2), d2);
                plan.mode = 2;
            }
        } else {
            float from[3];
            for (unsigned k = 0; k < 3; ++k) from[k] = __fsub_rn(point[k], a.origin[k]);
            native_normalize(from);
            for (unsigned edge = 0; edge < 2; ++edge) {
                const auto &other = edge ? c : b;
                if (zhlt_line_wall(walls + face.walls, face.wall_count, a.origin, other.origin)) continue;
                float delta[3];
                for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(other.origin[k], a.origin[k]);
                native_normalize(delta);
                if ((double)direct_dot(from, delta) < .01) continue;
                for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(point[k], a.origin[k]);
                float first = native_length(delta);
                for (unsigned k = 0; k < 3; ++k) delta[k] = __fsub_rn(point[k], other.origin[k]);
                float second = native_length(delta);
                // Preserve ZHLT's first-edge use of a for both light terms.
                plan.patches[1] = edge ? plan.patches[2] : plan.patches[0];
                plan.factors[0] = first; plan.factors[1] = second;
                plan.factors[2] = __fadd_rn(first, second); plan.mode = 3;
                break;
            }
        }
    }
    if (!plan.mode) {
        plan.mode = 1; plan.patches[0] = indices[face.points + ordered[0].patch];
        for (unsigned i = 0; i < face.point_count; ++i) {
            unsigned index = indices[face.points + ordered[i].patch];
            if (patches[index].face == (unsigned)sample.surface) { plan.patches[0] = index; break; }
        }
    }
    output[row] = plan;
}
extern "C" __global__ void replay_zhlt_interpolation_plans(const LMZhltInterpFace *faces,
    const LMZhltInterpPatch *patches, LMZhltInterpConfig config, const LMNativeLightmapSample *samples,
    unsigned count, const LMZhltInterpPlan *plans, LMZhltInterpResult *output) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const auto &sample = samples[row]; const auto &plan = plans[row];
    LMZhltInterpResult result{};
    for (unsigned k = 0; k < 3; ++k) result.light[k] = __fmul_rn(sample.light[k], config.direct_scale);
    result.floor = __fmul_rn(faces[sample.surface].floor, 128.0f);
    if (plan.mode) {
        float light[3], second[3], third[3];
        zhlt_patch_light(patches[plan.patches[0]], sample.style, light);
        if (plan.mode == 2) {
            float base[3]; for (unsigned k = 0; k < 3; ++k) base[k] = light[k];
            zhlt_patch_light(patches[plan.patches[1]], sample.style, second);
            zhlt_patch_light(patches[plan.patches[2]], sample.style, third);
            if ((double)fabsf(plan.factors[1]) >= .01)
                for (unsigned k = 0; k < 3; ++k) light[k] = __fadd_rn(light[k],
                    __fdiv_rn(__fmul_rn(plan.factors[0], __fsub_rn(third[k], base[k])), plan.factors[1]));
            if ((double)fabsf(plan.factors[3]) >= .01)
                for (unsigned k = 0; k < 3; ++k) light[k] = __fadd_rn(light[k],
                    __fdiv_rn(__fmul_rn(plan.factors[2], __fsub_rn(second[k], base[k])), plan.factors[3]));
        } else if (plan.mode == 3) {
            zhlt_patch_light(patches[plan.patches[1]], sample.style, second);
            for (unsigned k = 0; k < 3; ++k) light[k] = __fdiv_rn(__fadd_rn(
                __fmul_rn(light[k], plan.factors[1]), __fmul_rn(second[k], plan.factors[0])), plan.factors[2]);
        }
        if (isfinite(light[0]) && isfinite(light[1]) && isfinite(light[2]))
            for (unsigned k = 0; k < 3; ++k) {
                result.indirect[k] = light[k]; result.light[k] = __fadd_rn(result.light[k], light[k]);
            }
    }
    output[row] = result;
}
