// ZHLT patch geometry. Its winding cleanup and HuntForWorld semantics differ
// from QRAD and modern VHLT, including the ordered in-place candidate nudges.
// The runtime enables this with the native geometry dispatch. Explicit audits
// additionally run the original CPU constructors to check the returned data.
#if defined(LM_ENABLE_ZHLT_GEOMETRY_PORT)
namespace zhlt_geometry {
using Polygon = QradPolygon;
struct World {
    const LMTraceNode *nodes;
    const int *contents;
    unsigned node_count, leaf_count;
};
__device__ void copy(Polygon &destination, const Polygon &source) {
    destination.count = source.count;
    for (unsigned i = 0; i < source.count; ++i)
        for (unsigned c = 0; c < 3; ++c) destination.point[i][c] = source.point[i][c];
}
__device__ bool zero(const float *v) {
    for (unsigned c = 0; c < 3; ++c) if ((double)fabsf(v[c]) > .001) return false;
    return true;
}
__device__ void clean(Polygon &polygon) {
    if (!polygon.count) return;
    const unsigned count = polygon.count;
    unsigned kept = 0;
    float previous[3]{}, first[3];
    for (unsigned c = 0; c < 3; ++c) first[c] = polygon.point[0][c];
    if (polygon.count > 1) {
        for (unsigned c = 0; c < 3; ++c)
            previous[c] = __fsub_rn(polygon.point[0][c], polygon.point[polygon.count - 1][c]);
        native_normalize(previous);
    }
    for (unsigned i = 0; i < count; ++i) {
        float direction[3], sum[3];
        const float *next = i + 1 == count ? first : polygon.point[i + 1];
        for (unsigned c = 0; c < 3; ++c)
            direction[c] = __fsub_rn(polygon.point[i][c], next[c]);
        native_normalize(direction);
        for (unsigned c = 0; c < 3; ++c) sum[c] = __fadd_rn(direction[c], previous[c]);
        if (!zero(sum)) {
            for (unsigned c = 0; c < 3; ++c) polygon.point[kept][c] = polygon.point[i][c];
            ++kept;
        }
        for (unsigned c = 0; c < 3; ++c) previous[c] = -direction[c];
    }
    polygon.count = kept;
}
__device__ void bounds(const Polygon &polygon, float *mins, float *maxs) {
    for (unsigned c = 0; c < 3; ++c) { mins[c] = 1.0e9f; maxs[c] = -1.0e9f; }
    for (unsigned i = 0; i < polygon.count; ++i) for (unsigned c = 0; c < 3; ++c) {
        mins[c] = mins[c] < polygon.point[i][c] ? mins[c] : polygon.point[i][c];
        maxs[c] = maxs[c] > polygon.point[i][c] ? maxs[c] : polygon.point[i][c];
    }
}
__device__ bool append(Polygon &polygon, const float *point, unsigned *errors) {
    if (polygon.count == 128) { atomicOr(errors, 1u); return false; }
    for (unsigned c = 0; c < 3; ++c) polygon.point[polygon.count][c] = point[c];
    ++polygon.count; return true;
}
__device__ bool split(const Polygon &input, const float *normal, float distance,
                     Polygon &front, Polygon &back, unsigned *errors) {
    float distances[129]; unsigned sides[129], counts[3]{};
    front.count = back.count = 0;
    for (unsigned i = 0; i < input.count; ++i) {
        distances[i] = __fsub_rn(direct_dot(input.point[i], normal), distance);
        sides[i] = (double)distances[i] > .01 ? 0 : (double)distances[i] < -.01 ? 1 : 2;
        ++counts[sides[i]];
    }
    if (!counts[0]) { copy(back, input); return false; }
    if (!counts[1]) { copy(front, input); return false; }
    distances[input.count] = distances[0]; sides[input.count] = sides[0];
    for (unsigned i = 0; i < input.count; ++i) {
        const float *a = input.point[i], *b = input.point[(i + 1) % input.count];
        if (sides[i] == 2) {
            if (!append(front, a, errors) || !append(back, a, errors)) return false;
            continue;
        }
        if (!append(sides[i] ? back : front, a, errors)) return false;
        if (sides[i + 1] == 2 || sides[i + 1] == sides[i]) continue;
        float fraction = __fdiv_rn(distances[i], __fsub_rn(distances[i], distances[i + 1]));
        float middle[3];
        for (unsigned c = 0; c < 3; ++c)
            middle[c] = normal[c] == 1 ? distance : normal[c] == -1 ? -distance :
                __fadd_rn(a[c], __fmul_rn(fraction, __fsub_rn(b[c], a[c])));
        if (!append(front, middle, errors) || !append(back, middle, errors)) return false;
    }
    clean(front); clean(back);
    return true;
}
__device__ int leaf(const World &world, const float *point, unsigned *errors) {
    int node = 0; unsigned visits = 0;
    while (node >= 0) {
        if ((unsigned)node >= world.node_count || ++visits > world.node_count) {
            atomicOr(errors, 2u); return 0;
        }
        const auto &plane = world.nodes[node];
        float distance = __fsub_rn(direct_dot(point, plane.normal), plane.dist);
        node = plane.children[distance >= 0 ? 0 : 1];
    }
    unsigned result = (unsigned)(-node - 1);
    if (result >= world.leaf_count) { atomicOr(errors, 2u); return 0; }
    return (int)result;
}
__device__ int hunt_leaf(const World &world, float *point, const float *normal, float distance,
                        const float *offset, float hunt_offset, unsigned *errors,
                        unsigned size = 11, float spacing = .1f) {
    float original[3], best[3], current[3];
    for (unsigned c = 0; c < 3; ++c) original[c] = best[c] = point[c];
    float translated = __fadd_rn(distance, direct_dot(normal, offset));
    if ((double)spacing < .1) spacing = .1f;
    if (!size) size = 11;
    const float scales[3]{0, -spacing, spacing};
    int found = -1;
    for (unsigned ring = 1; ring < size; ++ring) {
        for (unsigned x = 0; x < 3; ++x) {
            current[0] = __fadd_rn(original[0], __fmul_rn(scales[x], (float)ring));
            for (unsigned y = 0; y < 3; ++y) {
                current[1] = __fadd_rn(original[1], __fmul_rn(scales[y], (float)ring));
                for (unsigned z = 0; z < 3; ++z) {
                    current[2] = __fadd_rn(original[2], __fmul_rn(scales[z], (float)ring));
                    float scale = __fsub_rn(__fadd_rn(translated, hunt_offset), direct_dot(normal, current));
                    for (unsigned c = 0; c < 3; ++c) current[c] = __fadd_rn(current[c], __fmul_rn(scale, normal[c]));
                    float delta[3];
                    for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(current[c], original[c]);
                    float distance_from_origin = __double2float_rn(native_interp_length(delta));
                    if (!(distance_from_origin < 99999999.0f)) continue;
                    int index = leaf(world, current, errors);
                    if (!index || world.contents[index] == -6 || world.contents[index] == -2) continue;
                    if (!x && !y && !z) {
                        for (unsigned c = 0; c < 3; ++c) point[c] = current[c];
                        return index;
                    }
                    for (unsigned c = 0; c < 3; ++c) best[c] = current[c];
                    found = index;
                    // The source never updates best_dist; the last accepted
                    // noncentral candidate wins in the first successful ring.
                }
            }
        }
        if (found >= 0) break;
    }
    for (unsigned c = 0; c < 3; ++c) point[c] = best[c];
    return found;
}
__device__ bool hunt(const World &world, float *point, const float *normal, float distance,
                    const float *offset, float hunt_offset, unsigned *errors) {
    return hunt_leaf(world, point, normal, distance, offset, hunt_offset, errors) >= 0;
}
__device__ void place(const World &world, float *point, const float *normal, float distance,
                     const float *offset, unsigned &flags, unsigned *errors) {
    const float shifts[5]{.01f, .1f, .5f, -.01f, -.1f};
    for (float shift : shifts) if (hunt(world, point, normal, distance, offset, shift, errors)) return;
    for (unsigned c = 0; c < 3; ++c) point[c] = __fadd_rn(normal[c], point[c]);
    if (leaf(world, point, errors) != 0) return;
    for (float shift : shifts) if (hunt(world, point, normal, distance, offset, shift, errors)) return;
    flags |= 1u;
}

using StripFrame = LMZhltStripFrame;
struct Strips {
    StripFrame current;
    StripFrame *pending;
    unsigned count, capacity;
    float normal[3], step;
    bool ready, search;
    unsigned *errors;

    __device__ bool accepted(const Polygon &front, const Polygon &back) const {
        return qrad_polygon_area(front) > 1.0f && qrad_polygon_area(back) > 1.0f;
    }
    __device__ bool descend(const Polygon &front, const Polygon &back, float distance) {
        if (count == capacity) { atomicOr(errors, 4u); ready = false; return false; }
        copy(pending[count].polygon, back); pending[count++].distance = distance;
        copy(current.polygon, front); current.distance = distance; search = true;
        return true;
    }
    // Return whether CreateStrips splits the initial winding. Its first cut is
    // exactly at the grid plane; only its descendants try +/- one grid step.
    __device__ bool begin(const Polygon &input, const float *axis, float distance, float spacing,
                         StripFrame *stack, unsigned size, unsigned *status) {
        pending = stack; capacity = size; count = 0; step = spacing; errors = status; ready = true; search = false;
        for (unsigned c = 0; c < 3; ++c) normal[c] = axis[c];
        copy(current.polygon, input); current.distance = distance;
        Polygon front, back;
        if (!split(input, normal, distance, front, back, errors) || !accepted(front, back)) return false;
        return descend(front, back, distance);
    }
    __device__ bool next(Polygon &output) {
        if (!ready) return false;
        if (!search) { copy(output, current.polygon); ready = false; return true; }
        for (;;) {
            Polygon front, back;
            float distance = __fadd_rn(current.distance, step);
            bool both = split(current.polygon, normal, distance, front, back, errors);
            bool divide = both && accepted(front, back);
            if (!both) {
                distance = __fsub_rn(current.distance, step);
                both = split(current.polygon, normal, distance, front, back, errors);
                divide = both && accepted(front, back);
            }
            if (divide) {
                if (!descend(front, back, distance)) return false;
                continue;
            }
            copy(output, current.polygon);
            if (count) {
                --count;
                copy(current.polygon, pending[count].polygon); current.distance = pending[count].distance;
            }
            else ready = false;
            return true;
        }
    }
};

__device__ void grid(const float *origin, const float *normal, const float texture[2][4],
                    float axes[2][3], float distances[2]) {
    for (unsigned t = 0; t < 2; ++t) {
        float delta1[3], delta2[3];
        // The original adds these vectors to the placed origin, then subtracts
        // the origin again. Keep both roundings before taking the cross product.
        for (unsigned c = 0; c < 3; ++c) {
            delta1[c] = __fsub_rn(__fadd_rn(origin[c], normal[c]), origin[c]);
            delta2[c] = __fsub_rn(__fadd_rn(origin[c], texture[t][c]), origin[c]);
        }
        native_cross(delta1, delta2, axes[t]); native_normalize(axes[t]);
        distances[t] = direct_dot(axes[t], origin);
    }
}
__device__ float texture_scale(const float texture[2][4], bool enabled) {
    if (!enabled) return 1;
    float lengths[2]{};
    for (unsigned t = 0; t < 2; ++t) {
        for (unsigned c = 0; c < 3; ++c)
            lengths[t] = __fadd_rn(lengths[t], __fmul_rn(texture[t][c], texture[t][c]));
        lengths[t] = __double2float_rn(__dsqrt_rn((double)lengths[t]));
    }
    return __double2float_rn(__ddiv_rn(2.0, (double)__fadd_rn(lengths[0], lengths[1])));
}

struct Output {
    World world;
    const LMZhltGeometryModelResult *model;
    LMZhltGeometryFaceResult *face;
    LMZhltGeometryPatch *patches;
    float *vertices;
    unsigned id, count = 0, points = 0, inherited_flags;
    bool generate;

    __device__ bool emit(const Polygon &polygon) {
        if (++count >= 16384 || points > (1u << 25) - polygon.count) {
            atomicOr(&face->status, 8u); return false;
        }
        if (generate) {
            if (count > face->patches || points + polygon.count > face->points) {
                atomicOr(&face->status, 16u); return false;
            }
            LMZhltGeometryPatch out{};
            out.face = id; out.style = model->style; out.scale = face->scale; out.chop = face->chop;
            out.flags = inherited_flags; out.first = face->first_point + points; out.count = polygon.count;
            if (face->divide) {
                out.area = qrad_polygon_area(polygon); qrad_polygon_center(polygon, out.origin);
                place(world, out.origin, face->normal, face->distance, model->origin, out.flags, &face->status);
                if (count == 1) inherited_flags = out.flags;
            } else {
                out.area = face->area;
                for (unsigned c = 0; c < 3; ++c) out.origin[c] = face->origin[c];
            }
            patches[face->first_patch + count - 1] = out;
            for (unsigned i = 0; i < polygon.count; ++i)
                for (unsigned c = 0; c < 3; ++c) vertices[size_t(out.first + i) * 3 + c] = polygon.point[i][c];
        }
        points += polygon.count;
        return true;
    }
};
} // namespace zhlt_geometry

extern "C" __global__ void prepare_zhlt_geometry_models(const LMZhltGeometryModel *models,
    unsigned count, LMZhltGeometryModelResult *results) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto &input = models[i]; LMZhltGeometryModelResult result{};
    for (unsigned c = 0; c < 3; ++c) {
        result.origin[c] = input.alternate_origin ? __fsub_rn(input.light_origin[c], input.model_center[c]) : input.origin[c];
        double value = input.transparency[c];
        if (value < 0) value = 0;
        result.transparency[c] = __double2float_rn(value);
    }
    result.style = input.style < 0 ? (unsigned)(-(long long)input.style) : (unsigned)input.style;
    result.lightmode = input.lightmode; result.transparent = input.transparent;
    results[i] = result;
}

extern "C" __global__ void prepare_zhlt_geometry_faces(const LMZhltGeometryFace *faces,
    const LMQradGeometryEdge *edges, const LMZhltGeometryModelResult *models,
    const LMTraceNode *nodes, const int *contents, LMZhltGeometryConfig config,
    LMZhltGeometryFaceResult *results, LMWinding128 *windings) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.faces) return;
    const auto &face = faces[i]; const auto &model = models[face.model];
    LMZhltGeometryFaceResult result{}; LMWinding128 winding{};
    for (unsigned c = 0; c < 3; ++c) result.normal[c] = face.side ? __fsub_rn(0.0f, face.normal[c]) : face.normal[c];
    result.distance = face.side ? -face.distance : face.distance;
    result.adjusted_distance = __fadd_rn(result.distance, direct_dot(result.normal, model.origin));
    if (!face.active) { results[i] = result; zhlt_geometry::copy(windings[i], winding); return; }
    if (face.count > 128) { result.status = 1; results[i] = result; return; }
    winding.count = face.count;
    for (unsigned e = 0; e < face.count; ++e) {
        const auto &edge = edges[face.first + e];
        for (unsigned c = 0; c < 3; ++c) winding.point[e][c] = edge.vertex[edge.index < 0 ? 1 : 0][c];
    }
    zhlt_geometry::clean(winding);
    for (unsigned p = 0; p < winding.count; ++p)
        for (unsigned c = 0; c < 3; ++c) winding.point[p][c] = __fadd_rn(winding.point[p][c], model.origin[c]);
    zhlt_geometry::copy(windings[i], winding); result.winding_count = winding.count;
    zhlt_geometry::bounds(winding, result.mins, result.maxs);
    if (face.special || winding.count < 3) { results[i] = result; return; }
    result.area = qrad_polygon_area(winding);
    qrad_polygon_center(winding, result.origin);
    zhlt_geometry::World world{nodes, contents, config.nodes, config.leaves};
    results[i].status = 0;
    zhlt_geometry::place(world, result.origin, result.normal, result.distance, model.origin, result.flags, &results[i].status);
    result.status = results[i].status;
    result.scale = zhlt_geometry::texture_scale(face.texture, config.texscale != 0);
    bool dark = zhlt_geometry::zero(face.emission);
    result.chop = __fmul_rn(dark ? config.chop : config.texchop, result.scale);
    if (!dark && config.extra) result.chop = __double2float_rn(__dmul_rn((double)result.chop, .5));
    for (unsigned e = 0; e < face.count; ++e) {
        const auto &edge = edges[face.first + e];
        for (unsigned c = 0; c < 3; ++c) {
            result.center[c] = __fadd_rn(edge.vertex[edge.index > 0 ? 0 : 1][c], result.center[c]);
            result.center[c] = __fadd_rn(edge.vertex[edge.index > 0 ? 1 : 0][c], result.center[c]);
        }
    }
    double reciprocal = __ddiv_rn(1.0, (double)(face.count * 2));
    for (unsigned c = 0; c < 3; ++c)
        result.center[c] = __fadd_rn(__double2float_rn(__dmul_rn((double)result.center[c], reciprocal)), model.origin[c]);
    float delta[3];
    for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(result.maxs[c], result.mins[c]);
    float length = __double2float_rn(native_interp_length(delta));
    result.divide = config.subdivide && length > (dark ? config.chop : config.texchop) && result.area >= 1.0f;
    result.patches = 1; result.points = winding.count;
    results[i] = result;
}

extern "C" __global__ void subdivide_zhlt_geometry(const LMZhltGeometryFace *faces,
    const LMZhltGeometryModelResult *models, const LMTraceNode *nodes, const int *contents,
    LMZhltGeometryConfig config, const unsigned *ids, unsigned count, unsigned capacity, unsigned generate,
    LMZhltStripFrame *stacks, const LMWinding128 *windings, LMZhltGeometryFaceResult *metadata,
    LMZhltGeometryPatch *patches, float *vertices) {
    unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= count) return;
    unsigned id = ids[task];
    auto &meta = metadata[id];
    if (!meta.patches) return;
    meta.status = 0;
    const auto &face = faces[id]; const auto &model = models[face.model];
    zhlt_geometry::Output output;
    output.world = {nodes, contents, config.nodes, config.leaves};
    output.model = &model; output.face = &meta; output.id = id; output.generate = generate != 0;
    output.patches = patches; output.vertices = vertices; output.inherited_flags = meta.flags;
    if (!meta.divide) {
        output.emit(windings[id]);
    } else {
        float axes[2][3], distances[2];
        zhlt_geometry::grid(meta.origin, meta.normal, face.texture, axes, distances);
        auto *stack_a = stacks + size_t(task) * capacity * 2;
        auto *stack_b = stack_a + capacity;
        unsigned a_count = 0, b_count = 0;
        // cutWindingWithGrid leaves unsplit A strips in their initial slots and
        // appends children of split A strips afterward. Preserve both groups.
        for (unsigned pass = 0; pass < 2; ++pass) {
            zhlt_geometry::Strips a;
            a.begin(windings[id], axes[0], distances[0], meta.chop, stack_a, capacity, &meta.status);
            if (meta.status) return;
            LMWinding128 strip;
            while (a.next(strip)) {
                if (meta.status) return;
                if (!pass && ++a_count >= 16384) { atomicOr(&meta.status, 8u); return; }
                zhlt_geometry::Strips b;
                bool divided = b.begin(strip, axes[1], distances[1], meta.chop, stack_b, capacity, &meta.status);
                if (meta.status) return;
                if (!divided) {
                    if (!pass && !output.emit(strip)) return;
                } else if (pass) {
                    LMWinding128 child;
                    while (b.next(child)) {
                        if (meta.status) return;
                        if (++b_count + a_count >= 16384) { atomicOr(&meta.status, 8u); return; }
                        if (!output.emit(child)) return;
                    }
                    if (meta.status) return;
                }
            }
            if (meta.status) return;
        }
    }
    if (generate) {
        if (output.count != meta.patches || output.points != meta.points) atomicOr(&meta.status, 16u);
    } else {
        meta.patches = output.count; meta.points = output.points;
    }
}

extern "C" __global__ void prefix_zhlt_geometry(const unsigned *order, LMZhltGeometryConfig config,
    LMZhltGeometryFaceResult *faces, LMZhltGeometryTotals *totals) {
    if (blockIdx.x || threadIdx.x) return;
    LMZhltGeometryTotals out{};
    for (unsigned i = 0; i < config.order; ++i) {
        auto &face = faces[order[i]];
        if (face.status) { out.status = face.status; *totals = out; return; }
        face.first_patch = out.patches; face.first_point = out.points; face.winding_first = out.winding_points;
        if (face.patches > 65535u * 4 - out.patches || face.points > (1u << 25) - out.points ||
            face.winding_count > (1u << 24) - out.winding_points) {
            out.status = 32u; *totals = out; return;
        }
        out.patches += face.patches; out.points += face.points; out.winding_points += face.winding_count;
        if (face.patches) out.area = __fadd_rn(out.area, face.area);
    }
    *totals = out;
}
extern "C" __global__ void pack_zhlt_face_windings(const LMWinding128 *input,
    const LMZhltGeometryFaceResult *faces, unsigned count, float *vertices) {
    unsigned face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= count) return;
    const auto &polygon = input[face]; const auto &meta = faces[face];
    for (unsigned i = 0; i < polygon.count; ++i)
        for (unsigned c = 0; c < 3; ++c) vertices[size_t(meta.winding_first + i) * 3 + c] = polygon.point[i][c];
}
extern "C" __global__ void sort_zhlt_geometry(const LMZhltGeometryPatch *patches, unsigned count,
    unsigned faces, LMZhltDistance *indices, LMZhltDistance *temporary, unsigned *order,
    unsigned *heads, unsigned *next) {
    if (blockIdx.x || threadIdx.x) return;
    for (unsigned i = 0; i < count; ++i) indices[i] = {(float)patches[i].face, i};
    zhlt_sort_distances(indices, temporary, count);
    for (unsigned i = 0; i < faces; ++i) heads[i] = ~0u;
    if (count) heads[0] = 0; // Preserve the legacy first-face assignment.
    for (unsigned i = 0; i < count; ++i) {
        order[i] = indices[i].patch; next[i] = ~0u;
        if (i) {
            unsigned face = patches[order[i]].face;
            if (face == patches[order[i - 1]].face) next[i - 1] = i;
            else heads[face] = i;
        }
    }
}
extern "C" __global__ void collect_zhlt_geometry_status(const unsigned *ids, unsigned count,
    const LMZhltGeometryFaceResult *faces, unsigned *status) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) status[i] = faces[ids[i]].status;
}
extern "C" __global__ void pair_zhlt_geometry_edges(const LMZhltGeometryFace *faces,
    const LMZhltGeometryFaceResult *planes, const unsigned *offsets, const unsigned *occurrences,
    LMZhltGeometryConfig config, LMZhltGeometryEdgeResult *output) {
    unsigned edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= config.edge_ids) return;
    LMZhltGeometryEdgeResult result{{-1, -1}, {0, 0, 0}, 0, 0};
    for (unsigned i = offsets[edge]; i < offsets[edge + 1]; ++i) {
        unsigned occurrence = occurrences[i];
        result.faces[occurrence & 1] = occurrence >> 1;
        if (result.faces[0] < 0 || result.faces[1] < 0) continue;
        if (faces[result.faces[0]].plane == faces[result.faces[1]].plane) {
            result.coplanar = 1;
        } else {
            const float *a = planes[result.faces[0]].normal, *b = planes[result.faces[1]].normal;
            result.cosine = direct_dot(a, b);
            if ((double)result.cosine > 1.0 - .00001) result.coplanar = 1;
            else if (config.smoothing > 0 && result.cosine >= config.smoothing) {
                for (unsigned c = 0; c < 3; ++c) result.normal[c] = __fadd_rn(a[c], b[c]);
                native_normalize(result.normal);
            }
        }
    }
    output[edge] = result;
}
#endif
