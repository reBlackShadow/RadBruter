// Native VL34 sample fragments and nearest-position lookup. Each query retains
// the original 100-fragment cap and list/edge encounter order in a bounded tile.
extern "C" __global__ void calculate_vhlt_back_positions(const LMVhltFragmentFace *faces,
    const LMVhltBackPositionQuery *queries, unsigned count, float *results, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    const auto &query = queries[id]; float point[3];
    for (unsigned c = 0; c < 3; ++c) point[c] = query.position[c];
    const float *normal = query.normal;
    if (!query.mode) {
        const auto &map = faces[query.face].map; const auto &winding = map.world_winding; normal = map.face.normal;
        if (winding.count < 3 || winding.count > 128) { atomicOr(errors, 1u); return; }
        if (!vhlt_trian::in_winding(&winding.point[0][0], winding.count, normal, point, .2f, true)) {
            float planes[128 * 4], first[132 * 3], second[132 * 3];
            vhlt_trian::snap_noedge(&winding.point[0][0], winding.count, normal, point,
                planes, first, second, 132, errors, .2f, .8f);
        }
    }
    double offset = -__dadd_rn((double)query.depth, 1.0);
    vhlt_patch::ma(point, offset, normal, results + size_t(id) * 3);
}
namespace vhlt_fragments {
using Matrix = vhlt_smoothing::Matrix;
__device__ void copy3(const float *a, float *b) { for (unsigned c = 0; c < 3; ++c) b[c] = a[c]; }
__device__ void sub3(const float *a, const float *b, float *out) { for (unsigned c = 0; c < 3; ++c) out[c] = __fsub_rn(a[c], b[c]); }
__device__ void ma3(const float *a, float scale, const float *b, float *out) {
    for (unsigned c = 0; c < 3; ++c) out[c] = __fadd_rn(a[c], __fmul_rn(scale, b[c]));
}
extern "C" __global__ void propagate_vhlt_samples(const LMVhltSamplePropagationJob *jobs,
    unsigned count, LMVhltSurfaceSample *samples) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    const auto &job = jobs[id]; auto *grid = samples + job.first;
    for (unsigned pass = 0; pass < job.width + job.height; ++pass) {
        bool adjusted = false;
        for (unsigned t = 0; t < job.height; ++t) for (unsigned s = 0; s < job.width; ++s) {
            auto &sample = grid[s + job.width * t]; if (sample.flag) continue;
            for (unsigned n = 0; n < 4; ++n) {
                int x = int(s), y = int(t);
                if (!n) ++x; else if (n == 1) --x; else if (n == 2) ++y; else --y;
                if (x < 0 || y < 0 || unsigned(x) >= job.width || unsigned(y) >= job.height) continue;
                const auto &other = grid[unsigned(x) + job.width * unsigned(y)];
                if (!other.flag || other.flag == 1) continue;
                sample = other; sample.flag = 1; adjusted = true; break;
            }
        }
        for (unsigned i = 0; i < job.count; ++i) if (grid[i].flag == 1) grid[i].flag = 2;
        if (!adjusted) break;
    }
}
__device__ void identity(float out[4][3]) {
    for (unsigned i = 0; i < 4; ++i) for (unsigned c = 0; c < 3; ++c) out[i][c] = i == c ? 1.f : 0.f;
}
__device__ void copy_matrix(const Matrix &in, float out[4][3]) {
    for (unsigned i = 0; i < 4; ++i) for (unsigned c = 0; c < 3; ++c) out[i][c] = in.v[i][c];
}
__device__ unsigned clip(const float *input, unsigned count, const float *normal, float distance,
    float epsilon, float *output, unsigned capacity, unsigned *errors) {
    unsigned front = 0, back = 0;
    for (unsigned i = 0; i < count; ++i) {
        float d = __fsub_rn(direct_dot(input + size_t(i) * 3, normal), distance);
        front += d > epsilon; back += d < -epsilon;
    }
    if (!front) return 0;
    if (!back) { for (unsigned i = 0; i < count * 3; ++i) output[i] = input[i]; return count; }
    unsigned size = 0;
    for (unsigned i = 0; i < count; ++i) {
        const float *a = input + size_t(i) * 3, *b = input + size_t((i + 1) % count) * 3;
        float da = __fsub_rn(direct_dot(a, normal), distance), db = __fsub_rn(direct_dot(b, normal), distance);
        int side = da > epsilon ? 0 : da < -epsilon ? 1 : 2, next = db > epsilon ? 0 : db < -epsilon ? 1 : 2;
        if (side == 2 || side == 0) {
            if (size >= capacity) { atomicOr(errors, 1u); return 0; }
            copy3(a, output + size_t(size++) * 3); if (side == 2) continue;
        }
        if (next == 2 || side == next) continue;
        if (size >= capacity) { atomicOr(errors, 1u); return 0; }
        float ratio = __fdiv_rn(da, __fsub_rn(da, db));
        for (unsigned c = 0; c < 3; ++c) output[size_t(size) * 3 + c] = normal[c] == 1 ? distance : normal[c] == -1 ? -distance :
            __fadd_rn(a[c], __fmul_rn(ratio, __fsub_rn(b[c], a[c])));
        ++size;
    }
    return native_feedback_clean(output, size, epsilon);
}
__device__ bool contains(const float *vertices, unsigned count, const float *normal, const float *point, float epsilon) {
    for (unsigned i = 0; i < count; ++i) {
        const float *a = vertices + size_t(i) * 3, *b = vertices + size_t((i + 1) % count) * 3;
        float delta[3], edge[3]; sub3(b, a, delta); native_cross(delta, normal, edge);
        float d = __fsub_rn(direct_dot(point, edge), direct_dot(a, edge));
        if (d < 0 && (!epsilon || __fmul_rn(d, d) > __fmul_rn(__fmul_rn(epsilon, epsilon), direct_dot(edge, edge)))) return false;
    }
    return true;
}
__device__ bool nearest(const LMVhltFragmentFace &face, const float *winding,
    unsigned count, float s, float t, float *position, float &best_s, float &best_t, float &distance, unsigned &nudged) {
    const auto &map = face.map; if (!map.valid) return false;
    float original[3] = {s, t, 0}; int lo[2], hi[2];
    if (contains(&map.texture_winding.point[0][0], map.texture_winding.count, map.texture_normal, original, .16f)) {
        for (unsigned c = 0; c < 2; ++c) {
            float difference = __fsub_rn(original[c], map.start[c]);
            lo[c] = int(ceil(__ddiv_rn(__dsub_rn((double)difference, .08), (double)map.step[c]))) - 1;
            hi[c] = int(floor(__ddiv_rn(__dadd_rn((double)difference, .08), (double)map.step[c])));
            lo[c] = max(0, lo[c]); hi[c] = min(hi[c], int(c ? map.height : map.width) - 1);
        }
        bool found = false; float best_distance = 0; unsigned best_index = 0, best_nudged = 1;
        for (int it = lo[1]; it <= hi[1]; ++it) for (int is = lo[0]; is <= hi[0]; ++is) {
            unsigned index = unsigned(is) + map.width * unsigned(it); const auto &p = face.grid[index];
            if (!(p.flags & 1)) continue;
            float delta[3] = {__fsub_rn(p.s, s), __fsub_rn(p.t, t), 0}; float d = native_length(delta); unsigned n = (p.flags & 2) != 0;
            if (!found || (!n && best_nudged) || (n == best_nudged && (double)d < __dsub_rn((double)best_distance, .08))) {
                found = true; best_index = index; best_distance = d; best_nudged = n;
            }
        }
        if (found) {
            const auto &p = face.grid[best_index]; copy3(p.position, position);
            best_s = p.s; best_t = p.t; distance = 0; nudged = (p.flags & 2) != 0; return true;
        }
    }
    nudged = 1; lo[0] = int(map.width); lo[1] = int(map.height); hi[0] = hi[1] = -1;
    for (unsigned i = 0; i < count; ++i) for (unsigned c = 0; c < 2; ++c) {
        float difference = __fsub_rn(winding[size_t(i) * 3 + c], map.start[c]);
        int a = int(floor(__ddiv_rn(__dadd_rn((double)difference, .02), (double)map.step[c])));
        int b = int(ceil(__ddiv_rn(__dsub_rn((double)difference, .02), (double)map.step[c]))) - 1;
        lo[c] = min(lo[c], a); hi[c] = max(hi[c], b);
    }
    for (unsigned c = 0; c < 2; ++c) { lo[c] = max(0, lo[c]); hi[c] = min(hi[c], int(c ? map.height : map.width) - 1); }
    bool found = false; float best_distance = 0; unsigned best_index = 0;
    for (int it = lo[1]; it <= hi[1]; ++it) for (int is = lo[0]; is <= hi[0]; ++is) {
        unsigned index = unsigned(is) + map.width * unsigned(it); const auto &p = face.grid[index];
        if (!(p.flags & 1)) continue;
        float delta[3] = {__fsub_rn(p.s, s), __fsub_rn(p.t, t), 0}; float d = native_length(delta);
        if (!found || (double)d < __dsub_rn((double)best_distance, .04)) { found = true; best_distance = d; best_index = index; }
    }
    if (!found) return false;
    const auto &p = face.grid[best_index]; copy3(p.position, position); best_s = p.s; best_t = p.t; distance = best_distance; return true;
}
__device__ void chop(LMVhltFragmentWork &frag, const LMVhltFragmentFace *faces,
    const LMVhltFragmentEdge *edges, LMVhltFragmentPriority *priority, unsigned max_edges,
    float *scratch, unsigned *errors) {
    const auto &face = faces[frag.face]; const auto &map = face.map;
    frag.local_count = map.texture_winding.count;
    for (unsigned i = 0; i < frag.local_count; ++i) copy3(map.texture_winding.point[i], frag.local_winding[i]);
    copy3(map.texture_normal, frag.local_normal);
    for (unsigned i = 0; i < 4 && frag.local_count; ++i) {
        frag.local_count = clip(&frag.local_winding[0][0], frag.local_count, frag.local_rectangle[i],
            frag.local_rectangle[i][3], .04f, scratch, 132, errors);
        for (unsigned j = 0; j < frag.local_count * 3; ++j) (&frag.local_winding[0][0])[j] = scratch[j];
    }
    Matrix backward = vhlt_positions::matrix(frag.backward), forward = vhlt_positions::matrix(map.world_to_texture);
    frag.count = frag.local_count;
    for (unsigned i = 0; i < frag.count; ++i) vhlt_smoothing::apply(backward, frag.local_winding[i], frag.winding[i]);
    frag.count = native_feedback_clean(&frag.winding[0][0], frag.count, .04f);
    copy3(frag.local_normal, frag.normal);
    if (vhlt_smoothing::sign(backward) < 0) frag.normal[2] = -frag.normal[2];
    frag.edge_count = 0;
    for (unsigned i = 0; i < face.edge_count; ++i) {
        const auto &source = edges[face.edge_first + i]; if (!source.smooth) continue;
        if (source.owner != frag.face) { atomicOr(errors, 2u); return; }
        if (source.other == frag.face) continue;
        if (frag.edge_count >= max_edges) { atomicOr(errors, 2u); return; }
        auto &edge = priority[frag.edge_count]; edge = {}; edge.source = face.edge_first + i;
        edge.edge = source.edge; edge.other = source.other;
        float point[3]; vhlt_smoothing::apply(forward, source.start, point);
        vhlt_smoothing::apply(backward, point, edge.start); edge.start[2] = 0;
        vhlt_smoothing::apply(forward, source.end, point);
        vhlt_smoothing::apply(backward, point, edge.end); edge.end[2] = 0;
        sub3(edge.end, edge.start, edge.direction); float length = native_normalize(edge.direction);
        if ((double)length <= .04) continue;
        float first = 0, last = 1;
        for (unsigned p = 0; p < 4; ++p) {
            float a = __fsub_rn(direct_dot(edge.start, frag.rectangle[p]), frag.rectangle[p][3]);
            float b = __fsub_rn(direct_dot(edge.end, frag.rectangle[p]), frag.rectangle[p][3]);
            if ((double)a <= .04 && (double)b <= .04) { first = 1; last = 0; }
            else if (a < 0) { float ratio = __fdiv_rn(a, __fsub_rn(a, b)); first = first > ratio ? first : ratio; }
            else if (b < 0) { float ratio = __fdiv_rn(a, __fsub_rn(a, b)); last = last < ratio ? last : ratio; }
        }
        if ((double)__fmul_rn(length, __fsub_rn(last, first)) <= .04) continue;
        ma3(edge.start, __fmul_rn(length, last), edge.direction, edge.end);
        ma3(edge.start, __fmul_rn(length, first), edge.direction, edge.start);
        edge.no_seam = frag.no_seam;
        float dot = direct_dot(frag.origin, edge.direction), lo = direct_dot(edge.start, edge.direction), hi = direct_dot(edge.end, edge.direction);
        dot = dot < hi ? dot : hi; dot = lo > dot ? lo : dot;
        float relative[3], normal[3]; ma3(edge.start, __fsub_rn(dot, lo), edge.direction, relative); sub3(relative, frag.origin, relative);
        edge.distance = native_length(relative); native_cross(edge.direction, frag.normal, normal); native_normalize(normal);
        edge.reduction = direct_dot(relative, normal);
        double cosine = (double)source.cosine < 1.0 ? (double)source.cosine : 1.0;
        edge.angle = __double2float_rn(__dadd_rn((double)frag.angle, acos(cosine)));
        edge.ratio = source.backward[2][2];
        if ((double)edge.ratio <= .00001 || (double)__fdiv_rn(1.f, edge.ratio) <= .00001) continue;
        if ((double)fabsf(__fsub_rn(edge.ratio, 1.f)) >= .005) edge.no_seam = 0;
        ++frag.edge_count;
    }
}
__device__ bool better_edge(const LMVhltFragmentPriority &edge, const LMVhltFragmentPriority &best) {
    constexpr double limit = 3.14159265358979323846 + .00001;
    bool front = (double)edge.angle < limit, best_front = (double)best.angle < limit;
    if (front != best_front) return front;
    if (edge.no_seam != best.no_seam) return edge.no_seam != 0;
    if ((double)fabsf(__fsub_rn(edge.distance, best.distance)) > .04) return edge.distance < best.distance;
    if ((double)fabsf(__fsub_rn(edge.reduction, best.reduction)) > .04) return edge.reduction > best.reduction;
    return edge.edge < best.edge;
}
__device__ bool grow(LMVhltFragmentWork *fragments, unsigned size, unsigned parent_index,
    const LMVhltFragmentPriority &parent_edge, const LMVhltFragmentFace *faces,
    const LMVhltFragmentEdge *edges, LMVhltFragmentPriority *priorities, unsigned max_edges,
    float *first, float *second, unsigned *errors) {
    const auto &parent = fragments[parent_index]; const auto &source = edges[parent_edge.source];
    // Every active field is assigned below/chop; untouched polygon tails are
    // never read. Avoid clearing the complete two-polygon capacity per try.
    auto &out = fragments[size]; out.face = parent_edge.other; out.angle = parent_edge.angle; out.no_seam = parent_edge.no_seam;
    Matrix forward, backward;
    vhlt_smoothing::multiply(vhlt_positions::matrix(source.forward), vhlt_positions::matrix(parent.forward), forward);
    vhlt_smoothing::multiply(vhlt_positions::matrix(parent.backward), vhlt_positions::matrix(source.backward), backward);
    copy_matrix(forward, out.forward); copy_matrix(backward, out.backward); copy3(parent.origin, out.origin);
    vhlt_smoothing::apply(forward, out.origin, out.local_origin);
    for (unsigned p = 0; p < 4; ++p) {
        for (unsigned c = 0; c < 4; ++c) out.rectangle[p][c] = parent.rectangle[p][c];
        for (unsigned c = 0; c < 3; ++c) out.local_rectangle[p][c] = direct_dot(parent.rectangle[p], backward.v[c]);
        out.local_rectangle[p][3] = -__fsub_rn(direct_dot(parent.rectangle[p], backward.v[3]), parent.rectangle[p][3]);
        double length = vhlt_patch::length(out.local_rectangle[p]); if (!length) return false;
        double scale = __ddiv_rn(1.0, length);
        for (unsigned c = 0; c < 3; ++c) out.local_rectangle[p][c] = __double2float_rn(__dmul_rn((double)out.local_rectangle[p][c], scale));
        out.local_rectangle[p][3] = __double2float_rn(__ddiv_rn((double)out.local_rectangle[p][3], length));
    }
    chop(out, faces, edges, priorities + size_t(size) * max_edges, max_edges, first, errors);
    if (!out.count || !out.local_count) return false;
    for (int previous = int(size) - 1; previous >= 0; --previous) {
        unsigned count = fragments[previous].count;
        for (unsigned i = 0; i < count * 3; ++i) first[i] = (&fragments[previous].winding[0][0])[i];
        float *input = first, *output = second;
        for (unsigned p = 0; p < out.count && count; ++p) {
            float delta[3], normal[3]; sub3(out.winding[(p + 1) % out.count], out.winding[p], delta); native_cross(delta, out.normal, normal);
            if (!native_normalize(normal)) continue;
            float distance = direct_dot(out.winding[p], normal);
            count = clip(input, count, normal, distance, .16f, output, 264, errors); float *swap = input; input = output; output = swap;
        }
        if (count) return false;
    }
    return true;
}
} // namespace vhlt_fragments

extern "C" __global__ void place_vhlt_fragment_samples(const LMVhltFragmentFace *faces,
    const LMVhltFragmentEdge *edges, LMVhltFragmentConfig config,
    const LMVhltFragmentQuery *queries, unsigned count, LMVhltFragmentWork *workspace,
    LMVhltFragmentPriority *edge_workspace, float *scratch, LMVhltFragmentResult *results, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    using namespace vhlt_fragments;
    auto *fragments = workspace + size_t(id) * 100;
    auto *priorities = edge_workspace + size_t(id) * 100 * config.max_edges;
    float *first = scratch + size_t(id) * 264 * 3 * 2, *second = first + 264 * 3;
    const auto &query = queries[id]; auto &head = fragments[0]; head.face = query.face; head.no_seam = 1; head.angle = 0;
    identity(head.forward); identity(head.backward); head.origin[0] = head.local_origin[0] = query.s;
    head.origin[1] = head.local_origin[1] = query.t;
    head.origin[2] = head.local_origin[2] = 0;
    const float normals[4][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    float distances[4] = {query.square[0][0], -query.square[1][0], query.square[0][1], -query.square[1][1]};
    for (unsigned p = 0; p < 4; ++p) {
        for (unsigned c = 0; c < 3; ++c) head.rectangle[p][c] = head.local_rectangle[p][c] = normals[p][c];
        head.rectangle[p][3] = head.local_rectangle[p][3] = distances[p];
    }
    chop(head, faces, edges, priorities, config.max_edges, first, errors);
    unsigned size = head.count && head.local_count ? 1 : 0;
    for (unsigned e = 0; e < head.edge_count; ++e) if (priorities[e].other == head.face) priorities[e].tried = 1;
    while (size && size < 100) {
        bool found = false; unsigned best_fragment = 0, best_edge = 0;
        for (int f = int(size) - 1; f >= 0; --f) for (unsigned e = 0; e < fragments[f].edge_count; ++e) {
            unsigned index = unsigned(f) * config.max_edges + e; const auto &edge = priorities[index]; if (edge.tried) continue;
            if (!found || better_edge(edge, priorities[best_edge])) { found = true; best_fragment = unsigned(f); best_edge = index; }
        }
        if (!found) break;
        LMVhltFragmentPriority edge = priorities[best_edge];
        bool accepted = grow(fragments, size, best_fragment, edge, faces, edges, priorities, config.max_edges, first, second, errors);
        priorities[best_edge].tried = 1;
        if (!accepted) continue;
        unsigned added = size++;
        for (int f = int(size) - 1; f >= 0; --f)
            for (unsigned e = 0; e < fragments[added].edge_count; ++e) {
                auto &item = priorities[size_t(added) * config.max_edges + e]; if (item.other == fragments[f].face) item.tried = 1;
            }
        for (int f = int(size) - 1; f >= 0; --f)
            for (unsigned e = 0; e < fragments[f].edge_count; ++e) {
                auto &item = priorities[size_t(f) * config.max_edges + e]; if (item.other == fragments[added].face) item.tried = 1;
            }
    }
    LMVhltFragmentResult result{}; result.surface = query.face; result.nudged = 1; result.fragments = size;
    bool found = false; unsigned best_fragment = 0, best_nudged = 0; float best_s = 0, best_t = 0, best_distance = 0;
    for (int f = int(size) - 1; f >= 0; --f) {
        const auto &fragment = fragments[f]; float position[3], s, t, distance; unsigned nudged;
        if (!nearest(faces[fragment.face], &fragment.local_winding[0][0], fragment.local_count,
            fragment.local_origin[0], fragment.local_origin[1], position, s, t, distance, nudged)) continue;
        bool better = !found;
        if (found) {
            if (nudged != best_nudged) better = !nudged;
            else if ((double)fabsf(__fsub_rn(distance, best_distance)) > .08) better = distance < best_distance;
            else if (fragment.no_seam != fragments[best_fragment].no_seam) better = fragment.no_seam != 0;
            else better = fragment.face < fragments[best_fragment].face;
        }
        if (!better) continue;
        found = true; best_fragment = unsigned(f); best_s = s; best_t = t; best_distance = distance; best_nudged = nudged;
        copy3(position, result.position);
    }
    if (found) {
        result.found = 1; result.surface = fragments[best_fragment].face; result.nudged = best_nudged;
        float texture[3] = {best_s, best_t, 0};
        vhlt_smoothing::apply(vhlt_positions::matrix(faces[result.surface].map.texture_to_world), texture, result.point);
        for (unsigned c = 0; c < 3; ++c) result.point[c] = __fadd_rn(result.point[c], faces[result.surface].map.face.offset[c]);
    } else {
        for (unsigned c = 0; c < 3; ++c) {
            float point = __fadd_rn(query.texture_origin[c], __fmul_rn(query.texture_to_world[0][c], query.s));
            point = __fadd_rn(point, __fmul_rn(query.texture_to_world[1][c], query.t));
            result.point[c] = __fadd_rn(point, faces[query.face].map.face.offset[c]);
        }
        vhlt_patch::ma(result.point, .5, faces[query.face].map.face.normal, result.position);
    }
    results[id] = result;
}
extern "C" __global__ void pack_vhlt_fragment_faces(const LMVhltPositionMap *const *maps,
    const LMVhltPosition *const *grids, const unsigned *edge_ranges, unsigned count, LMVhltFragmentFace *faces) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    LMVhltFragmentFace out{}; out.map = *maps[id]; out.grid = grids[id];
    out.grid_count = out.map.valid ? out.map.width * out.map.height : 0;
    out.edge_first = edge_ranges[id * 2]; out.edge_count = edge_ranges[id * 2 + 1]; faces[id] = out;
}
extern "C" __global__ void evaluate_vhlt_fragment_positions(const LMVhltFragmentResult *placements,
    unsigned count, const LMNativeSmoothFace *faces, const LMNativeSmoothEdge *edges,
    const LMTraceNode *nodes, LMVhltPvsConfig pvs, LMVhltFragmentEvaluation *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    LMVhltFragmentEvaluation result{}; result.placement = placements[id];
    if (result.placement.found) {
        native_phong_normal(faces, edges, result.placement.surface, result.placement.point, result.normal);
        for (unsigned c = 0; c < 3; ++c) result.normal[c + 3] = __fsub_rn(0.f, result.normal[c]);
        result.leaf = classify_vhlt_leaf_point(nodes, pvs, result.placement.position, errors);
        result.active = 1;
    }
    output[id] = result;
}
extern "C" __global__ void finalize_vhlt_cache_geometry(const LMVhltFragmentResult *placements,
    const LMVhltCacheCoordinate *coordinates, const LMVhltSurfaceSample *surfaces, unsigned surface_width,
    unsigned count, const LMNativeSmoothFace *faces, const LMNativeSmoothEdge *edges,
    const LMTraceNode *nodes, LMVhltPvsConfig pvs, LMVhltCacheGeometrySample *output, unsigned *errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= count) return;
    auto placement = placements[id]; bool blocked = false;
    if (!placement.found) {
        const auto &coordinate = coordinates[id];
        const auto &nearest = surfaces[unsigned(coordinate.nearest[0]) + surface_width * unsigned(coordinate.nearest[1])];
        if (nearest.flag) blocked = true;
        else {
            for (unsigned c = 0; c < 3; ++c) {
                placement.point[c] = nearest.point[c]; placement.position[c] = nearest.position[c];
            }
            placement.surface = nearest.surface;
        }
    }
    LMVhltCacheGeometrySample result{}; result.surface = placement.surface;
    for (unsigned c = 0; c < 3; ++c) result.position[c] = placement.position[c];
    native_phong_normal(faces, edges, placement.surface, placement.point, result.normal);
    result.leaf = classify_vhlt_leaf_point(nodes, pvs, placement.position, errors);
    result.wallflags = blocked ? 3u : (placement.nudged ? 1u : 0u);
    output[id] = result;
}
