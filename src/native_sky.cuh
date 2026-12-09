extern "C" __global__ void initialize_native_sky(double *points, LMNativeSkyEdge *edges, LMNativeSkyTriangle *triangles) {
    unsigned i = threadIdx.x;
    const double initial[6][3]{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    const unsigned connections[12][2]{{0,2},{2,1},{1,3},{3,0},{2,4},{4,3},{3,5},{5,2},{4,0},{0,5},{5,1},{1,4}};
    const LMNativeSkyTriangle mesh[8]{{{0,4,8},{0,0,0}},{{1,11,4},{0,0,1}},{{2,5,11},{0,1,1}},{{3,8,5},{0,1,0}},
        {{0,9,7},{1,0,0}},{{1,7,10},{1,1,0}},{{2,10,6},{1,1,1}},{{3,6,9},{1,0,1}}};
    if (i < 6) for (unsigned c = 0; c < 3; ++c) points[i * 3 + c] = initial[i][c];
    if (i < 12) edges[i] = {{connections[i][0], connections[i][1]}, 0, {0,0}};
    if (i < 8) triangles[i] = mesh[i];
}
extern "C" __global__ void prefix_native_sky_edges(LMNativeSkyEdge *edges, unsigned count) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned next = count;
    for (unsigned i = 0; i < count; ++i) if (!edges[i].divided) {
        edges[i].children[0] = next++; edges[i].children[1] = next++; edges[i].divided = 2;
    }
}
extern "C" __global__ void split_native_sky_edges(double *points, LMNativeSkyEdge *edges,
    unsigned old_points, unsigned old_edges) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= old_edges || edges[i].divided != 2) return;
    auto &edge = edges[i];
    unsigned point = old_points + (edge.children[0] - old_edges) / 2;
    double middle[3];
    for (unsigned c = 0; c < 3; ++c) middle[c] = __dadd_rn(points[edge.points[0] * 3 + c], points[edge.points[1] * 3 + c]);
    double length = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(middle[0], middle[0]), __dmul_rn(middle[1], middle[1])), __dmul_rn(middle[2], middle[2])));
    double scale = __ddiv_rn(1.0, length);
    for (unsigned c = 0; c < 3; ++c) points[point * 3 + c] = __dmul_rn(middle[c], scale);
    edges[edge.children[0]] = {{edge.points[0], point}, 0, {0,0}};
    edges[edge.children[1]] = {{point, edge.points[1]}, 0, {0,0}};
    edge.divided = 1;
}
extern "C" __global__ void split_native_sky_triangles(LMNativeSkyEdge *edges, LMNativeSkyTriangle *triangles,
    unsigned old_triangles, unsigned first_edge) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= old_triangles) return;
    auto original = triangles[i]; unsigned middle[3];
    for (unsigned k = 0; k < 3; ++k) {
        middle[k] = edges[edges[original.edges[k]].children[0]].points[1];
        unsigned next = (k + 1) % 3;
        triangles[old_triangles + i * 3 + k] = {{edges[original.edges[k]].children[1 - original.directions[k]],
            edges[original.edges[next]].children[original.directions[next]], first_edge + i * 3 + k},
            {original.directions[k], original.directions[next], 1}};
    }
    for (unsigned k = 0; k < 3; ++k) {
        unsigned edge = first_edge + i * 3 + k;
        triangles[i].edges[k] = edge; triangles[i].directions[k] = 0;
        edges[edge] = {{middle[k], middle[(k + 1) % 3]}, 0, {0,0}};
    }
}
extern "C" __global__ void measure_native_sky(const double *points, const LMNativeSkyEdge *edges,
    const LMNativeSkyTriangle *triangles, unsigned count, double *areas, unsigned *corners, unsigned *incidence_counts) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned point[3];
    for (unsigned k = 0; k < 3; ++k) {
        point[k] = edges[triangles[i].edges[k]].points[triangles[i].directions[k]];
        corners[i * 3 + k] = point[k]; atomicAdd(incidence_counts + point[k], 1u);
    }
    const double *a = points + point[0] * 3, *b = points + point[1] * 3, *c = points + point[2] * 3;
    double cross[3];
    for (unsigned k = 0; k < 3; ++k) {
        unsigned x = (k + 1) % 3, y = (k + 2) % 3;
        cross[k] = __dadd_rn(__dmul_rn(a[x], b[y]), -__dmul_rn(a[y], b[x]));
    }
    areas[i] = __dadd_rn(__dadd_rn(__dmul_rn(cross[0], c[0]), __dmul_rn(cross[1], c[1])), __dmul_rn(cross[2], c[2]));
}
extern "C" __global__ void prefix_native_sky_weights(const unsigned *counts, unsigned points,
    const double *areas, unsigned triangles, unsigned *offsets, double *total) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned position = 0; offsets[0] = 0;
    for (unsigned i = 0; i < points; ++i) { position += counts[i]; offsets[i + 1] = position; }
    double sum = 0;
    for (unsigned i = 0; i < triangles; ++i) sum = __dadd_rn(sum, areas[i]);
    *total = sum;
}
extern "C" __global__ void scatter_native_sky_incidence(const unsigned *corners, unsigned triangles,
    const unsigned *offsets, unsigned *counts, unsigned *indices) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= triangles) return;
    for (unsigned k = 0; k < 3; ++k) {
        unsigned point = corners[i * 3 + k];
        indices[offsets[point] + atomicAdd(counts + point, 1u)] = i;
    }
}
extern "C" __global__ void finish_native_sky(const double *points, unsigned count, const double *areas,
    const unsigned *offsets, const unsigned *indices, const double *total, unsigned first,
    float *normals, float *weights, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned size = offsets[i + 1] - offsets[i];
    if (size > 8) { atomicOr(errors, 1u); return; }
    unsigned ordered[8];
    for (unsigned j = 0; j < size; ++j) {
        unsigned value = indices[offsets[i] + j], at = j;
        while (at && ordered[at - 1] > value) { ordered[at] = ordered[at - 1]; --at; }
        ordered[at] = value;
    }
    float weight = 0;
    for (unsigned j = 0; j < size; ++j) weight = __double2float_rn(__dadd_rn((double)weight, __ddiv_rn(areas[ordered[j]], 3.0)));
    weights[first + i] = __double2float_rn(__ddiv_rn((double)weight, *total));
    for (unsigned c = 0; c < 3; ++c) normals[(first + i) * 3 + c] = __double2float_rn(points[i * 3 + c]);
}
