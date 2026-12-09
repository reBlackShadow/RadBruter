#ifndef LM_GPU_TYPES_H
#define LM_GPU_TYPES_H

typedef struct LMNativeFilterConfig {
    unsigned int grid_width, grid_height, sample_width, samples;
    unsigned int density, offset, side, styles;
    float blur, epsilon;
    unsigned int bleedfix, drawnudge;
} LMNativeFilterConfig;

typedef struct LMNativeFeedbackConfig {
    float worldtotex[2][3], texorg[3], face_offset[3];
    int texmins[2];
    unsigned int width, samples, patches, vertices, styles, capacity;
    double epsilon;
} LMNativeFeedbackConfig;
typedef struct LMNativeFeedbackPatch {
    unsigned int first, count;
    float samples;
    unsigned char styles[64];
    float samplelight[64][3], direct[64][3];
} LMNativeFeedbackPatch;

typedef struct LMFitConfig {
    double scale[3], gamma[3];
    double preclip, postclip, minimum, rounding, width, margin;
    unsigned int rows, parameters, interval, cauchy, qrad, reserved;
} LMFitConfig;

// Per-row exact results, valid only after the first evaluation of one solve.
typedef struct LMFitRowMemo {
    double input[3], encoded[3], slope[3];
    double value[3], loss[3], local[3];
} LMFitRowMemo;
typedef struct LMTraceNode {
    int type;
    float normal[3], dist;
    int children[2], pad;
} LMTraceNode;
typedef struct LMTraceRay {
    float start[3], stop[3];
    int node;
    unsigned int bit;
} LMTraceRay;
typedef struct LMWinding128 {
    unsigned int count;
    float point[128][3];
} LMWinding128;
typedef struct LMZhltStripFrame {
    LMWinding128 polygon;
    float distance;
} LMZhltStripFrame;
typedef struct LMZhltGeometryModel {
    float origin[3], light_origin[3], model_center[3];
    double transparency[3];
    int style;
    unsigned int alternate_origin, lightmode, transparent;
} LMZhltGeometryModel;
typedef struct LMZhltGeometryModelResult {
    float origin[3], transparency[3];
    unsigned int style, lightmode, transparent;
} LMZhltGeometryModelResult;
typedef struct LMZhltGeometryFace {
    float normal[3], distance, texture[2][4], emission[3];
    unsigned int first, count, model, plane, side, special, active;
} LMZhltGeometryFace;
typedef struct LMZhltGeometryFaceResult {
    float normal[3], distance, center[3], mins[3], maxs[3], area, scale, chop;
    float origin[3], adjusted_distance;
    unsigned int patches, points, first_patch, first_point, winding_first, winding_count, flags, divide, status;
} LMZhltGeometryFaceResult;
typedef struct LMZhltGeometryPatch {
    float origin[3], area, scale, chop;
    unsigned int face, flags, first, count, style;
} LMZhltGeometryPatch;
typedef struct LMZhltGeometryEdgeResult {
    int faces[2];
    float normal[3], cosine;
    unsigned int coplanar;
} LMZhltGeometryEdgeResult;
typedef struct LMZhltGeometryConfig {
    unsigned int models, faces, edges, edge_ids, occurrences, nodes, leaves, order, texscale, extra, subdivide, allow_opaques;
    float chop, texchop, smoothing;
    unsigned int cache;
} LMZhltGeometryConfig;
typedef struct LMZhltGeometryTotals {
    unsigned int patches, points, winding_points, status;
    float area;
} LMZhltGeometryTotals;
typedef struct LMZhltSampleFace {
    float normal[3], distance, offset[3], center[3], texture[2][4];
    unsigned int first, count, lightmode, special, original_grid;
    int mins[2], size[2];
} LMZhltSampleFace;
typedef struct LMZhltSampleMapping {
    float origin[3], vectors[2][3], exact_mins[2], exact_maxs[2], middle[2];
    int mins[2], size[2];
    unsigned int first, count, query_first, queries;
} LMZhltSampleMapping;
typedef struct LMZhltSampleCenter {
    float point[3];
    int leaf;
} LMZhltSampleCenter;
typedef struct LMZhltSampleConfig {
    unsigned int faces, edges, edge_ids, nodes, leaves, world_leaves, visbytes, opaque_faces, opaque_vertices, extra;
    float smoothing;
    unsigned int cache;
} LMZhltSampleConfig;
typedef struct LMZhltSampleQuery {
    float position[3], normal[3];
    unsigned int point, neighbor, weight, leaf;
} LMZhltSampleQuery;
typedef struct LMZhltFaceLightConfig {
    unsigned int faces, points, queries, patches, vertices, indices, contributions;
    unsigned int extra, bounces, circus;
    float ambient[3];
} LMZhltFaceLightConfig;
typedef struct LMZhltFaceLightFace {
    unsigned int first, count, query_first, queries, patch_first, patch_count, special;
    float transparency;
} LMZhltFaceLightFace;
typedef struct LMZhltFaceLightPatch {
    unsigned int first, count;
    int styles[4], samples[4], emitstyle;
    float samplelight[4][3], total[4][3], direct[4][3], baselight[3];
} LMZhltFaceLightPatch;
typedef struct LMZhltFaceLightValue {
    float light[4][3];
    float before_emission[3];
} LMZhltFaceLightValue;
typedef struct LMZhltFaceLightResult {
    unsigned char styles[4];
    unsigned int warnings;
} LMZhltFaceLightResult;
typedef struct LMNativeCopyNode {
    LMTraceNode plane;
    unsigned int first, count;
} LMNativeCopyNode;
typedef struct LMNativeCopyFace {
    float texture[2][4], extent_texture[2][4];
    unsigned int first, count, sky;
    int light_offset;
    unsigned char styles[4];
    int grid_mins[2], grid_size[2];
    unsigned int original_grid;
} LMNativeCopyFace;
typedef struct LMNativeCopyQuery {
    float from[3], to[3];
} LMNativeCopyQuery;
typedef struct LMNativeCopyConfig {
    unsigned int nodes, faces, vertices, queries, bytes;
} LMNativeCopyConfig;
typedef struct LMNativeCopyExtent {
    int mins[2], size[2];
} LMNativeCopyExtent;
typedef struct LMNativeCopySample {
    int face, sample, size;
} LMNativeCopySample;
typedef struct LMNativeCopyStack {
    int node, side;
    float middle[3], end[3];
} LMNativeCopyStack;
// Geometry-only interpolation recipe. Triangle x/y divisions are retained
// separately to preserve QRAD's rounding and ordered additions.
typedef struct LMIndirectSample {
    unsigned int kind, patch[3]; // 0: empty, 1: copy, 2: triangle, 3: edge
    float x, y, x2, y1;
} LMIndirectSample;
typedef struct LMIndirectResult {
    float light[3];
    unsigned int uncertain;
} LMIndirectResult;

// Decoded by the originating compiler, in its original transfer order. Keep
// transfer and reflectivity separate: multiplying them early changes rounding.
typedef struct LMNativeTransfer {
    unsigned int source;
    int style;
    float weight[3];
} LMNativeTransfer;
typedef struct LMNativePatch {
    unsigned char totalstyle[4], directstyle[4];
    int bouncestyle;
    float reflectivity[3];
    float total[4][3], direct[4][3], emission[4][3];
} LMNativePatch;

typedef struct LMNativeFinishConfig {
    float ambient[3], emission[3], coring[64], circus_colors[7][3];
    float discarded, discard_position[3], face_center[3];
    unsigned int samples, styles, capacity, patches, has_emission, circus, emitstyle;
    double epsilon;
} LMNativeFinishConfig;
typedef struct LMNativeFinishPatch {
    float origin[3];
    unsigned char styles[64];
    float total[64][3], direct[64][3];
    LMNativePatch result;
    float discarded[2][64];
} LMNativeFinishPatch;
typedef struct LMNativeFinishResult {
    unsigned char styles[64];
    int slots[4], zero_slot, emit_slot;
    float discarded, discard_position[3];
    unsigned int overflow, circus_amount;
} LMNativeFinishResult;

typedef struct LMNativeComposeJob {
    float translucent[3];
    unsigned int first, styles, has_back, additive, drawnudge, wallflags, zero_slot;
} LMNativeComposeJob;

typedef struct LMVhltSampleFace {
    float normal[3], distance, texture[2][4], canonical_texture[2][4];
    unsigned int first, count, special, original_grid;
    int mins[2], size[2];
} LMVhltSampleFace;
typedef struct LMVhltSampleConfig {
    unsigned int faces, vertices, extra, fastmode, max_extent;
    float blur;
} LMVhltSampleConfig;
typedef struct LMVhltSampleMapping {
    float worldtotex[2][3], textoworld[2][3], origin[3], normal[3];
    float exact_mins[2], exact_maxs[2];
    int mins[2], size[2];
    unsigned int density, side, offset, width, height, error;
} LMVhltSampleMapping;
typedef struct LMVhltCacheCoordinate {
    float s, t, s_vec, t_vec;
    int nearest[2];
    float square[2][2];
} LMVhltCacheCoordinate;

typedef struct LMVhltSmoothFace {
    float normal[3], distance, offset[3], center[3], texture[2][4];
    float smooth, translucent[3], cone[2];
    unsigned int plane, side, texture_id, special, first, count;
} LMVhltSmoothFace;
typedef struct LMVhltSmoothEdge {
    unsigned int vertices[2];
    int faces[2];
    float normal[3], cosine, vertex_normal[2][3], matrices[2][4][3];
    unsigned int coplanar, smooth, neighbor_count[2], diagnostics;
} LMVhltSmoothEdge;
typedef struct LMVhltSmoothConfig {
    unsigned int faces, edges, vertices, occurrences, capacity, visits, acos_mode;
    float secondary_threshold;
} LMVhltSmoothConfig;

typedef struct LMVhltNormalQuery {
    float position[3];
    unsigned int face, reverse;
} LMVhltNormalQuery;

typedef struct LMVhltLayoutConfig {
    float coring[64], discarded, discard_position[3];
    unsigned int faces, patches, indices, samples, limit;
    double epsilon;
} LMVhltLayoutConfig;
typedef struct LMVhltLayoutFace {
    unsigned int first, samples, patch_first, patch_count, special;
    unsigned char styles[4];
    int offset;
    float center[3];
} LMVhltLayoutFace;
typedef struct LMVhltLayoutPatch {
    unsigned char styles[4];
    float light[4][3];
} LMVhltLayoutPatch;
typedef struct LMVhltLayoutResult {
    unsigned char styles[4];
    int slots[4], offset;
} LMVhltLayoutResult;
typedef struct LMVhltLayoutTotals {
    unsigned int bytes;
    float discarded, discard_position[3];
} LMVhltLayoutTotals;
typedef struct LMVhltPvsConfig {
    unsigned int nodes, leaves, world_leaves, bytes;
} LMVhltPvsConfig;
typedef struct LMQradBouncePatch {
    float total[3], direct[3];
    unsigned int sky;
} LMQradBouncePatch;
typedef struct LMQradDirectLight {
    float origin[3], normal[3], intensity[3];
    float stopdot, stopdot2;
    int type, style, leaf;
} LMQradDirectLight;
typedef struct LMQradDirectSample {
    float position[3], normal[3];
    int leaf;
    unsigned int face, weight;
} LMQradDirectSample;
typedef struct LMQradDirectResult {
    float light[4][3];
} LMQradDirectResult;
typedef struct LMQradDirectBaseResult {
    float light[1][3];
} LMQradDirectBaseResult;
typedef struct LMQradDirectConfig {
    unsigned int nodes, leaves, faces, visbytes;
    float coring, indirect_sun;
    unsigned int styled, world_leaves;
    float ambient[3];
    unsigned int bounces, fixed_styles, cache;
} LMQradDirectConfig;

typedef struct LMQradDirectWeight {
    unsigned int light;
    float ratio;
} LMQradDirectWeight;
typedef struct LMQradDirectCacheRow {
    unsigned int count, tail, offset, capacity;
    int sky;
    float sun[3];
} LMQradDirectCacheRow;
typedef struct LMQradDirectGroup {
    float position[3];
    unsigned int face, first, count;
    int membership;
} LMQradDirectGroup;
typedef struct LMQradDirectPatch {
    float mins[3], maxs[3], total[3], direct[3], samplelight[3];
    unsigned int face, samples;
} LMQradDirectPatch;

// BSP children in this table retain leaf indices (-1-leaf), unlike the
// tracing table whose negative children are contents values.
typedef struct LMQradTransferPatch {
    float origin[3], normal[3], offset[3], distance, area;
    unsigned int face, sky;
} LMQradTransferPatch;
typedef struct LMQradTransferConfig {
    unsigned int patches, nodes, leaves, faces, visbytes, marks;
    unsigned int first_brush_face, previous_rows, world_leaves;
} LMQradTransferConfig;
typedef struct LMQradTransferRow {
    int leaf;
    unsigned int eligible;
    float distance;
} LMQradTransferRow;
typedef struct LMZhltOpaqueFace {
    float normal[3], distance, mins[3], maxs[3], transparency[3];
    unsigned int first, count;
    int face;
    unsigned int transparent;
} LMZhltOpaqueFace;
typedef struct LMZhltTransferConfig {
    unsigned int opaque_faces, vertices, rgb, shadows;
    unsigned int method; // 0: original matrix, 1: sparse, 2: no matrix
    unsigned int reserved[3];
} LMZhltTransferConfig;

typedef struct LMNativeOpaqueNode {
    LMTraceNode plane;
    unsigned int first, count;
} LMNativeOpaqueNode;
typedef struct LMNativeOpaqueFace {
    unsigned int first, count, alpha, canvas;
    float texvec[2][4];
    unsigned int width, height;
} LMNativeOpaqueFace;
typedef struct LMNativeOpaqueModel {
    float mins[3], maxs[3], origin[3], transparency[3];
    int root, style;
    unsigned int transparent, solid;
} LMNativeOpaqueModel;
typedef struct LMNativeTraceResult {
    int contents, style;
    float skyhit[3], transparency[3];
    unsigned int opaque;
} LMNativeTraceResult;
typedef struct LMNativeTraceConfig {
    unsigned int nodes, opaque_nodes, faces, models, edges, canvas;
    unsigned int sdhlt, studio_models, studio_facets, studio_planes, studio_nodes, studio_links;
} LMNativeTraceConfig;
typedef struct LMStudioPlane {
    float normal[3], distance;
    unsigned int type, signbits;
} LMStudioPlane;
typedef struct LMStudioFacet {
    float triangle[3][5], mins[3], maxs[3], edge1[3], edge2[3];
    unsigned int first, count, texture, canvas, width, height;
} LMStudioFacet;
typedef struct LMStudioNode {
    int axis, children[2];
    float distance;
    unsigned int first, count;
} LMStudioNode;
typedef struct LMStudioModel {
    float mins[3], maxs[3];
    unsigned int first, count;
    int root, mode;
} LMStudioModel;
typedef struct LMStudioDeviceScene {
    const LMStudioModel *models;
    const LMStudioFacet *facets;
    const LMStudioPlane *planes;
    const LMStudioNode *nodes;
    const unsigned int *links;
    const unsigned char *canvas;
    unsigned int model_count, facet_count, plane_count, node_count, link_count;
    int mode_override;
} LMStudioDeviceScene;
typedef struct LMNativePatchGeometry {
    LMQradTransferPatch plane;
    float emitter_range, exposure, translucent[3], lighting_power, lighting_scale;
    unsigned int first, count, skylevel, back, leaf;
} LMNativePatchGeometry;
typedef struct LMNativeGeometryConfig {
    LMNativeTraceConfig trace;
    unsigned int leaves, patches, vertices, sky_levels, sky_vectors, reserved;
} LMNativeGeometryConfig;
typedef struct LMNativeGeometryQuery {
    float position[3], normal[3], power, scale;
    unsigned int patch;
} LMNativeGeometryQuery;
typedef struct LMNativeGeometryResult {
    float origin[3], sight_area;
} LMNativeGeometryResult;
typedef struct LMNativeTransferBuildConfig {
    LMNativeGeometryConfig geometry;
    unsigned int method, rgb, codec, shadows, visbytes, world_leaves;
    float translucent_depth;
    unsigned int reserved;
} LMNativeTransferBuildConfig;
typedef struct LMNativeTransferDeviceScene {
    LMNativeTransferBuildConfig config;
    const LMTraceNode *bsp, *nodes;
    const int *contents, *leaf_offsets;
    const LMNativeOpaqueModel *models;
    const LMNativeOpaqueNode *opaque_nodes;
    const LMNativeOpaqueFace *faces;
    const float *edges;
    const unsigned char *canvas, *pvs;
    const LMNativePatchGeometry *patches;
    const float *vertices;
    const unsigned int *sky_offsets;
    const float *sky_normals, *sky_weights;
    LMStudioDeviceScene studio;
} LMNativeTransferDeviceScene;
typedef struct LMNativeDirectLight {
    float origin[3], normal[3], intensity[3], diffuse[3], diffuse2[3];
    float fade, stopdot, stopdot2, area, range, gap;
    unsigned int type, style, leaf, topatch, patch, sun_first, sun_count, falloff, head_sky;
} LMNativeDirectLight;
typedef struct LMNativeLightPatch {
    float origin[3], normal[3], light[3], reflectivity[3];
    float area, exposure, range, scale, gap, cone, cone2;
    int style;
    unsigned int emitmode, two_sided, has_scale, has_gap, has_cone, has_cone2;
} LMNativeLightPatch;
typedef struct LMNativeLightEntity {
    float origin[3], light[4], diffuse[4], diffuse2[4], angles[3], target[3];
    float angle, pitch, cone, cone2, sky_key, fade, spread, coring;
    int style, arguments, diffuse_arguments, diffuse2_arguments, falloff, fast;
    unsigned int spot, sky, target_mode, skip, has_coring;
} LMNativeLightEntity;
typedef struct LMZhltTexlightInput {
    float value[4];
    unsigned int arguments;
} LMZhltTexlightInput;
typedef struct LMNativeLightConfig {
    unsigned int family, nodes, leaves, patches, entities, sky_count, fastmode, allow_spread;
    float threshold, fade, gap, softlight[3], softlight_distance, coring[64];
    unsigned int falloff;
} LMNativeLightConfig;
typedef struct LMNativeLightResult {
    LMNativeDirectLight light;
    float spread, total_weight, testdot;
    unsigned int active;
} LMNativeLightResult;
typedef struct LMNativeReflectTexture {
    unsigned int first, count, masked;
    unsigned char palette[256][3];
} LMNativeReflectTexture;
typedef struct LMNativeReflectConfig {
    unsigned int textures, pixels;
    float gamma, scale;
} LMNativeReflectConfig;
typedef struct LMNativeDirectFace {
    float normal[3], texvec[2][4];
    int mins[2], size[2];
} LMNativeDirectFace;
typedef struct LMNativeDirectConfig {
    LMNativeGeometryConfig geometry;
    unsigned int family, lights, faces, textures, sun_normals, legacy_faces, legacy_vertices;
    unsigned int pvs_stride, sky_fix, softsky, fastmode, pcf;
    float coring[64], indirect_sun, fade;
    unsigned int falloff, pvs_rows, face_batch, cache, query_cache;
} LMNativeDirectConfig;
typedef struct LMNativeDirectQuery {
    float position[3], normal[3];
    unsigned int face, texture, step, initial, initial_styles, pvs_row;
    unsigned char styles[64];
} LMNativeDirectQuery;
typedef struct LMNativeDirectValue {
    float light[64][3];
    unsigned char styles[64];
    unsigned int count;
} LMNativeDirectValue;
typedef struct LMZhltDirectSmallValue {
    float light[4][3];
    unsigned char styles[4];
    unsigned int count;
} LMZhltDirectSmallValue;
typedef struct LMNativeDirectFaceRange {
    unsigned int first, count, face;
} LMNativeDirectFaceRange;
/* One light's contribution to one sample; a negative style means the serial gather skipped it. */
typedef struct LMNativeDirectPair {
    float added[3];
    int style;
} LMNativeDirectPair;
typedef struct LMZhltDirectWeight {
    unsigned int light, errors;
    float ratio, attenuation[3];
} LMZhltDirectWeight;
typedef struct LMNativeDirectDeviceScene {
    LMNativeTransferDeviceScene geometry;
    LMNativeDirectConfig config;
    const LMNativeDirectLight *lights;
    const LMNativeDirectFace *faces;
    const float *cones, *sun_normals, *sun_weights;
    const LMZhltOpaqueFace *legacy_faces;
    const float *legacy_vertices;
    const double *legacy_sky;
    const unsigned char *pvs_table;
} LMNativeDirectDeviceScene;
typedef struct LMNativeSmoothFace {
    float normal[3], center[3], offset[3];
    unsigned int first, count, special;
} LMNativeSmoothFace;
typedef struct LMNativeSmoothEdge {
    float start[3], end[3], normal[3], vertex_normal[2][3];
    unsigned int smooth, coplanar;
} LMNativeSmoothEdge;
typedef struct LMNativeInterpWedge {
    int shape, leftpatchnum;
    float leftspot[3], leftdirection[3], wedgenormal[3];
} LMNativeInterpWedge;
typedef struct LMNativeInterpHull {
    float spot[3], direction[3];
} LMNativeInterpHull;
typedef struct LMNativeInterpLocal {
    float plane_normal[3], plane_distance, center[3], normal[3];
    int patchnum;
    unsigned int neighbors, neighbor_count, wedges, wedge_count, hulls, hull_count, vertices, vertex_count;
} LMNativeInterpLocal;
typedef struct LMNativeInterpFace {
    unsigned int neighbors, neighbor_count, locals, local_count;
} LMNativeInterpFace;
typedef struct LMNativeInterpPatch {
    unsigned char styles[4];
    float light[4][3];
    unsigned int flags;
} LMNativeInterpPatch;
typedef struct LMNativeLightmapSample {
    float position[3], light[3];
    int surface, style;
} LMNativeLightmapSample;
typedef struct LMNativeInterpConfig {
    unsigned int faces, edges, patches, locals, neighbors, wedges, hulls, vertices;
    unsigned int enabled, draw;
    float direct_scale, coring[64];
} LMNativeInterpConfig;
typedef struct LMNativeInterpDeviceScene {
    LMNativeInterpConfig config;
    const LMNativeSmoothFace *surfaces;
    const LMNativeSmoothEdge *edges;
    const LMNativeInterpFace *faces;
    const LMNativeInterpLocal *locals;
    const LMNativeInterpWedge *wedges;
    const LMNativeInterpHull *hulls;
    const LMNativeInterpPatch *patches;
    const unsigned int *neighbors;
    const float *vertices;
} LMNativeInterpDeviceScene;

typedef struct LMVhltTrianConfig {
    unsigned int faces, edges, patches, indices, vertex_neighbors, vertices, enabled, windows_math;
} LMVhltTrianConfig;
typedef struct LMVhltTrianFace {
    LMNativeSmoothFace smooth;
    float distance;
    unsigned int patch_first, patch_count, neighbor_first, neighbor_capacity;
} LMVhltTrianFace;
typedef struct LMVhltTrianEdge {
    LMNativeSmoothEdge smooth;
    float vertices[2][3];
    int other;
    unsigned int neighbor_first[2], neighbor_count[2];
} LMVhltTrianEdge;
typedef struct LMVhltTrianPatch {
    float origin[3];
    unsigned int face, first, count;
} LMVhltTrianPatch;
typedef struct LMVhltTrianWall {
    float points[2][3], direction[3], normal[3];
} LMVhltTrianWall;
typedef struct LMVhltTrianFaceResult {
    unsigned int neighbor_first, neighbor_count, wall_first, wall_count, candidates, used_first, used_count;
} LMVhltTrianFaceResult;
typedef struct LMVhltTrianTotals {
    unsigned int walls, used_capacity, wedges, hulls;
} LMVhltTrianTotals;
typedef struct LMVhltTrianWorkspace {
    unsigned int points, winding;
} LMVhltTrianWorkspace;
typedef struct LMZhltInterpFace {
    float normal[3], floor;
    unsigned int points, point_count, walls, wall_count;
} LMZhltInterpFace;
typedef struct LMZhltInterpWall {
    float normal[3], distance, vertices[4][3];
} LMZhltInterpWall;
typedef struct LMZhltInterpPatch {
    float origin[3];
    LMNativeInterpPatch light;
    unsigned int face;
} LMZhltInterpPatch;
typedef struct LMZhltDistance {
    float distance;
    unsigned int patch;
} LMZhltDistance;
typedef struct LMZhltInterpPlan {
    unsigned mode, patches[3]; /* none, nearest, triangle, edge */
    float factors[4];
} LMZhltInterpPlan;
typedef struct LMZhltInterpResult {
    float light[3], floor;
    float indirect[3];
} LMZhltInterpResult;
typedef struct LMZhltInterpConfig {
    unsigned int faces, patches, points, walls, max_points, enabled, bounces;
    float direct_scale;
    unsigned int edges, indices, audit;
} LMZhltInterpConfig;
typedef struct LMZhltInterpSurface {
    float distance, center[3], offset[3];
    unsigned int edge_first, edge_count, patch_first, patch_count, active;
} LMZhltInterpSurface;
typedef struct LMZhltInterpEdge {
    int neighbor;
    unsigned int smooth;
    float vertex[2][3];
} LMZhltInterpEdge;
typedef struct LMZhltLightmapLayout {
    unsigned int samples, special, has_patch, warnings;
    unsigned char styles[4];
    int patch_styles[4], offset;
} LMZhltLightmapLayout;
typedef struct LMQradGeometryFace {
    float normal[3], distance, texture[2][4], offset[3], emission[3];
    unsigned int first, count, plane, side, active, sky;
} LMQradGeometryFace;

typedef struct LMQradSubdivision {
    LMWinding128 polygon;
    unsigned int id, adjust;
    float chop;
} LMQradSubdivision;
typedef struct LMQradGeometryEdge {
    float vertex[2][3];
    int index;
} LMQradGeometryEdge;
typedef struct LMQradGeometryConfig {
    unsigned int faces, edges, edge_ids, occurrences, order, texscale, extra, reserved;
    float maxchop, minchop, smoothing;
} LMQradGeometryConfig;
typedef struct LMQradGeometryFaceResult {
    float normal[3], distance, center[3], area;
    unsigned int patches, points, root, extra, vertices;
} LMQradGeometryFaceResult;
typedef struct LMQradGeometryPatch {
    float mins[3], maxs[3], face_mins[3], face_maxs[3], origin[3], normal[3], scale[2], chop, area;
    unsigned int face, next, first, count;
} LMQradGeometryPatch;
typedef struct LMQradGeometryEdgeResult {
    int faces[2];
    float normal[3];
    unsigned int coplanar;
} LMQradGeometryEdgeResult;
typedef struct LMQradGeometryTotals {
    unsigned int roots, patches, vertices;
    float area;
} LMQradGeometryTotals;
typedef struct LMQradGeometryError {
    unsigned int flags, face, code, points;
} LMQradGeometryError;
typedef struct LMQradSampleGrid {
    int mins[2], size[2], previous_edge;
    unsigned int valid, special;
} LMQradSampleGrid;
typedef struct LMQradSampleConfig {
    unsigned int faces, nodes, leaves, visbytes, extra;
    float smoothing;
} LMQradSampleConfig;
typedef struct LMQradSampleMapping {
    float origin[3], vectors[2][3], middle[2], start[2];
    int width, height;
    unsigned int first, count, query_first, queries;
} LMQradSampleMapping;
typedef struct LMQradLightPatch {
    float origin[3], normal[3], light[3], area;
} LMQradLightPatch;
typedef struct LMQradLightEntity {
    float origin[3], light[4], angles[3], target[3], angle, pitch, cone, cone2, sky_key;
    int style, arguments;
    unsigned int spot, sky, target_mode;
} LMQradLightEntity;
typedef struct LMQradLightConfig {
    unsigned int nodes, leaves, patches, entities;
    float threshold;
} LMQradLightConfig;
typedef struct LMQradPlanConfig {
    unsigned int faces, edges, edge_ids, patches, samples;
} LMQradPlanConfig;
typedef struct LMQradTriEdge {
    unsigned int p0, p1;
    float normal[3], distance;
    int triangle;
} LMQradTriEdge;
typedef struct LMQradTriTriangle {
    unsigned int edges[3];
} LMQradTriTriangle;
typedef struct LMNativeSkyEdge {
    unsigned int points[2], divided, children[2];
} LMNativeSkyEdge;
typedef struct LMNativeSkyTriangle {
    unsigned int edges[3], directions[3];
} LMNativeSkyTriangle;

// Four native light styles belonging to one spatial lightmap sample. Keeping
// them together preserves VHLT/SDHLT's style-0 addition and encoded subtraction.
typedef struct LMEncodeSample {
    float light[4][3];
    float indirect[3];
    float floor; // QRAD: raw entity value; native engines: brightness units.
    unsigned int styles;
} LMEncodeSample;

typedef struct LMQradEncodeBaseSample {
    float light[1][3], indirect[3], floor;
    unsigned int styles;
} LMQradEncodeBaseSample;
typedef struct LMEncodeResult {
    float raw[4][3];
    unsigned char bytes[4][3];
} LMEncodeResult;
typedef struct LMEncodeBytes {
    unsigned char bytes[4][3];
} LMEncodeBytes;

typedef struct LMQradEncodeBaseBytes {
    unsigned char bytes[1][3];
} LMQradEncodeBaseBytes;
typedef struct LMEncodeConfig {
    float scale[3], gamma[3];
    float preclip, postclip, minimum;
    unsigned int additive_styles, draw_overload, qrad;
    unsigned int zhlt_local;
    float direct_scale;
    float colour_jitter[3], mono_jitter[3];
    unsigned int jitter_seed, jitter_groups, jitter_mode; // 0: legacy; 1: VHLT MS CRT; 2: VHLT glibc
} LMEncodeConfig;
typedef struct LMEncodeJitterGroup { unsigned int first, count; } LMEncodeJitterGroup;

// VHLT's patch stage retains one resident tracing scene while processing faces.
// Native pointers and allocation remain in the worker; all patch numerics are
// returned by the device, including ordered winding splits and origin hunting.
typedef struct LMVhltPatchConfig {
    LMNativeTraceConfig trace;
    unsigned int nodes, leaves, texscale, subdivide;
    float chop, texchop, threshold, reflect_gamma, reflect_scale;
    unsigned int no_emitter_range;
} LMVhltPatchConfig;
typedef struct LMVhltPatchJob {
    LMQradTransferPatch plane;
    LMWinding128 winding;
    float texture[2][3], emission[3], reflectivity[3], translucent[3];
    float texture_color[3], transparency[3], custom_chop, chop_scale, emission_scale, previous_area;
    double custom_light[4];
    float endpoints[256][3];
    unsigned int edges, light_values, has_custom_light, has_texture_color;
    unsigned int has_custom_chop, has_emission_scale, world, hidden, opaque, raw_winding;
    unsigned int prepared_center;
    float center[3];
    int fast, style, bounce_style;
} LMVhltPatchJob;
typedef struct LMVhltPatchSummary {
    float area, total_area, center[3], scale, chop, emission[3], reflectivity[3], bounce_reflectivity[3];
    unsigned int patches, emit_mode, translucent;
    int style, bounce_style;
} LMVhltPatchSummary;
typedef struct LMVhltPatchResult {
    LMWinding128 winding;
    float area, origin[3], exposure, emitter_range;
    unsigned int flags, sky_level, leaf;
} LMVhltPatchResult;
typedef struct LMVhltPatchWindingResult {
    LMWinding128 winding;
    float center[3];
} LMVhltPatchWindingResult;
typedef struct LMVhltWindingRange { unsigned int first, count; } LMVhltWindingRange;
typedef struct LMVhltPositionMap {
    LMVhltSmoothFace face;
    LMWinding128 winding, world_winding, texture_winding;
    float world_to_texture[4][3], texture_to_world[4][3];
    float texture_normal[3], texture_center[3], start[3], step[3], adjusted_distance;
    unsigned int face_id, valid, width, height, fast;
} LMVhltPositionMap;
typedef struct LMVhltPosition {
    unsigned int flags; // bit 0: valid; bit 1: nudged
    float s, t, position[3];
} LMVhltPosition;
typedef struct LMVhltPositionConfig {
    LMNativeTraceConfig trace;
    unsigned int nodes, leaves, faces, fast;
} LMVhltPositionConfig;
typedef struct LMVhltFragmentFace {
    LMVhltPositionMap map;
    const LMVhltPosition *grid;
    unsigned int grid_first, grid_count, edge_first, edge_count;
} LMVhltFragmentFace;
typedef struct LMVhltFragmentEdge {
    float start[3], end[3], cosine, forward[4][3], backward[4][3];
    unsigned int edge, owner, other, smooth;
} LMVhltFragmentEdge;
typedef struct LMVhltFragmentConfig {
    unsigned int faces, grids, edges, max_edges;
} LMVhltFragmentConfig;
typedef struct LMVhltFragmentQuery {
    unsigned int face;
    float s, t, square[2][2], texture_origin[3], texture_to_world[2][3];
} LMVhltFragmentQuery;
typedef struct LMVhltFragmentResult {
    float point[3], position[3];
    unsigned int surface, nudged, found, fragments;
} LMVhltFragmentResult;
typedef struct LMVhltFragmentEvaluation {
    LMVhltFragmentResult placement;
    float normal[6];
    unsigned int leaf, active;
} LMVhltFragmentEvaluation;
typedef struct LMVhltCacheGeometrySample {
    float position[3], normal[3];
    unsigned int surface, leaf, wallflags;
} LMVhltCacheGeometrySample;
typedef struct LMVhltCacheLightingJob { unsigned int first, count, texture; } LMVhltCacheLightingJob;
typedef struct LMVhltCoordinateJob { LMVhltSampleMapping mapping; unsigned long long first; } LMVhltCoordinateJob;
typedef struct LMVhltFilterFeedbackJob {
    LMNativeFilterConfig filter;
    LMNativeFeedbackConfig feedback;
    unsigned long long light, normal, flags, output, weights, totals, patches, vertices, styles, workspace;
} LMVhltFilterFeedbackJob;
typedef struct LMVhltFinishJob {
    LMNativeFinishConfig config;
    unsigned long long light, patches;
} LMVhltFinishJob;
typedef struct LMVhltFragmentPriority {
    float start[3], end[3], direction[3], distance, reduction, angle, ratio;
    unsigned int edge, source, other, tried, no_seam;
} LMVhltFragmentPriority;
typedef struct LMVhltFragmentWork {
    float forward[4][3], backward[4][3], origin[3], local_origin[3], rectangle[4][4], local_rectangle[4][4];
    float winding[132][3], local_winding[132][3], normal[3], local_normal[3], angle;
    unsigned int face, no_seam, count, local_count, edge_count;
} LMVhltFragmentWork;
typedef struct LMVhltParameter {
    double first, second;
    unsigned int operation, math_mode;
} LMVhltParameter;
typedef struct LMVhltTexlightFace {
    float normal[3], offset[3];
} LMVhltTexlightFace;
typedef struct LMVhltTexlightCandidate {
    float origin[3], range, plane_range;
    unsigned int flags;
} LMVhltTexlightCandidate;
typedef struct LMVhltOpaqueConfig {
    unsigned int faces, nodes, models, points;
} LMVhltOpaqueConfig;
typedef struct LMVhltOpaqueFace {
    float normal[3], distance;
    unsigned int type, side, texinfo, alpha, source, first, count, reserved;
} LMVhltOpaqueFace;
typedef struct LMVhltOpaqueRange {
    unsigned int first, count, point_first, point_capacity;
} LMVhltOpaqueRange;
typedef struct LMVhltOpaqueBounds {
    float mins[3], maxs[3];
} LMVhltOpaqueBounds;
typedef struct LMVhltBackPositionQuery {
    float position[3], normal[3], depth;
    unsigned int face, mode;
} LMVhltBackPositionQuery;
typedef struct LMVhltSurfaceSample {
    float point[3], position[3];
    unsigned int surface, flag;
} LMVhltSurfaceSample;
typedef struct LMVhltSamplePropagationJob {
    unsigned int first, count, width, height;
} LMVhltSamplePropagationJob;
#endif
