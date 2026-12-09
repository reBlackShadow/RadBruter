// Native direct-light equations. A task's input/output styles remain attached
// to that task, so batching never changes style admission or addition order.
__device__ float native_peak(const float *v) { return studio_max(v[0], studio_max(v[1], v[2])); }
__device__ bool native_zero(const float *v) {
    return (double)fabsf(v[0]) <= .001 && (double)fabsf(v[1]) <= .001 && (double)fabsf(v[2]) <= .001;
}
__device__ float native_cone_dot(float dot, float power, float scale) {
    return (power == 1.0f && scale == 1.0f) ? dot :
        __fmul_rn(scale, native_float_pow(dot, power));
}
__device__ int native_light_style(unsigned style, int opaque) {
    if (opaque == -1) return (int)style;
    return style == 0 || style == (unsigned)opaque ? opaque : -1;
}
__device__ void native_add_style(float adds[64][3], int style, const float *light) {
    if (style < 0 || style >= 64) return;
    for (unsigned c = 0; c < 3; ++c) adds[style][c] = __fadd_rn(adds[style][c], light[c]);
}
__device__ bool native_direct_opaque(const LMNativeDirectDeviceScene &scene,
    const float *start, const float *end, float *attenuation, int &style, unsigned *errors) {
    const auto &g = scene.geometry;
    return native_opaque_segment(g.models, g.opaque_nodes, g.faces, g.edges, g.canvas,
        start, end, g.config.geometry.trace, attenuation, style, errors, &g.studio);
}
__device__ void direct_texture_vectors(const LMNativeDirectFace &face, float textoworld[2][3]) {
    for (unsigned x = 0; x < 2; ++x) {
        native_cross(face.texvec[1 - x], face.normal, textoworld[x]);
        float length = direct_dot(textoworld[x], face.texvec[x]);
        if ((double)fabsf(length) < .00001) textoworld[x][0] = textoworld[x][1] = textoworld[x][2] = 0;
        else {
            float reciprocal = __fdiv_rn(1.0f, length);
            for (unsigned c = 0; c < 3; ++c) textoworld[x][c] = __fmul_rn(textoworld[x][c], reciprocal);
        }
    }
}
__device__ float native_pcf(const LMNativeDirectDeviceScene &scene, const LMNativeDirectQuery &query,
    const float textoworld[2][3], const float *target, bool sky, unsigned *errors) {
    const auto &face = scene.faces[query.face];
    unsigned taps = scene.config.pcf;
    if (taps <= 1) {
        float hit[3], end[3];
        for (unsigned c = 0; c < 3; ++c)
            end[c] = sky ? __fadd_rn(query.position[c], __fmul_rn(target[c], -131072.0f)) : target[c];
        return native_world_trace(scene.geometry.nodes, scene.config.geometry.trace.nodes,
                                  query.position, end, hit, errors) == (sky ? -6 : -1) ? 1.0f : 0.0f;
    }
    float step = __fdiv_rn(16.0f, (float)taps);
    float first = __double2float_rn(__dadd_rn(-8.0, __ddiv_rn((double)step, 2.0)));
    const float rotation = .70710678118f;
    unsigned tested = 0, visible = 0;
    for (unsigned i = 0; i < taps; ++i) for (unsigned j = 0; j < taps; ++j) {
        float s = __fadd_rn(first, __fmul_rn((float)i, step));
        float t = __fadd_rn(first, __fmul_rn((float)j, step));
        float rs = __fsub_rn(__fmul_rn(s, rotation), __fmul_rn(t, rotation));
        float rt = __fadd_rn(__fmul_rn(s, rotation), __fmul_rn(t, rotation));
        float position[3], end[3], hit[3];
        for (unsigned c = 0; c < 3; ++c) {
            position[c] = __fadd_rn(query.position[c], __fmul_rn(rs, textoworld[0][c]));
            position[c] = __fadd_rn(position[c], __fmul_rn(rt, textoworld[1][c]));
            end[c] = sky ? __fadd_rn(position[c], __fmul_rn(target[c], -131072.0f)) : target[c];
        }
        float u = __fadd_rn(direct_dot(position, face.texvec[0]), face.texvec[0][3]);
        float v = __fadd_rn(direct_dot(position, face.texvec[1]), face.texvec[1][3]);
        if (u < (float)(face.mins[0] * 16) || u > (float)((face.mins[0] + face.size[0]) * 16) ||
            v < (float)(face.mins[1] * 16) || v > (float)((face.mins[1] + face.size[1]) * 16)) continue;
        ++tested;
        if (native_world_trace(scene.geometry.nodes, scene.config.geometry.trace.nodes, position, end, hit, errors) == (sky ? -6 : -1)) ++visible;
    }
    return tested ? __fdiv_rn((float)visible, (float)tested) : 0.0f;
}
// The serial gather visits every light for every sample; one thread per sample with a loop over
// thousands of surface lights leaves the device nearly idle. Contributions are therefore computed
// one (sample, light) pair per thread and then added per sample in the original light order, which
// keeps every intermediate value and rounding identical to the serial loop.
__device__ bool modern_light_visible(const LMNativeDirectDeviceScene &scene, const LMNativeDirectLight &light,
                                     const unsigned char *pvs) {
    return light.leaf == 0 ? scene.config.sky_fix != 0 : (pvs[(light.leaf - 1) >> 3] & (1u << ((light.leaf - 1) & 7))) != 0;
}
__device__ bool modern_light_culled(const LMNativeDirectQuery &query, const LMNativeDirectLight &light) {
    float peak = native_peak(light.intensity);
    if (peak <= .5f) return true;
    float delta[3];
    for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(query.position[c], light.origin[c]);
    float fade = light.fade > 0 ? light.fade : 1.0f;
    if (direct_dot(delta, delta) > __fdiv_rn(__fmul_rn(peak, fade), .5f)) return true;
    for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(light.origin[c], query.position[c]);
    return (double)direct_dot(delta, delta) >= .04 * .04 && direct_dot(query.normal, delta) <= 0;
}
__device__ void modern_sky_light(const LMNativeDirectDeviceScene &scene, const LMNativeDirectQuery &query,
    const LMNativeDirectLight &light, float power, float scale, const float textoworld[2][3],
    float (*adds)[3], unsigned *errors) {
    if (query.step == light.topatch && (light.intensity[0] || light.intensity[1] || light.intensity[2])) {
        for (unsigned j = 0; j < light.sun_count; ++j) {
            const float *direction = scene.sun_normals + (unsigned long long)(light.sun_first + j) * 3;
            float dot = -direct_dot(query.normal, direction);
            if ((double)dot <= .00001) continue;
            float end[3], hit[3], attenuation[3]; int opaque;
            for (unsigned c = 0; c < 3; ++c) hit[c] = end[c] = __fadd_rn(query.position[c], __fmul_rn(direction[c], -131072.0f));
            if (native_world_trace(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, end, hit, errors) != -6) continue;
            if (native_direct_opaque(scene, query.position, hit, attenuation, opaque, errors)) continue;
            float visibility = scene.config.family == 2 && scene.config.pcf > 1 ? native_pcf(scene, query, textoworld, direction, true, errors) : 1.0f;
            if (visibility <= 0) continue;
            dot = native_cone_dot(dot, power, scale);
            float ratio = __fmul_rn(dot, scene.sun_weights[light.sun_first + j]);
            if (scene.config.family == 2) ratio = __fmul_rn(ratio, visibility);
            float added[3];
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(__fmul_rn(light.intensity[c], ratio), attenuation[c]);
            native_add_style(adds, native_light_style(light.style, opaque), added);
        }
    }
    unsigned diffuse_step = scene.config.softsky || scene.config.fastmode ? 1 : 0;
    if (query.step != diffuse_step || scene.config.indirect_sun <= 0 ||
        (native_zero(light.diffuse) && native_zero(light.diffuse2))) return;
    unsigned level = scene.config.softsky ? 7 : 4;
    for (unsigned j = scene.geometry.sky_offsets[level]; j < scene.geometry.sky_offsets[level + 1]; ++j) {
        const float *direction = scene.geometry.sky_normals + (unsigned long long)j * 3;
        float dot = -direct_dot(query.normal, direction);
        if ((double)dot <= .00001) continue;
        float end[3], hit[3], attenuation[3]; int opaque;
        for (unsigned c = 0; c < 3; ++c) hit[c] = end[c] = __fadd_rn(query.position[c], __fmul_rn(direction[c], -131072.0f));
        if (native_world_trace(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, end, hit, errors) != -6) continue;
        if (native_direct_opaque(scene, query.position, hit, attenuation, opaque, errors)) continue;
        float visibility = scene.config.family == 2 && scene.config.pcf > 1 ? native_pcf(scene, query, textoworld, direction, true, errors) : 1.0f;
        if (visibility <= 0) continue;
        float factor = __fdiv_rn(__fsub_rn(1.0f, direct_dot(light.normal, direction)), 2.0f);
        factor = fminf(1.0f, fmaxf(0.0f, factor));
        float weight = __fdiv_rn(__fmul_rn(scene.geometry.sky_weights[j], scene.config.indirect_sun), 2.0f);
        dot = native_cone_dot(dot, power, scale);
        float ratio = scene.config.family == 2 ? __fmul_rn(dot, visibility) : dot;
        float added[3];
        for (unsigned c = 0; c < 3; ++c) {
            float intensity = __fmul_rn(light.diffuse[c], __fsub_rn(1.0f, factor));
            intensity = __fadd_rn(intensity, __fmul_rn(factor, light.diffuse2[c]));
            intensity = __fmul_rn(intensity, weight);
            added[c] = __fmul_rn(__fmul_rn(intensity, ratio), attenuation[c]);
        }
        native_add_style(adds, native_light_style(light.style, opaque), added);
    }
}
// One non-sky light's contribution to one sample; false wherever the serial loop continued.
__device__ bool modern_direct_light(const LMNativeDirectDeviceScene &scene, const LMNativeDirectQuery &query,
    const LMNativeDirectLight &light, float power, float scale, const float textoworld[2][3],
    float *added, int &style, unsigned *errors) {
        if (query.step != light.topatch || !(light.intensity[0] || light.intensity[1] || light.intensity[2])) return false;
        float target[3], delta[3];
        for (unsigned c = 0; c < 3; ++c) {
            target[c] = light.origin[c]; delta[c] = __fsub_rn(light.origin[c], query.position[c]);
            if (light.type == 0) delta[c] = __double2float_rn(__dadd_rn((double)delta[c], __dmul_rn(-.5, (double)light.normal[c])));
        }
        float distance = native_normalize(delta), dot = direct_dot(delta, query.normal);
        if (distance < 1.0f) distance = 1.0f;
        float ratio;
        if (light.type == 0) {
            bool behind = (double)dot <= .00001;
            if (!behind) dot = native_cone_dot(dot, power, scale);
            float facing = -direct_dot(delta, light.normal);
            if (light.gap > 0) {
                float test = __fmul_rn(facing, distance);
                test = __fsub_rn(test, __fmul_rn(light.gap, fabsf(direct_dot(light.normal, textoworld[0]))));
                test = __fsub_rn(test, __fmul_rn(light.gap, fabsf(direct_dot(light.normal, textoworld[1]))));
                if ((double)test < -.04) return false;
            }
            if ((double)__fmul_rn(facing, distance) <= .04) return false;
            float range = light.range;
            if (light.stopdot > 0) {
                float range_scale = __fsub_rn(1.0f, __fmul_rn(light.stopdot2, light.stopdot2));
                range_scale = __double2float_rn(__ddiv_rn(1.0, __dsqrt_rn(fmax(.00001, (double)range_scale))));
                if (range_scale > 2) range_scale = 2;
                range = __fmul_rn(range, range_scale);
                if ((double)facing <= (double)light.stopdot2 + .00001) {
                    if (distance >= range) return false;
                    ratio = 0;
                } else if (facing <= light.stopdot)
                    ratio = __fdiv_rn(__fmul_rn(__fmul_rn(dot, facing), __fsub_rn(facing, light.stopdot2)),
                        __fmul_rn(__fmul_rn(distance, distance), __fsub_rn(light.stopdot, light.stopdot2)));
                else ratio = __fdiv_rn(__fmul_rn(dot, facing), __fmul_rn(distance, distance));
            } else ratio = __fdiv_rn(__fmul_rn(dot, facing), __fmul_rn(distance, distance));
            if (__fmul_rn(ratio, light.area) > .4f) ratio = __fdiv_rn(.4f, light.area);
            if ((double)distance < (double)range - .04) {
                if (behind) ratio = 0;
                if (light.patch >= scene.config.geometry.patches) { atomicOr(errors, 4096u); return false; }
                auto patch = scene.geometry.patches[light.patch];
                transfer_alternate_origin(scene.geometry, query.position, query.normal, patch, target, errors);
                if (light.stopdot > 0 && (double)light.stopdot2 >= .8) ++patch.skylevel;
                if (patch.skylevel >= scene.config.geometry.sky_levels) { atomicOr(errors, 4096u); return false; }
                float area = native_sight_area(query.position, query.normal, patch, scene.geometry.vertices,
                    scene.geometry.sky_offsets, scene.geometry.sky_normals, scene.geometry.sky_weights,
                    power, scale, errors, light.stopdot > 0 ? patch.plane.normal : nullptr, light.stopdot, light.stopdot2);
                float fraction = __fdiv_rn(distance, range);
                fraction = __double2float_rn(__dmul_rn(__dadd_rn((double)fraction, -.5), 2.0));
                fraction = fmaxf(0, fminf(1, fraction));
                ratio = __fadd_rn(__fmul_rn(fraction, ratio),
                    __fmul_rn(__fsub_rn(1.0f, fraction), __fdiv_rn(area, light.area)));
            } else if (behind) return false;
        } else if (light.type == 1) {
            if ((double)dot <= .00001) return false;
            float denominator = __fmul_rn(__fmul_rn(distance, distance), light.fade);
            dot = native_cone_dot(dot, power, scale);
            ratio = __fdiv_rn(dot, denominator);
        } else {
            if ((double)dot <= .00001) return false;
            float facing = -direct_dot(delta, light.normal);
            if (facing <= light.stopdot2) return false;
            float denominator = __fmul_rn(__fmul_rn(distance, light.fade), distance);
            dot = native_cone_dot(dot, power, scale);
            ratio = __fdiv_rn(__fmul_rn(dot, facing), denominator);
            if (facing <= light.stopdot)
                ratio = __fmul_rn(ratio, __fdiv_rn(__fsub_rn(facing, light.stopdot2), __fsub_rn(light.stopdot, light.stopdot2)));
        }
        float visibility;
        if (scene.config.family == 2) visibility = native_pcf(scene, query, textoworld, target, false, errors);
        else {
            float hit[3];
            visibility = native_world_trace(scene.geometry.nodes, scene.config.geometry.trace.nodes,
                                             query.position, target, hit, errors) == -1 ? 1.0f : 0.0f;
        }
        if (visibility <= 0) return false;
        float attenuation[3]; int opaque;
        if (native_direct_opaque(scene, query.position, target, attenuation, opaque, errors)) return false;
        for (unsigned c = 0; c < 3; ++c) {
            added[c] = __fmul_rn(__fmul_rn(light.intensity[c], ratio), attenuation[c]);
            if (scene.config.family == 2) added[c] = __fmul_rn(added[c], visibility);
        }
        style = native_light_style(light.style, opaque);
        return true;
}

__device__ void legacy_direct_add(LMNativeDirectValue &result, unsigned style, const float *added, unsigned limit) {
    if (style >= 255) return;
    unsigned slot = 0;
    while (slot < limit && result.styles[slot] != style && result.styles[slot] != 255) ++slot;
    if (slot == limit) return;
    result.styles[slot] = (unsigned char)style;
    for (unsigned c = 0; c < 3; ++c) result.light[slot][c] = __fadd_rn(result.light[slot][c], added[c]);
}
__device__ bool zhlt_light_visible(const LMNativeDirectDeviceScene &scene, const LMNativeDirectLight &light,
                                   const unsigned char *pvs) {
    return (light.head_sky && scene.config.sky_fix) || (pvs[(light.leaf - 1) >> 3] & (1u << ((light.leaf - 1) & 7)));
}
// One light's contribution to one ZHLT sample; a sky light is only passed here when it is the
// first visible one, which the serial gather selected. False wherever that loop continued.
__device__ bool zhlt_direct_light(const LMNativeDirectDeviceScene &scene, const LMNativeDirectQuery &query,
    const LMNativeDirectLight &light, float *added, unsigned *errors) {
        float delta[3], attenuation[3]{1, 1, 1};
        if (light.type == 3) {
            float dot = -direct_dot(query.normal, light.normal);
            if ((double)dot <= .001) return false;
            for (unsigned c = 0; c < 3; ++c) delta[c] = __fadd_rn(query.position[c], __fmul_rn(light.normal[c], -10000.0f));
            int visible = trace_visibility(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, delta, 0, -6);
            if (visible == 2) { atomicOr(errors, 2u); return false; }
            if (!visible) return false;
            int blocked = zhlt_opaque_segment(scene.legacy_faces, scene.config.legacy_faces, scene.legacy_vertices,
                                               query.position, delta, attenuation);
            if (blocked >= 0 && blocked != (int)query.face) return false;
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(__fmul_rn(light.intensity[c], dot), attenuation[c]);
        } else {
            for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(light.origin[c], query.position[c]);
            float distance = native_normalize(delta), dot = direct_dot(delta, query.normal);
            if ((double)dot <= .001) return false;
            if (distance < 1) distance = 1;
            float fade = light.type == 0 ? scene.config.fade : light.fade;
            unsigned falloff = light.type == 0 ? scene.config.falloff : light.falloff;
            float denominator = __fmul_rn(distance, fade);
            if (falloff == 2) denominator = __fmul_rn(denominator, distance);
            float ratio;
            if (light.type == 1) ratio = __fdiv_rn(dot, denominator);
            else {
                float facing = -direct_dot(delta, light.normal);
                if (light.type == 0 ? (double)facing <= .001 : facing <= light.stopdot2) return false;
                ratio = __fdiv_rn(__fmul_rn(dot, facing), denominator);
                if (light.type == 2 && facing <= light.stopdot)
                    ratio = __fmul_rn(ratio, __fdiv_rn(__fsub_rn(facing, light.stopdot2), __fsub_rn(light.stopdot, light.stopdot2)));
            }
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(light.intensity[c], ratio);
        }
        if (native_peak(added) <= (light.style ? scene.config.coring[0] : 0.0f)) return false;
        if (light.type != 3) {
            int visible = trace_visibility(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, light.origin);
            if (visible == 2) { atomicOr(errors, 2u); return false; }
            if (!visible) return false;
            // ZHLT passes the normalized delta to this legacy opaque test.
            int blocked = zhlt_opaque_segment(scene.legacy_faces, scene.config.legacy_faces, scene.legacy_vertices,
                                               query.position, delta, attenuation);
            if (blocked >= 0 && blocked != (int)query.face) return false;
            for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(added[c], attenuation[c]);
        }
        return true;
}
__device__ void zhlt_indirect_sun(const LMNativeDirectDeviceScene &scene, const LMNativeDirectQuery &query,
    const LMNativeDirectLight &light, LMNativeDirectValue &result, unsigned *errors) {
        float intensity[3], total[3]{};
        float weight = __fdiv_rn(scene.config.indirect_sun, 324.0f);
        for (unsigned c = 0; c < 3; ++c) intensity[c] = __fmul_rn(light.diffuse[c], weight);
        for (unsigned i = 0; i < 162; ++i) {
            const double *direction = scene.legacy_sky + i * 3;
            double dot64 = __dadd_rn(__dadd_rn(__dmul_rn((double)query.normal[0], direction[0]),
                __dmul_rn((double)query.normal[1], direction[1])), __dmul_rn((double)query.normal[2], direction[2]));
            float dot = __double2float_rn(-dot64);
            if ((double)dot <= .001) continue;
            float end[3];
            for (unsigned c = 0; c < 3; ++c)
                end[c] = __fadd_rn(query.position[c], __double2float_rn(__dmul_rn(direction[c], -10000.0)));
            int visible = trace_visibility(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, end, 0, -6);
            if (visible == 2) { atomicOr(errors, 2u); continue; }
            if (!visible) continue;
            for (unsigned c = 0; c < 3; ++c) total[c] = __fadd_rn(total[c], __fmul_rn(intensity[c], dot));
        }
        if (native_peak(total) > 0) legacy_direct_add(result, light.style, total, scene.config.face_batch ? 64 : 4);
}
    __device__ const unsigned char *native_direct_pvs(const LMNativeDirectDeviceScene &scene,
        const LMNativeDirectQuery &query, const unsigned char *pvs, unsigned row) {
        return scene.config.pvs_rows ? scene.pvs_table + (unsigned long long)query.pvs_row * scene.config.pvs_stride
                    : pvs + (unsigned long long)row * scene.config.pvs_stride;
    }
// Pairs are stored light-major so the ordered accumulation reads coalesced rows.
extern "C" __global__ void evaluate_native_direct_pairs(LMNativeDirectDeviceScene scene,
    const LMNativeDirectQuery *queries, unsigned count, const unsigned char *pvs, unsigned first, unsigned lights,
    const unsigned *sky_lights, unsigned sky_count, LMNativeDirectPair *pairs, int *sky_choice, unsigned *errors) {
    unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= (unsigned long long)count * lights) return;
    unsigned q = (unsigned)(p % count), index = first + (unsigned)(p / count);
    const auto &query = queries[q];
    const auto &light = scene.lights[index];
    const unsigned char *mask = native_direct_pvs(scene, query, pvs, q);
    LMNativeDirectPair pair;
    pair.added[0] = pair.added[1] = pair.added[2] = 0;
    pair.style = -1;
    if (scene.config.family == 0) {
        bool visible = zhlt_light_visible(scene, light, mask);
        if (visible && light.type == 3) {
            // The serial gather keeps only the first visible sky light and remembers it for the indirect sun.
            for (unsigned k = 0; visible && k < sky_count && sky_lights[k] < index; ++k)
                if (zhlt_light_visible(scene, scene.lights[sky_lights[k]], mask)) visible = false;
            if (visible) sky_choice[q] = (int)index;
        }
        if (visible && zhlt_direct_light(scene, query, light, pair.added, errors)) pair.style = (int)light.style;
    } else if (light.type != 3 && modern_light_visible(scene, light, mask) &&
               !(scene.config.family == 2 && modern_light_culled(query, light))) {
        float power = scene.cones[query.texture * 2], scale = scene.cones[query.texture * 2 + 1];
        float textoworld[2][3];
        direct_texture_vectors(scene.faces[query.face], textoworld);
        int style;
        if (modern_direct_light(scene, query, light, power, scale, textoworld, pair.added, style, errors)) pair.style = style;
    }
    pairs[p] = pair;
}
// Adds one light range per sample in light order. Sky lights of the modern compilers keep their
// serial inner loops here; the ZHLT sky contribution is an ordinary pair.
extern "C" __global__ void accumulate_native_direct(LMNativeDirectDeviceScene scene,
    const LMNativeDirectQuery *queries, unsigned count, const unsigned char *pvs, const float *initial,
    unsigned first, unsigned lights, const LMNativeDirectPair *pairs, float *sums, int *sky_choice,
    LMNativeDirectValue *values, unsigned *errors) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    const auto &query = queries[q];
    float (*adds)[3] = reinterpret_cast<float (*)[3]>(sums + (unsigned long long)q * 64 * 3);
    LMNativeDirectValue result;
    if (!first) {
        result = LMNativeDirectValue{};
        for (unsigned s = 0; s < 64; ++s) result.styles[s] = query.styles[s];
        for (unsigned s = 0; s < query.initial_styles; ++s)
            for (unsigned c = 0; c < 3; ++c) result.light[s][c] = initial[query.initial + s * 3 + c];
        for (unsigned s = 0; s < 64; ++s) adds[s][0] = adds[s][1] = adds[s][2] = 0;
    } else result = values[q];
    const unsigned char *mask = native_direct_pvs(scene, query, pvs, q);
    float power = 0, scale = 0, textoworld[2][3];
    if (scene.config.family != 0) {
        power = scene.cones[query.texture * 2]; scale = scene.cones[query.texture * 2 + 1];
        direct_texture_vectors(scene.faces[query.face], textoworld);
    }
    for (unsigned i = 0; i < lights; ++i) {
        const auto &pair = pairs[(unsigned long long)i * count + q];
        if (scene.config.family == 0) {
            if (pair.style >= 0) legacy_direct_add(result, (unsigned)pair.style, pair.added, scene.config.face_batch ? 64 : 4);
            continue;
        }
        const auto &light = scene.lights[first + i];
        if (light.type != 3) {
            if (pair.style >= 0) native_add_style(adds, pair.style, pair.added);
            continue;
        }
        if (!modern_light_visible(scene, light, mask)) continue;
        if (!scene.config.sky_fix) {
            if (sky_choice[q] >= 0) continue;
            sky_choice[q] = (int)(first + i);
        }
        modern_sky_light(scene, query, light, power, scale, textoworld, adds, errors);
    }
    values[q] = result;
}
// Modern sky rays are independent until their contributions are added. Trace
// them across the device, then retain the native sun/diffuse ray order in the
// per-sample addition kernel. No reduction tree or sampling change is used.
extern "C" __global__ void initialize_modern_direct(const LMNativeDirectQuery *queries,
    unsigned count, const float *initial, float *sums, LMNativeDirectValue *values) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= count) return;
    const auto &query = queries[q]; LMNativeDirectValue result{};
    for (unsigned s = 0; s < 64; ++s) result.styles[s] = query.styles[s];
    for (unsigned s = 0; s < query.initial_styles; ++s)
        for (unsigned c = 0; c < 3; ++c) result.light[s][c] = initial[query.initial + s * 3 + c];
    for (unsigned s = 0; s < 64 * 3; ++s) sums[(unsigned long long)q * 64 * 3 + s] = 0;
    values[q] = result;
}
extern "C" __global__ void accumulate_modern_direct_pairs(const LMNativeDirectPair *pairs,
    unsigned count, unsigned first, unsigned lights, float *sums, const unsigned *indices) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x; if (row >= count) return;
    unsigned q = indices ? indices[row] : row;
    float (*adds)[3] = reinterpret_cast<float (*)[3]>(sums + (unsigned long long)q * 64 * 3);
    int cached_style = -1; float cached[3];
    for (unsigned i = first; i < first + lights; ++i) {
        const auto &pair = pairs[(unsigned long long)i * count + row];
        if (pair.style < 0 || pair.style >= 64) continue;
        if (pair.style != cached_style) {
            if (cached_style >= 0) for (unsigned c = 0; c < 3; ++c) adds[cached_style][c] = cached[c];
            cached_style = pair.style;
            for (unsigned c = 0; c < 3; ++c) cached[c] = adds[cached_style][c];
        }
        for (unsigned c = 0; c < 3; ++c) cached[c] = __fadd_rn(cached[c], pair.added[c]);
    }
    if (cached_style >= 0) for (unsigned c = 0; c < 3; ++c) adds[cached_style][c] = cached[c];
}
// One warp per sky sample loads consecutive rays together. Its leader still
// adds admitted rays in ascending order, including each separately rounded
// addition. Ballots skip rejected rays without visiting uninitialized values.
extern "C" __global__ void accumulate_vhlt_sky_rays(const LMNativeDirectPair *pairs,
    const unsigned *indices, unsigned count, unsigned rays, float *sums) {
    unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned row = thread / 32, lane = thread % 32; if (row >= count) return;
    unsigned q = indices[row];
    float (*adds)[3] = reinterpret_cast<float (*)[3]>(sums + (unsigned long long)q * 64 * 3);
    int cached_style = -1; float cached[3];
    for (unsigned first = 0; first < rays; first += 32) {
        LMNativeDirectPair pair{}; pair.style = -1;
        if (first + lane < rays) pair = pairs[(unsigned long long)row * rays + first + lane];
        unsigned admitted = __ballot_sync(0xffffffffu, pair.style >= 0 && pair.style < 64);
        while (admitted) {
            unsigned source = (unsigned)(__ffs(admitted) - 1);
            int style = __shfl_sync(0xffffffffu, pair.style, source);
            float color[3];
            for (unsigned c = 0; c < 3; ++c) color[c] = __shfl_sync(0xffffffffu, pair.added[c], source);
            if (!lane) {
                if (style != cached_style) {
                    if (cached_style >= 0) for (unsigned c = 0; c < 3; ++c) adds[cached_style][c] = cached[c];
                    cached_style = style;
                    for (unsigned c = 0; c < 3; ++c) cached[c] = adds[cached_style][c];
                }
                for (unsigned c = 0; c < 3; ++c) cached[c] = __fadd_rn(cached[c], color[c]);
            }
            admitted &= admitted - 1;
        }
    }
    if (!lane && cached_style >= 0) for (unsigned c = 0; c < 3; ++c) adds[cached_style][c] = cached[c];
}
extern "C" __global__ void evaluate_vhlt_sky_rays(LMNativeDirectDeviceScene scene,
    const LMNativeDirectQuery *queries, const unsigned *indices, unsigned count, const unsigned char *pvs, unsigned light_index,
    const unsigned *sky_lights, unsigned sky_count, unsigned diffuse, unsigned first, unsigned rays,
    LMNativeDirectPair *pairs, unsigned *errors) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (unsigned long long)count * rays) return;
    unsigned q = indices[(unsigned)(index / rays)], ray = first + (unsigned)(index % rays);
    const auto &query = queries[q]; const auto &light = scene.lights[light_index];
    LMNativeDirectPair pair{}; pair.style = -1;
    const auto *mask = native_direct_pvs(scene, query, pvs, q);
    bool visible = modern_light_visible(scene, light, mask);
    if (visible && !scene.config.sky_fix)
        for (unsigned s = 0; visible && s < sky_count && sky_lights[s] < light_index; ++s)
            if (modern_light_visible(scene, scene.lights[sky_lights[s]], mask)) visible = false;
    if (visible) {
        unsigned diffuse_step = scene.config.softsky || scene.config.fastmode ? 1 : 0;
        bool active = diffuse ? query.step == diffuse_step && scene.config.indirect_sun > 0 &&
            !(native_zero(light.diffuse) && native_zero(light.diffuse2)) :
            query.step == light.topatch && (light.intensity[0] || light.intensity[1] || light.intensity[2]);
        if (active) {
            unsigned direction_index = diffuse ? scene.geometry.sky_offsets[scene.config.softsky ? 7 : 4] + ray : light.sun_first + ray;
            const float *direction = (diffuse ? scene.geometry.sky_normals : scene.sun_normals) +
                (unsigned long long)direction_index * 3;
            float dot = -direct_dot(query.normal, direction);
            if ((double)dot > .00001) {
                float end[3], hit[3], attenuation[3]; int opaque;
                for (unsigned c = 0; c < 3; ++c)
                    hit[c] = end[c] = __fadd_rn(query.position[c], __fmul_rn(direction[c], -131072.0f));
                if (native_world_trace(scene.geometry.nodes, scene.config.geometry.trace.nodes,
                    query.position, end, hit, errors) == -6 &&
                    !native_direct_opaque(scene, query.position, hit, attenuation, opaque, errors)) {
                    {
                        float power = scene.cones[query.texture * 2], scale = scene.cones[query.texture * 2 + 1];
                        dot = native_cone_dot(dot, power, scale);
                        if (diffuse) {
                            float factor = __fdiv_rn(__fsub_rn(1.0f, direct_dot(light.normal, direction)), 2.0f);
                            factor = fminf(1.0f, fmaxf(0.0f, factor));
                            float weight = __fdiv_rn(__fmul_rn(scene.geometry.sky_weights[direction_index], scene.config.indirect_sun), 2.0f);
                            float ratio = dot;
                            for (unsigned c = 0; c < 3; ++c) {
                                float intensity = __fmul_rn(light.diffuse[c], __fsub_rn(1.0f, factor));
                                intensity = __fadd_rn(intensity, __fmul_rn(factor, light.diffuse2[c]));
                                intensity = __fmul_rn(intensity, weight);
                                pair.added[c] = __fmul_rn(__fmul_rn(intensity, ratio), attenuation[c]);
                            }
                        } else {
                            float ratio = __fmul_rn(dot, scene.sun_weights[direction_index]);
                            for (unsigned c = 0; c < 3; ++c)
                                pair.added[c] = __fmul_rn(__fmul_rn(light.intensity[c], ratio), attenuation[c]);
                        }
                        pair.style = native_light_style(light.style, opaque);
                    }
                }
            }
        }
    }
    pairs[index] = pair;
}
extern "C" __global__ void finish_native_direct(LMNativeDirectDeviceScene scene, const LMNativeDirectQuery *queries,
    unsigned count, const float *sums, const int *sky_choice, LMNativeDirectValue *values, unsigned *errors) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    LMNativeDirectValue result = values[q];
    if (scene.config.family == 0) {
        if (sky_choice[q] >= 0 && scene.config.indirect_sun != 0)
            zhlt_indirect_sun(scene, queries[q], scene.lights[sky_choice[q]], result, errors);
    } else {
        const float (*adds)[3] = reinterpret_cast<const float (*)[3]>(sums + (unsigned long long)q * 64 * 3);
        for (unsigned style = 0; style < 64; ++style) {
            if ((double)native_peak(adds[style]) <= (double)scene.config.coring[style] * .1) continue;
            unsigned slot = 0;
            while (slot < 64 && result.styles[slot] != 255 && result.styles[slot] != style) ++slot;
            if (slot == 64) break;
            result.styles[slot] = (unsigned char)style;
            for (unsigned c = 0; c < 3; ++c) result.light[slot][c] = __fadd_rn(result.light[slot][c], adds[style][c]);
        }
    }
    unsigned limit = scene.config.family || scene.config.face_batch ? 64 : 4;
    while (result.count < limit && result.styles[result.count] != 255) ++result.count;
    for (unsigned s = 0; s < result.count; ++s)
        for (unsigned c = 0; c < 3; ++c) if (!isfinite(result.light[s][c])) atomicOr(errors, 4096u);
    values[q] = result;
}
extern "C" __global__ void count_native_direct(const LMNativeDirectValue *values, unsigned count, unsigned *sizes) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) sizes[i] = values[i].count;
}
extern "C" __global__ void compact_native_direct(const LMNativeDirectValue *values, unsigned count,
    const unsigned *offsets, unsigned char *styles, float *light) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    for (unsigned s = 0; s < values[i].count; ++s) {
        unsigned index = offsets[i] + s;
        styles[index] = values[i].styles[s];
        for (unsigned c = 0; c < 3; ++c) light[index * 3 + c] = values[i].light[s][c];
    }
}
// Fixed rows allow all result copies to share one synchronization. The host
// subsequently packs only admitted styles by copying already computed bytes.
extern "C" __global__ void pack_vhlt_direct_rows(const LMNativeDirectValue *values, unsigned count,
    unsigned capacity, unsigned *sizes, unsigned char *styles, float *light, unsigned *errors) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= count) return;
    const auto &value = values[q]; sizes[q] = value.count;
    if (value.count > capacity) { atomicCAS(errors, 0u, 7u); return; }
    for (unsigned s = 0; s < value.count; ++s) {
        unsigned long long index = (unsigned long long)q * capacity + s; styles[index] = value.styles[s];
        for (unsigned c = 0; c < 3; ++c) light[index * 3 + c] = value.light[s][c];
    }
}

// Cache only the geometry of a ZHLT light/sample pair. Replaying its color uses
// the original multiply/coring/attenuation order, including the sky exception.
// Trace faults stay attached to the pair: a below-coring non-sky light never
// reached that trace in the original gather and must not acquire a new error.
__device__ bool zhlt_direct_weight(const LMNativeDirectDeviceScene &scene, const LMNativeDirectQuery &query,
    const LMNativeDirectLight &light, LMZhltDirectWeight &weight) {
    float delta[3]; weight.errors = 0;
    for (unsigned c = 0; c < 3; ++c) weight.attenuation[c] = 1;
    if (light.type == 3) {
        weight.ratio = -direct_dot(query.normal, light.normal);
        if ((double)weight.ratio <= .001) return false;
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fadd_rn(query.position[c], __fmul_rn(light.normal[c], -10000.0f));
        int visible = trace_visibility(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, delta, 0, -6);
        if (visible == 2) { weight.errors = 2; return true; }
        if (!visible) return false;
    } else {
        for (unsigned c = 0; c < 3; ++c) delta[c] = __fsub_rn(light.origin[c], query.position[c]);
        float distance = native_normalize(delta), dot = direct_dot(delta, query.normal);
        if ((double)dot <= .001) return false;
        if (distance < 1) distance = 1;
        float fade = light.type == 0 ? scene.config.fade : light.fade;
        unsigned falloff = light.type == 0 ? scene.config.falloff : light.falloff;
        float denominator = __fmul_rn(distance, fade);
        if (falloff == 2) denominator = __fmul_rn(denominator, distance);
        if (light.type == 1) weight.ratio = __fdiv_rn(dot, denominator);
        else {
            float facing = -direct_dot(delta, light.normal);
            if (light.type == 0 ? (double)facing <= .001 : facing <= light.stopdot2) return false;
            weight.ratio = __fdiv_rn(__fmul_rn(dot, facing), denominator);
            if (light.type == 2 && facing <= light.stopdot)
                weight.ratio = __fmul_rn(weight.ratio, __fdiv_rn(__fsub_rn(facing, light.stopdot2), __fsub_rn(light.stopdot, light.stopdot2)));
        }
        int visible = trace_visibility(scene.geometry.nodes, scene.config.geometry.trace.nodes, query.position, light.origin);
        if (visible == 2) { weight.errors = 2; return true; }
        if (!visible) return false;
    }
    int blocked = zhlt_opaque_segment(scene.legacy_faces, scene.config.legacy_faces, scene.legacy_vertices,
        query.position, delta, weight.attenuation);
    return blocked < 0 || blocked == (int)query.face;
}
__device__ bool zhlt_weight_color(const LMNativeDirectDeviceScene &scene, const LMNativeDirectLight &light,
    const LMZhltDirectWeight &weight, float *added, unsigned *errors) {
    if (light.type == 3 && weight.errors) { atomicOr(errors, weight.errors); return false; }
    for (unsigned c = 0; c < 3; ++c) {
        added[c] = __fmul_rn(light.intensity[c], weight.ratio);
        if (light.type == 3) added[c] = __fmul_rn(added[c], weight.attenuation[c]);
    }
    if (native_peak(added) <= (light.style ? scene.config.coring[0] : 0.0f)) return false;
    if (light.type != 3) {
        if (weight.errors) { atomicOr(errors, weight.errors); return false; }
        for (unsigned c = 0; c < 3; ++c) added[c] = __fmul_rn(added[c], weight.attenuation[c]);
    }
    return true;
}
// Two passes produce compact per-query rows in original light order. No
// floating-point reductions or parallel style admissions are introduced.
extern "C" __global__ void build_zhlt_direct_weights(LMNativeDirectDeviceScene scene,
    const LMNativeDirectQuery *queries, unsigned count, unsigned generate, unsigned *counts,
    const unsigned *offsets, LMZhltDirectWeight *weights, LMNativeDirectPair *sun, unsigned *errors) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= count) return;
    const auto &query = queries[q];
    const auto *mask = native_direct_pvs(scene, query, nullptr, q);
    unsigned cursor = generate ? offsets[q] : 0; int sky = -1;
    for (unsigned i = 0; i < scene.config.lights; ++i) {
        const auto &light = scene.lights[i];
        if (!zhlt_light_visible(scene, light, mask)) continue;
        if (light.type == 3) { if (sky >= 0) continue; sky = (int)i; }
        LMZhltDirectWeight weight; weight.light = i;
        if (!zhlt_direct_weight(scene, query, light, weight)) continue;
        if (generate) {
            if (cursor >= offsets[q + 1]) { atomicOr(errors, 16u); return; }
            weights[cursor] = weight;
        }
        ++cursor;
    }
    if (!generate) { counts[q] = cursor; return; }
    if (cursor != offsets[q + 1]) { atomicOr(errors, 16u); return; }
    LMNativeDirectPair indirect{}; indirect.style = -1;
    if (sky >= 0 && scene.config.indirect_sun != 0) {
        LMNativeDirectValue value{};
        for (unsigned s = 0; s < 64; ++s) value.styles[s] = 255;
        zhlt_indirect_sun(scene, query, scene.lights[sky], value, errors);
        if (value.styles[0] != 255) {
            indirect.style = value.styles[0];
            for (unsigned c = 0; c < 3; ++c) indirect.added[c] = value.light[0][c];
        }
    }
    sun[q] = indirect;
}
template<unsigned Slots> struct ZhltReplayValue {
    float light[Slots][3]; unsigned char styles[Slots]; unsigned count;
};
template<unsigned Slots> __device__ void zhlt_replay_add(ZhltReplayValue<Slots> &result, unsigned style, const float *added) {
    if (style >= 255) return;
    unsigned slot = 0;
    while (slot < result.count && result.styles[slot] != style) ++slot;
    if (slot == Slots) return;
    if (slot == result.count) {
        ++result.count; result.styles[slot] = (unsigned char)style;
        for (unsigned c = 0; c < 3; ++c) result.light[slot][c] = 0;
    }
    for (unsigned c = 0; c < 3; ++c) result.light[slot][c] = __fadd_rn(result.light[slot][c], added[c]);
}
template<unsigned Slots> __device__ void zhlt_replay_weights(LMNativeDirectDeviceScene scene, unsigned count, unsigned stride,
    const unsigned *offsets, const LMZhltDirectWeight *weights, const LMNativeDirectPair *sun,
    unsigned *sizes, unsigned char *styles, float *light_output, unsigned *errors) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= count) return;
    ZhltReplayValue<Slots> result; result.count = 0;
    for (unsigned i = offsets[q]; i < offsets[q + 1]; ++i) {
        const auto &weight = weights[i]; const auto &light = scene.lights[weight.light]; float added[3];
        if (zhlt_weight_color(scene, light, weight, added, errors)) zhlt_replay_add(result, light.style, added);
    }
    if (sun[q].style >= 0) zhlt_replay_add(result, (unsigned)sun[q].style, sun[q].added);
    if (result.count > stride) { atomicOr(errors, 4096u); return; }
    for (unsigned s = 0; s < result.count; ++s)
        for (unsigned c = 0; c < 3; ++c) if (!isfinite(result.light[s][c])) atomicOr(errors, 4096u);
    sizes[q] = result.count;
    for (unsigned s = 0; s < stride; ++s) {
        unsigned long long index = (unsigned long long)q * stride + s;
        styles[index] = s < result.count ? result.styles[s] : 255;
        for (unsigned c = 0; c < 3; ++c) light_output[index * 3 + c] = s < result.count ? result.light[s][c] : 0;
    }
}
extern "C" __global__ void replay_zhlt_direct_weights_4(LMNativeDirectDeviceScene scene, unsigned count, unsigned stride,
    const unsigned *offsets, const LMZhltDirectWeight *weights, const LMNativeDirectPair *sun,
    unsigned *sizes, unsigned char *styles, float *light, unsigned *errors) {
    zhlt_replay_weights<4>(scene, count, stride, offsets, weights, sun, sizes, styles, light, errors);
}
extern "C" __global__ void replay_zhlt_direct_weights_64(LMNativeDirectDeviceScene scene, unsigned count, unsigned stride,
    const unsigned *offsets, const LMZhltDirectWeight *weights, const LMNativeDirectPair *sun,
    unsigned *sizes, unsigned char *styles, float *light, unsigned *errors) {
    zhlt_replay_weights<64>(scene, count, stride, offsets, weights, sun, sizes, styles, light, errors);
}
static_assert(sizeof(ZhltReplayValue<4>) == sizeof(LMZhltDirectSmallValue), "ZHLT compact direct layout");
extern "C" __global__ void accumulate_zhlt_direct_small(const LMNativeDirectPair *pairs, unsigned count,
    unsigned first, unsigned lights, ZhltReplayValue<4> *values) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= count) return;
    ZhltReplayValue<4> result{};
    if (first) result = values[q];
    for (unsigned i = 0; i < lights; ++i) {
        const auto &pair = pairs[(unsigned long long)i * count + q];
        if (pair.style >= 0) zhlt_replay_add(result, (unsigned)pair.style, pair.added);
    }
    values[q] = result;
}
extern "C" __global__ void finish_zhlt_direct_small(LMNativeDirectDeviceScene scene, const LMNativeDirectQuery *queries,
    unsigned count, unsigned stride, const int *sky_choice, const ZhltReplayValue<4> *values,
    unsigned *sizes, unsigned char *styles, float *light, unsigned *errors) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= count) return;
    auto result = values[q];
    if (sky_choice[q] >= 0 && scene.config.indirect_sun != 0) {
        LMNativeDirectValue indirect{};
        for (unsigned s = 0; s < 64; ++s) indirect.styles[s] = 255;
        zhlt_indirect_sun(scene, queries[q], scene.lights[sky_choice[q]], indirect, errors);
        if (indirect.styles[0] != 255) zhlt_replay_add(result, (unsigned)indirect.styles[0], indirect.light[0]);
    }
    if (result.count > stride) { atomicOr(errors, 4096u); return; }
    sizes[q] = result.count;
    for (unsigned s = 0; s < stride; ++s) {
        unsigned long long index = (unsigned long long)q * stride + s;
        styles[index] = s < result.count ? result.styles[s] : 255;
        for (unsigned c = 0; c < 3; ++c) {
            float value = s < result.count ? result.light[s][c] : 0;
            if (!isfinite(value)) atomicOr(errors, 4096u);
            light[index * 3 + c] = value;
        }
    }
}
