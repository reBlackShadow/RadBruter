extern "C" __global__ void convert_zhlt_texlights(const LMZhltTexlightInput *input, unsigned count, float *output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto &recipe = input[i];
    for (unsigned c = 0; c < 3; ++c) {
        float value = recipe.value[recipe.arguments == 1 ? 0 : c];
        // ZHLT's RAD readers use r *= i / 255.0. Both the division and
        // multiplication are double precision, with one final float rounding.
        if (recipe.arguments == 4)
            value = __double2float_rn(__dmul_rn((double)value, __ddiv_rn((double)recipe.value[3], 255.0)));
        output[(unsigned long long)i * 3 + c] = value;
    }
}
__device__ unsigned native_light_leaf(const LMTraceNode *nodes, LMNativeLightConfig config,
                                      const float *point, unsigned *errors) {
    int node = 0;
    unsigned visits = 0;
    while (node >= 0) {
        if ((unsigned)node >= config.nodes || ++visits > config.nodes) {
            atomicOr(errors, 1u);
            return 0;
        }
        const auto &plane = nodes[node];
        float distance = __fsub_rn(direct_dot(point, plane.normal), plane.dist);
        node = plane.children[distance >= 0 ? 0 : 1];
    }
    unsigned leaf = (unsigned)(-node - 1);
    if (leaf >= config.leaves) {
        atomicOr(errors, 1u);
        return 0;
    }
    return leaf;
}
__device__ bool native_parse_light(const float *input, int arguments, float *out) {
    out[0] = input[0];
    if (arguments == 1) {
        out[1] = out[2] = input[0];
        return true;
    }
    if (arguments != 3 && arguments != 4)
        return false;
    out[1] = input[1];
    out[2] = input[2];
    if (arguments == 4)
        for (unsigned c = 0; c < 3; ++c)
            out[c] = __fmul_rn(__fdiv_rn(out[c], 255.0f), input[3]);
    return true;
}
extern "C" __global__ void create_native_lights(const LMTraceNode *nodes, const LMNativeLightPatch *patches,
                                                const LMNativeLightEntity *entities, const float *sky_normals,
                                                const float *sky_weights, LMNativeLightConfig config,
                                                LMNativeLightResult *output, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.patches + config.entities)
        return;
    LMNativeLightResult result{};
    auto &light = result.light;
    light.patch = ~0u;
    if (i < config.patches) {
        const auto &patch = patches[i];
        output[i * 2] = result;
        output[i * 2 + 1] = result;
        float brightness = config.family
                               ? direct_dot(patch.light, patch.reflectivity)
                               : __fadd_rn(__fadd_rn(patch.light[0], patch.light[1]), patch.light[2]);
        brightness = __fdiv_rn(brightness, 3.0f);
        if (config.family ? !(brightness > 0) || (patch.has_scale && patch.scale <= 0)
                          : !(brightness >= config.threshold))
            return;
        result.active = 1;
        light.style = patch.style;
        for (unsigned c = 0; c < 3; ++c) {
            light.origin[c] = patch.origin[c];
            light.normal[c] = patch.normal[c];
        }
        light.leaf = native_light_leaf(nodes, config, light.origin, errors);
        if (config.family) {
            light.topatch = !patch.emitmode || config.fastmode;
            light.patch = i;
            light.area = patch.area;
            light.range = patch.range;
            light.gap = patch.has_gap ? patch.gap : config.gap;
            if (patch.has_cone)
                light.stopdot = patch.cone >= 90 ? 0 : qrad_angle_cos(patch.cone);
            if (patch.has_cone2)
                light.stopdot2 = patch.cone2 >= 90 ? 0 : qrad_angle_cos(patch.cone2);
            if (light.stopdot2 > light.stopdot)
                light.stopdot2 = light.stopdot;
        }
        for (unsigned c = 0; c < 3; ++c) {
            float value = patch.light[c];
            if (config.family && patch.has_scale)
                value = __fmul_rn(value, patch.scale);
            value = __fmul_rn(value, patch.area);
            if (config.family) {
                value = __fmul_rn(value, patch.exposure);
                value = __double2float_rn(__dmul_rn((double)value, 1.0 / 3.14159265358979323846));
                value = __fmul_rn(value, patch.reflectivity[c]);
            } else
                value = __fmul_rn(value, .1f);
            light.intensity[c] = value;
        }
        output[i * 2] = result;
        if (config.family ? patch.two_sided != 0
                          : config.softlight[0] || config.softlight[1] || config.softlight[2]) {
            for (unsigned c = 0; c < 3; ++c) {
                float distance = config.family ? -2.0f : config.softlight_distance;
                light.origin[c] = __fadd_rn(light.origin[c], __fmul_rn(distance, light.normal[c]));
                light.normal[c] =
                    config.family ? __fsub_rn(0.0f, light.normal[c]) : __fmul_rn(light.normal[c], -1.0f);
                if (!config.family)
                    light.intensity[c] = __fmul_rn(light.intensity[c], config.softlight[c]);
            }
            if (config.family)
                light.leaf = native_light_leaf(nodes, config, light.origin, errors);
            else
                light.style = 0; // Legacy soft lights are linked using the unshifted origin and style zero.
            output[i * 2 + 1] = result;
        }
        return;
    }
    unsigned at = config.patches * 2 + i - config.patches;
    const auto &entity = entities[i - config.patches];
    output[at] = result;
    if (config.family && entity.skip)
        return;
    result.active = 1;
    for (unsigned c = 0; c < 3; ++c)
        light.origin[c] = entity.origin[c];
    light.leaf = native_light_leaf(nodes, config, light.origin, errors);
    light.style = entity.style < 0 ? (unsigned)(-(long long)entity.style) : (unsigned)entity.style;
    if (config.family) {
        light.style &= 255;
        if (light.style >= 64) {
            atomicOr(errors, 2u);
            return;
        }
        light.topatch = entity.fast == 1 || config.fastmode;
    }
    if (!native_parse_light(entity.light, entity.arguments, light.intensity)) {
        output[at] = result;
        return;
    }
    light.fade = entity.fade == 0 ? config.fade : entity.fade;
    if (!config.family) {
        light.falloff = (unsigned char)entity.falloff;
        if (!light.falloff)
            light.falloff = (unsigned char)config.falloff;
    }
    float average =
        __fdiv_rn(__fadd_rn(__fadd_rn(light.intensity[0], light.intensity[1]), light.intensity[2]), 3.0f);
    if (entity.spot) {
        if (!config.family && !average)
            light.intensity[0] = light.intensity[1] = light.intensity[2] = 500;
        light.type = 2;
        float cone = entity.cone == 0 ? 10 : entity.cone;
        float cone2 = entity.cone2 == 0 ? cone : entity.cone2;
        if (cone2 < cone)
            cone2 = cone;
        light.stopdot = qrad_angle_cos(cone);
        light.stopdot2 = qrad_angle_cos(cone2);
        if (entity.target_mode == 2) {
            for (unsigned c = 0; c < 3; ++c)
                light.normal[c] = __fsub_rn(entity.target[c], light.origin[c]);
            native_normalize(light.normal);
        } else if (!entity.target_mode || config.family) {
            float yaw = entity.angle;
            if (yaw == -1)
                light.normal[2] = 1;
            else if (yaw == -2)
                light.normal[2] = -1;
            else {
                if (!yaw)
                    yaw = entity.angles[1];
                light.normal[0] = qrad_angle_cos(yaw);
                light.normal[1] = qrad_angle_sin(yaw);
            }
            float pitch = entity.pitch == 0 ? entity.angles[0] : entity.pitch;
            light.normal[2] = qrad_angle_sin(pitch);
            light.normal[0] = __fmul_rn(light.normal[0], qrad_angle_cos(pitch));
            light.normal[1] = __fmul_rn(light.normal[1], qrad_angle_cos(pitch));
        }
        if (entity.sky) {
            if (!native_parse_light(entity.diffuse, entity.diffuse_arguments, light.diffuse))
                for (unsigned c = 0; c < 3; ++c)
                    light.diffuse[c] = light.intensity[c];
            if (config.family &&
                !native_parse_light(entity.diffuse2, entity.diffuse2_arguments, light.diffuse2))
                for (unsigned c = 0; c < 3; ++c)
                    light.diffuse2[c] = light.diffuse[c];
            light.type = 3;
            light.stopdot2 = entity.sky_key;
            if (config.family) {
                result.spread = config.allow_spread ? entity.spread : 0;
                if (result.spread < 0 || result.spread > 180) {
                    atomicOr(errors, 4u);
                    return;
                }
                if (result.spread > 0) {
                    float angle = result.spread < 15 ? 15 : result.spread;
                    result.testdot =
                        __double2float_rn(cos(__dmul_rn((double)angle, 3.14159265358979323846 / 180.0)));
                    for (unsigned s = 0; s < config.sky_count; ++s) {
                        float dot = direct_dot(light.normal, sky_normals + s * 3);
                        if ((double)dot >= __dadd_rn((double)result.testdot, -.00001)) {
                            float difference = __fsub_rn(dot, result.testdot);
                            float weight = __fmul_rn(difference > 0 ? difference : 0, sky_weights[s]);
                            result.total_weight = __fadd_rn(result.total_weight, weight);
                            ++light.sun_count;
                        }
                    }
                    if (light.sun_count <= 10 || result.total_weight <= .00001) {
                        atomicOr(errors, 8u);
                        return;
                    }
                } else
                    light.sun_count = 1;
            }
        }
    } else {
        if (!config.family && !average)
            light.intensity[0] = light.intensity[1] = light.intensity[2] = 300;
        light.type = 1;
    }
    if (light.type != 3) {
        float peak = native_peak(light.intensity), factor = __fdiv_rn(__fmul_rn(peak, peak), 10.0f);
        for (unsigned c = 0; c < 3; ++c)
            light.intensity[c] = __fmul_rn(light.intensity[c], factor);
    }
    output[at] = result;
}
extern "C" __global__ void prefix_native_lights(LMNativeLightResult *lights,
                                                const LMNativeLightEntity *entities,
                                                LMNativeLightConfig config, float *coring, unsigned *total,
                                                unsigned *errors) {
    if (blockIdx.x || threadIdx.x)
        return;
    unsigned count = 0;
    for (unsigned i = 0; i < config.patches * 2 + config.entities; ++i) {
        auto &light = lights[i].light;
        light.sun_first = count;
        if (light.sun_count > (1u << 24) - count) {
            atomicOr(errors, 16u);
            return;
        }
        count += light.sun_count;
    }
    *total = count;
    for (unsigned s = 0; s < 64; ++s)
        coring[s] = config.coring[s];
    if (config.family)
        for (unsigned i = 0; i < config.entities; ++i) {
            const auto &entity = entities[i];
            unsigned style =
                (entity.style < 0 ? (unsigned)(-(long long)entity.style) : (unsigned)entity.style) & 255;
            if (style && style < 64 && entity.has_coring)
                coring[style] = entity.coring;
        }
}
extern "C" __global__ void finish_native_sun_normals(const LMNativeLightResult *lights,
                                                     const float *sky_normals, const float *sky_weights,
                                                     LMNativeLightConfig config, float *normals,
                                                     float *weights, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.entities)
        return;
    const auto &result = lights[config.patches * 2 + i];
    const auto &light = result.light;
    if (!light.sun_count)
        return;
    if (!result.spread) {
        for (unsigned c = 0; c < 3; ++c)
            normals[light.sun_first * 3 + c] = light.normal[c];
        weights[light.sun_first] = 1;
        return;
    }
    unsigned count = 0;
    for (unsigned s = 0; s < config.sky_count; ++s) {
        const float *normal = sky_normals + s * 3;
        float dot = direct_dot(light.normal, normal);
        if ((double)dot < __dadd_rn((double)result.testdot, -.00001))
            continue;
        if (count >= light.sun_count) {
            atomicOr(errors, 32u);
            return;
        }
        unsigned at = light.sun_first + count++;
        float difference = __fsub_rn(dot, result.testdot);
        weights[at] =
            __fdiv_rn(__fmul_rn(difference > 0 ? difference : 0, sky_weights[s]), result.total_weight);
        float *out = normals + at * 3;
        for (unsigned c = 0; c < 3; ++c)
            out[c] = normal[c];
        if (result.spread < 15) {
            float reciprocal = __fdiv_rn(1.0f, dot);
            for (unsigned c = 0; c < 3; ++c) {
                float tangent = __fsub_rn(__fmul_rn(normal[c], reciprocal), light.normal[c]);
                out[c] = __double2float_rn(
                    __dadd_rn((double)light.normal[c],
                              __dmul_rn(__ddiv_rn((double)result.spread, 15.0), (double)tangent)));
            }
            native_normalize(out);
        }
    }
    if (count != light.sun_count)
        atomicOr(errors, 32u);
}
