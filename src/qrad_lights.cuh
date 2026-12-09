__device__ float qrad_angle_sin(float angle) {
    return __double2float_rn(sin(__dmul_rn((double)__fdiv_rn(angle, 180.0f), 3.14159265358979323846)));
}
__device__ float qrad_angle_cos(float angle) {
    return __double2float_rn(cos(__dmul_rn((double)__fdiv_rn(angle, 180.0f), 3.14159265358979323846)));
}
extern "C" __global__ void create_qrad_lights(const LMTraceNode *nodes, const LMQradLightPatch *patches,
    const LMQradLightEntity *entities, LMQradLightConfig config, LMQradDirectLight *lights,
    unsigned char *active, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= config.patches + config.entities) return;
    LMQradDirectLight light{};
    active[i] = 0;
    if (i < config.patches) {
        const auto &patch = patches[i];
        float average = __fdiv_rn(__fadd_rn(__fadd_rn(patch.light[0], patch.light[1]), patch.light[2]), 3.0f);
        if (average < config.threshold) { lights[i] = light; return; }
        for (unsigned c = 0; c < 3; ++c) {
            light.origin[c] = patch.origin[c]; light.normal[c] = patch.normal[c];
            light.intensity[c] = __fmul_rn(__fmul_rn(patch.light[c], patch.area), .1f);
        }
    } else {
        const auto &entity = entities[i - config.patches];
        for (unsigned c = 0; c < 3; ++c) light.origin[c] = entity.origin[c];
        light.style = entity.style; light.intensity[0] = entity.light[0];
        if (entity.arguments == 1) light.intensity[1] = light.intensity[2] = entity.light[0];
        else if (entity.arguments == 3 || entity.arguments == 4) {
            light.intensity[1] = entity.light[1]; light.intensity[2] = entity.light[2];
            if (entity.arguments == 4)
                for (unsigned c = 0; c < 3; ++c) light.intensity[c] = __fmul_rn(__fdiv_rn(light.intensity[c], 255.0f), entity.light[3]);
        }
        if (entity.arguments == 1 || entity.arguments == 3 || entity.arguments == 4) {
            float average = __fdiv_rn(__fadd_rn(__fadd_rn(light.intensity[0], light.intensity[1]), light.intensity[2]), 3.0f);
            if (entity.spot) {
                if (!average) light.intensity[0] = light.intensity[1] = light.intensity[2] = 500;
                light.type = 2;
                float cone = entity.cone == 0 ? 10 : entity.cone;
                float cone2 = entity.cone2 == 0 ? cone : entity.cone2;
                if (cone2 < cone) cone2 = cone;
                light.stopdot2 = qrad_angle_cos(cone2); light.stopdot = qrad_angle_cos(cone);
                if (entity.target_mode) {
                    if (entity.target_mode == 2) {
                        for (unsigned c = 0; c < 3; ++c) light.normal[c] = __fsub_rn(entity.target[c], light.origin[c]);
                        qrad_normalize(light.normal);
                    }
                } else {
                    float yaw = entity.angle;
                    if (yaw == -1) light.normal[2] = 1;
                    else if (yaw == -2) light.normal[2] = -1;
                    else {
                        if (!yaw) yaw = entity.angles[1];
                        light.normal[0] = qrad_angle_cos(yaw); light.normal[1] = qrad_angle_sin(yaw);
                    }
                    float pitch = entity.pitch == 0 ? entity.angles[0] : entity.pitch;
                    light.normal[2] = qrad_angle_sin(pitch);
                    light.normal[0] = __fmul_rn(light.normal[0], qrad_angle_cos(pitch));
                    light.normal[1] = __fmul_rn(light.normal[1], qrad_angle_cos(pitch));
                }
                if (entity.sky) { light.type = 3; light.stopdot2 = entity.sky_key; }
            } else {
                if (!average) light.intensity[0] = light.intensity[1] = light.intensity[2] = 300;
                light.type = 1;
            }
            if (light.type != 3) {
                float peak = native_peak(light.intensity);
                float factor = __fdiv_rn(__fmul_rn(peak, peak), 10.0f);
                for (unsigned c = 0; c < 3; ++c) light.intensity[c] = __fmul_rn(light.intensity[c], factor);
            }
        }
    }
    light.leaf = qrad_sample_leaf(nodes, config.nodes, light.origin, errors);
    if (light.leaf < 0 || (unsigned)light.leaf >= config.leaves) { atomicOr(errors, 2u); return; }
    lights[i] = light; active[i] = 1;
}
