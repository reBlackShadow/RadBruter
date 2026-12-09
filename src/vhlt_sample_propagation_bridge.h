#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
static_assert(LightOutside == 0 && LightShifted == 1 && LightShiftedInside == 2 && LightNormal == 3);
static std::vector<LMVhltSurfaceSample> lm_vhlt_prepare_sample_propagation(lightinfo_t *light, const light_flag_t *flags) {
    if (!lm_native_cuda_active()) return {};
    std::vector<LMVhltSurfaceSample> samples(light->numsurfpt);
    for (unsigned i = 0; i < samples.size(); ++i) {
        memcpy(samples[i].point, light->surfpt[i], sizeof(vec3_t)); memcpy(samples[i].position, light->surfpt_position[i], sizeof(vec3_t));
        samples[i].surface = unsigned(light->surfpt_surface[i]); samples[i].flag = unsigned(flags[i]);
    }
    lm_native_vhlt_propagate_samples(unsigned(light->texsize[0] + 1), unsigned(light->texsize[1] + 1), samples);
    return samples;
}
static void lm_vhlt_accept_sample_propagation(lightinfo_t *light, light_flag_t *flags,
    const std::vector<LMVhltSurfaceSample> &samples, bool audit) {
    if (samples.empty()) return;
    memset(light->surfpt_lightoutside, 1, sizeof light->surfpt_lightoutside);
    for (unsigned i = 0; i < samples.size(); ++i) {
        const auto &sample = samples[i];
        if (audit && (sample.flag != unsigned(flags[i]) || sample.surface != unsigned(light->surfpt_surface[i]) ||
            memcmp(sample.point, light->surfpt[i], sizeof(vec3_t)) || memcmp(sample.position, light->surfpt_position[i], sizeof(vec3_t))))
            throw std::runtime_error("VHLT CUDA valid-sample propagation differs from the original loop");
        flags[i] = light_flag_t(sample.flag); light->surfpt_surface[i] = int(sample.surface); light->surfpt_lightoutside[i] = sample.flag == LightOutside;
        memcpy(light->surfpt[i], sample.point, sizeof(vec3_t)); memcpy(light->surfpt_position[i], sample.position, sizeof(vec3_t));
    }
}
