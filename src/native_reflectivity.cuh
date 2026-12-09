extern "C" __global__ void prepare_native_reflectivity(const LMNativeReflectTexture *textures,
                                                       LMNativeReflectConfig config, float *palettes) {
    unsigned texture = blockIdx.x, color = threadIdx.x;
    if (texture >= config.textures || color >= 256)
        return;
    const auto &input = textures[texture];
    for (unsigned c = 0; c < 3; ++c) {
        float value = 0;
        if (!input.masked || color != 255) {
            value = __double2float_rn(__dmul_rn((double)input.palette[color][c], 1.0 / 255.0));
            value = native_float_pow(value, config.gamma);
            value = __fmul_rn(value, config.scale);
        }
        palettes[(size_t(texture) * 256 + color) * 3 + c] = value;
    }
}
extern "C" __global__ void sum_native_reflectivity(const LMNativeReflectTexture *textures,
                                                   const unsigned char *pixels, const float *palettes,
                                                   LMNativeReflectConfig config, float *reflectivity) {
    unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= config.textures * 3)
        return;
    unsigned texture = task / 3, channel = task % 3;
    const auto &input = textures[texture];
    const float *palette = palettes + size_t(texture) * 768 + channel;
    float total = 0;
    // Preserve the source's float addition order, including transparent pixels.
    for (unsigned p = 0; p < input.count; ++p)
        total = __fadd_rn(total, palette[pixels[input.first + p] * 3]);
    reflectivity[task] = __double2float_rn(__dmul_rn((double)total, __ddiv_rn(1.0, (double)input.count)));
}
