extern "C" __global__ void convert_qrad_texlights(const LMZhltTexlightInput *input,
                                                  unsigned count, float *output) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const auto &value = input[row];
    for (unsigned c = 0; c < 3; ++c) {
        float result = value.value[value.arguments == 1 ? 0 : c];
        if (value.arguments == 4)
            result = __double2float_rn(__dmul_rn((double)result, __ddiv_rn((double)value.value[3], 255.0)));
        output[row * 3 + c] = result;
    }
}
