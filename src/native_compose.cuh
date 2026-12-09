// VHLT's back contribution rounds to float before entering the double front
// expression. Additive patch light rounds only after adding the existing total.
extern "C" __global__ void compose_native_samples(const LMNativeComposeJob *jobs,
    const float *front, const float *back, const float *initial, float *result) {
    const auto &job = jobs[blockIdx.x];
    for (unsigned component = threadIdx.x; component < job.styles * 3; component += blockDim.x) {
        unsigned channel = component % 3, slot = component / 3, index = job.first + component;
        float value = front[index];
        if (job.has_back) {
            float rear = __fmul_rn(job.translucent[channel], back[index]);
            double forward = __dmul_rn(__dadd_rn(1.0, -(double)job.translucent[channel]), (double)value);
            double combined = __dadd_rn(forward, (double)rear);
            if (job.additive) combined = __dadd_rn((double)initial[index], combined);
            value = __double2float_rn(combined);
        } else if (job.additive) value = __fadd_rn(initial[index], value);
        if (job.drawnudge) {
            value = 0;
            if (slot == job.zero_slot) {
                if (job.wallflags & 2u) value = channel ? 0.f : 200.f;
                else if (job.wallflags & 1u) value = 100.f;
            }
        }
        result[index] = value;
    }
}
