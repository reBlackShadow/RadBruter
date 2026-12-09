// Native Windows float power, including its approximation and intermediate
// rounding. Lighting uses nonnegative finite bases; unusual domains retain the
// libdevice handling. Mode 0 uses separate operations, mode 1 the CRT FMA path.
__device__ unsigned native_math_fma = 1;
extern "C" __global__ void set_native_math_mode(unsigned mode) {
    if (!blockIdx.x && !threadIdx.x) native_math_fma = mode;
}
__device__ double native_powf_bits(unsigned long long bits) { return __longlong_as_double((long long)bits); }
__device__ float native_windows_powf(float x, float y, unsigned mode) {
    if (!y || x == 1.f) return 1.f;
    if (y == 1.f) return x;
    if (x == 0.f) return powf(x, y);
    if (!(x > 0.f) || !isfinite(x) || !isfinite(y)) return powf(x, y);
    double logarithm, delta = __dsub_rn((double)x, 1.0);
    bool near_one = fabs(delta) < .0625;
    if (near_one) {
        double quotient = __ddiv_rn(delta, __dadd_rn(delta, 2.0));
        double twice = __dadd_rn(quotient, quotient), square = __dmul_rn(twice, twice);
        double correction = __dmul_rn(quotient, delta);
        double first = __dadd_rn(__dmul_rn(square, native_powf_bits(0x3f89999999bac6d4ull)), native_powf_bits(0x3fb55555555554e6ull));
        double second = __dadd_rn(__dmul_rn(square, native_powf_bits(0x3f3c8034c85dfff0ull)), native_powf_bits(0x3f62492307f1519full));
        double cube = __dmul_rn(twice, square), seventh = __dmul_rn(__dmul_rn(square, square), cube);
        double terms = __dadd_rn(__dmul_rn(cube, first), __dmul_rn(seventh, second));
        logarithm = __dadd_rn(delta, __dsub_rn(terms, correction));
    } else {
        unsigned long long bits = (unsigned long long)__double_as_longlong((double)x);
        unsigned long long fraction = bits & 0x000fffffffffffffull;
        unsigned index = unsigned(fraction >> 44) + unsigned((fraction >> 43) & 1);
        double normalized = native_powf_bits(fraction | 0x3fe0000000000000ull);
        double center = native_powf_bits((unsigned long long)(index | 0x3fe00u) << 44);
        double reciprocal = __ddiv_rn(1.0, center);
        double r = __dmul_rn(__dsub_rn(center, normalized), reciprocal), reduced;
        const double third = native_powf_bits(0x3fd5555555555555ull);
        if (mode) {
            double polynomial = __fma_rn(third, r, .5);
            polynomial = __fma_rn(polynomial, r, 1.0); reduced = __dmul_rn(r, polynomial);
        } else {
            double polynomial = __dadd_rn(__dmul_rn(third, r), .5);
            reduced = __dadd_rn(__dmul_rn(__dmul_rn(r, r), polynomial), r);
        }
        int exponent = int(bits >> 52) - 1023;
        double e = __dmul_rn((double)exponent, native_powf_bits(0x3fe62e42fefa39efull));
        logarithm = __dsub_rn(__dadd_rn(e, native_powf_log_table[index]), reduced);
    }
    double value = __dmul_rn((double)y, logarithm);
    if (value > native_powf_bits(0x40562e4300000000ull)) return __int_as_float(0x7f800000);
    if (value <= native_powf_bits(0xc059d1da00000000ull)) return 0.f;
    int n = __double2int_rn(__dmul_rn(value, native_powf_bits(0x40571547652b82feull)));
    const double step = native_powf_bits(0x3f862e42fefa39efull), sixth = native_powf_bits(0x3fc5555555555555ull);
    // The CRT's near-one FMA path joins its separately rounded exp path.
    bool fused = mode && !near_one; double remainder, exponential;
    if (fused) {
        remainder = __fma_rn(-(double)n, step, value);
        double polynomial = __fma_rn(sixth, remainder, .5);
        polynomial = __fma_rn(polynomial, remainder, 1.0);
        exponential = __dmul_rn(remainder, polynomial);
    } else {
        remainder = __dsub_rn(value, __dmul_rn((double)n, step));
        double polynomial = __dadd_rn(__dmul_rn(sixth, remainder), .5);
        exponential = __dadd_rn(__dmul_rn(__dmul_rn(remainder, remainder), polynomial), remainder);
    }
    double scale = native_powf_exp_table[unsigned(n) & 63];
    double result = fused ? __fma_rn(exponential, scale, scale) : __dadd_rn(__dmul_rn(exponential, scale), scale);
    unsigned long long result_bits = (unsigned long long)__double_as_longlong(result);
    result_bits += (unsigned long long)(long long)(n >> 6) << 52;
    return __double2float_rn(native_powf_bits(result_bits));
}
__device__ float native_float_pow(float x, float y) {
#ifdef LM_WINDOWS_ARITHMETIC
    return native_windows_powf(x, y, native_math_fma);
#else
    return __double2float_rn(pow((double)x, (double)y));
#endif
}
