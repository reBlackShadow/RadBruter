extern "C" __global__ void initialize_fitting_solver(LMFitSolveConfig config, LMFitSolveState *state,
    double *x, const double *lo, const double *hi) {
    if (!blockIdx.x && !threadIdx.x) rb_fit_solver::initialize(config, *state, x, lo, hi);
}
extern "C" __global__ void advance_fitting_solver(LMFitSolveConfig config, LMFitSolveState *state,
    double *x, const double *lo, const double *hi, const double *objective,
    double *vectors, double *corrections, double *coefficients) {
    if (!blockIdx.x && !threadIdx.x)
        rb_fit_solver::advance(config, *state, x, lo, hi, objective, vectors, corrections, coefficients);
}
