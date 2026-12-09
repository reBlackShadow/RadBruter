#ifndef RB_FIT_SOLVER_TYPES_H
#define RB_FIT_SOLVER_TYPES_H
typedef struct LMFitSolveConfig {
    unsigned int dimensions, history, iterations, line_searches;
    double epsilon, epsilon_relative, delta, minimum_step, maximum_step;
    double armijo, wolfe;
} LMFitSolveConfig;
typedef struct LMFitSolveState {
    unsigned int phase, status, iteration, evaluations, searches, used, head;
    unsigned int best_valid;
    double best_loss, previous_loss, slope, step, maximum_step;
    double bracket_low, bracket_high, low_loss, low_slope;
    double loss, projected_gradient;
} LMFitSolveState;
// status: 0 running, 1 converged, 2 iteration limit, 3 line-search stall,
// 4 minimum-step stall, 5 maximum-step stall, 6 invalid numerical input.
#endif
