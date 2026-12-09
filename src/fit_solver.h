#ifndef RB_FIT_SOLVER_H
#define RB_FIT_SOLVER_H
#ifndef __CUDACC__
#include "fit_solver_types.h"
#include <cmath>
#include <limits>
#define RB_FIT_DEVICE inline
#else
#define RB_FIT_DEVICE __device__
#endif

namespace rb_fit_solver {
RB_FIT_DEVICE double add(double a, double b) {
#ifdef __CUDACC__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
RB_FIT_DEVICE double sub(double a, double b) {
#ifdef __CUDACC__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
RB_FIT_DEVICE double mul(double a, double b) {
#ifdef __CUDACC__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
RB_FIT_DEVICE double div(double a, double b) {
#ifdef __CUDACC__
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
RB_FIT_DEVICE double root(double a) {
#ifdef __CUDACC__
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
RB_FIT_DEVICE bool finite(double a) {
#ifdef __CUDACC__
    return isfinite(a);
#else
    return std::isfinite(a);
#endif
}
RB_FIT_DEVICE double absolute(double a) { return a < 0 ? -a : a; }
RB_FIT_DEVICE double minimum(double a, double b) { return a < b ? a : b; }
RB_FIT_DEVICE double maximum(double a, double b) { return a > b ? a : b; }
RB_FIT_DEVICE double dot(const double *a, const double *b, unsigned n) {
    double result = 0;
    for (unsigned i = 0; i < n; ++i) result = add(result, mul(a[i], b[i]));
    return result;
}
RB_FIT_DEVICE void finish(LMFitSolveState &state, double *x, const double *best, unsigned n, unsigned status) {
    state.status = status;
    if (state.best_valid) for (unsigned i = 0; i < n; ++i) x[i] = best[i];
    state.loss = state.best_loss;
}
RB_FIT_DEVICE bool initialize(LMFitSolveConfig config, LMFitSolveState &state,
                              double *x, const double *lo, const double *hi) {
    state = {};
    state.best_loss = 1.7976931348623157e308;
    if (!config.dimensions || !config.history || config.history > 30 || !config.iterations ||
        !config.line_searches || config.line_searches > 1000 || !finite(config.epsilon) || config.epsilon < 0 ||
        !finite(config.epsilon_relative) || config.epsilon_relative < 0 || !finite(config.delta) || config.delta < 0 ||
        !finite(config.minimum_step) || config.minimum_step <= 0 || !finite(config.maximum_step) ||
        config.maximum_step < config.minimum_step || !finite(config.armijo) || config.armijo <= 0 ||
        !finite(config.wolfe) || config.wolfe <= config.armijo || config.wolfe >= 1) {
        state.status = 6; return false;
    }
    for (unsigned i = 0; i < config.dimensions; ++i) {
        if (!finite(x[i]) || lo[i] != lo[i] || hi[i] != hi[i] || lo[i] > hi[i]) {
            state.status = 6; return false;
        }
        x[i] = minimum(hi[i], maximum(lo[i], x[i]));
        if (!finite(x[i])) { state.status = 6; return false; }
    }
    return true;
}

// A bounded, projected L-BFGS iteration. The device owns all vector, curvature,
// line-search and convergence arithmetic. The host only dispatches objective
// evaluations and transports progress/final values. Corrections retain their
// ordered products and separate rounding; no atomic floating-point reductions.
RB_FIT_DEVICE void advance(LMFitSolveConfig config, LMFitSolveState &state, double *x,
    const double *lo, const double *hi, const double *objective, double *vectors,
    double *corrections, double *coefficients) {
    if (state.status) return;
    const unsigned n = config.dimensions, m = config.history;
    double *previous = vectors, *old_gradient = previous + n, *direction = old_gradient + n;
    double *work = direction + n, *best = work + n;
    double *s = corrections, *y = s + (unsigned long long)m * n;
    double *rho = coefficients, *alpha = rho + m;
    const double loss = objective[0], *gradient = objective + 1;
    ++state.evaluations;
    if (!finite(loss)) { finish(state, x, best, n, 6); return; }
    for (unsigned i = 0; i < n; ++i)
        if (!finite(gradient[i]) || !finite(x[i]) || x[i] < lo[i] || x[i] > hi[i]) {
            finish(state, x, best, n, 6); return;
        }
    if (!state.best_valid || loss < state.best_loss) {
        state.best_valid = 1; state.best_loss = loss;
        for (unsigned i = 0; i < n; ++i) best[i] = x[i];
    }
    bool accepted = state.phase == 0;
    if (!accepted) {
        ++state.searches;
        const double slope = dot(gradient, direction, n);
        const double sufficient = add(state.previous_loss, mul(mul(config.armijo, state.step), state.slope));
        accepted = loss <= sufficient && (absolute(slope) <= -mul(config.wolfe, state.slope) ||
                                         (state.step == state.maximum_step && slope < 0));
        if (!accepted) {
            if (state.searches >= config.line_searches) { finish(state, x, best, n, 3); return; }
            if (loss > sufficient || slope >= 0) state.bracket_high = state.step;
            else { state.bracket_low = state.step; state.low_loss = loss; state.low_slope = slope; }
            double step = state.bracket_high > 0 ?
                mul(.5, add(state.bracket_low, state.bracket_high)) : minimum(mul(2, state.step), state.maximum_step);
            if (step < config.minimum_step || step == state.step) {
                finish(state, x, best, n, state.bracket_high > 0 ? 4 : 5); return;
            }
            state.step = step;
            for (unsigned i = 0; i < n; ++i)
                x[i] = minimum(hi[i], maximum(lo[i], add(previous[i], mul(step, direction[i]))));
            return;
        }
        ++state.iteration;
    }
    double projected = 0;
    for (unsigned i = 0; i < n; ++i)
        projected = maximum(projected, absolute(sub(minimum(hi[i], maximum(lo[i], sub(x[i], gradient[i]))), x[i])));
    state.projected_gradient = projected;
    if (projected <= config.epsilon || projected <= mul(config.epsilon_relative, root(dot(x, x, n)))) {
        finish(state, x, best, n, 1); return;
    }
    if (state.phase && absolute(sub(state.previous_loss, loss)) <=
        mul(config.delta, maximum(1, maximum(absolute(state.previous_loss), absolute(loss))))) {
        finish(state, x, best, n, 1); return;
    }
    if (state.iteration >= config.iterations) { finish(state, x, best, n, 2); return; }
    if (state.phase) {
        const unsigned slot = state.head;
        double sy = 0, yy = 0;
        for (unsigned i = 0; i < n; ++i) {
            const double a = sub(x[i], previous[i]), b = sub(gradient[i], old_gradient[i]);
            sy = add(sy, mul(a, b)); yy = add(yy, mul(b, b));
        }
        if (finite(sy) && finite(yy) && sy > mul(2.2204460492503131e-16, yy)) {
            for (unsigned i = 0; i < n; ++i) {
                s[(unsigned long long)slot * n + i] = sub(x[i], previous[i]);
                y[(unsigned long long)slot * n + i] = sub(gradient[i], old_gradient[i]);
            }
            rho[slot] = div(1, sy);
            state.head = (slot + 1) % m; if (state.used < m) ++state.used;
        }
    }
    for (unsigned i = 0; i < n; ++i) work[i] = gradient[i];
    for (unsigned j = 0; j < state.used; ++j) {
        const unsigned slot = (state.head + m - 1 - j) % m;
        const double *a = s + (unsigned long long)slot * n, *b = y + (unsigned long long)slot * n;
        alpha[slot] = mul(rho[slot], dot(a, work, n));
        for (unsigned i = 0; i < n; ++i) work[i] = sub(work[i], mul(alpha[slot], b[i]));
    }
    double scaling = 1;
    if (state.used) {
        const unsigned slot = (state.head + m - 1) % m;
        const double *a = s + (unsigned long long)slot * n, *b = y + (unsigned long long)slot * n;
        scaling = div(dot(a, b, n), dot(b, b, n));
    }
    for (unsigned i = 0; i < n; ++i) work[i] = mul(work[i], scaling);
    for (unsigned j = state.used; j-- > 0;) {
        const unsigned slot = (state.head + m - 1 - j) % m;
        const double *a = s + (unsigned long long)slot * n, *b = y + (unsigned long long)slot * n;
        const double coefficient = sub(alpha[slot], mul(rho[slot], dot(b, work, n)));
        for (unsigned i = 0; i < n; ++i) work[i] = add(work[i], mul(coefficient, a[i]));
    }
    for (unsigned i = 0; i < n; ++i) {
        direction[i] = -work[i];
        if ((x[i] <= lo[i] && direction[i] < 0) || (x[i] >= hi[i] && direction[i] > 0)) direction[i] = 0;
    }
    double slope = dot(gradient, direction, n);
    if (!finite(slope) || slope >= 0) {
        state.used = state.head = 0;
        for (unsigned i = 0; i < n; ++i)
            direction[i] = sub(minimum(hi[i], maximum(lo[i], sub(x[i], gradient[i]))), x[i]);
        slope = dot(gradient, direction, n);
    }
    if (slope >= 0 || !finite(slope)) { finish(state, x, best, n, 3); return; }
    if (!state.phase) {
        const double length = root(dot(direction, direction, n));
        for (unsigned i = 0; i < n; ++i) direction[i] = div(direction[i], length);
        slope = dot(gradient, direction, n);
    }
    double maximum_step = config.maximum_step;
    for (unsigned i = 0; i < n; ++i) {
        if (direction[i] > 0) maximum_step = minimum(maximum_step, div(sub(hi[i], x[i]), direction[i]));
        else if (direction[i] < 0) maximum_step = minimum(maximum_step, div(sub(lo[i], x[i]), direction[i]));
    }
    if (maximum_step < config.minimum_step) { finish(state, x, best, n, 4); return; }
    state.previous_loss = loss; state.slope = slope; state.maximum_step = maximum_step;
    state.step = minimum(1, maximum_step); state.searches = 0;
    state.bracket_low = state.bracket_high = 0; state.low_loss = loss; state.low_slope = slope;
    for (unsigned i = 0; i < n; ++i) {
        previous[i] = x[i]; old_gradient[i] = gradient[i];
        x[i] = minimum(hi[i], maximum(lo[i], add(x[i], mul(state.step, direction[i]))));
    }
    state.phase = 1;
}
} // namespace rb_fit_solver
#undef RB_FIT_DEVICE
#endif
