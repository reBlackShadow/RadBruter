#ifndef RB_FIT_NNLS_TYPES_H
#define RB_FIT_NNLS_TYPES_H
typedef struct LMFitNnlsConfig {
    unsigned int rows, columns, passes, reserved;
    unsigned int prepare, native, exclude_floor, channel;
    double ceiling, scale, gamma, rounding;
} LMFitNnlsConfig;
typedef struct LMFitNnlsRow {
    double target[3], baseline, floor;
    unsigned int eligible, reserved;
} LMFitNnlsRow;
#endif
