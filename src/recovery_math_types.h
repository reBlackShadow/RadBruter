#ifndef RB_RECOVERY_MATH_TYPES_H
#define RB_RECOVERY_MATH_TYPES_H

enum LMRecoveryOperation {
    LM_RECOVERY_DIFFERENCE, LM_RECOVERY_SCALE, LM_RECOVERY_MATCH,
    LM_RECOVERY_QUALITY, LM_RECOVERY_RECIPES, LM_RECOVERY_PLATEAU,
    LM_RECOVERY_ENCODER, LM_RECOVERY_RESIDUAL, LM_RECOVERY_UPDATE,
    LM_RECOVERY_CONSENSUS
};
typedef struct LMRecoveryMathConfig {
    unsigned int operation, rows, columns, channel;
    unsigned int flags, reserved[3];
    double positive[3], negative[3];
} LMRecoveryMathConfig;

enum LMRecoveryConsensusOperation {
    LM_CONSENSUS_PLATEAU, LM_CONSENSUS_UPDATE, LM_CONSENSUS_READ, LM_CONSENSUS_CLOSE
};
typedef struct LMRecoveryConsensusCommand {
    unsigned int operation, column, channel, reserved;
    double lo, hi, step;
} LMRecoveryConsensusCommand;
typedef struct LMRecoveryEncoding {
    double scale[3], gamma[3], preclip, postclip, minimum, rounding;
} LMRecoveryEncoding;
typedef struct LMRecoveryEncoder {
    double scale[3], cut[3][257], cap;
    unsigned int minimum, supported;
} LMRecoveryEncoder;
typedef struct LMRecoveryScore {
    unsigned long long exact, absolute;
} LMRecoveryScore;
typedef struct LMRecoveryQuality {
    double mae, capped, rmse, exact, within2, train_mae, train_capped;
    double heldout_mae, style0_exact, style0_mae, max_increase;
    unsigned long long style0_count, style0_exact_count, style0_absolute;
} LMRecoveryQuality;
typedef struct LMRecoveryTotals {
    unsigned long long value[15];
} LMRecoveryTotals;
typedef struct LMRecoveryEvent {
    double point;
    int change;
    unsigned int order;
} LMRecoveryEvent;
typedef struct LMRecoveryPlateau {
    double lo, hi;
    int support, current, votes, limited;
} LMRecoveryPlateau;

#endif
