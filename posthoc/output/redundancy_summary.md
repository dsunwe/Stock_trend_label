# Redundancy analyses: results

## Null simulation (BA, percentage points)

| variant | model | quantity | reps | observed_pp | null_mean_pp | null_q025_pp | null_q975_pp | mc_p | holm_p__BA pooled (primary) | excess_pp | excess_low_pp | excess_high_pp | share_reproduced | null_M0_level | observed_M0_level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clustered | LR | BA_dev_pooled | 200 | -1.047 | -1.2136 | -1.7275 | -0.6866 | 0.5622 | 1.0 | 0.1666 | -0.3604 | 0.6805 | 1.1591 | 0.7031 | 0.7002 |
| clustered | LR | BA_dev_fold_averaged | 200 | -0.6607 | -1.0349 | -1.5015 | -0.5736 | 0.1692 |  | 0.3743 | -0.0871 | 0.8409 | 1.5665 | 0.7009 | 0.6979 |
| clustered | LR | BA_audit | 200 | -0.1449 | -0.4241 | -1.0953 | 0.2225 | 0.3632 | 1.0 | 0.2792 | -0.3674 | 0.9504 | 2.9271 | 0.701 | 0.6964 |
| clustered | XGBoost | BA_dev_pooled | 200 | -0.5956 | -0.6431 | -1.0473 | -0.2564 | 0.8109 | 1.0 | 0.0474 | -0.3393 | 0.4516 | 1.0796 | 0.7006 | 0.6962 |
| clustered | XGBoost | BA_dev_fold_averaged | 200 | -0.5462 | -0.4728 | -0.8282 | -0.1229 | 0.7761 |  | -0.0734 | -0.4232 | 0.282 | 0.8657 | 0.6985 | 0.6948 |
| clustered | XGBoost | BA_audit | 200 | -0.0947 | -0.3006 | -0.9447 | 0.3032 | 0.4627 | 1.0 | 0.2059 | -0.3979 | 0.85 | 3.1748 | 0.6996 | 0.6972 |

## Null simulation by fold (BA increment, pp)

| variant | model | fold | observed_pp | null_mean_pp | null_sd_pp |
|---|---|---|---|---|---|
| clustered | LR | 1 | -1.627 | -1.452 | 0.589 |
| clustered | LR | 2 | -0.306 | -1.583 | 0.605 |
| clustered | LR | 3 | 0.06 | -0.605 | 0.438 |
| clustered | LR | 4 | -0.783 | -0.793 | 0.498 |
| clustered | LR | 5 | -0.648 | -0.742 | 0.46 |
| clustered | LR | audit | -0.145 | -0.424 | 0.314 |
| clustered | XGBoost | 1 | -0.44 | -0.447 | 0.415 |
| clustered | XGBoost | 2 | -0.881 | -0.664 | 0.5 |
| clustered | XGBoost | 3 | -0.482 | -0.325 | 0.407 |
| clustered | XGBoost | 4 | -0.729 | -0.454 | 0.45 |
| clustered | XGBoost | 5 | -0.199 | -0.474 | 0.457 |
| clustered | XGBoost | audit | -0.095 | -0.301 | 0.31 |

## Placebo features (BA, percentage points)

| period | rule | model | effect | seeds | estimate_pp | ci_low_pp | ci_high_pp | p | holm_p__pooled | holm_p__fold-averaged |
|---|---|---|---|---|---|---|---|---|---|---|
| development | pooled | LR | delta_F6 (archive check) | 1 | -1.047 | -1.4715 | -0.6091 | 0.0005 |  |  |
| development | pooled | LR | delta_Z | 10 | -0.8591 | -1.0435 | -0.6743 | 0.0005 | 0.004 |  |
| development | pooled | LR | C = BA(S+F6) - BA(S+Z6) | 10 | -0.1879 | -0.5917 | 0.2444 | 0.3633 | 1.0 |  |
| development | fold-averaged | LR | delta_F6 (archive check) | 1 | -0.6607 | -1.0531 | -0.3043 | 0.001 |  |  |
| development | fold-averaged | LR | delta_Z | 10 | -0.8322 | -1.0115 | -0.6336 | 0.0005 |  | 0.004 |
| development | fold-averaged | LR | C = BA(S+F6) - BA(S+Z6) | 10 | 0.1715 | -0.219 | 0.4941 | 0.3488 |  | 1.0 |
| development | pooled | XGBoost | delta_F6 (archive check) | 1 | -0.5956 | -0.967 | -0.1991 | 0.0035 |  |  |
| development | pooled | XGBoost | delta_Z | 10 | -0.4618 | -0.6632 | -0.2567 | 0.0005 | 0.004 |  |
| development | pooled | XGBoost | C = BA(S+F6) - BA(S+Z6) | 10 | -0.1338 | -0.483 | 0.2604 | 0.4803 | 1.0 |  |
| development | fold-averaged | XGBoost | delta_F6 (archive check) | 1 | -0.5462 | -0.9335 | -0.1837 | 0.004 |  |  |
| development | fold-averaged | XGBoost | delta_Z | 10 | -0.4906 | -0.681 | -0.2996 | 0.0005 |  | 0.004 |
| development | fold-averaged | XGBoost | C = BA(S+F6) - BA(S+Z6) | 10 | -0.0556 | -0.4248 | 0.282 | 0.7516 |  | 1.0 |
| audit | single segment | LR | delta_F6 (archive check) | 1 | -0.1449 | -0.77 | 0.4476 | 0.6517 |  |  |
| audit | single segment | LR | delta_Z | 10 | -0.3061 | -0.689 | 0.088 | 0.1159 | 0.5797 | 0.5797 |
| audit | single segment | LR | C = BA(S+F6) - BA(S+Z6) | 10 | 0.1612 | -0.3608 | 0.6207 | 0.5147 | 1.0 | 1.0 |
| audit | single segment | XGBoost | delta_F6 (archive check) | 1 | -0.0947 | -0.5586 | 0.3627 | 0.6977 |  |  |
| audit | single segment | XGBoost | delta_Z | 10 | -0.3056 | -0.543 | -0.0591 | 0.011 | 0.066 | 0.066 |
| audit | single segment | XGBoost | C = BA(S+F6) - BA(S+Z6) | 10 | 0.2109 | -0.3001 | 0.7026 | 0.4063 | 1.0 | 1.0 |

## Placebo fidelity

| statistic (median over stocks and seeds) | F6 | Z6 |
|---|---|---|
| r2_S_on_first_three | 0.829 | 0.828 |
| r2_S_on_six | 0.829 | 0.829 |
| corr_with_S__Daily_Return | 0.727 | 0.726 |
| lag1_autocorr__Daily_Return | -0.056 | 0.279 |
| corr_with_S__Momentum_5 | 0.806 | 0.805 |
| lag1_autocorr__Momentum_5 | 0.792 | 0.599 |
| corr_with_S__EMA8_13_State | 0.283 | 0.305 |
| lag1_autocorr__EMA8_13_State | 0.877 | 0.7 |
| corr_with_S__Volatility_20 | 0.008 | 0.002 |
| lag1_autocorr__Volatility_20 | 0.986 | 0.986 |
| corr_with_S__Drawdown | 0.18 | -0.01 |
| lag1_autocorr__Drawdown | 0.991 | 0.991 |
| corr_with_S__Volume_Ratio | -0.101 | 0.003 |
| lag1_autocorr__Volume_Ratio | 0.346 | 0.346 |

