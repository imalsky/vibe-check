# vibe-check report: Lorenz trajectory MLP

Overall: **WARN**

vibecheck 0.1.0; numpy 2.5.2; 2026-09-05; rows: train 5000, val 1294, test 1688; input (3,), output (18,)

| check | status | summary |
| --- | --- | --- |
| distribution.drift | WARN | moderate marginal drift (max KS 0.12) vs X_val |
| calibration.coverage | WARN | coverage gap 0.08 above the warn tolerance, intervals too wide |
| leakage.normalization | PASS | normalization statistics match the train-only statistics |
| leakage.split_overlap | PASS | no duplicate or near-duplicate rows detected across splits |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance) |
| error.pointwise | PASS | RMSE 0.1565, skill 0.98 |
| error.by_input | PASS | error is spread evenly across the inputs (worst bin 1.6x the rest, overall RMSE 0.156) |
| model.determinism | PASS | predict is repeatable and independent of the batch size |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 2.9e-06) |
| speed.inference | PASS | within budget: 665091 samples/s, 1.5e-06s/sample |
| error.field | SKIP | skipped: output with per-sample shape (18,) is not treated as a spatial field; set metadata['error_field']['is_field'] = True if it is one (a 1-D profile, say) |
| constraints.physical | SKIP | skipped: need metadata['constraints'] and predictions (predict with X_test, or y_pred) |

## distribution.drift - WARN
moderate marginal drift (max KS 0.12) vs X_val

Next: Check whether X_val was drawn from the same population as the training split; if the shift is intended, expect the coverage and error checks to move with it.

- `max_ks_distance`: 0.1222
- `worst_feature_index`: 0
- `mean_ks_distance`: 0.07172
- `warn_ks`: 0.1
- `fail_ks`: 0.2

- train vs X_val: max KS 0.122 at x
- train vs X_test: max KS 0.080 at x

(2 figures attached; see the HTML report)

## calibration.coverage - WARN
coverage gap 0.08 above the warn tolerance, intervals too wide

Next: Shrink the predictive std, or calibrate it on validation residuals; the intervals are wider than the errors need.

- `empirical_coverage_1sigma`: 0.7602
- `empirical_coverage_2sigma`: 0.9576
- `empirical_coverage_3sigma`: 0.9864
- `nominal_coverage_1sigma`: 0.6827
- `nominal_coverage_2sigma`: 0.9545
- `nominal_coverage_3sigma`: 0.9973
- `max_abs_coverage_deviation`: 0.07755
- `warn_tol`: 0.07
- `fail_tol`: 0.15

(1 figure attached; see the HTML report)

## leakage.normalization - PASS
normalization statistics match the train-only statistics

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.02016
- `rtol`: 0.001

## leakage.split_overlap - PASS
no duplicate or near-duplicate rows detected across splits

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 0
- `min_standardized_distance`: 0.002892
- `atol`: 0.001

- X_train vs X_val: 0 exact, 0 near-duplicate rows
- X_train vs X_test: 0 exact, 0 near-duplicate rows
- X_val vs X_test: 0 exact, 0 near-duplicate rows
- note: splits over 3000 rows were subsampled

## distribution.coverage - PASS
0.0% of test points outside the training domain (within tolerance)

- `frac_test_out_of_domain`: 0
- `n_features_with_extrapolation`: 0
- `max_feature_out_of_domain_frac`: 0
- `max_excursion_in_feature_ranges`: 0
- `warn_frac`: 0.01
- `fail_frac`: 0.1

(1 figure attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.1565, skill 0.98

- `rmse`: 0.1565
- `mae`: 0.1052
- `max_abs_error`: 2.065
- `r2`: 0.9999
- `skill_vs_mean_baseline`: 0.9818
- `warn_skill`: 0.5

Per-channel RMSE:
- x t+1: 0.08028
- y t+1: 0.1461
- z t+1: 0.1473
- x t+2: 0.0809
- y t+2: 0.1656
- z t+2: 0.1381
- x t+3: 0.09924
- y t+3: 0.182
- z t+3: 0.1472
- x t+4: 0.07958
- y t+4: 0.1653
- z t+4: 0.1545
- x t+5: 0.1078
- y t+5: 0.2006
- z t+5: 0.1657
- x t+6: 0.1214
- y t+6: 0.2922
- z t+6: 0.1912

(2 figures attached; see the HTML report)

## error.by_input - PASS
error is spread evenly across the inputs (worst bin 1.6x the rest, overall RMSE 0.156)

- `overall_rmse`: 0.1565
- `worst_bin_rmse`: 0.2357
- `rest_rmse`: 0.145
- `worst_ratio`: 1.625
- `worst_feature_index`: 1
- `worst_bin_low`: -23.97
- `worst_bin_high`: -12.75
- `n_bins`: 10
- `warn_ratio`: 2
- `fail_ratio`: 3

- x: worst bin [-18, -11.2], RMSE 0.229, 1.6x the rest
- y: worst bin [-24, -12.7], RMSE 0.236, 1.6x the rest
- z: worst bin [36.1, 44.7], RMSE 0.205, 1.4x the rest

(1 figure attached; see the HTML report)

## model.determinism - PASS
predict is repeatable and independent of the batch size

- `atol`: 0.0001
- `rtol`: 0.001
- `repeat_fraction_mismatched`: 0
- `repeat_max_abs_difference`: 0
- `batch_fraction_mismatched`: 0
- `batch_max_abs_difference`: 0

## export.roundtrip - PASS
exported model matches in-memory model (max abs diff 2.9e-06)

- `max_abs_difference`: 2.896e-06
- `max_rel_difference`: 0.0003828
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001

## speed.inference - PASS
within budget: 665091 samples/s, 1.5e-06s/sample

- `median_batch_seconds`: 0.002538
- `throughput_samples_per_s`: 6.651e+05
- `latency_per_sample_s`: 1.504e-06
- `n_samples`: 1688
- `min_throughput`: 10000

## error.field - SKIP
skipped: output with per-sample shape (18,) is not treated as a spatial field; set metadata['error_field']['is_field'] = True if it is one (a 1-D profile, say)

## constraints.physical - SKIP
skipped: need metadata['constraints'] and predictions (predict with X_test, or y_pred)
