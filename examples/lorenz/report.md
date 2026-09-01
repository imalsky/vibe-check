# vibe-check report: Lorenz trajectory MLP

Overall: **WARN**

vibecheck 0.1.0; numpy 2.5.2; 2026-09-01; rows: train 5000, val 1294, test 1688; input (3,), output (18,)

| check | status | summary |
| --- | --- | --- |
| distribution.drift | WARN | moderate marginal drift (max KS 0.12) vs X_val |
| calibration.coverage | WARN | coverage gap 0.08 above the warn tolerance, intervals too wide |
| leakage.normalization | PASS | normalization statistics match the train-only statistics |
| leakage.split_overlap | PASS | no duplicate or near-duplicate rows detected across splits |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance) |
| error.pointwise | PASS | RMSE 0.1565, skill 0.98 |
| error.by_input | PASS | error is spread evenly across the inputs (worst bin 1.6x the rest, overall RMSE 0.156) |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 2.9e-06) |
| speed.inference | PASS | within budget: 701847 samples/s, 1.42e-06s/sample |
| error.field | SKIP | skipped: output is not a spatial field (field size 18); set metadata['error_field']['is_field'] = True to force it |
| constraints.physical | SKIP | skipped: need metadata['constraints'] and predictions (predict with X_test, or y_pred) |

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

## distribution.drift - WARN
moderate marginal drift (max KS 0.12) vs X_val

Next: Check whether X_val was drawn from the same population as the training split; if the shift is intended, expect the coverage and error checks to move with it.

- `max_ks_distance`: 0.1222
- `worst_feature_index`: 0
- `mean_ks_distance`: 0.07172
- `warn_ks`: 0.1
- `fail_ks`: 0.2

- train vs X_val: max KS 0.122 at feature 0
- train vs X_test: max KS 0.080 at feature 0

(2 figures attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.1565, skill 0.98

- `rmse`: 0.1565
- `mae`: 0.1052
- `max_abs_error`: 2.065
- `r2`: 0.9999
- `skill_vs_mean_baseline`: 0.9818
- `warn_skill`: 0.5

Per-channel RMSE:
- channel 0: 0.08028
- channel 1: 0.1461
- channel 2: 0.1473
- channel 3: 0.0809
- channel 4: 0.1656
- channel 5: 0.1381
- channel 6: 0.09924
- channel 7: 0.182
- channel 8: 0.1472
- channel 9: 0.07958
- channel 10: 0.1653
- channel 11: 0.1545
- channel 12: 0.1078
- channel 13: 0.2006
- channel 14: 0.1657
- channel 15: 0.1214
- channel 16: 0.2922
- channel 17: 0.1912

(2 figures attached; see the HTML report)

## error.field - SKIP
skipped: output is not a spatial field (field size 18); set metadata['error_field']['is_field'] = True to force it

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

- feature 0: worst bin [-18, -11.2], RMSE 0.229, 1.6x the rest
- feature 1: worst bin [-24, -12.7], RMSE 0.236, 1.6x the rest
- feature 2: worst bin [36.1, 44.7], RMSE 0.205, 1.4x the rest

(1 figure attached; see the HTML report)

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

## constraints.physical - SKIP
skipped: need metadata['constraints'] and predictions (predict with X_test, or y_pred)

## export.roundtrip - PASS
exported model matches in-memory model (max abs diff 2.9e-06)

- `max_abs_difference`: 2.896e-06
- `max_rel_difference`: 0.0003828
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001

## speed.inference - PASS
within budget: 701847 samples/s, 1.42e-06s/sample

- `median_batch_seconds`: 0.002405
- `throughput_samples_per_s`: 7.018e+05
- `latency_per_sample_s`: 1.425e-06
- `n_samples`: 1688
- `min_throughput`: 10000
