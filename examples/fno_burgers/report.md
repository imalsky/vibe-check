# vibe-check report: FNO on 1-D Burgers

Overall: **WARN**

vibecheck 0.1.0; numpy 2.5.2; 2026-09-05; rows: train 700, val 150, test 150; input (64,), output (64,)

| check | status | summary |
| --- | --- | --- |
| calibration.coverage | WARN | coverage gap 0.09 above the warn tolerance, intervals too wide |
| leakage.normalization | PASS | normalization statistics match the train-only statistics |
| leakage.split_overlap | PASS | no duplicate or near-duplicate rows detected across splits |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance) |
| distribution.drift | PASS | train and held-out marginals are close (max KS 0.11) |
| error.pointwise | PASS | RMSE 0.001574, skill 0.99 |
| error.field | PASS | mean field error 0.6%, skill 0.99 |
| error.by_input | PASS | error is spread evenly across the inputs (worst bin 1.5x the rest, overall RMSE 0.00157) |
| model.determinism | PASS | predict is repeatable and independent of the batch size |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 0) |
| speed.inference | PASS | within budget: 5532 samples/s, 0.000181s/sample |
| constraints.physical | SKIP | skipped: need metadata['constraints'] and predictions (predict with X_test, or y_pred) |

## calibration.coverage - WARN
coverage gap 0.09 above the warn tolerance, intervals too wide

Next: Shrink the predictive std, or calibrate it on validation residuals; the intervals are wider than the errors need.

- `empirical_coverage_1sigma`: 0.775
- `empirical_coverage_2sigma`: 0.9382
- `empirical_coverage_3sigma`: 0.978
- `nominal_coverage_1sigma`: 0.6827
- `nominal_coverage_2sigma`: 0.9545
- `nominal_coverage_3sigma`: 0.9973
- `max_abs_coverage_deviation`: 0.09231
- `warn_tol`: 0.07
- `fail_tol`: 0.15

(1 figure attached; see the HTML report)

## leakage.normalization - PASS
normalization statistics match the train-only statistics

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.007839
- `rtol`: 0.001

## leakage.split_overlap - PASS
no duplicate or near-duplicate rows detected across splits

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 0
- `min_standardized_distance`: 0.1786
- `atol`: 0.001

- X_train vs X_val: 0 exact, 0 near-duplicate rows
- X_train vs X_test: 0 exact, 0 near-duplicate rows
- X_val vs X_test: 0 exact, 0 near-duplicate rows

## distribution.coverage - PASS
0.0% of test points outside the training domain (within tolerance)

- `frac_test_out_of_domain`: 0
- `n_features_with_extrapolation`: 0
- `max_feature_out_of_domain_frac`: 0
- `max_excursion_in_feature_ranges`: 0
- `warn_frac`: 0.2772
- `fail_frac`: 0.5545

(1 figure attached; see the HTML report)

## distribution.drift - PASS
train and held-out marginals are close (max KS 0.11)

- `max_ks_distance`: 0.1148
- `worst_feature_index`: 10
- `mean_ks_distance`: 0.06918
- `warn_ks`: 0.2182
- `fail_ks`: 0.4363

- train vs X_val: max KS 0.114 at feature 11
- train vs X_test: max KS 0.115 at feature 10

(2 figures attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.001574, skill 0.99

- `rmse`: 0.001574
- `mae`: 0.001079
- `max_abs_error`: 0.01604
- `r2`: 1
- `skill_vs_mean_baseline`: 0.9935
- `warn_skill`: 0.5

Worst 10 of 64 channels by RMSE:
- channel 38: 0.002098
- channel 41: 0.002017
- channel 37: 0.001848
- channel 40: 0.001846
- channel 55: 0.001837
- channel 63: 0.001775
- channel 25: 0.001772
- channel 36: 0.001767
- channel 27: 0.001744
- channel 52: 0.001733

(2 figures attached; see the HTML report)

## error.field - PASS
mean field error 0.6%, skill 0.99

- `field_rmse`: 0.001574
- `mean_abs_percent_error`: 0.6448
- `max_abs_percent_error`: 4.758
- `worst_sample_index`: 107
- `skill_vs_mean_field`: 0.9935
- `warn_pct`: 5
- `fail_pct`: 20
- `warn_high_band`: 0.5
- `min_band_share`: 0.0001
- `spectral_rel_error_low`: 0.004601
- `spectral_rel_error_mid`: 9.341
- `spectral_rel_error_high`: 2.555e+04
- `spectral_energy_share_low`: 1
- `spectral_energy_share_mid`: 1.346e-07
- `spectral_energy_share_high`: 1.435e-14

Wavenumber bands, low to high: share of true energy 1, 1.3e-07, 1.4e-14; relative error 0.0046, 9.3, 2.6e+04

(2 figures attached; see the HTML report)

## error.by_input - PASS
error is spread evenly across the inputs (worst bin 1.5x the rest, overall RMSE 0.00157)

- `overall_rmse`: 0.001574
- `worst_bin_rmse`: 0.002168
- `rest_rmse`: 0.001455
- `worst_ratio`: 1.49
- `worst_feature_index`: 5
- `worst_bin_low`: -0.3619
- `worst_bin_high`: -0.1642
- `n_bins`: 7
- `warn_ratio`: 2
- `fail_ratio`: 3

- feature 0: worst bin [-0.0735, 0.115], RMSE 0.00194, 1.3x the rest
- feature 1: worst bin [-0.516, -0.318], RMSE 0.00172, 1.1x the rest
- feature 2: worst bin [-0.337, -0.112], RMSE 0.00183, 1.2x the rest
- feature 3: worst bin [-0.369, -0.199], RMSE 0.00198, 1.3x the rest
- feature 4: worst bin [-0.361, -0.145], RMSE 0.00204, 1.4x the rest
- feature 5: worst bin [-0.362, -0.164], RMSE 0.00217, 1.5x the rest
- feature 6: worst bin [-0.632, -0.421], RMSE 0.0018, 1.2x the rest
- feature 7: worst bin [-1.16, -0.652], RMSE 0.00201, 1.4x the rest
- feature 8: worst bin [-1.15, -0.659], RMSE 0.00212, 1.4x the rest
- feature 9: worst bin [-1.32, -0.658], RMSE 0.0018, 1.2x the rest
- feature 10: worst bin [0.0863, 0.366], RMSE 0.00185, 1.2x the rest
- feature 11: worst bin [0.115, 0.357], RMSE 0.00174, 1.1x the rest
- feature 12: worst bin [0.567, 1.1], RMSE 0.00175, 1.1x the rest
- feature 13: worst bin [-0.122, 0.118], RMSE 0.00185, 1.2x the rest
- feature 14: worst bin [-0.149, 0.124], RMSE 0.00177, 1.2x the rest
- feature 15: worst bin [0.353, 0.648], RMSE 0.00178, 1.2x the rest
- feature 16: worst bin [0.649, 1.01], RMSE 0.00199, 1.3x the rest
- feature 17: worst bin [0.598, 0.983], RMSE 0.00192, 1.3x the rest
- feature 18: worst bin [0.578, 0.996], RMSE 0.00171, 1.1x the rest
- feature 19: worst bin [0.171, 0.374], RMSE 0.00196, 1.3x the rest

(1 figure attached; see the HTML report)

## model.determinism - PASS
predict is repeatable and independent of the batch size

- `atol`: 0.0001
- `rtol`: 0.001
- `repeat_fraction_mismatched`: 0
- `repeat_max_abs_difference`: 0
- `batch_fraction_mismatched`: 0
- `batch_max_abs_difference`: 5.922e-08

## export.roundtrip - PASS
exported model matches in-memory model (max abs diff 0)

- `max_abs_difference`: 0
- `max_rel_difference`: 0
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001

## speed.inference - PASS
within budget: 5532 samples/s, 0.000181s/sample

- `median_batch_seconds`: 0.02711
- `throughput_samples_per_s`: 5532
- `latency_per_sample_s`: 0.0001808
- `n_samples`: 150
- `min_throughput`: 100

## constraints.physical - SKIP
skipped: need metadata['constraints'] and predictions (predict with X_test, or y_pred)
