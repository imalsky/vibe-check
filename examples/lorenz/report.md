# vibe-check report: Lorenz trajectory MLP

Overall: **WARN** (10 of 12 checks ran, 2 skipped)

vibecheck 0.1.1; numpy 2.5.5; Python 3.12.14; Darwin arm64; 2026-11-30; rows: train 5000, val 1294, test 1688; input (3,), output (18,)

| check | status | summary |
| --- | --- | --- |
| distribution.drift | WARN | moderate marginal drift (max KS 0.12, warn line 0.10) vs X_val at x; 67% of features shifted |
| calibration.coverage | WARN | coverage gap 0.08 above the warn tolerance, intervals too wide at 1 sigma but too narrow in the tails (1.4% beyond 3 sigma) |
| leakage.normalization | PASS | input and target normalization statistics match the train-only statistics |
| leakage.split_overlap | PASS | no duplicate or near-duplicate rows detected across splits |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance, warn threshold 1.0%) |
| error.pointwise | PASS | RMSE 0.1565, skill 0.98 (worst channel y t+6, 0.97) |
| error.by_input | PASS | error is spread evenly across the inputs (worst bin 1.6x the rest, overall RMSE 0.156) |
| model.determinism | PASS | predict is repeatable and independent of the batch size |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 2.9e-06) |
| speed.inference | PASS | within budget: 1.29e+06 samples/s in batches of 1688, 3.72e-05 s for one input |
| error.field | SKIP | skipped: output with per-sample shape (18,) is not treated as a spatial field; set metadata['error_field']['is_field'] = True if it is one (a 1-D profile, say) |
| constraints.physical | SKIP | skipped: need metadata['constraints'] and predictions |

## distribution.drift - WARN
moderate marginal drift (max KS 0.12, warn line 0.10) vs X_val at x; 67% of features shifted

Next: Check whether X_val was drawn from the same population as the training split; if the shift is intended, expect the coverage and error checks to move with it.

Assumes: Each column is the same feature in every split; one feature is compared at a time, so a change in how features vary together is not seen.

- `max_ks_distance`: 0.1222
- `worst_feature_index`: 0
- `mean_ks_distance`: 0.07172
- `frac_features_shifted`: 0.6667
- `warn_ks`: 0.1
- `fail_ks`: 0.2

- train vs X_val: max KS 0.122 at x; 67% of features above the single-feature line 0.061
- train vs X_test: max KS 0.080 at x; 67% of features above the single-feature line 0.055
The warn line 0.100 is the KS critical value corrected for 3 feature(s) and these sample sizes.

(1 figure attached; see the HTML report)

## calibration.coverage - WARN
coverage gap 0.08 above the warn tolerance, intervals too wide at 1 sigma but too narrow in the tails (1.4% beyond 3 sigma)

Next: The errors are heavier-tailed than a Gaussian, so rescaling the std cannot fix both; calibrate the intervals per quantile on validation residuals (conformal prediction) instead.

Assumes: The predicted std describes a Gaussian interval around the mean, and every output value with a positive std counts equally.

- `empirical_coverage_1sigma`: 0.7602
- `empirical_coverage_2sigma`: 0.9576
- `empirical_coverage_3sigma`: 0.9864
- `nominal_coverage_1sigma`: 0.6827
- `nominal_coverage_2sigma`: 0.9545
- `nominal_coverage_3sigma`: 0.9973
- `max_abs_coverage_deviation`: 0.07755
- `fraction_beyond_3sigma`: 0.01363
- `warn_tol`: 0.07
- `fail_tol`: 0.15
- `zero_std_exact_values`: 0

1.36% of values fall beyond 3 sigma, against 0.27% for a Gaussian.

(1 figure attached; see the HTML report)

## leakage.normalization - PASS
input and target normalization statistics match the train-only statistics

Assumes: The statistics given in metadata are the ones the model's pipeline applied to its inputs (and targets).

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.03026
- `rtol`: 0.001
- `target_rel_distance_to_train_stats`: 0
- `target_rel_distance_to_full_stats`: 0.03025
- `target_rtol`: 0.001

## leakage.split_overlap - PASS
no duplicate or near-duplicate rows detected across splits

Assumes: Rows are independent samples; related rows that are not near-identical, such as neighbouring states of one trajectory, are not seen unless the split is made by trajectory or group.

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 0
- `min_standardized_distance`: 0.002892
- `atol`: 0.001
- `rows_left_out_nonfinite`: 0

- X_train vs X_val: 0 exact, 0 near-duplicate rows
- X_train vs X_test: 0 exact, 0 near-duplicate rows
- X_val vs X_test: 0 exact, 0 near-duplicate rows
- note: exact duplicates were counted on every row; the near-duplicate search used at most 3000 rows per split

## distribution.coverage - PASS
0.0% of test points outside the training domain (within tolerance, warn threshold 1.0%)

Assumes: The envelope judges one feature at a time, so a point inside every range can still be far from the training data jointly; nearest-neighbour mode weighs every standardized feature equally.

- `frac_test_out_of_domain`: 0
- `expected_frac_iid`: 0.0012
- `n_features_with_extrapolation`: 0
- `max_feature_out_of_domain_frac`: 0
- `max_excursion_in_feature_ranges`: 0
- `margin`: 0
- `warn_frac`: 0.01
- `fail_frac`: 0.1

iid test points would fall outside the envelope at about 0.1% (leave-one-out estimate on the training rows).

(1 figure attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.1565, skill 0.98 (worst channel y t+6, 0.97)

Assumes: The skill baseline predicts the training mean of each output, and a channel's error pools all of its values.

- `rmse`: 0.1565
- `mae`: 0.1052
- `max_abs_error`: 2.065
- `r2`: 0.9999
- `skill_vs_mean_baseline`: 0.9818
- `warn_skill`: 0.5
- `worst_channel_skill`: 0.9679
- `worst_channel_index`: 16

Per-channel RMSE and skill:
- x t+1: RMSE 0.08028, skill 0.990
- y t+1: RMSE 0.1461, skill 0.984
- z t+1: RMSE 0.1473, skill 0.983
- x t+2: RMSE 0.0809, skill 0.990
- y t+2: RMSE 0.1656, skill 0.982
- z t+2: RMSE 0.1381, skill 0.984
- x t+3: RMSE 0.09924, skill 0.988
- y t+3: RMSE 0.182, skill 0.980
- z t+3: RMSE 0.1472, skill 0.983
- x t+4: RMSE 0.07958, skill 0.990
- y t+4: RMSE 0.1653, skill 0.982
- z t+4: RMSE 0.1545, skill 0.982
- x t+5: RMSE 0.1078, skill 0.986
- y t+5: RMSE 0.2006, skill 0.978
- z t+5: RMSE 0.1657, skill 0.981
- x t+6: RMSE 0.1214, skill 0.985
- y t+6: RMSE 0.2922, skill 0.968
- z t+6: RMSE 0.1912, skill 0.978

(2 figures attached; see the HTML report)

## error.by_input - PASS
error is spread evenly across the inputs (worst bin 1.6x the rest, overall RMSE 0.156)

Assumes: Error is binned along one input feature (or one input summary) at a time, so error that depends on a combination of features can be missed.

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

Assumes: Repeat calls in this process stand in for repeat runs; differences across machines or library versions are not seen.

- `atol`: 0.0001
- `rtol`: 0.001
- `warn_frac`: 0.01
- `repeat_fraction_mismatched`: 0
- `repeat_max_abs_difference`: 0
- `batch_fraction_mismatched`: 0
- `batch_max_abs_difference`: 0

## export.roundtrip - PASS
exported model matches in-memory model (max abs diff 2.9e-06)

Assumes: The exported callable takes the same raw inputs as predict and applies its own preprocessing.

- `max_abs_difference`: 2.896e-06
- `max_rel_difference`: 0.0003828
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001
- `warn_frac`: 0.01

## speed.inference - PASS
within budget: 1.29e+06 samples/s in batches of 1688, 3.72e-05 s for one input

Assumes: Timings hold for this machine, this load, and these batch sizes only.

- `median_batch_seconds`: 0.001313
- `throughput_samples_per_s`: 1.286e+06
- `batch_seconds_per_sample`: 7.776e-07
- `latency_single_s`: 3.717e-05
- `n_samples`: 1688
- `min_throughput`: 10000

Timed on arm64, Darwin, Python 3.12.14: median of 3 call(s) after 1 warmup call(s), each on all 1688 rows and on one row.

## error.field - SKIP
skipped: output with per-sample shape (18,) is not treated as a spatial field; set metadata['error_field']['is_field'] = True if it is one (a 1-D profile, say)

## constraints.physical - SKIP
skipped: need metadata['constraints'] and predictions
