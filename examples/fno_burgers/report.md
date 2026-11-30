# vibe-check report: FNO on 1-D Burgers

Overall: **WARN** (11 of 12 checks ran, 1 skipped)

vibecheck 0.1.1; numpy 2.5.5; Python 3.12.14; Darwin arm64; 2026-11-30; rows: train 700, val 150, test 150; input (64,), output (64,)

| check | status | summary |
| --- | --- | --- |
| calibration.coverage | WARN | coverage gap 0.09 above the warn tolerance, intervals too wide at 1 sigma but too narrow in the tails (2.2% beyond 3 sigma) |
| leakage.normalization | PASS | input and target normalization statistics match the train-only statistics |
| leakage.split_overlap | PASS | no duplicate or near-duplicate rows detected across splits |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance, warn threshold 1.6%) |
| distribution.drift | PASS | no marginal drift detected: max KS 0.11 is under the warn line 0.22 |
| error.pointwise | PASS | RMSE 0.001574, skill 0.99 |
| error.field | PASS | mean field error 0.6%, skill 0.99 |
| error.by_input | PASS | error is spread evenly across the inputs (worst bin 1.5x the rest, overall RMSE 0.00157) |
| model.determinism | PASS | predict is repeatable and independent of the batch size |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 0) |
| speed.inference | PASS | within budget: 1.08e+04 samples/s in batches of 150, 0.000252 s for one input |
| constraints.physical | SKIP | skipped: need metadata['constraints'] and predictions |

## calibration.coverage - WARN
coverage gap 0.09 above the warn tolerance, intervals too wide at 1 sigma but too narrow in the tails (2.2% beyond 3 sigma)

Next: The errors are heavier-tailed than a Gaussian, so rescaling the std cannot fix both; calibrate the intervals per quantile on validation residuals (conformal prediction) instead.

Assumes: The predicted std describes a Gaussian interval around the mean, and every output value with a positive std counts equally.

- `empirical_coverage_1sigma`: 0.775
- `empirical_coverage_2sigma`: 0.9382
- `empirical_coverage_3sigma`: 0.978
- `nominal_coverage_1sigma`: 0.6827
- `nominal_coverage_2sigma`: 0.9545
- `nominal_coverage_3sigma`: 0.9973
- `max_abs_coverage_deviation`: 0.09231
- `fraction_beyond_3sigma`: 0.02198
- `warn_tol`: 0.07
- `fail_tol`: 0.15
- `zero_std_exact_values`: 0

2.20% of values fall beyond 3 sigma, against 0.27% for a Gaussian.

(1 figure attached; see the HTML report)

## leakage.normalization - PASS
input and target normalization statistics match the train-only statistics

Assumes: The statistics given in metadata are the ones the model's pipeline applied to its inputs (and targets).

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.01719
- `rtol`: 0.001
- `target_rel_distance_to_train_stats`: 0
- `target_rel_distance_to_full_stats`: 0.0131
- `target_rtol`: 0.001

## leakage.split_overlap - PASS
no duplicate or near-duplicate rows detected across splits

Assumes: Rows are independent samples; related rows that are not near-identical, such as neighbouring states of one trajectory, are not seen unless the split is made by trajectory or group.

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 0
- `min_standardized_distance`: 0.1786
- `atol`: 0.001
- `rows_left_out_nonfinite`: 0

- X_train vs X_val: 0 exact, 0 near-duplicate rows
- X_train vs X_test: 0 exact, 0 near-duplicate rows
- X_val vs X_test: 0 exact, 0 near-duplicate rows

## distribution.coverage - PASS
0.0% of test points outside the training domain (within tolerance, warn threshold 1.6%)

Assumes: The envelope judges one feature at a time, so a point inside every range can still be far from the training data jointly; nearest-neighbour mode weighs every standardized feature equally.

- `frac_test_out_of_domain`: 0
- `expected_frac_iid`: 0.002857
- `n_features_with_extrapolation`: 0
- `max_feature_out_of_domain_frac`: 0
- `max_excursion_in_feature_ranges`: 0
- `margin`: 0.1
- `warn_frac`: 0.01593
- `fail_frac`: 0.1

iid test points would fall outside the envelope at about 0.3% (leave-one-out estimate on the training rows).

(1 figure attached; see the HTML report)

## distribution.drift - PASS
no marginal drift detected: max KS 0.11 is under the warn line 0.22

Assumes: Each column is the same feature in every split; one feature is compared at a time, so a change in how features vary together is not seen.

- `max_ks_distance`: 0.1148
- `worst_feature_index`: 10
- `mean_ks_distance`: 0.06918
- `frac_features_shifted`: 0
- `warn_ks`: 0.2182
- `fail_ks`: 0.4363

- train vs X_val: max KS 0.114 at feature 11; 0% of features above the single-feature line 0.175
- train vs X_test: max KS 0.115 at feature 10; 0% of features above the single-feature line 0.175
The warn line 0.218 is the KS critical value corrected for 64 feature(s) and these sample sizes.

(1 figure attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.001574, skill 0.99

Assumes: The skill baseline predicts the training mean of each output, and a channel's error pools all of its values.

- `rmse`: 0.001574
- `mae`: 0.001079
- `max_abs_error`: 0.01604
- `r2`: 1
- `skill_vs_mean_baseline`: 0.9935
- `warn_skill`: 0.5

(2 figures attached; see the HTML report)

## error.field - PASS
mean field error 0.6%, skill 0.99

Assumes: The output is a field on a uniform periodic grid for the wavenumber bands; percent error is relative to each sample's mean magnitude.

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

Assumes: Error is binned along one input feature (or one input summary) at a time, so error that depends on a combination of features can be missed.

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

Assumes: Repeat calls in this process stand in for repeat runs; differences across machines or library versions are not seen.

- `atol`: 0.0001
- `rtol`: 0.001
- `warn_frac`: 0.01
- `repeat_fraction_mismatched`: 0
- `repeat_max_abs_difference`: 0
- `batch_fraction_mismatched`: 0
- `batch_max_abs_difference`: 0

## export.roundtrip - PASS
exported model matches in-memory model (max abs diff 0)

Assumes: The exported callable takes the same raw inputs as predict and applies its own preprocessing.

- `max_abs_difference`: 0
- `max_rel_difference`: 0
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001
- `warn_frac`: 0.01

## speed.inference - PASS
within budget: 1.08e+04 samples/s in batches of 150, 0.000252 s for one input

Assumes: Timings hold for this machine, this load, and these batch sizes only.

- `median_batch_seconds`: 0.01391
- `throughput_samples_per_s`: 1.079e+04
- `batch_seconds_per_sample`: 9.271e-05
- `latency_single_s`: 0.0002518
- `n_samples`: 150
- `min_throughput`: 100

Timed on arm64, Darwin, Python 3.12.14: median of 3 call(s) after 1 warmup call(s), each on all 150 rows and on one row.

## constraints.physical - SKIP
skipped: need metadata['constraints'] and predictions
