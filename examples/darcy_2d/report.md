# vibe-check report: FNO on 2-D Darcy flow

Overall: **WARN** (12 of 12 checks ran)

vibecheck 0.1.1; numpy 2.5.5; Python 3.12.14; Darwin arm64; 2026-11-30; rows: train 400, val 100, test 100; input (32, 32), output (32, 32)

| check | status | summary |
| --- | --- | --- |
| calibration.coverage | WARN | intervals hold in the bulk (coverage gap 0.02), but 0.8% of values fall beyond 3 sigma against 0.27%: the tails are too narrow |
| leakage.normalization | PASS | input and target normalization statistics match the train-only statistics |
| leakage.split_overlap | PASS | no duplicate or near-duplicate rows detected across splits |
| distribution.coverage | PASS | nearest-neighbour mode: 0.0% of test points beyond the training set's 99th-percentile neighbour distance (within tolerance) |
| distribution.drift | PASS | no marginal drift detected: max KS 0.20 is under the warn line 0.30 |
| error.pointwise | PASS | RMSE 0.0007598, skill 0.88 |
| error.field | PASS | mean field error 1.5%, skill 0.88 |
| error.by_input | PASS | error is spread evenly across the inputs (worst bin 1.3x the rest, overall RMSE 0.00076) |
| constraints.physical | PASS | all declared physical constraints satisfied |
| model.determinism | PASS | predict is repeatable and independent of the batch size |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 0) |
| speed.inference | PASS | within budget: 1.6e+03 samples/s in batches of 100, 0.00147 s for one input |

## calibration.coverage - WARN
intervals hold in the bulk (coverage gap 0.02), but 0.8% of values fall beyond 3 sigma against 0.27%: the tails are too narrow

Next: The errors are heavier-tailed than a Gaussian, so rescaling the std cannot fix both; calibrate the intervals per quantile on validation residuals (conformal prediction) instead.

Assumes: The predicted std describes a Gaussian interval around the mean, and every output value with a positive std counts equally.

- `empirical_coverage_1sigma`: 0.7027
- `empirical_coverage_2sigma`: 0.9468
- `empirical_coverage_3sigma`: 0.9923
- `nominal_coverage_1sigma`: 0.6827
- `nominal_coverage_2sigma`: 0.9545
- `nominal_coverage_3sigma`: 0.9973
- `max_abs_coverage_deviation`: 0.02001
- `fraction_beyond_3sigma`: 0.007695
- `warn_tol`: 0.07
- `fail_tol`: 0.15
- `zero_std_exact_values`: 0

0.77% of values fall beyond 3 sigma, against 0.27% for a Gaussian.

(1 figure attached; see the HTML report)

## leakage.normalization - PASS
input and target normalization statistics match the train-only statistics

Assumes: The statistics given in metadata are the ones the model's pipeline applied to its inputs (and targets).

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.06408
- `rtol`: 0.001
- `target_rel_distance_to_train_stats`: 0
- `target_rel_distance_to_full_stats`: 0.05479
- `target_rtol`: 0.001

## leakage.split_overlap - PASS
no duplicate or near-duplicate rows detected across splits

Assumes: Rows are independent samples; related rows that are not near-identical, such as neighbouring states of one trajectory, are not seen unless the split is made by trajectory or group.

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 0
- `min_standardized_distance`: 0.5529
- `atol`: 0.001
- `rows_left_out_nonfinite`: 0

- X_train vs X_val: 0 exact, 0 near-duplicate rows
- X_train vs X_test: 0 exact, 0 near-duplicate rows
- X_val vs X_test: 0 exact, 0 near-duplicate rows

## distribution.coverage - PASS
nearest-neighbour mode: 0.0% of test points beyond the training set's 99th-percentile neighbour distance (within tolerance)

Assumes: The envelope judges one feature at a time, so a point inside every range can still be far from the training data jointly; nearest-neighbour mode weighs every standardized feature equally.

- `frac_test_out_of_domain`: 0
- `nn_distance_p99_train`: 34.83
- `nn_distance_median_test`: 27.69
- `warn_frac`: 0.05
- `fail_frac`: 0.2

Nearest-neighbour mode: 1024 features for 400 training rows, so iid points would leave the per-feature envelope about 78% of the time. A test point is out of domain when its distance to the nearest training point exceeds the 99th percentile of the training points' own nearest-neighbour distances.

(1 figure attached; see the HTML report)

## distribution.drift - PASS
no marginal drift detected: max KS 0.20 is under the warn line 0.30

Assumes: Each column is the same feature in every split; one feature is compared at a time, so a change in how features vary together is not seen.

- `max_ks_distance`: 0.2
- `worst_feature_index`: 452
- `mean_ks_distance`: 0.08868
- `frac_features_shifted`: 0
- `warn_ks`: 0.3014
- `fail_ks`: 0.6028

- train vs X_val: max KS 0.175 at feature 331; 0% of features above the single-feature line 0.218
- train vs X_test: max KS 0.200 at feature 452; 0% of features above the single-feature line 0.218
The warn line 0.301 is the KS critical value corrected for 1024 feature(s) and these sample sizes.

(1 figure attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.0007598, skill 0.88

Assumes: The skill baseline predicts the training mean of each output, and a channel's error pools all of its values.

- `rmse`: 0.0007598
- `mae`: 0.0005627
- `max_abs_error`: 0.006705
- `r2`: 0.9987
- `skill_vs_mean_baseline`: 0.8768
- `warn_skill`: 0.5

(2 figures attached; see the HTML report)

## error.field - PASS
mean field error 1.5%, skill 0.88

Assumes: The output is a field on a uniform periodic grid for the wavenumber bands; percent error is relative to each sample's mean magnitude.

- `field_rmse`: 0.0007598
- `mean_abs_percent_error`: 1.54
- `max_abs_percent_error`: 3.505
- `worst_sample_index`: 0
- `skill_vs_mean_field`: 0.8768
- `warn_pct`: 5
- `fail_pct`: 20
- `warn_high_band`: 0.5
- `min_band_share`: 0.0001
- `spectral_rel_error_low`: 0.01737
- `spectral_rel_error_mid`: 0.3919
- `spectral_rel_error_high`: 2.772
- `spectral_energy_share_low`: 0.9998
- `spectral_energy_share_mid`: 0.000163
- `spectral_energy_share_high`: 1.384e-07

Wavenumber bands, low to high: share of true energy 1, 0.00016, 1.4e-07; relative error 0.017, 0.39, 2.8

(4 figures attached; see the HTML report)

## error.by_input - PASS
error is spread evenly across the inputs (worst bin 1.3x the rest, overall RMSE 0.00076)

Assumes: Error is binned along one input feature (or one input summary) at a time, so error that depends on a combination of features can be missed.

- `overall_rmse`: 0.0007598
- `worst_bin_rmse`: 0.0009275
- `rest_rmse`: 0.0007117
- `worst_ratio`: 1.303
- `worst_feature_index`: 3
- `worst_bin_low`: 4.113
- `worst_bin_high`: 6.516
- `n_bins`: 5
- `warn_ratio`: 2
- `fail_ratio`: 3

Inputs have 1024 features for 100 rows, so the error is binned by four per-sample summaries (mean, std, min, max) instead.
- input mean: worst bin [1.14, 1.16], RMSE 0.000868, 1.2x the rest
- input std: worst bin [0.619, 0.776], RMSE 0.000905, 1.3x the rest
- input min: worst bin [0.295, 0.319], RMSE 0.000847, 1.2x the rest
- input max: worst bin [4.11, 6.52], RMSE 0.000927, 1.3x the rest

(1 figure attached; see the HTML report)

## constraints.physical - PASS
all declared physical constraints satisfied

Assumes: Only the constraints declared in metadata are tested, each at its absolute tolerance.

- `constraint_pressure_nonneg_violation_fraction`: 0
- `constraint_pressure_nonneg_tol`: 0.0001
- `max_violation_fraction`: 0
- `fail_frac`: 0.01

- pressure_nonneg: 0/102400 violations beyond tolerance 0.0001 (fraction 0, max magnitude 0)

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
within budget: 1.6e+03 samples/s in batches of 100, 0.00147 s for one input

Assumes: Timings hold for this machine, this load, and these batch sizes only.

- `median_batch_seconds`: 0.06233
- `throughput_samples_per_s`: 1604
- `batch_seconds_per_sample`: 0.0006233
- `latency_single_s`: 0.001474
- `n_samples`: 100
- `min_throughput`: 100

Timed on arm64, Darwin, Python 3.12.14: median of 3 call(s) after 1 warmup call(s), each on all 100 rows and on one row.
