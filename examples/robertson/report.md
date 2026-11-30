# vibe-check report: Robertson state-to-state MLP

Overall: **WARN** (10 of 12 checks ran, 2 skipped)

vibecheck 0.1.1; numpy 2.5.5; Python 3.12.14; Darwin arm64; 2026-11-30; rows: train 4452, val 954, test 954; input (4,), output (3,)

| check | status | summary |
| --- | --- | --- |
| leakage.split_overlap | WARN | 1401 near-duplicate row(s) across splits (standardized distance < 0.001) |
| distribution.drift | WARN | moderate marginal drift (max KS 0.19, warn line 0.10) vs X_test at y3; 75% of features shifted |
| error.by_input | WARN | error is uneven: log10 dt in [0.167, 1.17] has RMSE 0.0026, 2.1x the rest |
| leakage.normalization | PASS | input and target normalization statistics match the train-only statistics |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance, warn threshold 1.0%) |
| error.pointwise | PASS | RMSE 0.001422, skill 0.99 (worst channel y2, 0.99) |
| constraints.physical | PASS | all declared physical constraints satisfied |
| model.determinism | PASS | predict is repeatable and independent of the batch size |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 6.56e-08) |
| speed.inference | PASS | within budget: 2.42e+06 samples/s in batches of 954, 3.37e-05 s for one input |
| error.field | SKIP | skipped: output with per-sample shape (3,) is not treated as a spatial field; set metadata['error_field']['is_field'] = True if it is one (a 1-D profile, say) |
| calibration.coverage | SKIP | skipped: no predicted uncertainty (return (mean, std) or set metadata['predicted_std']) |

## leakage.split_overlap - WARN
1401 near-duplicate row(s) across splits (standardized distance < 0.001)

Next: Split by trajectory, run, or parameter set rather than by row, so neighbouring states do not straddle the splits. If the splits already are, the shared states are where the trajectories converge; say so in the model's documentation.

Assumes: Rows are independent samples; related rows that are not near-identical, such as neighbouring states of one trajectory, are not seen unless the split is made by trajectory or group.

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 1401
- `min_standardized_distance`: 9.307e-08
- `atol`: 0.001
- `rows_left_out_nonfinite`: 0

- X_train vs X_val: 0 exact, 603 near-duplicate rows
- X_train vs X_test: 0 exact, 617 near-duplicate rows
- X_val vs X_test: 0 exact, 181 near-duplicate rows
- note: exact duplicates were counted on every row; the near-duplicate search used at most 3000 rows per split

## distribution.drift - WARN
moderate marginal drift (max KS 0.19, warn line 0.10) vs X_test at y3; 75% of features shifted

Next: Check whether X_test was drawn from the same population as the training split; if the shift is intended, expect the coverage and error checks to move with it.

Assumes: Each column is the same feature in every split; one feature is compared at a time, so a change in how features vary together is not seen.

- `max_ks_distance`: 0.1916
- `worst_feature_index`: 2
- `mean_ks_distance`: 0.1311
- `frac_features_shifted`: 0.75
- `warn_ks`: 0.1
- `fail_ks`: 0.2

- train vs X_val: max KS 0.189 at y3; 75% of features above the single-feature line 0.070
- train vs X_test: max KS 0.192 at y3; 75% of features above the single-feature line 0.070
The warn line 0.100 is the KS critical value corrected for 4 feature(s) and these sample sizes.

(1 figure attached; see the HTML report)

## error.by_input - WARN
error is uneven: log10 dt in [0.167, 1.17] has RMSE 0.0026, 2.1x the rest

Next: Add training data in that input region, or state it as outside the valid domain.

Assumes: Error is binned along one input feature (or one input summary) at a time, so error that depends on a combination of features can be missed.

- `overall_rmse`: 0.001422
- `worst_bin_rmse`: 0.002604
- `rest_rmse`: 0.001221
- `worst_ratio`: 2.133
- `worst_feature_index`: 3
- `worst_bin_low`: 0.1675
- `worst_bin_high`: 1.174
- `n_bins`: 10
- `warn_ratio`: 2
- `fail_ratio`: 3

- y1: worst bin [0.339, 0.518], RMSE 0.00242, 1.9x the rest
- y2: worst bin [3.75e-06, 4.23e-06], RMSE 0.00201, 1.5x the rest
- y3: worst bin [0.482, 0.661], RMSE 0.00242, 1.9x the rest
- log10 dt: worst bin [0.167, 1.17], RMSE 0.0026, 2.1x the rest

(1 figure attached; see the HTML report)

## leakage.normalization - PASS
input and target normalization statistics match the train-only statistics

Assumes: The statistics given in metadata are the ones the model's pipeline applied to its inputs (and targets).

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.04052
- `rtol`: 0.001
- `target_rel_distance_to_train_stats`: 0
- `target_rel_distance_to_full_stats`: 0.04052
- `target_rtol`: 0.001

## distribution.coverage - PASS
0.0% of test points outside the training domain (within tolerance, warn threshold 1.0%)

Assumes: The envelope judges one feature at a time, so a point inside every range can still be far from the training data jointly; nearest-neighbour mode weighs every standardized feature equally.

- `frac_test_out_of_domain`: 0
- `expected_frac_iid`: 0.0006739
- `n_features_with_extrapolation`: 0
- `max_feature_out_of_domain_frac`: 0
- `max_excursion_in_feature_ranges`: 0
- `margin`: 0
- `warn_frac`: 0.01
- `fail_frac`: 0.1

iid test points would fall outside the envelope at about 0.1% (leave-one-out estimate on the training rows).

(1 figure attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.001422, skill 0.99 (worst channel y2, 0.99)

Assumes: The skill baseline predicts the training mean of each output, and a channel's error pools all of its values.

- `rmse`: 0.001422
- `mae`: 0.0009012
- `max_abs_error`: 0.005767
- `r2`: 1
- `skill_vs_mean_baseline`: 0.9934
- `warn_skill`: 0.5
- `worst_channel_skill`: 0.9879
- `worst_channel_index`: 1

Per-channel RMSE and skill:
- y1: RMSE 0.001742, skill 0.993
- y2: RMSE 8.036e-08, skill 0.988
- y3: RMSE 0.001742, skill 0.993

(2 figures attached; see the HTML report)

## constraints.physical - PASS
all declared physical constraints satisfied

Assumes: Only the constraints declared in metadata are tested, each at its absolute tolerance.

- `constraint_species_nonneg_violation_fraction`: 0
- `constraint_species_nonneg_tol`: 1e-06
- `constraint_mass_conservation_violation_fraction`: 0
- `constraint_mass_conservation_tol`: 0.01
- `max_violation_fraction`: 0
- `fail_frac`: 0.01

- species_nonneg: 0/2862 violations beyond tolerance 1e-06 (fraction 0, max magnitude 8.87e-08)
- mass_conservation: 0/954 violations beyond tolerance 0.01 (fraction 0, max magnitude 0.00162)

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
exported model matches in-memory model (max abs diff 6.56e-08)

Assumes: The exported callable takes the same raw inputs as predict and applies its own preprocessing.

- `max_abs_difference`: 6.557e-08
- `max_rel_difference`: 2.401e-06
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001
- `warn_frac`: 0.01

## speed.inference - PASS
within budget: 2.42e+06 samples/s in batches of 954, 3.37e-05 s for one input

Assumes: Timings hold for this machine, this load, and these batch sizes only.

- `median_batch_seconds`: 0.0003937
- `throughput_samples_per_s`: 2.423e+06
- `batch_seconds_per_sample`: 4.127e-07
- `latency_single_s`: 3.375e-05
- `n_samples`: 954
- `min_throughput`: 10000

Timed on arm64, Darwin, Python 3.12.14: median of 3 call(s) after 1 warmup call(s), each on all 954 rows and on one row.

## error.field - SKIP
skipped: output with per-sample shape (3,) is not treated as a spatial field; set metadata['error_field']['is_field'] = True if it is one (a 1-D profile, say)

## calibration.coverage - SKIP
skipped: no predicted uncertainty (return (mean, std) or set metadata['predicted_std'])
