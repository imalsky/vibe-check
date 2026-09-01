# vibe-check report: Robertson state-to-state MLP

Overall: **WARN**

vibecheck 0.1.0; numpy 2.5.2; 2026-09-01; rows: train 4452, val 954, test 954; input (4,), output (3,)

| check | status | summary |
| --- | --- | --- |
| leakage.split_overlap | WARN | 1401 near-duplicate row(s) across splits (standardized distance < 0.001) |
| distribution.drift | WARN | moderate marginal drift (max KS 0.19) vs X_test |
| error.by_input | WARN | error is uneven: feature 3 in [0.167, 1.17] has RMSE 0.00284, 2.3x the rest |
| leakage.normalization | PASS | normalization statistics match the train-only statistics |
| distribution.coverage | PASS | 0.0% of test points outside the training domain (within tolerance) |
| error.pointwise | PASS | RMSE 0.001481, skill 0.99 |
| constraints.physical | PASS | all declared physical constraints satisfied |
| export.roundtrip | PASS | exported model matches in-memory model (max abs diff 6.41e-08) |
| speed.inference | PASS | within budget: 1206387 samples/s, 8.29e-07s/sample |
| error.field | SKIP | skipped: output is not a spatial field (field size 3); set metadata['error_field']['is_field'] = True to force it |
| calibration.coverage | SKIP | skipped: no predicted uncertainty (return (mean, std) or set metadata['predicted_std']) |

## leakage.normalization - PASS
normalization statistics match the train-only statistics

- `rel_distance_to_train_stats`: 0
- `rel_distance_to_full_stats`: 0.02654
- `rtol`: 0.001

## leakage.split_overlap - WARN
1401 near-duplicate row(s) across splits (standardized distance < 0.001)

Next: Split by trajectory, run, or parameter set rather than by row, so neighbouring states do not straddle the splits.

- `exact_duplicate_rows`: 0
- `near_duplicate_rows`: 1401
- `min_standardized_distance`: 9.307e-08
- `atol`: 0.001

- X_train vs X_val: 0 exact, 603 near-duplicate rows
- X_train vs X_test: 0 exact, 617 near-duplicate rows
- X_val vs X_test: 0 exact, 181 near-duplicate rows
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
moderate marginal drift (max KS 0.19) vs X_test

Next: Check whether X_test was drawn from the same population as the training split; if the shift is intended, expect the coverage and error checks to move with it.

- `max_ks_distance`: 0.1916
- `worst_feature_index`: 2
- `mean_ks_distance`: 0.1311
- `warn_ks`: 0.1
- `fail_ks`: 0.2

- train vs X_val: max KS 0.189 at feature 2
- train vs X_test: max KS 0.192 at feature 2

(2 figures attached; see the HTML report)

## error.pointwise - PASS
RMSE 0.001481, skill 0.99

- `rmse`: 0.001481
- `mae`: 0.0008974
- `max_abs_error`: 0.006323
- `r2`: 1
- `skill_vs_mean_baseline`: 0.9932
- `warn_skill`: 0.5

Per-channel RMSE:
- channel 0: 0.001791
- channel 1: 8.041e-08
- channel 2: 0.001837

(2 figures attached; see the HTML report)

## error.field - SKIP
skipped: output is not a spatial field (field size 3); set metadata['error_field']['is_field'] = True to force it

## error.by_input - WARN
error is uneven: feature 3 in [0.167, 1.17] has RMSE 0.00284, 2.3x the rest

Next: Add training data in that input region, or state it as outside the valid domain.

- `overall_rmse`: 0.001481
- `worst_bin_rmse`: 0.002841
- `rest_rmse`: 0.001239
- `worst_ratio`: 2.293
- `worst_feature_index`: 3
- `worst_bin_low`: 0.1675
- `worst_bin_high`: 1.174
- `n_bins`: 10
- `warn_ratio`: 2
- `fail_ratio`: 3

- feature 0: worst bin [0.339, 0.518], RMSE 0.00267, 2.1x the rest
- feature 1: worst bin [3.75e-06, 4.23e-06], RMSE 0.00221, 1.6x the rest
- feature 2: worst bin [0.482, 0.661], RMSE 0.00267, 2.1x the rest
- feature 3: worst bin [0.167, 1.17], RMSE 0.00284, 2.3x the rest

(1 figure attached; see the HTML report)

## calibration.coverage - SKIP
skipped: no predicted uncertainty (return (mean, std) or set metadata['predicted_std'])

## constraints.physical - PASS
all declared physical constraints satisfied

- `constraint_species_nonneg_violation_fraction`: 0
- `constraint_mass_conservation_violation_fraction`: 0
- `max_violation_fraction`: 0

- species_nonneg: 0/2862 violations (fraction 0, max magnitude 1.23e-07)
- mass_conservation: 0/954 violations (fraction 0, max magnitude 0.00142)

## export.roundtrip - PASS
exported model matches in-memory model (max abs diff 6.41e-08)

- `max_abs_difference`: 6.413e-08
- `max_rel_difference`: 2.114e-06
- `fraction_mismatched`: 0
- `atol`: 0.0001
- `rtol`: 0.001

## speed.inference - PASS
within budget: 1206387 samples/s, 8.29e-07s/sample

- `median_batch_seconds`: 0.0007908
- `throughput_samples_per_s`: 1.206e+06
- `latency_per_sample_s`: 8.289e-07
- `n_samples`: 954
- `min_throughput`: 10000
