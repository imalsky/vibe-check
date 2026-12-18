# Settings

Every setting is a key of the `metadata` dict passed to `check`. There are
no environment variables and no config file. Every key is optional, an
unknown top-level key gives a `UserWarning`, and a NaN threshold raises
`ValueError`. Each check records the thresholds it used in its `metrics`.

The keys, and the check that reads each, are in the metadata table of
[`VALIDATION_CONTRACT.md`](VALIDATION_CONTRACT.md). This page gives the
defaults. The formulas behind the computed ones are in
[`METHOD.md`](METHOD.md).

## Default thresholds

| key | setting | default |
|---|---|---|
| `normalization`, `target_normalization` | `rtol` | 1e-3 |
| `split_overlap` | `atol` | 1e-3 |
| `split_overlap` | `max_rows` | 3000 |
| `coverage` | `margin` | 0 |
| `coverage` | `warn_frac`, `fail_frac` | computed from the training data; 0.05 and 0.2 in nearest-neighbour mode |
| `coverage` | `max_rows` | 3000 |
| `drift` | `warn_ks`, `fail_ks` | computed from the sample sizes and the number of features, with floors of 0.1 and 0.2 |
| `error` | `warn_skill` | 0.5 |
| `error` | `max_rmse` | none: no budget |
| `error_field` | `warn_pct`, `fail_pct` | 5, 20 |
| `error_field` | `warn_high_band` | 0.5 |
| `error_field` | `min_band_share` | 1e-4 |
| `error_field` | `max_rmse` | none: no budget |
| `error_field` | `is_field` | true for an output with two or more axes per sample |
| `error_by_input` | `n_bins` | 10, fewer when a bin would hold under 20 rows |
| `error_by_input` | `warn_ratio`, `fail_ratio` | 2, 3 |
| `calibration` | `warn_tol`, `fail_tol` | 0.07, 0.15 |
| `constraints_config` | `fail_frac` | 0.01 |
| `export` | `atol`, `rtol`, `warn_frac` | 1e-4, 1e-3, 0.01 |
| `determinism` | `atol`, `rtol`, `warn_frac` | 1e-4, 1e-3, 0.01 |
| `speed` | `warmup`, `repeats` | 1, 3 |
| `speed` | `min_throughput`, `max_latency_s` | none: with no budget the check SKIPs |

## Constraint specs

Each entry of `metadata["constraints"]` is a dict with a `type` and these
optional keys.

| key | default |
|---|---|
| `tol` | 1e-6, or 1e-3 for `sum` |
| `axis` | the last axis |
| `value` (for `sum`) | 1.0 |
| `low`, `high` (for `bounds`) | no bound |
| `increasing` (for `monotonic`) | true |
| `channels`, `channel_axis` | every output; the last axis |

## Inputs that are not thresholds

`predicted_std`, `constraints`, `exported_predict`, `feature_names`, and
`output_names` supply data or callables to a check. `make_figures` is off
by default; set it to `True` to attach figures, which needs matplotlib
(the `viz` extra).
