# Validation contract

This document defines the interface every vibe-check check follows. The core
types (`Status`, `CheckResult`, `Report`) are implemented and their shape is
stable as of 0.1.0. The set of checks and their default thresholds may change
before 1.0 as feedback comes in.

## Design goals

1. A user brings a trained surrogate and their data splits and gets back a
   report that a non-author can read.
2. Every check runs on its own, is inexpensive unless figures are requested,
   and reports what it did and did not test.
3. A check that cannot run reports `SKIP`, which is distinct from `PASS`.
   An empty test split is such a case for every check that judges test
   rows.

## What a check sees

`vibe-check` does not depend on any ML framework. A surrogate is reduced to a
callable:

```
predict: Callable[[ArrayLike], ArrayLike]   # X -> y_hat, batched
```

It may also return a tuple `(mean, std)`; a list is read as one output.
The output must hold real numbers and one row per input row. The
orchestrator calls it once on `X_test`, converts torch or jax outputs to
numpy, and shares the result with every check; `model.determinism` calls it
twice more and `speed.inference` times it separately. Saved predictions for
`X_test` can be passed as `y_pred` in place of `predict`. When both are
given, the saved predictions are the shared reference, and
`model.determinism` calls `predict` once more for a live baseline.

Also, optionally, the arrays used to build and evaluate it:

```
X_train, y_train, X_val, y_val, X_test, y_test : ArrayLike
```

and an optional `metadata` dict of thresholds, constraints, and extra
inputs (the table below).

## CheckResult

Every check returns a `CheckResult`:

- `name: str`: stable identifier, e.g. `"leakage.normalization"`.
- `status: Status`: one of `PASS`, `WARN`, `FAIL`, `SKIP`, `ERROR`.
- `summary: str`: one line a non-author can understand.
- `metrics: dict[str, float]`: machine-readable numbers behind the verdict.
- `figures: list[Figure]`: optional matplotlib figures (only if `viz` used).
- `details: str`: optional longer explanation, plain text; line breaks are
  kept.
- `action: str`: for WARN and FAIL, one sentence on what to do about it.
- `assumes: str`: one sentence on what the check takes for granted, set by
  `check` on every result that ran. Each check function carries it as its
  `assumes` attribute, beside its `check_name`.

## Report

A `Report` aggregates `CheckResult`s and renders them:

- `report.to_markdown(path)`: text report, no heavy deps.
- `report.to_html(path)`: self-contained HTML with embedded figures (`viz`).
- `report.to_json(path)`: overall status, the counts per status, the run
  block, and every check's status, summary, action, assumption, metrics,
  and details. Figures are dropped and
  non-finite metrics become null.
- `report.summary()`: the worst status across checks; `report.failed` is
  True when it is FAIL or ERROR, for CI gating. SKIP ranks below PASS, so
  every format prints, next to the overall status, how many checks ran and
  how many were skipped; `report.counts()` gives the number per status.
- `report.run`: provenance recorded by `check`: vibe-check, numpy, and
  Python versions, the operating system and machine, a UTC timestamp, split
  sizes, input and output shapes, and whether saved predictions were used.
  Rendered as one line under the title in every format.

The markdown and HTML renderers accept an optional `title` keyword, so a
report can name the surrogate it describes. `print(report)` gives a short,
per-check listing.

`check(..., skip=[...])` leaves out checks by name; one name may be given as
a string, and an unknown name raises `ValueError`.

`check` refuses arguments that cannot be meant, before any check runs: an
`X` and `y` of one split with different numbers of rows, an `X` or `y`
that is a single number, or a NaN threshold in `metadata`, raise
`ValueError`; a `metadata` that is not a dict, or an
array argument with complex values, raises `TypeError`. A `predict` that
returns None, as a function with no `return` statement does, or that
returns complex values, a ragged list, or a number of rows other than its
input's, is a FAIL of every check that uses it, worded as such. A check
whose other inputs are missing still SKIPs, and `speed.inference` with no
budget SKIPs.

## The core checks

The twelve checks:

| id                        | detects                                                        |
|---------------------------|---------------------------------------------------------------|
| `leakage.normalization`   | scaler/stats fit on test or full data instead of train only   |
| `leakage.split_overlap`   | duplicate or near-duplicate rows across train/test            |
| `distribution.coverage`   | test inputs outside the training domain (extrapolation)       |
| `distribution.drift`      | train vs val vs test marginal drift (per-feature KS distance; histogram and Q-Q figures) |
| `error.pointwise`         | predicted-vs-true, residuals, per-channel error tables        |
| `error.field`             | field-level true / predicted / percent-error maps, error by wavenumber band |
| `error.by_input`          | error concentrated in one region of input space               |
| `calibration.coverage`    | stated uncertainty vs empirical coverage (Gaussian intervals) |
| `constraints.physical`    | conservation, positivity, monotonicity, symmetry, bounds      |
| `model.determinism`       | outputs that change between calls or with the batch size      |
| `export.roundtrip`        | exported model output matches in-memory model                 |
| `speed.inference`         | batch throughput and single-input latency vs a user-set budget |

Each check's docstring states what it assumes, what WARN and FAIL mean, and
which metadata keys tune it.

## Metadata conventions

Some checks need more than the arrays. They read extra settings from a shared,
optional `metadata` dict. Every key is optional. A check that does not find
what it needs returns `SKIP`. Checks record the thresholds they used in
`metrics`. The keys in use today:

| key                          | used by                 | meaning                                                           |
|------------------------------|-------------------------|-------------------------------------------------------------------|
| `normalization`              | `leakage.normalization` | `{"mean", "std"}` (optional `rtol`): the scaler stats you applied, per feature or per channel |
| `target_normalization`       | `leakage.normalization` | the same, for the scaler applied to the targets                   |
| `split_overlap`              | `leakage.split_overlap` | `{"atol", "max_rows"}`: near-duplicate threshold and subsample cap|
| `coverage`                   | `distribution.coverage` | `{"warn_frac", "fail_frac", "margin", "max_rows"}`                |
| `drift`                      | `distribution.drift`    | `{"warn_ks", "fail_ks"}`                                          |
| `error`                      | `error.pointwise`       | `{"max_rmse", "warn_skill"}`                                      |
| `error_field`                | `error.field`           | `{"warn_pct", "fail_pct", "warn_high_band", "min_band_share", "max_rmse", "is_field"}` |
| `error_by_input`             | `error.by_input`        | `{"n_bins", "warn_ratio", "fail_ratio"}`                          |
| `predicted_std`              | `calibration.coverage`  | array aligned with `y_test`, or a scalar (or return `(mean, std)`)|
| `calibration`                | `calibration.coverage`  | `{"warn_tol", "fail_tol"}`                                        |
| `constraints`                | `constraints.physical`  | list of constraint specs (see that check's docstring)             |
| `constraints_config`         | `constraints.physical`  | `{"fail_frac"}`                                                   |
| `exported_predict`           | `export.roundtrip`      | a callable `X -> y_hat` for the exported model                    |
| `export`                     | `export.roundtrip`      | `{"atol", "rtol", "warn_frac"}`                                   |
| `determinism`                | `model.determinism`     | `{"atol", "rtol", "warn_frac"}`                                   |
| `speed`                      | `speed.inference`       | `{"min_throughput", "max_latency_s", "warmup", "repeats"}`; the latency is one call on one input |
| `make_figures`               | all viz-capable checks  | set `True` to attach matplotlib figures (off by default)          |
| `feature_names`              | `distribution.coverage`, `distribution.drift`, `error.by_input` | one name per input feature; reports use them instead of `feature 3` |
| `output_names`               | `error.pointwise`       | one name per output channel (axis 1 of `(n, C, H, W)`, else per output value) |
