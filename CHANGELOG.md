# Changelog

Notable changes are recorded here. The project follows semantic versioning.
While the major version is 0 the public API may change.

## 0.1.1 (2026-11-30)

Fixes from a review of 0.1.0. Each has a regression test.

- `export.roundtrip`: exactly `warn_frac` of outputs differing is a WARN, as
  documented, not a FAIL; an exported model that returns `(mean, std)` is
  unpacked like `predict`; `warn_frac` is recorded in the metrics.
- Every FAIL carries an action sentence, as the contract says: a `predict`
  that raised or returned no array, and a prediction shape that does not
  match `y_test`, had none.
- The run block records `y_pred_supplied` whenever `y_pred` is given, also
  when `predict` is passed beside it.
- Outputs of `predict` are copied, so a model that reuses its output buffer
  can no longer change an earlier result; `model.determinism` now catches
  such a model.
- A `predict` output with complex values, ragged rows, or a number of rows
  other than its input's is a FAIL of every check that uses it; before, a
  complex output passed with its imaginary error dropped and a ragged one
  stopped the whole report. Only a tuple of two is read as `(mean, std)`.
- `check` refuses complex array arguments (`TypeError`) and NaN thresholds
  in `metadata` (`ValueError`), naming the argument; a NaN threshold made a
  check pass anything.
- Inputs and saved predictions are read through `detach()` where they have
  it, so a torch tensor that requires grad works; complex values held as
  objects are refused too; an output too large for a float is a predict
  error rather than an exception that stops the report.
- Predictions are aligned with `y_test` only when the sample axes match:
  `(1, n)` no longer passes against `(n, 1)`. A `sum` constraint on a 1-D
  output is per sample; it summed across samples.
- `model.determinism` compares a returned predictive std as well as the
  mean, records `warn_frac`, and takes a live baseline when saved
  predictions are passed beside `predict`, so stale saved values are not
  reported as nondeterminism; called on its own with `y_pred`, it does the
  same.
- Smaller fixes: a scalar split argument is refused; `error.field` SKIPs an
  output declared not a field before it reports a failed `predict`; the
  export summary says the predicted std is not compared when the models
  return one; `leakage.split_overlap` counts the rows it left out when it
  SKIPs; `calibration.coverage` records how many values had a zero std.
- A failed `predict` no longer turns a check whose other inputs are missing
  into a FAIL: constraints without `metadata['constraints']`, the error and
  calibration checks without `y_test`, and `speed.inference` without a
  budget SKIP, as the SKIP rule says.
- `speed.inference` checks every timed output: a call that returns None or
  the wrong number of rows is a FAIL, not a fast pass, and a returned std is
  converted inside the timing too. A squeezed output for a single input row
  counts as that row.
- An empty test split makes every check that judges test rows SKIP with
  "no test rows", and `predict` is not called on an empty batch. Before,
  some checks passed, failed, or raised. `leakage.split_overlap` leaves an
  empty split out, and `leakage.normalization` SKIPs when every held-out
  split is empty. Empty saved predictions beside a non-empty test split are
  a shape mismatch, not an empty split.
- `error.pointwise` judges the lower of the worst channel's skill and the
  overall skill. A channel with a constant target has no skill of its own,
  so a channel off by 1e6 passed while the overall skill was -34642. An
  error so large its square overflows is no skill too.
- `leakage.normalization` compares a feature that is constant in train but
  varies in the full data on its mean, scaled by the full-data std. Such a
  feature was left out, so a full-data scaler passed as train-only when a
  held-out split shifted it.
- `error.by_input` bins a feature with few distinct values (a flag, a
  category) by value. Its quantile edges tied, so all its values fell in one
  bin and a regime with 100 times the error passed. A quantile bin that tied
  edges left with under half its share of rows is not judged, and the
  details count every bin left out.
- `distribution.drift` and `distribution.coverage` use a given FAIL line
  even when the default WARN line would SKIP for too few rows. Drift leaves
  NaN and inf out of each KS distance and FAILs a split with no finite value
  for a feature; all-NaN splits passed with a KS distance of 0. Each
  feature's lines use its own finite values, so one sparse feature cannot
  hide drift in the others.
- `leakage.split_overlap` leaves rows with NaN or inf out and counts them.
  One NaN in a training row made every distance NaN, so near-duplicates
  passed.
- `calibration.coverage` judges values with a zero std apart: a miss is a
  FAIL, an exact hit is left out of the coverage, and all exact hits SKIP.
  Exact predictions with zero std had failed as "too wide". With the
  default `fail_tol` it SKIPs when 38 values or fewer have a positive std;
  one value had always failed.
- Packaging: the publish workflow runs the tests and checks that the tag
  matches the built and imported version before it uploads. The sdist
  leaves out `blog_posts/`, `timeline.md`, and `docs/progress/`. The README
  links and images are absolute, so they work on the PyPI page.

## 0.1.0 (2026-11-30)

First functional release.

- Core types: `Status`, `CheckResult` (with a one-sentence `action` on every
  WARN and FAIL, and an `assumes` sentence on every result that ran),
  `Report` (`to_markdown`, `to_html` with embedded figures, `to_json`, a
  provenance `run` block with the Python version and platform, `summary()`,
  `counts()`, and `failed` for CI gating), and the `check` orchestrator.
  Every format prints how many checks ran beside the overall status, since
  SKIP ranks below PASS. `predict` is called once on
  `X_test` and shared by the checks; it may return torch or jax arrays, or a
  `(mean, std)` pair. Saved predictions can be passed as `y_pred` instead of
  `predict`, and `skip` leaves out checks by name. A check that raises is
  recorded as ERROR. Unknown `metadata` keys warn, at the top level and inside
  each dict-valued entry. `check` refuses a split whose `X` and `y` differ
  in rows and a `metadata` that is not a dict, takes one `skip` name as a
  string, and reports a `predict` that returns None as such.
- Twelve checks: `leakage.normalization`, `leakage.split_overlap`,
  `distribution.coverage`, `distribution.drift`, `error.pointwise`,
  `error.field`, `error.by_input`, `calibration.coverage`,
  `constraints.physical`, `model.determinism`, `export.roundtrip`,
  `speed.inference`. Each returns SKIP when its inputs are missing and reads
  its thresholds from `metadata`.
  The distribution checks scale their default thresholds with sample size
  and feature count: coverage estimates the iid out-of-envelope rate from
  the training rows (leave-one-out) and switches to nearest-neighbour
  distances when that rate is above 10%, as for spatial fields; drift skips
  comparisons too small to detect anything and warns when most features
  shift at once. Normalization statistics may be per feature or per channel,
  for the input scaler and, through `target_normalization`, the target
  scaler; the verdict uses the worst entry. `error.pointwise` judges skill
  per output channel. `calibration.coverage` rejects a negative or
  non-finite std and warns when the tails beyond 3 sigma miss far more
  often than a Gaussian's. `constraints.physical` counts NaN outputs as
  violations and raises on an unknown constraint type. The error and
  calibration checks fail on a `y_test` with NaN or inf and say so, instead
  of passing on a NaN error. `speed.inference`
  budgets single-input latency separately from batch throughput. `error.field` reports the
  error in three wavenumber bands on outputs with two or more trailing axes
  (a `(n, L)` output is a field only when `is_field` says so);
  `error.by_input` finds the region of input space where the error
  concentrates and skips constant input features. `leakage.normalization`
  accepts a std computed with ddof 0 or 1.
- Reports name the physical variables when `feature_names` and `output_names`
  are given, list the features that extrapolate and the ten worst channels of
  a wide output, and order their sections worst first. Figures follow one
  set of conventions (square panels, Okabe-Ito colours, labelled axes and
  colorbars, no titles), and coverage draws a map of the test points over
  the training data.
- Four examples with committed reports: Robertson stiff kinetics, the Lorenz
  system, a Fourier neural operator on 1-D Burgers, and a 2-D Fourier neural
  operator on Darcy flow.
- Documentation: validation contract with the metadata table, tutorial, and a
  case study on normalization leakage with a runnable demo.
- CI on Python 3.10 through 3.13 (ruff and pytest), plus a build check.
