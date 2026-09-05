# Changelog

Notable changes are recorded here. The project follows semantic versioning.
While the major version is 0 the public API may change.

## 0.1.0 (unreleased)

First functional release.

- Core types: `Status`, `CheckResult` (with a one-sentence `action` on every
  WARN and FAIL), `Report` (`to_markdown`, `to_html` with embedded figures,
  `to_json`, a provenance `run` block, `summary()` and `failed` for CI
  gating), and the `check` orchestrator. `predict` is called once on
  `X_test` and shared by the checks; it may return torch or jax arrays, or a
  `(mean, std)` pair. Saved predictions can be passed as `y_pred` instead of
  `predict`, and `skip` leaves out checks by name. A check that raises is
  recorded as ERROR. Unknown `metadata` keys warn, at the top level and inside
  each dict-valued entry.
- Twelve checks: `leakage.normalization`, `leakage.split_overlap`,
  `distribution.coverage`, `distribution.drift`, `error.pointwise`,
  `error.field`, `error.by_input`, `calibration.coverage`,
  `constraints.physical`, `model.determinism`, `export.roundtrip`,
  `speed.inference`. Each returns SKIP when its inputs are missing and reads
  its thresholds from `metadata`.
  The distribution checks scale their default thresholds with sample size
  and feature count; coverage switches to nearest-neighbour distances when
  features outnumber training rows, as for spatial fields. Normalization
  statistics may be per feature or per channel. `error.field` reports the
  error in three wavenumber bands on outputs with two or more trailing axes
  (a `(n, L)` output is a field only when `is_field` says so);
  `error.by_input` finds the region of input space where the error
  concentrates and skips constant input features. `leakage.normalization`
  accepts a std computed with ddof 0 or 1.
- Reports name the physical variables when `feature_names` and `output_names`
  are given, list the features that extrapolate and the ten worst channels of
  a wide output, and order their sections worst first.
- Four examples with committed reports: Robertson stiff kinetics, the Lorenz
  system, a Fourier neural operator on 1-D Burgers, and a 2-D Fourier neural
  operator on Darcy flow.
- Documentation: validation contract with the metadata table, tutorial, and a
  case study on normalization leakage with a runnable demo.
- CI on Python 3.10 through 3.13 (ruff and pytest), plus a build check.
