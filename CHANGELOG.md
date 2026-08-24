# Changelog

Notable changes are recorded here. The project follows semantic versioning.
While the major version is 0 the public API may change.

## 0.1.0 (unreleased)

First functional release.

- Core types: `Status`, `CheckResult`, `Report` (`to_markdown`, `to_html` with
  embedded figures, `summary()` for CI gating), and the `check` orchestrator.
  A check that raises is recorded as ERROR. Unknown top-level `metadata` keys
  raise a `UserWarning`.
- Ten checks: `leakage.normalization`, `leakage.split_overlap`,
  `distribution.coverage`, `distribution.drift`, `error.pointwise`,
  `error.field`, `calibration.coverage`, `constraints.physical`,
  `export.roundtrip`, `speed.inference`. Each returns SKIP when its inputs are
  missing and reads its thresholds from `metadata`. The distribution checks
  scale their default thresholds with sample size.
- Three examples with committed reports: Robertson stiff kinetics, the Lorenz
  system, and a Fourier neural operator on Burgers.
- Documentation: validation contract with the metadata table, tutorial, and a
  case study on normalization leakage with a runnable demo.
- CI on Python 3.10, 3.11, and 3.12 (ruff and pytest), plus a build check.
