# Contributing

Different scientific domains need different reliability checks, and the
current set comes from one group's experience. The most useful contribution
is telling us which checks are missing, too narrow, or too expensive for
routine use. Open an issue; there is a "Diagnostic request or feedback"
template.

## Development

```
pip install -e ".[dev,viz]"
ruff check .
pytest
```

## Adding a check

1. Implement it in the right module under `src/vibecheck/checks/`. Follow
   `docs/VALIDATION_CONTRACT.md`: accept the orchestrator context, return a
   `CheckResult`, and return `SKIP` when required inputs are missing.
2. Register it in `vibecheck.core._REGISTERED_CHECKS`.
3. Add a test with a case that should PASS and a case that should FAIL.
4. In the docstring, state what the check assumes and what WARN and FAIL mean.

The core depends only on numpy. Plotting lives behind the `viz` extra. No
check imports a framework: the user wraps the model in a callable, and
`vibecheck._utils.to_numpy` converts torch and jax outputs without importing
either.
