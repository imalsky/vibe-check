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
2. Give the function two attributes: `check_name`, its stable identifier
   (`"family.name"`), and `assumes`, one sentence on what it takes for
   granted, which the report prints under every result that ran.
3. Add it to the list in `_register_default_checks()` in
   `src/vibecheck/core.py`.
4. Add a row for it to the check tables in `README.md` and
   `docs/VALIDATION_CONTRACT.md`; `tests/test_docs.py` fails until both
   match the registry.
5. If it reads new `metadata` keys, add them to `_METADATA_KEYS` in
   `core.py`, to the `check` docstring, and to the metadata table in the
   contract. Unknown keys warn, so a key left out of `_METADATA_KEYS` makes
   every user's run warn.
6. Add a test with a case that should PASS and a case that should FAIL.
7. In the docstring, state what the check assumes and what WARN and FAIL mean.

The core depends only on numpy. Plotting lives behind the `viz` extra. No
check imports a framework: the user wraps the model in a callable, and
`vibecheck._utils.to_numpy` converts torch and jax outputs without importing
either.
