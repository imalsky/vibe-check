# API

`vibecheck.__all__` exports four names: `check`, `Report`, `CheckResult`,
and `Status`. Each check is also a function under `vibecheck.checks` that
can be called on its own with the same keyword arguments; its docstring is
its reference. What each field and argument means is in
[`VALIDATION_CONTRACT.md`](VALIDATION_CONTRACT.md); this page lists the
signatures.

## check

```python
check(
    predict=None,
    *,
    X_train=None, y_train=None,
    X_val=None, y_val=None,
    X_test=None, y_test=None,
    y_pred=None,
    metadata=None,
    skip=(),
) -> Report
```

- `predict`: a callable from a batch of inputs to a batch of outputs, or
  to a `(mean, std)` tuple.
- `X_*`, `y_*`: the data splits, one row per sample. Each is optional.
- `y_pred`: saved predictions for `X_test`, in place of `predict`.
- `metadata`: a dict of settings; see [`SETTINGS.md`](SETTINGS.md).
- `skip`: names of checks to leave out, or one name as a string.

Raises `ValueError` or `TypeError` for arguments that cannot be meant; the
contract lists the cases. An exception inside a check is not raised: it is
recorded as an `ERROR` result.

## Report

| member | returns |
|---|---|
| `results` | the list of `CheckResult`, in the order the checks ran |
| `run` | a dict of provenance: versions, platform, timestamp, split sizes, shapes |
| `summary()` | the worst `Status` over the checks; `SKIP` for an empty report |
| `counts()` | a dict from status name to the number of checks with it |
| `failed` | `True` when any check is `FAIL` or `ERROR` |
| `to_markdown(path=None, *, title=...)` | the report as markdown |
| `to_html(path=None, *, title=...)` | the report as one HTML document, with figures embedded |
| `to_json(path=None)` | the report as JSON, without figures |
| `add(result)` | nothing; appends a `CheckResult` |

Each `to_*` method returns the text and also writes it when `path` is
given. `str(report)` is a short listing, one line per check.

## CheckResult

A dataclass with the fields `name`, `status`, `summary`, `metrics`,
`details`, `figures`, `action`, and `assumes`.

## Status

An enum with the members `PASS`, `WARN`, `FAIL`, `SKIP`, and `ERROR`. Its
`rank` property orders them by severity: `SKIP`, `PASS`, `WARN`, `FAIL`,
`ERROR`.
