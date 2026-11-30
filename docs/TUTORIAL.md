# Tutorial: from a trained surrogate to a report

vibe-check does not train anything. You bring a trained model and the data it
was trained and tested on. The package checks them and writes a report.

## Install

```
pip install "vibe-check-ml[viz]"
```

The core needs only numpy. The `viz` extra adds matplotlib for figures.
No check imports a framework: you wrap your model in a plain function.

## What you pass in

A `predict` function that maps a batch of inputs to a batch of outputs, numpy
in, and numpy, torch, or jax out:

```
predict(X) -> y_hat
```

and the data splits: `X_train`, `y_train`, `X_test`, `y_test`, and optionally
`X_val`, `y_val`. `predict` is called once on `X_test` and the result is
shared by the checks. If you have saved predictions for `X_test`, pass them
as `y_pred` instead of `predict`; the error, calibration, constraint, and
export checks then run without the model, and the determinism and speed
checks report SKIP.
Everything else goes in an optional `metadata` dict and turns on more
checks.

## First run

`examples/quickstart.py` is a complete run on a linear least-squares
surrogate for 1-D diffusion. The call that does the work:

```python
report = vc.check(
    predict,
    X_train=u0_train, y_train=ut_train,
    X_test=u0_test, y_test=ut_test,
    metadata={
        "normalization": {"mean": u0_train.mean(0), "std": u0_train.std(0)},
        "speed": {"min_throughput": 1e4},
        "error_field": {"is_field": True},  # the 64 output values are a 1-D field
        "make_figures": True,
    },
)
print(report)
report.to_markdown("report.md")
report.to_html("report.html")
report.to_json("report.json")
```

`normalization` gives the leakage check the scaler statistics you applied, so
it can tell whether they came from the training split alone. `speed` states a
throughput budget, so "fast enough" has a number to compare against. Without
these two keys the corresponding checks report SKIP. `error_field` says the 64
output values are a 1-D field; an output with a single trailing axis could
just as well be unrelated quantities, so `error.field` does not guess and
reports SKIP until told. `make_figures` attaches the figures.

`print(report)` lists one line per check. `to_markdown` writes the same
listing with every metric. `to_html` writes a single self-contained page and,
with `metadata["make_figures"] = True` and the `viz` extra installed, embeds
the figures. `to_json` writes the statuses, metrics, and actions as JSON for
a CI job or a model card. Every format opens with the overall status, how
many checks ran and how many were skipped, and a provenance line: the
vibe-check, numpy, and Python versions, the operating system and machine,
the date, the split sizes, and the input and output shapes.

## Reading the report

Each check returns a `CheckResult` with a `status`, a one-line `summary`, a
`metrics` dict, and, for WARN and FAIL, a one-sentence `action` saying what
to do about it. Every check that ran also states, in one `assumes` sentence,
what it takes for granted, such as Gaussian intervals for the calibration
check. Read those before trusting a PASS. The statuses:

- `PASS`: the check ran and the model met it.
- `WARN`: worth a look, not necessarily wrong.
- `FAIL`: a problem the check is confident about.
- `SKIP`: the check did not have the inputs it needs. Not a pass.
- `ERROR`: the check itself raised.

`report.summary()` returns the worst status across all checks, and
`report.failed` is True when that is FAIL or ERROR. It can gate CI:

```python
if report.failed:
    raise SystemExit("surrogate failed validation")
```

SKIP is not a pass, but it ranks below PASS: a report with one PASS and
eleven SKIPs has the overall status PASS. The overall line says "1 of 12
checks ran, 11 skipped" for that reason. In CI, also assert that the checks
you rely on did not SKIP.

## Running in CI

A pytest test that fails the build on FAIL or ERROR, refuses a silently
skipped check, and leaves the reports behind as artifacts:

```python
import vibecheck as vc

def test_surrogate_is_reliable():
    report = vc.check(predict, X_train=..., y_train=..., X_test=..., y_test=...,
                      metadata=metadata, skip=["speed.inference"])
    report.to_json("report.json")
    report.to_html("report.html")
    skipped = [r.name for r in report.results if r.status is vc.Status.SKIP]
    assert "error.pointwise" not in skipped
    assert not report.failed, "\n" + str(report)
```

`skip` leaves out checks by name; the speed check is the usual one to drop
on a shared runner, where timings mean little. In GitHub Actions, upload the
two files so a reviewer can read them without rerunning:

```yaml
- run: pytest tests/test_surrogate.py
- uses: actions/upload-artifact@v7
  if: always()
  with:
    name: vibe-check-report
    path: |
      report.json
      report.html
```

If the model needs a GPU or a framework the runner does not have, save the
test-set predictions once and pass them as `y_pred`; the checks that need
the model to run (determinism, speed) report SKIP and the rest run from
numpy. The export check runs when the exported model is given, against the
saved predictions.

## Turning on more checks

A check that does not find its inputs in `metadata` returns SKIP, so you turn
a check on by providing what it needs:

```python
metadata = {
    # leakage.normalization: the scaler statistics you applied, to inputs and targets
    "normalization": {"mean": x_train.mean(0), "std": x_train.std(0)},
    "target_normalization": {"mean": y_train.mean(0), "std": y_train.std(0)},
    # calibration.coverage: a predictive std per sample (or return (mean, std) from predict)
    "predicted_std": per_sample_std,
    # constraints.physical: what the outputs must obey
    "constraints": [
        {"type": "positivity"},
        {"type": "sum", "value": 1.0, "axis": -1, "tol": 1e-3},
    ],
    # export.roundtrip: a second callable for the exported model
    "exported_predict": onnx_session_wrapped_as_a_callable,
    # speed.inference: samples per second on a batch, and seconds for one input
    "speed": {"min_throughput": 1e4, "max_latency_s": 1e-3},
    # attach matplotlib figures (off by default)
    "make_figures": True,
    # name the inputs and outputs, so the report says "log10 dt", not "feature 3"
    "feature_names": ["T", "p", "log10 dt"],
    "output_names": ["y1", "y2", "y3"],
}
```

The full list of keys, per check, is the metadata table in
[`VALIDATION_CONTRACT.md`](VALIDATION_CONTRACT.md).

## Thresholds

Each check reads its thresholds from `metadata`, for example
`metadata["drift"] = {"warn_ks": 0.15, "fail_ks": 0.3}`, and records the
thresholds it used in its `metrics`. To leave a check out, name it in
`skip`; a check whose inputs are missing reports SKIP on its own.

## Next steps

The [`examples/`](../examples) directory has four trained surrogates
(Robertson kinetics, the Lorenz system, an FNO on 1-D Burgers, and a 2-D FNO
on Darcy flow), each with a committed report. Use them as templates for your
own model.
