# vibe-check

Reliability checks for machine-learning surrogates in scientific software.

A surrogate (an emulator, neural operator, or learned solver component) is
usually judged by its average test error. That number can hide problems: the
model may be extrapolating outside its training data, the preprocessing may
have leaked test data, or the outputs may break a physical constraint.
vibe-check takes a `predict` function (or saved predictions) and your data
splits, runs twelve checks, and writes a report that someone who did not
train the model can read.

This work is supported by the US Research Software Sustainability Institute
(URSSI) via grant G-2022-19347 from the Sloan Foundation.

## Install

```
pip install "vibe-check-ml[viz]"
```

The core needs only numpy. The `viz` extra adds matplotlib for report figures.
The distribution is named `vibe-check-ml`; the module you import is `vibecheck`.
To work on the code, clone the repository and run `pip install -e ".[dev,viz]"`.
The unrelated PyPI package `vibecheck` also installs a module named `vibecheck`,
so do not install both in one environment.

## Example

`examples/quickstart.py` is the smallest complete run: a linear least-squares
surrogate for 1-D diffusion. It maps an initial field on a 64-point periodic
grid to the field the heat equation produces at a later time, with observation
noise on the targets. The solution operator of the heat equation is a matrix,
so least squares is a fair surrogate for it. The script needs numpy and
matplotlib.

The check itself is one call. `predict` is the fitted surrogate, and the
metadata names the input scaler the model used, a throughput budget, and the
fact that the 64 outputs are a 1-D field:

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

The script prints one line per check (SKIP means the check did not get the
inputs it needs, and the line names them) and an overall status that says
how many checks ran. It writes `report.md`, `report.html`, and
`report.json`, and draws the figure below. On the left, one test field
diffuses from `u(x, 0)` to `u(x, T)` and the surrogate lies over it. On the
right, predicted against true across the whole test set.

![One test field before and after diffusion with the surrogate over it, and predicted against true test values](https://raw.githubusercontent.com/imalsky/vibe-check/main/docs/figures/quickstart.png)

## What it checks

| check | what it detects |
|---|---|
| `leakage.normalization` | input or target scaler statistics fit on test or full data instead of train only |
| `leakage.split_overlap` | duplicate or near-duplicate rows across train, validation, and test |
| `distribution.coverage` | test inputs outside the training domain, with a coverage map |
| `distribution.drift` | drift between the train, validation, and test marginals |
| `error.pointwise` | RMSE and skill per output channel, predicted vs true, residuals |
| `error.field` | true, predicted, and percent-error maps for spatial fields, and error by wavenumber band |
| `error.by_input` | where in input space the error concentrates: the worst quantile bin, or value of a flag, against the rest |
| `calibration.coverage` | stated uncertainty vs observed coverage of 1, 2, and 3 sigma intervals, and the tails beyond 3 sigma |
| `constraints.physical` | conservation, positivity, monotonicity, symmetry, bounds |
| `model.determinism` | outputs that change between calls or with the batch size: dropout or batch-norm left in training mode |
| `export.roundtrip` | whether an exported model reproduces the in-memory one |
| `speed.inference` | batch throughput and single-input latency against a stated budget |

## Worked examples

Four small trained surrogates with committed reports, one per common shape
of scientific ML model:

- `examples/robertson`: Robertson stiff chemical kinetics, a state-to-state
  MLP ([report](https://github.com/imalsky/vibe-check/blob/main/examples/robertson/report.md)).
- `examples/lorenz`: the Lorenz system, an MLP that predicts the next several
  states ([report](https://github.com/imalsky/vibe-check/blob/main/examples/lorenz/report.md)).
- `examples/fno_burgers`: a Fourier neural operator on 1-D Burgers, a
  spatial-field model ([report](https://github.com/imalsky/vibe-check/blob/main/examples/fno_burgers/report.md)).
- `examples/darcy_2d`: a 2-D Fourier neural operator on Darcy flow, a
  2-D field model with a positivity constraint
  ([report](https://github.com/imalsky/vibe-check/blob/main/examples/darcy_2d/report.md)).

`examples/README.md` says how to run them. The Darcy report's worst test
sample, as `error.field` draws it: the true pressure field, the predicted
field on the same colour scale, and the percent error.

<p>
<img src="https://raw.githubusercontent.com/imalsky/vibe-check/main/docs/figures/darcy_true.png" width="32%" alt="True pressure field of the worst Darcy test sample">
<img src="https://raw.githubusercontent.com/imalsky/vibe-check/main/docs/figures/darcy_predicted.png" width="32%" alt="Predicted pressure field of the same sample, on the same colour scale">
<img src="https://raw.githubusercontent.com/imalsky/vibe-check/main/docs/figures/darcy_error.png" width="32%" alt="Percent error of the prediction for the same sample">
</p>

## Documentation

- [`docs/TUTORIAL.md`](https://github.com/imalsky/vibe-check/blob/main/docs/TUTORIAL.md): from a trained model to a report,
  how to turn on more checks, and how to gate CI.
- [`docs/RECIPES.md`](https://github.com/imalsky/vibe-check/blob/main/docs/RECIPES.md): wrapping PyTorch, JAX, scikit-learn,
  and ONNX models as `predict`, field-shaped arrays, and running from saved
  predictions.
- [`docs/VALIDATION_CONTRACT.md`](https://github.com/imalsky/vibe-check/blob/main/docs/VALIDATION_CONTRACT.md): the interface
  every check follows and the `metadata` keys each one reads.
- [`docs/CASE_STUDY_normalization_leakage.md`](https://github.com/imalsky/vibe-check/blob/main/docs/CASE_STUDY_normalization_leakage.md):
  how a scaler fit on the full dataset inflates test accuracy, with a runnable
  demo.
- [`docs/RELEASING.md`](https://github.com/imalsky/vibe-check/blob/main/docs/RELEASING.md): the release checklist.

## Related tools

[deepchecks](https://github.com/deepchecks/deepchecks) and
[Evidently](https://github.com/evidentlyai/evidently) test tabular data and
models in pandas. [uncertainty-toolbox](https://github.com/uncertainty-toolbox/uncertainty-toolbox)
scores predictive uncertainty and [MAPIE](https://github.com/scikit-learn-contrib/MAPIE)
builds conformal intervals. [PDEBench](https://github.com/pdebench/PDEBench)
and [The Well](https://github.com/PolymathicAI/the_well) benchmark PDE
surrogates on their own datasets, and
[diagnostics_for_physics](https://github.com/lennonshikhman/diagnostics_for_physics)
audits the physical structure of learned PDE time-steppers. None of them
takes a bare `predict` function with numpy splits and reports leakage,
coverage, calibration, constraints, export, and speed together; that is
the gap vibe-check fills.

## Status

The current version, 0.1.1, was released on 2026-11-30. The public API may
change before 1.0. See `CHANGELOG.md`.

## Citing

Cite the archived software with
[doi:10.5281/zenodo.24697057](https://doi.org/10.5281/zenodo.24697057),
which covers every version; version 0.1.0 alone is
[doi:10.5281/zenodo.24697058](https://doi.org/10.5281/zenodo.24697058).
`CITATION.cff` holds the full citation.

## License

MIT. See `LICENSE`.
