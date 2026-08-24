# vibe-check

Reliability checks for machine-learning surrogates in scientific software.

A surrogate (an emulator, neural operator, or learned solver component) is
usually judged by its average test error. That number can hide problems: the
model may be extrapolating outside its training data, the preprocessing may
have leaked test data, or the outputs may break a physical constraint.
vibe-check takes a `predict` function and your data splits, runs ten checks,
and writes a report that someone who did not train the model can read.

This work is supported by the US Research Software Sustainability Institute
(URSSI) via grant G-2022-19347 from the Sloan Foundation.

## Install

The package is not on PyPI yet. Clone the repository and install it in place:

```
git clone https://github.com/imalsky/vibe-check.git
cd vibe-check
pip install -e ".[viz]"
```

The core needs only numpy. The `viz` extra adds matplotlib for report figures.
The distribution is named `vibe-check`; the module you import is `vibecheck`.

## Example

`examples/quickstart.py` fits a linear least-squares surrogate to synthetic
data and checks it. It needs numpy and matplotlib.

```python
import pathlib

import matplotlib.style
import numpy as np

import vibecheck as vc

matplotlib.style.use(pathlib.Path(__file__).with_name("science.mplstyle"))

rng = np.random.default_rng(0)
w_true = rng.normal(size=(4, 2))


def sample(n):
    x = rng.normal(size=(n, 4))
    y = x @ w_true + rng.normal(0.0, 0.1, size=(n, 2))
    return x, y


x_train, y_train = sample(400)
x_test, y_test = sample(200)
w_fit, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)


def predict(x):
    return np.asarray(x) @ w_fit


report = vc.check(
    predict,
    X_train=x_train, y_train=y_train,
    X_test=x_test, y_test=y_test,
    metadata={
        "normalization": {"mean": x_train.mean(0), "std": x_train.std(0)},
        "speed": {"min_throughput": 1e4},
        "make_figures": True,
    },
)
print(report)
report.to_markdown("report.md")
report.to_html("report.html")

error = next(r for r in report.results if r.name == "error.pointwise")
error.figures[0].savefig("predicted_vs_true.png")
```

The script prints one line per check (SKIP means the check did not get the
inputs it needs, and the line names them) and writes `report.md`,
`report.html`, and the `error.pointwise` figure below: predicted against true
test values.

![Predicted against true test values for the least-squares surrogate](docs/figures/quickstart_predicted_vs_true.png)

## What it checks

| check | what it detects |
|---|---|
| `leakage.normalization` | scaler statistics fit on test or full data instead of train only |
| `leakage.split_overlap` | duplicate or near-duplicate rows across train, validation, and test |
| `distribution.coverage` | test inputs outside the training domain |
| `distribution.drift` | drift between the train, validation, and test marginals |
| `error.pointwise` | RMSE, skill, predicted vs true, residuals, per-channel error |
| `error.field` | true, predicted, and percent-error maps for spatial fields |
| `calibration.coverage` | stated uncertainty vs observed coverage of 1, 2, and 3 sigma intervals |
| `constraints.physical` | conservation, positivity, monotonicity, symmetry, bounds |
| `export.roundtrip` | whether an exported model reproduces the in-memory one |
| `speed.inference` | throughput and latency against a stated budget |

## Worked examples

Three small trained surrogates with committed reports, one per common shape
of scientific ML model:

- `examples/robertson`: Robertson stiff chemical kinetics, a state-to-state
  MLP ([report](examples/robertson/report.md)).
- `examples/lorenz`: the Lorenz system, an MLP that predicts the next several
  states ([report](examples/lorenz/report.md)).
- `examples/fno_burgers`: a Fourier neural operator on 1-D Burgers, a
  spatial-field model ([report](examples/fno_burgers/report.md)).

`examples/README.md` says how to run them.

## Documentation

- [`docs/TUTORIAL.md`](docs/TUTORIAL.md): from a trained model to a report,
  and how to turn on more checks.
- [`docs/VALIDATION_CONTRACT.md`](docs/VALIDATION_CONTRACT.md): the interface
  every check follows and the `metadata` keys each one reads.
- [`docs/CASE_STUDY_normalization_leakage.md`](docs/CASE_STUDY_normalization_leakage.md):
  how a scaler fit on the full dataset inflates test accuracy, with a runnable
  demo.

## Status

Version 0.1.0 is prepared but not yet tagged or published. The public API may
change before 1.0. See `CHANGELOG.md`.

## License

MIT. See `LICENSE`.
