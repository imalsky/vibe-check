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
data and checks it. It needs nothing beyond numpy.

```python
import numpy as np

import vibecheck as vc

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
    },
)
print(report)
report.to_markdown("report.md")
report.to_html("report.html")
```

Running it prints:

```
vibe-check: PASS
  leakage.normalization: PASS - normalization statistics match the train-only statistics
  leakage.split_overlap: PASS - no duplicate or near-duplicate rows detected across splits
  distribution.coverage: PASS - 1.0% of test points outside the training domain (within tolerance)
  distribution.drift: PASS - train and held-out marginals are close (max KS 0.11)
  error.pointwise: PASS - RMSE 0.09773, skill 0.93
  error.field: SKIP - skipped: output is not a spatial field (field size 2)
  calibration.coverage: SKIP - skipped: no predicted uncertainty (return (mean, std) or set metadata['predicted_std'])
  constraints.physical: SKIP - skipped: need predict, X_test, and metadata['constraints']
  export.roundtrip: SKIP - skipped: need predict, X_test, and metadata['exported_predict']
  speed.inference: PASS - within budget: 85726821 samples/s, 1.17e-08s/sample
```

Each line is one check. PASS, WARN, and FAIL mean the check ran. SKIP means
the check did not have the inputs it needs, and the line says what to pass to
turn it on. The speed numbers depend on the machine. The script also writes
`report.md` (every metric behind each line) and `report.html` (one
self-contained page; set `metadata["make_figures"] = True` to embed figures).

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
