# Recipes

Short wrappers that turn a model into the `predict` callable vibe-check
needs, and the `metadata` that turns on each check. `predict` takes a numpy
batch and returns a numpy, torch, or jax batch; vibe-check converts the
result, and one call on `X_test` is shared by the checks.

## Wrapping a model as `predict`

PyTorch:

```python
import numpy as np
import torch

model.eval()
device = next(model.parameters()).device

def predict(x):
    with torch.no_grad():
        out = model(torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device))
    return out.cpu().numpy()
```

Returning the tensor itself also works; vibe-check calls `detach()` and
`cpu()` on whatever comes back.

JAX:

```python
import jax.numpy as jnp

def predict(x):
    return np.asarray(apply_fn(params, jnp.asarray(x)))
```

scikit-learn, with a scaler fit on the training split only:

```python
def predict(x):
    return model.predict(scaler.transform(x))

metadata["normalization"] = {"mean": scaler.mean_, "std": scaler.scale_}
```

The `normalization` entry lets `leakage.normalization` tell whether those
statistics came from the training split or from all the data.

ONNX Runtime, as the exported model for `export.roundtrip`:

```python
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")
input_name = session.get_inputs()[0].name

def exported_predict(x):
    return session.run(None, {input_name: np.asarray(x, dtype=np.float32)})[0]

metadata["exported_predict"] = exported_predict
```

An ensemble, returning `(mean, std)`:

```python
def predict(x):
    outputs = np.stack([member(x) for member in members])
    return outputs.mean(axis=0), outputs.std(axis=0)
```

The mean goes to every check and the std to `calibration.coverage`.

A predictive std from validation residuals, when the model has none:

```python
residuals = predict(X_val) - y_val
metadata["predicted_std"] = np.broadcast_to(residuals.std(axis=0), y_test.shape)
```

This is what the Lorenz example does. The calibration check reads the std as
Gaussian one, two, and three sigma intervals, so a std from residuals gives
the coverage of a model that assumes its validation error is typical.

## Field inputs and outputs

Arrays of shape `(n, C, H, W)` work as they are. What each check does with
them:

- `distribution.coverage` switches to nearest-neighbour distances, since a
  per-gridpoint envelope means nothing when there are more grid points than
  training samples. `distribution.drift` corrects its threshold for the
  number of grid points.
- `leakage.normalization` accepts per-channel statistics, for example
  `{"mean": X_train.mean(axis=(0, 2, 3)), "std": X_train.std(axis=(0, 2, 3))}`,
  as well as per-gridpoint ones.
- `error.pointwise` reports RMSE per channel (axis 1); `error.field` pools
  the channels, draws the worst sample's first channel as true / predicted /
  percent-error maps, and reports the error in three wavenumber bands.
- `error.by_input` bins the error by per-sample input summaries (mean, std,
  min, max) instead of by grid point.

## Running without the model

Save the test-set predictions once, then run the checks on any machine:

```python
np.save("y_pred.npy", predict(X_test))
```

```python
report = vc.check(
    y_pred=np.load("y_pred.npy"),
    X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
    metadata=metadata,
)
```

`model.determinism`, `export.roundtrip`, and `speed.inference` need the model
and report SKIP; the rest run from numpy. This is the path for a CI runner
without a GPU or the training framework, and for a reviewer who has the
arrays but not the weights.

## Leaving checks out

```python
report = vc.check(predict, skip=["speed.inference"], ...)
```

A check whose inputs are missing reports SKIP on its own; `skip` is for
checks that would run but should not, such as the speed check on a shared
runner.

## Which metadata key turns on which check

| key | check | what to pass |
|---|---|---|
| `normalization` | `leakage.normalization` | the mean and std you applied to the inputs |
| `predicted_std` | `calibration.coverage` | a predictive std per test sample, or a scalar |
| `constraints` | `constraints.physical` | a list such as `[{"type": "positivity"}, {"type": "sum", "value": 1.0}]` |
| `exported_predict` | `export.roundtrip` | a second callable for the exported model |
| `speed` | `speed.inference` | `{"min_throughput": samples_per_second}` or `{"max_latency_s": seconds}` |
| `make_figures` | every check that draws | `True` (needs the `viz` extra) |

The checks not listed run whenever the arrays they need are present. The
thresholds every check reads, and their defaults, are in the metadata table
of [`VALIDATION_CONTRACT.md`](VALIDATION_CONTRACT.md).
