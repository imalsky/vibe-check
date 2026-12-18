# Architecture

A map of the code: what each module holds and what calls it. The
interface the checks follow is in
[`VALIDATION_CONTRACT.md`](VALIDATION_CONTRACT.md).

## Package

`src/vibecheck/` depends on numpy only.

| module | holds | called by |
|---|---|---|
| `__init__.py` | the public names: `check`, `Report`, `CheckResult`, `Status` | the user |
| `core.py` | the three types, the `check` entry point, the registry of checks, the list of known `metadata` keys, and the markdown, HTML, and JSON renderers | the user, and every check module for the types |
| `checks/leakage.py` | `normalization`, `split_overlap` | `core.check` |
| `checks/distribution.py` | `coverage`, `drift` | `core.check` |
| `checks/error.py` | `pointwise`, `field`, `by_input` | `core.check` |
| `checks/calibration.py` | `coverage` | `core.check` |
| `checks/constraints.py` | `physical` | `core.check` |
| `checks/model.py` | `determinism` | `core.check` |
| `checks/export.py` | `roundtrip` | `core.check` |
| `checks/speed.py` | `inference` | `core.check` |
| `_utils.py` | helpers shared by the checks: the single `predict` call, conversion of model outputs to numpy, shape matching, nearest-neighbour distances, the KS distance, and the stock SKIP and FAIL results | the check modules and `core.check` |
| `_plot.py` | figure conventions: palette, panels, colorbars, legend placement | the checks that draw figures |

## One run

`core.check` does the following, in order.

1. Refuses arguments that cannot be meant: an unknown name in `skip`, a
   `metadata` that is not a dict, mismatched row counts, complex values,
   a NaN threshold. Unknown top-level `metadata` keys give a warning.
2. Gets the predictions for `X_test` once: `y_pred` if it was passed,
   else one call to `predict` through `_utils.run_predict`. A call that
   raises is kept as an error string, not raised.
3. Builds the context, one dict holding `predict`, the six arrays, the
   predictions, the predicted std, the error string, and `metadata`.
4. Records the provenance in `Report.run`.
5. Calls each function in `_REGISTERED_CHECKS` with the context as
   keyword arguments, except those named in `skip`. A check that raises
   becomes an `ERROR` result and the run goes on.

A check is a function that takes the context and returns a `CheckResult`.
It carries two attributes: `check_name`, its identifier in reports and in
`skip`, and `assumes`, the sentence the report prints under its result.
The checks do not call each other. They run in registry order, which is
also the order of the tables in the README and the contract.

## Imports

`core.py` defines the types and then imports the check modules inside
`_register_default_checks`, because each check module imports the types
from `core.py`. For the same reason `check` imports `_utils` inside the
function.

matplotlib is never imported at module load. `_utils.want_figures`
imports it when `metadata["make_figures"]` is set, and the checks pass
pyplot on to `_plot.py`. No module imports torch, jax, or onnx:
`_utils.to_numpy` calls `detach()` and `cpu()` on an output that has them.

## Outside the package

- `tests/`: the tests of each check, plus the argument checks, the
  renderers, an end-to-end run, and `test_docs.py`, which fails when the
  tables in the README and the contract drift from the registry and the
  known `metadata` keys.
- `examples/`: `quickstart.py` and four trained surrogates, each with a
  `run.py` and a committed `report.md`. Framework code lives here, not in
  the package.
- `docs/case_study/leakage_demo.py`: the script behind the normalization
  leakage case study.
