"""Helpers shared by the checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from .core import CheckResult, Status

NEED_PREDICTIONS = "need y_test and predictions (predict with X_test, or y_pred)"

RETURNED_NONE = "predict returned None; it must return the predictions for the batch it is given"

ACTION_PREDICT = (
    "Call predict on a few rows of X_test by hand, fix what fails, and make it return "
    "one output row per input row."
)

ACTION_SHAPE = (
    "Return one prediction per test row in the layout of y_test; a transposed or "
    "flattened output is the usual cause."
)

ACTION_NONFINITE = (
    "Find the inputs that give non-finite outputs; clip or renormalize them, or "
    "restrict the domain."
)


def skip(name: str, reason: str) -> CheckResult:
    """Build a SKIP result for a check whose inputs were absent."""
    return CheckResult(name=name, status=Status.SKIP, summary=f"skipped: {reason}")


def match_shape(a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray | None:
    """Return ``a`` reshaped to ``shape``, or None when the two layouts differ.

    The sample axis (the first) must match, and the other axes must agree
    after dropping size-1 axes: ``(n, 1)`` against ``(n,)`` is accepted, but
    ``(1, n)`` against ``(n, 1)`` and a transposed ``(C, n)`` against
    ``(n, C)`` are not, even though the sizes match.
    """
    shape = tuple(shape)
    if a.shape == shape:
        return a
    if (
        a.ndim >= 1
        and len(shape) >= 1
        and a.shape[0] == shape[0]
        and _squeezed(a.shape[1:]) == _squeezed(shape[1:])
    ):
        return a.reshape(shape)
    return None


def predict_failed(name: str, summary: str) -> CheckResult:
    """Build the FAIL result for a ``predict`` call that raised or returned no array."""
    return CheckResult(name=name, status=Status.FAIL, summary=summary, action=ACTION_PREDICT)


def shape_mismatch(
    name: str, got: tuple[int, ...], want: tuple[int, ...], what: str = "prediction"
) -> CheckResult:
    """Build the FAIL result for an output whose shape cannot be aligned with ``y_test``."""
    return CheckResult(
        name=name,
        status=Status.FAIL,
        summary=f"{what} shape {tuple(got)} does not match y_test shape {tuple(want)}",
        action=ACTION_SHAPE,
    )


def nonfinite_targets(name: str, y_test: np.ndarray) -> CheckResult:
    """Build the FAIL result for a ``y_test`` that holds NaN or inf.

    One such value makes every pooled error NaN, and NaN compares False with
    every threshold, so without this a check would pass on an undefined error.
    """
    n_bad = int(np.sum(~np.isfinite(y_test)))
    return CheckResult(
        name=name,
        status=Status.FAIL,
        summary=f"y_test has {n_bad} NaN or inf value(s) of {y_test.size}",
        action=(
            "Drop the test rows whose targets are NaN or inf, or fix how the targets "
            "were loaded."
        ),
    )


def _squeezed(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return ``shape`` with size-1 axes removed, e.g. ``(n, 1)`` -> ``(n,)``."""
    return tuple(d for d in shape if d != 1)


def same_sample_shape(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> bool:
    """True when two arrays hold samples of the same shape, ignoring size-1 axes."""
    return _squeezed(a_shape[1:]) == _squeezed(b_shape[1:])


def varies(std: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """True where a feature varies: its std is above the rounding noise of its mean.

    The test is relative, so a feature measured in small units (values near
    1e-20, say) still counts as varying; an absolute cutoff would drop it.
    """
    floor = np.maximum(1e-9 * np.abs(mean), np.finfo(float).tiny)
    return np.asarray(std) > floor


def standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and std of ``x``; a constant column gets std 1 so it scales to 0."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    return mu, np.where(varies(sd, mu), sd, 1.0)


def subsample_rows(n: int, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of at most ``cap`` of ``n`` rows, drawn without replacement and kept in order."""
    if n <= cap:
        return np.arange(n)
    return np.sort(rng.choice(n, size=cap, replace=False))


def no_test_rows(context: dict[str, Any]) -> bool:
    """True when ``X_test`` or ``y_test`` was given with zero rows.

    Saved predictions do not count: an empty ``y_pred`` beside a non-empty
    test split is a shape mismatch, not an empty split.
    """
    for key in ("X_test", "y_test"):
        value = context.get(key)
        if value is not None and np.ndim(value) >= 1 and np.shape(value)[0] == 0:
            return True
    return False


def get_array(context: dict[str, Any], key: str) -> np.ndarray | None:
    """Return ``context[key]`` as a float ndarray, or None if it is absent."""
    value = context.get(key)
    if value is None:
        return None
    return np.asarray(_detached(value), dtype=float)


def _detached(value: Any) -> Any:
    """``value`` with ``detach()`` and ``cpu()`` applied where it has them (a torch tensor)."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return value


def holds_complex(value: Any) -> bool:
    """True when ``value`` has complex entries, as a complex dtype or as complex objects."""
    arr = np.asarray(_detached(value))
    if np.iscomplexobj(arr):
        return True
    return arr.dtype == object and any(
        isinstance(v, (complex, np.complexfloating)) for v in arr.flat
    )


def to_numpy(value: Any, *, copy: bool = True) -> np.ndarray:
    """Convert a model output to a float ndarray, a copy unless ``copy`` is False.

    Torch tensors need ``detach()`` and ``cpu()`` first; both are called when
    present, so no framework is imported here. Anything numpy can read works.
    The copy keeps a later call that reuses its output buffer from changing
    this result. Complex values raise ``TypeError``: casting them to float
    would drop the imaginary part.
    """
    arr = np.asarray(_detached(value))
    if holds_complex(arr):
        raise TypeError(
            f"got complex values (dtype {arr.dtype}); pass the real and imaginary parts "
            "as separate outputs"
        )
    return np.array(arr, dtype=float) if copy else np.asarray(arr, dtype=float)


def run_predict(predict: Any, x: Any) -> tuple[np.ndarray | None, Any, str | None]:
    """Call ``predict`` once on ``x``. Returns ``(y_pred, predicted_std, error)``.

    A tuple of two is ``(mean, std)``; a list is one output. A raised call gives
    ``(None, None, "predict raised: ...")``, and a call that returns None,
    as a function with no ``return`` statement does, gives ``RETURNED_NONE``.
    An output that is not a real array (ragged, complex) or that does not have
    one row per input row is an error too, so every check reports it.
    """
    x = np.asarray(_detached(x))
    try:
        out = predict(x)
    except Exception as exc:
        return None, None, f"predict raised: {exc!r}"
    if out is None:
        return None, None, RETURNED_NONE
    try:
        if isinstance(out, tuple) and len(out) == 2:
            mean, std = to_numpy(out[0]), to_numpy(out[1])
        else:
            mean, std = to_numpy(out), None
    except Exception as exc:  # ragged, complex, or too large for a float
        return None, None, f"predict returned an output that is not a real array: {exc!r}"
    if x.ndim >= 1 and x.shape[0] == 1 and mean.ndim == 0:
        mean = mean.reshape(1)  # a squeezed output for one input row is that row
    if x.ndim >= 1 and (mean.ndim == 0 or mean.shape[0] != x.shape[0]):
        return None, None, (
            f"predict returned shape {mean.shape} for {x.shape[0]} input rows; it must "
            "return one output row per input row"
        )
    return mean, std, None


def predictions(context: dict[str, Any]) -> tuple[np.ndarray | None, Any, str | None]:
    """Return ``(y_pred, predicted_std, error)`` for ``X_test``.

    The orchestrator runs ``predict`` once and stores the result in the
    context; a check called on its own gets the same by calling ``predict``
    here. ``predicted_std`` is ``metadata['predicted_std']`` when set, else the
    std from a ``(mean, std)`` return, else None.
    """
    metadata = context.get("metadata") or {}
    std = metadata.get("predicted_std")
    if "y_pred" in context:
        if std is None:
            std = context.get("y_pred_std")
        return context.get("y_pred"), std, context.get("predict_error")
    predict, x_test = context.get("predict"), context.get("X_test")
    if predict is None or x_test is None:
        return None, std, None
    y_pred, tuple_std, error = run_predict(predict, x_test)
    return y_pred, std if std is not None else tuple_std, error


def names(context: dict[str, Any], key: str, n: int, default: str) -> tuple[list[str], str | None]:
    """Names from ``metadata[key]`` when there are exactly ``n``, else ``"<default> j"``.

    The second value is a note for the report when the count does not match.
    """
    given = (context.get("metadata") or {}).get(key)
    fallback = [f"{default} {j}" for j in range(n)]
    if given is None:
        return fallback, None
    if len(given) != n:
        return fallback, f"{key} has {len(given)} entries for {n} {default}s; using indices"
    return [str(s) for s in given], None


def nn_distances(
    a: np.ndarray, b: np.ndarray, *, exclude_self: bool = False, block: int = 2_000_000
) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each row of ``a`` to its nearest row of ``b``, and that row's index.

    Uses ``|a|^2 + |b|^2 - 2 a.b`` on blocks of at most ``block`` distances,
    so memory is bounded by the output block rather than by the feature count.
    With ``exclude_self`` (``a`` is ``b``) each row's match with itself is
    ignored. Rounding in the expansion leaves exact matches at about 1e-7
    rather than 0; recompute from the index when that matters. Empty inputs
    give NaN distances.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dist = np.full(a.shape[0], np.nan)
    index = np.zeros(a.shape[0], dtype=int)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return dist, index
    b_sq = (b * b).sum(axis=1)
    chunk = max(1, block // b.shape[0])
    for start in range(0, a.shape[0], chunk):
        rows = a[start : start + chunk]
        d2 = (rows * rows).sum(axis=1)[:, None] + b_sq[None, :] - 2.0 * rows @ b.T
        if exclude_self:
            d2[np.arange(rows.shape[0]), np.arange(start, start + rows.shape[0])] = np.inf
        j = d2.argmin(axis=1)
        index[start : start + chunk] = j
        dist[start : start + chunk] = np.sqrt(np.clip(d2[np.arange(rows.shape[0]), j], 0.0, None))
    return dist, index


def as_2d(a: np.ndarray) -> np.ndarray:
    """Reshape to ``(n_samples, n_features)`` by flattening trailing axes.

    A zero-row input is reshaped explicitly because ``reshape(0, -1)`` is
    ambiguous in numpy.
    """
    a = np.asarray(a)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    if a.size == 0:
        return a.reshape(a.shape[0], int(np.prod(a.shape[1:])))
    return a.reshape(a.shape[0], -1)


def want_figures(context: dict[str, Any]):
    """Return pyplot when ``metadata['make_figures']`` is set and matplotlib is installed.

    Returns None otherwise. Figures are off by default.
    """
    metadata = context.get("metadata") or {}
    if not metadata.get("make_figures", False):
        return None
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov distance: the largest gap between the two empirical CDFs.

    NaN and inf are left out. Returns NaN if either sample has no finite value.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    a, b = np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)])
    if a.size == 0 or b.size == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))
