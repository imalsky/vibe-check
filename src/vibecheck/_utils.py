"""Helpers shared by the checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from .core import CheckResult, Status


def skip(name: str, reason: str) -> CheckResult:
    """Build a SKIP result for a check whose inputs were absent."""
    return CheckResult(name=name, status=Status.SKIP, summary=f"skipped: {reason}")


def get_array(context: dict[str, Any], key: str) -> np.ndarray | None:
    """Return ``context[key]`` as a float ndarray, or None if it is absent."""
    value = context.get(key)
    if value is None:
        return None
    return np.asarray(value, dtype=float)


def to_numpy(value: Any) -> np.ndarray:
    """Convert a model output to a float ndarray.

    Torch tensors need ``detach()`` and ``cpu()`` first; both are called when
    present, so no framework is imported here. Anything numpy can read works.
    """
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=float)


def run_predict(predict: Any, x: Any) -> tuple[np.ndarray | None, Any, str | None]:
    """Call ``predict`` once on ``x``. Returns ``(y_pred, predicted_std, error)``.

    A ``(mean, std)`` return is split into the first two. A raised call gives
    ``(None, None, "predict raised: ...")``.
    """
    try:
        out = predict(np.asarray(x))
    except Exception as exc:
        return None, None, f"predict raised: {exc!r}"
    if isinstance(out, (tuple, list)) and len(out) == 2:
        return to_numpy(out[0]), to_numpy(out[1]), None
    return to_numpy(out), None, None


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

    Returns NaN if either sample is empty.
    """
    a = np.sort(np.asarray(a, dtype=float).ravel())
    b = np.sort(np.asarray(b, dtype=float).ravel())
    if a.size == 0 or b.size == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))
