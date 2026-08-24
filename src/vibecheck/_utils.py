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
