"""Constraint check: user-declared physical constraints on the outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import ACTION_SHAPE, no_test_rows, predict_failed, predictions, skip
from ..core import CheckResult, Status


def physical(**context: Any) -> CheckResult:
    """Test user-declared physical constraints against the surrogate's outputs.

    Constraints are listed in ``metadata['constraints']``, each a dict with a
    ``type`` and its parameters. Supported types:

    - ``positivity`` / ``nonnegative``: values are >= 0.
    - ``bounds``: ``low`` <= values <= ``high``.
    - ``sum`` / ``conservation``: values sum to ``value`` (default 1.0) along
      ``axis`` (default last), e.g. mass fractions. A 1-D output ``(n,)`` is
      one value per sample, so by default each value is its own sum.
    - ``monotonic`` / ``monotonicity``: values are non-decreasing
      (``increasing=True``, default) or non-increasing along ``axis``.
    - ``symmetry``: values equal their reverse along ``axis``.

    Every type accepts an absolute ``tol`` (default 1e-6, or 1e-3 for ``sum``,
    since a learned model never sums exactly), an optional
    ``channels`` list (with ``channel_axis``, default last) to restrict which
    outputs it applies to, and a ``name`` for the report. Per-constraint
    violation fractions are reported as
    ``constraint_<name>_violation_fraction`` and the tolerance used as
    ``constraint_<name>_tol``. A NaN or inf output counts as a violation of
    every constraint that covers it. The verdict is on the worst
    per-constraint violation fraction: above ``fail_frac`` (default 0.01,
    under ``metadata['constraints_config']``) -> FAIL, any smaller violation ->
    WARN, none -> PASS. An unknown ``type`` raises ``ValueError``, which the
    orchestrator records as ERROR, so a misspelled constraint is never
    reported as satisfied. Needs ``metadata['constraints']`` and predictions;
    SKIPs otherwise.
    """
    name = "constraints.physical"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    specs = metadata.get("constraints")
    cfg = metadata.get("constraints_config") or {}
    fail_frac = float(cfg.get("fail_frac", 0.01))
    if not specs:
        return skip(name, "need metadata['constraints'] and predictions")
    y_hat, _, error = predictions(context)
    if error:
        return predict_failed(name, error)
    if y_hat is not None and y_hat.shape[:1] == (0,):
        n_test = max((np.shape(context[k])[0] for k in ("X_test", "y_test")
                      if context.get(k) is not None and np.ndim(context[k])), default=0)
        if n_test:
            return CheckResult(
                name=name, status=Status.FAIL,
                summary=f"predictions have 0 rows for {n_test} test rows",
                action=ACTION_SHAPE,
            )
        return skip(name, "no test rows")
    if y_hat is None:
        return skip(
            name,
            "need metadata['constraints'] and predictions (predict with X_test, or y_pred)",
        )

    if y_hat.ndim == 1:
        y_hat = y_hat[:, None]  # one value per sample; the last axis must not be the samples
    unknown = sorted({str(spec.get("type")) for spec in specs} - set(_TYPES))
    if unknown:
        raise ValueError(
            f"unknown constraint type(s) {', '.join(unknown)}; "
            f"the types are {', '.join(sorted(_TYPES))}"
        )

    metrics: dict[str, float] = {}
    detail_lines = []
    worst_frac = 0.0
    n_nonfinite = int(np.sum(~np.isfinite(y_hat)))
    for i, spec in enumerate(specs):
        label = spec.get("name") or f"{spec['type']}_{i}"
        tol = _tolerance(spec)
        n_viol, n_total, max_mag = _eval_constraint(y_hat, spec, tol)
        frac = n_viol / n_total if n_total else 0.0
        worst_frac = max(worst_frac, frac)
        metrics[f"constraint_{label}_violation_fraction"] = frac
        metrics[f"constraint_{label}_tol"] = tol
        detail_lines.append(
            f"- {label}: {n_viol}/{n_total} violations beyond tolerance {tol:g} "
            f"(fraction {frac:.3g}, max magnitude {max_mag:.3g})"
        )
    if n_nonfinite:
        detail_lines.append(
            f"{n_nonfinite} output value(s) are NaN or inf; each counts as a violation."
        )

    metrics["max_violation_fraction"] = worst_frac
    metrics["fail_frac"] = fail_frac
    details = "\n".join(detail_lines)

    action = (
        "Enforce the constraint in the model (a projection or output layer) or "
        "postprocess the outputs, and say which in the model's documentation."
    )
    if worst_frac > fail_frac:
        status = Status.FAIL
        summary = f"declared constraints violated (worst {worst_frac:.1%} of values)"
    elif worst_frac > 0:
        status = Status.WARN
        summary = f"minor constraint violations (worst {worst_frac:.2%} of values)"
    else:
        status = Status.PASS
        summary = "all declared physical constraints satisfied"
        action = ""

    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics, details=details,
        action=action,
    )


physical.check_name = "constraints.physical"
physical.assumes = (
    "Only the constraints declared in metadata are tested, each at its absolute "
    "tolerance."
)


def _select(y: np.ndarray, spec: dict) -> np.ndarray:
    """Restrict ``y`` to the constraint's channels, if any were named."""
    channels = spec.get("channels")
    if channels is None:
        return y
    return np.take(y, np.asarray(channels), axis=int(spec.get("channel_axis", -1)))


# Each constraint type and its aliases.
_TYPES = (
    "positivity", "nonnegative", "bounds", "sum", "conservation",
    "monotonic", "monotonicity", "symmetry",
)


def _tolerance(spec: dict) -> float:
    """The absolute tolerance of a constraint: ``spec['tol']``, else the type's default."""
    default = 1e-3 if spec["type"] in ("sum", "conservation") else 1e-6
    return float(spec.get("tol", default))


def _eval_constraint(y: np.ndarray, spec: dict, tol: float) -> tuple[int, int, float]:
    """Return ``(n_violations, n_total, max_magnitude)`` for one known constraint.

    Each branch computes, for every place the constraint is checked, how far
    the outputs are from satisfying it (``excess``, at most 0 when satisfied)
    and whether the outputs it involves are finite (``finite``). A place
    counts as satisfied only when its outputs are finite and its excess is
    within ``tol``, so NaN and inf outputs are violations even where the
    excess alone would hide them (an infinite value is "positive").
    """
    ctype = spec["type"]
    vals = _select(y, spec)
    axis = int(spec.get("axis", -1))
    finite_vals = np.isfinite(vals)
    if ctype in ("positivity", "nonnegative"):
        excess, finite = -vals, finite_vals
    elif ctype == "bounds":
        low = float(spec.get("low", -np.inf))
        high = float(spec.get("high", np.inf))
        with np.errstate(invalid="ignore"):
            excess = np.maximum(low - vals, vals - high)  # -inf with no bounds: satisfied
        finite = finite_vals
    elif ctype in ("sum", "conservation"):
        excess = np.abs(vals.sum(axis=axis) - float(spec.get("value", 1.0)))
        finite = finite_vals.all(axis=axis)
    elif ctype in ("monotonic", "monotonicity"):
        if vals.shape[axis] < 2:
            # Nothing to order along a length-1 axis; only non-finite values can violate.
            excess, finite = np.zeros(vals.shape), finite_vals
        else:
            diffs = np.diff(vals, axis=axis)
            excess = -diffs if bool(spec.get("increasing", True)) else diffs
            n = vals.shape[axis]
            finite = (np.take(finite_vals, range(1, n), axis=axis)
                      & np.take(finite_vals, range(n - 1), axis=axis))
    else:  # symmetry
        excess = np.abs(vals - np.flip(vals, axis=axis))
        finite = finite_vals & np.flip(finite_vals, axis=axis)
    with np.errstate(invalid="ignore"):
        excess = np.maximum(excess, 0.0)  # NaN stays NaN
        satisfied = finite & (excess <= tol)
    magnitude = np.where(finite & np.isfinite(excess), excess, np.inf)
    return int(np.sum(~satisfied)), int(satisfied.size), _max0(magnitude)


def _max0(a: np.ndarray) -> float:
    return float(a.max()) if a.size else 0.0
