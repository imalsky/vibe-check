"""Calibration check: stated uncertainty against observed coverage."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._plot import CYC, INK, MS, RED, legend, panels
from .._utils import (
    ACTION_NONFINITE,
    NEED_PREDICTIONS,
    get_array,
    match_shape,
    no_test_rows,
    nonfinite_targets,
    predict_failed,
    predictions,
    shape_mismatch,
    skip,
    want_figures,
)
from ..core import CheckResult, Status


def coverage(**context: Any) -> CheckResult:
    """Compare a surrogate's stated uncertainty against its empirical coverage.

    The surrogate must supply a predictive standard deviation, either by having
    ``predict`` return a ``(mean, std)`` tuple, or via
    ``metadata['predicted_std']`` (an array aligned with ``y_test``, or a single
    scalar). Under a Gaussian reading, the check measures how often the true
    value falls within k standard deviations of the mean for k in {1, 2, 3} and
    compares that to the nominal Gaussian coverage (68.3, 95.5, 99.7 percent).

    The verdict is on the largest gap between empirical and nominal coverage:
    above ``fail_tol`` (default 0.15) -> FAIL, above ``warn_tol`` (default
    0.07) -> WARN, otherwise PASS. Thresholds live under
    ``metadata['calibration']``. The summary and the suggested fix follow the
    level with the largest gap: coverage below nominal means the intervals are
    too narrow, above means too wide.

    The 3-sigma coverage gap stays small in absolute terms even when the tails
    are badly wrong, so the check also counts the values beyond 3 sigma. When
    the count is clearly above the Gaussian 0.27% (above twice the expected
    count, at least five values, and four Poisson standard deviations over
    the expectation), the verdict is at least WARN. If the intervals are also
    too wide in the bulk, the errors are heavier-tailed than a Gaussian, and
    the report says that rescaling the std cannot fix both.

    FAIL also covers a raised ``predict``, a mean or std whose shape cannot be
    aligned with ``y_test`` (the rule is in ``_utils.match_shape``), a
    ``y_test`` or mean with NaN or inf, and a std with negative or non-finite
    values. A value whose std is exactly zero makes no interval claim: it is
    left out of the coverage, and a miss on it is a FAIL; when every std is
    zero and every prediction exact, the check SKIPs. With the default
    ``fail_tol`` it also SKIPs when too few values have a positive std for
    the 1-sigma coverage to be measured: when two binomial standard errors,
    ``2 sqrt(p (1 - p) / n)`` with ``p = 0.683``, exceed ``fail_tol``, which
    at the default is 38 values or fewer. The values are taken as
    independent; correlated values in a field have a larger sampling error.
    SKIPs when no uncertainty is given. Set
    ``metadata['make_figures'] = True`` for a reliability plot.
    """
    name = "calibration.coverage"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("calibration") or {}
    y_test = get_array(context, "y_test")
    if y_test is None:
        return skip(name, NEED_PREDICTIONS)
    mean, std, error = predictions(context)
    if error:
        return predict_failed(name, error)
    if mean is None:
        return skip(name, NEED_PREDICTIONS)
    if std is None:
        return skip(
            name,
            "no predicted uncertainty (return (mean, std) or set "
            "metadata['predicted_std'])",
        )
    y_true = y_test
    if y_true.size == 0:
        return skip(name, "y_test is empty")
    aligned = match_shape(mean, y_true.shape)
    if aligned is None:
        return shape_mismatch(name, mean.shape, y_true.shape)
    mean = aligned
    std = np.asarray(std, dtype=float)
    if std.size == 1:
        std = np.full(y_true.shape, float(std.ravel()[0]))
    else:
        aligned = match_shape(std, y_true.shape)
        if aligned is None:
            return shape_mismatch(name, std.shape, y_true.shape, what="predicted std")
        std = aligned

    if not np.isfinite(y_true).all():
        return nonfinite_targets(name, y_true)
    if not np.isfinite(mean).all():
        return CheckResult(
            name=name, status=Status.FAIL, summary="predictions contain NaN or inf",
            action=ACTION_NONFINITE,
        )
    bad_std = int(np.sum(~np.isfinite(std) | (std < 0)))
    if bad_std:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=f"predicted std has {bad_std} negative or non-finite value(s)",
            action=(
                "Return a finite, non-negative standard deviation; for a log-variance "
                "output, pass exp(0.5 * log_var)."
            ),
        )

    # A zero std makes no interval claim to test: an exact hit is fine, a miss is a
    # FAIL, and neither enters the coverage. z is the error in units of the std.
    abs_err = np.abs(y_true - mean)
    zero = std == 0
    zero_misses = int(np.sum(zero & (abs_err > 0)))
    if zero_misses:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=f"{zero_misses} prediction(s) claim zero uncertainty but miss the target",
            action="Give these outputs a positive predictive std; a zero std claims an "
            "exact prediction.",
        )
    z = abs_err[~zero] / std[~zero]
    if z.size == 0:
        return skip(name, "every predictive std is zero and every prediction exact")
    warn_tol = float(cfg.get("warn_tol", 0.07))
    fail_tol = float(cfg.get("fail_tol", 0.15))
    p_one = math.erf(1.0 / math.sqrt(2.0))
    sampling = 2.0 * math.sqrt(p_one * (1.0 - p_one) / z.size)
    if cfg.get("fail_tol") is None and sampling > fail_tol:
        return skip(
            name,
            f"{z.size} value(s) with a positive std are too few: the 1-sigma coverage "
            f"has a sampling error of {sampling:.2f}, above the fail tolerance "
            f"{fail_tol:.2f}; set metadata['calibration']['fail_tol'] to judge them",
        )
    ks = (1.0, 2.0, 3.0)
    empirical = {k: float(np.mean(z <= k)) for k in ks}
    nominal = {k: math.erf(k / math.sqrt(2.0)) for k in ks}
    signed = {k: empirical[k] - nominal[k] for k in ks}
    worst_k = max(ks, key=lambda k: abs(signed[k]))
    max_dev = abs(signed[worst_k])
    too_narrow = signed[worst_k] < 0

    # Tail check: the 3-sigma coverage gap is small in absolute terms even when the
    # tails are badly wrong, so compare the miss rate beyond 3 sigma with its nominal.
    n_beyond = int(np.sum(z > 3.0))
    beyond = n_beyond / z.size if z.size else 0.0
    nominal_beyond = 1.0 - nominal[3.0]
    expected = nominal_beyond * z.size
    tail_excess = n_beyond > max(5.0, 2.0 * expected, expected + 4.0 * math.sqrt(expected))
    heavy_tails = tail_excess and not too_narrow

    metrics = {
        "empirical_coverage_1sigma": empirical[1.0],
        "empirical_coverage_2sigma": empirical[2.0],
        "empirical_coverage_3sigma": empirical[3.0],
        "nominal_coverage_1sigma": nominal[1.0],
        "nominal_coverage_2sigma": nominal[2.0],
        "nominal_coverage_3sigma": nominal[3.0],
        "max_abs_coverage_deviation": max_dev,
        "fraction_beyond_3sigma": beyond,
        "warn_tol": warn_tol,
        "fail_tol": fail_tol,
        "zero_std_exact_values": float(np.sum(zero)),
    }
    details = (
        f"{beyond:.2%} of values fall beyond 3 sigma, against {nominal_beyond:.2%} "
        "for a Gaussian."
    )

    figures = []
    plt = want_figures(context)
    if plt is not None:
        figures.append(_reliability_figure(plt, z, empirical, nominal))

    if heavy_tails:
        direction = (
            f"intervals too wide at {worst_k:g} sigma but too narrow in the tails "
            f"({beyond:.1%} beyond 3 sigma)"
        )
        action = (
            "The errors are heavier-tailed than a Gaussian, so rescaling the std cannot "
            "fix both; calibrate the intervals per quantile on validation residuals "
            "(conformal prediction) instead."
        )
    elif too_narrow:
        direction = f"intervals too narrow at {worst_k:g} sigma"
        action = (
            "Widen the predictive std, or calibrate it on validation residuals; the "
            "intervals miss the truth more often than they claim."
        )
    else:
        direction = f"intervals too wide at {worst_k:g} sigma"
        action = (
            "Shrink the predictive std, or calibrate it on validation residuals; the "
            "intervals are wider than the errors need."
        )
    if max_dev > fail_tol:
        status = Status.FAIL
        summary = f"stated uncertainty is miscalibrated: coverage gap {max_dev:.2f}, {direction}"
    elif max_dev > warn_tol:
        status = Status.WARN
        summary = f"coverage gap {max_dev:.2f} above the warn tolerance, {direction}"
    elif tail_excess:
        status = Status.WARN
        summary = (
            f"intervals hold in the bulk (coverage gap {max_dev:.2f}), but {beyond:.1%} "
            f"of values fall beyond 3 sigma against {nominal_beyond:.2%}: the tails "
            "are too narrow"
        )
    else:
        status = Status.PASS
        summary = f"stated uncertainty is well calibrated (coverage gap {max_dev:.2f})"
        action = ""

    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics, details=details,
        figures=figures, action=action,
    )


coverage.check_name = "calibration.coverage"
coverage.assumes = (
    "The predicted std describes a Gaussian interval around the mean, and every output "
    "value with a positive std counts equally."
)


def _reliability_figure(plt, z, empirical, nominal):
    """Empirical against nominal coverage over a sweep of interval widths."""
    sweep = np.linspace(0.05, 3.5, 70)
    nom_curve = [math.erf(k / math.sqrt(2.0)) for k in sweep]
    emp_curve = [float(np.mean(z <= k)) for k in sweep]
    fig, ax = panels(plt)
    ax.plot([0, 1], [0, 1], color=INK, lw=1.0, ls="--", label="perfect calibration")
    ax.plot(nom_curve, emp_curve, color=CYC[0], lw=1.5, label="surrogate")
    levels = sorted(nominal)
    ax.plot(
        [nominal[k] for k in levels], [empirical[k] for k in levels], "o", ms=MS + 1,
        color=RED, label="1, 2, 3 sigma",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    legend(ax)
    return fig
