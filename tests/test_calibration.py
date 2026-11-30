"""Tests for the calibration.coverage check."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck.checks import calibration


def _standard_normal_targets(seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1.0, size=(5000, 1))
    x = np.zeros((5000, 1))
    return x, y


def test_calibration_pass_when_std_matches_noise():
    x, y = _standard_normal_targets(seed=0)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": np.ones_like(y)},
    )
    assert result.status is vc.Status.PASS


def test_calibration_fail_when_overconfident():
    x, y = _standard_normal_targets(seed=1)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": 0.3},  # far too small
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["empirical_coverage_1sigma"] < result.metrics[
        "nominal_coverage_1sigma"
    ]


def test_calibration_warn_when_slightly_overconfident():
    x, y = _standard_normal_targets(seed=2)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": 0.8},
    )
    assert result.status is vc.Status.WARN


def test_calibration_accepts_mean_std_tuple():
    x, y = _standard_normal_targets(seed=3)
    result = calibration.coverage(
        X_test=x,
        y_test=y,
        predict=lambda xx: (np.zeros((xx.shape[0], 1)), np.ones((xx.shape[0], 1))),
    )
    assert result.status is vc.Status.PASS


def test_calibration_skips_without_uncertainty():
    x, y = _standard_normal_targets(seed=4)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1))
    )
    assert result.status is vc.Status.SKIP


def test_calibration_attaches_figure_when_requested():
    pytest.importorskip("matplotlib")
    x, y = _standard_normal_targets(seed=5)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": np.ones_like(y), "make_figures": True},
    )
    assert len(result.figures) == 1


def test_calibration_fail_when_predict_raises():
    x, y = _standard_normal_targets(seed=6)

    def predict(xx):
        raise RuntimeError("boom")

    result = calibration.coverage(
        X_test=x, y_test=y, predict=predict, metadata={"predicted_std": 1.0}
    )
    assert result.status is vc.Status.FAIL
    assert "predict raised" in result.summary


def test_calibration_fail_on_mean_shape_mismatch():
    x, y = _standard_normal_targets(seed=7)
    result = calibration.coverage(
        X_test=x,
        y_test=y,
        predict=lambda xx: np.zeros((xx.shape[0] + 1, 1)),  # wrong sample count
        metadata={"predicted_std": 1.0},
    )
    assert result.status is vc.Status.FAIL
    assert "shape" in result.summary


def test_calibration_fail_on_negative_std():
    # abs() used to turn a negative std positive, so this passed as well calibrated.
    x, y = _standard_normal_targets(seed=8)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": -np.ones_like(y)},
    )
    assert result.status is vc.Status.FAIL
    assert "negative or non-finite" in result.summary


def test_calibration_fail_on_nan_std():
    x, y = _standard_normal_targets(seed=9)
    std = np.ones_like(y)
    std[0, 0] = np.nan
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": std},
    )
    assert result.status is vc.Status.FAIL


def test_calibration_fail_on_transposed_mean():
    # Same size, different layout: the rule is the one error.pointwise uses.
    rng = np.random.default_rng(10)
    y = rng.normal(size=(400, 2))
    result = calibration.coverage(
        X_test=np.zeros((400, 1)), y_test=y, y_pred=y.T, metadata={"predicted_std": 1.0},
    )
    assert result.status is vc.Status.FAIL
    assert "shape" in result.summary


def test_calibration_fail_on_std_shape_mismatch():
    x, y = _standard_normal_targets(seed=11)
    result = calibration.coverage(
        X_test=x, y_test=y, predict=lambda xx: np.zeros((xx.shape[0], 1)),
        metadata={"predicted_std": np.ones(7)},
    )
    assert result.status is vc.Status.FAIL
    assert "predicted std shape" in result.summary


def test_calibration_warns_on_heavy_tails_the_coverage_gaps_miss():
    # Student-t errors with 2 degrees of freedom and a std that fits the bulk:
    # every coverage gap is under the warn tolerance, but 3.8% of values fall
    # beyond 3 sigma against 0.27% for a Gaussian.
    rng = np.random.default_rng(12)
    y = rng.standard_t(2, size=(5000, 1))
    result = calibration.coverage(
        X_test=np.zeros((5000, 1)), y_test=y, y_pred=np.zeros_like(y),
        metadata={"predicted_std": 1.6},
    )
    assert result.metrics["max_abs_coverage_deviation"] < result.metrics["warn_tol"]
    assert result.status is vc.Status.WARN
    assert "tails" in result.summary
    assert "conformal" in result.action


def test_calibration_wide_bulk_with_heavy_tails_does_not_say_shrink():
    # A std this large makes the 1-sigma intervals far too wide, yet the tails
    # still miss: shrinking the std, the old advice, would make them worse.
    rng = np.random.default_rng(13)
    y = rng.standard_t(1.5, size=(5000, 1))
    result = calibration.coverage(
        X_test=np.zeros((5000, 1)), y_test=y, y_pred=np.zeros_like(y),
        metadata={"predicted_std": 3.0},
    )
    assert result.status is vc.Status.FAIL
    assert "too wide" in result.summary and "tails" in result.summary
    assert "Shrink" not in result.action


def test_calibration_tail_rule_quiet_for_gaussian_errors():
    x, y = _standard_normal_targets(seed=14)
    result = calibration.coverage(
        X_test=x, y_test=y, y_pred=np.zeros_like(y), metadata={"predicted_std": 1.0},
    )
    assert result.status is vc.Status.PASS


def test_calibration_zero_std_misses_every_nonzero_error():
    x, y = _standard_normal_targets(seed=15)
    result = calibration.coverage(
        X_test=x, y_test=y, y_pred=np.zeros_like(y), metadata={"predicted_std": 0.0},
    )
    assert result.status is vc.Status.FAIL
    assert f"{y.size} prediction(s) claim zero uncertainty but miss" in result.summary


def test_calibration_zero_std_on_exact_predictions_is_not_too_wide():
    x, y = _standard_normal_targets(seed=16)
    meta = {"predicted_std": np.where(np.arange(y.shape[0])[:, None] % 2 == 0, 0.0, 1.0)}
    # Even rows are exact with zero std; odd rows carry a well calibrated std of 1.
    y_pred = np.where(meta["predicted_std"] == 0.0, y, 0.0)
    result = calibration.coverage(X_test=x, y_test=y, y_pred=y_pred, metadata=meta)
    assert result.status is vc.Status.PASS, result.summary
    assert result.metrics["zero_std_exact_values"] == y.shape[0] // 2
    exact = calibration.coverage(X_test=x, y_test=y, y_pred=y, metadata={"predicted_std": 0.0})
    assert exact.status is vc.Status.SKIP


def test_calibration_skips_too_few_values_unless_fail_tol_is_given():
    one = dict(y_test=np.array([[1.0]]), y_pred=np.array([[1.0]]))
    assert calibration.coverage(**one, metadata={"predicted_std": 1.0}).status is vc.Status.SKIP
    meta = {"predicted_std": 1.0, "calibration": {"fail_tol": 0.15}}
    assert calibration.coverage(**one, metadata=meta).status is vc.Status.FAIL


def test_calibration_skips_empty_targets():
    result = calibration.coverage(
        y_test=np.empty((0, 1)), y_pred=np.empty((0, 1)), metadata={"predicted_std": 1.0}
    )
    assert result.status is vc.Status.SKIP
