"""Tests for the error checks."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck.checks import error


def _linear_data(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(400, 4))
    w = rng.normal(size=(4, 2))
    y = x @ w
    return x, y, w


def test_pointwise_pass_for_accurate_surrogate():
    x, y, w = _linear_data()

    def predict(xx):
        return xx @ w  # exact

    result = error.pointwise(X_test=x, y_test=y, y_train=y, predict=predict)
    assert result.status is vc.Status.PASS
    assert result.metrics["skill_vs_mean_baseline"] > 0.99


def test_pointwise_fail_when_worse_than_baseline():
    x, y, _ = _linear_data(seed=1)
    y = y + 10.0  # non-zero mean, so the mean baseline is informative

    def predict(xx):
        return np.zeros((xx.shape[0], 2))  # ignores input, worse than the mean

    result = error.pointwise(X_test=x, y_test=y, y_train=y, predict=predict)
    assert result.status is vc.Status.FAIL
    assert result.metrics["skill_vs_mean_baseline"] <= 0


def test_pointwise_warn_on_moderate_skill():
    rng = np.random.default_rng(3)
    n = 5000
    y = rng.normal(size=(n, 1))
    x = y.copy()
    noise = rng.normal(scale=np.sqrt(0.7), size=(n, 1))

    def predict(xx):
        return xx + noise  # r2 ~ 0.3, between 0 and warn_skill

    result = error.pointwise(X_test=x, y_test=y, predict=predict)
    assert result.status is vc.Status.WARN


def test_pointwise_fail_when_rmse_budget_exceeded():
    x, y, w = _linear_data(seed=4)

    def predict(xx):
        return xx @ w + 0.5  # small but non-zero error, RMSE = 0.5

    result = error.pointwise(
        X_test=x, y_test=y, predict=predict, metadata={"error": {"max_rmse": 1e-3}}
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["rmse"] > 1e-3


def test_pointwise_skips_without_targets():
    x, _, w = _linear_data(seed=5)
    result = error.pointwise(X_test=x, predict=lambda xx: xx @ w)
    assert result.status is vc.Status.SKIP


def test_pointwise_attaches_figures_when_requested():
    pytest.importorskip("matplotlib")
    x, y, w = _linear_data(seed=6)
    result = error.pointwise(
        X_test=x, y_test=y, predict=lambda xx: xx @ w, metadata={"make_figures": True}
    )
    assert len(result.figures) == 2


def test_pointwise_fail_on_nonfinite_predictions_with_figures():
    pytest.importorskip("matplotlib")
    x, y, w = _linear_data(seed=7)

    def predict(xx):
        out = xx @ w
        out[0, 0] = np.inf
        out[1, 0] = np.nan
        return out

    result = error.pointwise(
        X_test=x, y_test=y, predict=predict, metadata={"make_figures": True}
    )
    assert result.status is vc.Status.FAIL
    assert "NaN or inf" in result.summary


def test_pointwise_fail_on_transposed_predictions():
    x, y, w = _linear_data(seed=8)  # y has shape (400, 2)

    def predict(xx):
        return (xx @ w).T  # (2, 400): same size, incompatible layout

    result = error.pointwise(X_test=x, y_test=y, predict=predict)
    assert result.status is vc.Status.FAIL
    assert "shape" in result.summary
    assert "skill" not in result.summary


def test_pointwise_reshapes_benign_trailing_axis():
    rng = np.random.default_rng(9)
    y = rng.normal(size=(100, 1))
    x = y.copy()
    result = error.pointwise(
        X_test=x, y_test=y, predict=lambda xx: xx.ravel()  # (100,) vs (100, 1)
    )
    assert result.status is vc.Status.PASS


def test_pointwise_falls_back_when_y_train_shape_mismatches():
    x, y, w = _linear_data(seed=10)  # y has per-sample shape (2,)
    y_train = np.zeros((49, 3))  # mismatched trailing shape, odd total size

    def predict(xx):
        return xx @ w  # exact

    result = error.pointwise(X_test=x, y_test=y, y_train=y_train, predict=predict)
    assert result.status is vc.Status.PASS
    assert "the test-set mean instead of the training mean" in result.details
    assert result.metrics["skill_vs_mean_baseline"] == 1.0


def test_pointwise_warn_on_constant_target():
    y = np.full((50, 1), 3.0)
    x = np.zeros((50, 1))
    result = error.pointwise(X_test=x, y_test=y, y_train=y, predict=lambda xx: y)
    assert result.status is vc.Status.WARN
    assert "skill undefined" in result.summary



def test_pointwise_per_channel_table_uses_channel_axis_for_fields():
    rng = np.random.default_rng(11)
    y = rng.normal(size=(20, 3, 8, 8))  # (n, channels, H, W)
    y_hat = y.copy()
    y_hat[:, 2] += 1.0  # channel 2 carries all the error
    result = error.pointwise(X_test=np.zeros((20, 1)), y_test=y, predict=lambda xx: y_hat)
    assert "channel 2: RMSE 1," in result.details
    assert "channel 3" not in result.details


def test_pointwise_per_channel_table_uses_output_names():
    x, y, w = _linear_data(seed=12)
    result = error.pointwise(
        X_test=x, y_test=y, predict=lambda xx: xx @ w, metadata={"output_names": ["u", "v"]}
    )
    assert "- u: " in result.details and "- v: " in result.details
    assert "channel 0" not in result.details


def test_pointwise_lists_the_worst_channels_of_a_wide_output():
    rng = np.random.default_rng(13)
    y = rng.normal(size=(50, 30))  # thirty species, say
    y_hat = y.copy()
    y_hat[:, 7] += 3.0  # channel 7 carries the error
    result = error.pointwise(X_test=np.zeros((50, 1)), y_test=y, predict=lambda xx: y_hat)
    lines = result.details.splitlines()
    assert lines[0] == "Worst 10 of 30 channels by skill:"
    assert lines[1].startswith("- channel 7: RMSE 3")
    assert len(lines) == 11


def test_pointwise_has_no_channel_table_for_a_declared_1d_field():
    rng = np.random.default_rng(14)
    y = rng.normal(size=(50, 64))  # grid points, not channels
    result = error.pointwise(
        X_test=np.zeros((50, 1)), y_test=y, predict=lambda xx: y + 1e-3,
        metadata={"error_field": {"is_field": True}},
    )
    assert "channel" not in result.details


def test_pointwise_fails_a_channel_the_pooled_skill_hides():
    # Channel 0 is in large units and fit well; channel 1 is in small units and
    # predicted as its mean. The pooled skill is near 1, which used to PASS.
    rng = np.random.default_rng(15)
    y = np.column_stack([rng.normal(0.0, 1000.0, 500), rng.normal(0.0, 1e-3, 500)])
    y_hat = np.column_stack([y[:, 0] + rng.normal(0.0, 1.0, 500), np.zeros(500)])
    result = error.pointwise(
        X_test=np.zeros((500, 1)), y_test=y, y_train=y, predict=lambda xx: y_hat,
        metadata={"output_names": ["pressure", "abundance"]},
    )
    assert result.metrics["skill_vs_mean_baseline"] > 0.99
    assert result.status is vc.Status.FAIL
    assert "no skill on abundance" in result.summary
    assert result.metrics["worst_channel_index"] == 1.0


def test_pointwise_warns_on_one_weak_channel():
    rng = np.random.default_rng(16)
    y = rng.normal(size=(500, 3))
    y_hat = y.copy()
    y_hat[:, 2] = 0.3 * y[:, 2]  # skill about 0.3 on channel 2 alone
    result = error.pointwise(
        X_test=np.zeros((500, 1)), y_test=y, y_train=y, predict=lambda xx: y_hat
    )
    assert result.status is vc.Status.WARN
    assert "on channel 2" in result.summary


def test_pointwise_fails_when_samples_lie_along_the_wrong_axis():
    y = np.arange(100.0)[:, None]
    result = error.pointwise(y_test=y, y_pred=y.T.copy())  # (1, 100) against (100, 1)
    assert result.status is vc.Status.FAIL
    assert "shape" in result.summary


@pytest.mark.parametrize("offset", [1e6, 1e200])  # 1e200 overflows the squared error
def test_pointwise_fails_a_constant_channel_with_a_huge_error(offset):
    x = np.arange(100.0)
    y = np.stack([x, np.zeros(100)], axis=1)  # channel 1 is constant, so it has no skill
    y_pred = np.stack([x, np.full(100, offset)], axis=1)
    with np.errstate(over="ignore"):
        result = error.pointwise(y_test=y, y_pred=y_pred, y_train=y)
    assert result.status is vc.Status.FAIL, result.summary
    assert "overall" in result.summary
