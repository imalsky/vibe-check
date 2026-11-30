"""Tests for the error.by_input check: where in input space the error concentrates."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck.checks import error


def _data(seed, n=2000):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, 3))
    y = np.sin(3.0 * x[:, :1]) + x[:, 1:2] ** 2
    return x, y, rng


def test_by_input_pass_when_error_is_uniform():
    x, y, rng = _data(0)
    noise = rng.normal(0.0, 0.05, size=y.shape)
    result = error.by_input(X_test=x, y_test=y, predict=lambda xx: y + noise)
    assert result.status is vc.Status.PASS
    assert result.metrics["worst_ratio"] < 2.0


def test_by_input_fail_when_error_concentrates_in_one_region():
    x, y, rng = _data(1)
    y_hat = y + rng.normal(0.0, 0.05, size=y.shape)
    hot = x[:, 0] > np.quantile(x[:, 0], 0.9)  # the top decile of feature 0
    y_hat[hot] += 2.0
    result = error.by_input(X_test=x, y_test=y, predict=lambda xx: y_hat)
    assert result.status is vc.Status.FAIL
    assert result.metrics["worst_feature_index"] == 0
    assert result.metrics["worst_bin_low"] > 0.5
    assert "feature 0" in result.summary


def test_by_input_warn_between_ratios():
    x, y, rng = _data(2)
    y_hat = y + rng.normal(0.0, 0.1, size=y.shape)
    hot = x[:, 1] > np.quantile(x[:, 1], 0.9)
    y_hat[hot] += rng.normal(0.0, 0.2, size=(hot.sum(), 1))  # about 2.4x the base RMSE
    result = error.by_input(X_test=x, y_test=y, predict=lambda xx: y_hat)
    assert result.status is vc.Status.WARN


def test_by_input_skips_without_inputs():
    x, y, _ = _data(3)
    assert error.by_input(X_test=x, predict=lambda xx: y).status is vc.Status.SKIP
    assert error.by_input(y_test=y, y_pred=y).status is vc.Status.SKIP


def test_by_input_uses_sample_summaries_for_wide_inputs():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(300, 8, 8, 8))  # 512 features for 300 rows
    y = x.mean(axis=(1, 2, 3), keepdims=False)[:, None]
    y_hat = y + rng.normal(0.0, 0.01, size=y.shape)
    y_hat[x.std(axis=(1, 2, 3)) > np.quantile(x.std(axis=(1, 2, 3)), 0.9)] += 1.0
    result = error.by_input(X_test=x, y_test=y, predict=lambda xx: y_hat)
    assert result.status is vc.Status.FAIL
    assert "summaries" in result.details
    assert "std" in result.summary


def test_by_input_attaches_figure_when_requested():
    pytest.importorskip("matplotlib")
    x, y, rng = _data(5)
    result = error.by_input(
        X_test=x, y_test=y, predict=lambda xx: y + rng.normal(0.0, 0.05, size=y.shape),
        metadata={"make_figures": True},
    )
    assert len(result.figures) == 1


def test_by_input_ignores_a_constant_feature():
    # A held-fixed knob puts every row in one bin; there is no "rest" to compare against.
    x, y, rng = _data(6)
    x = np.column_stack([x, np.full(len(x), 7.0)])
    y_hat = y + rng.normal(0.0, 0.05, size=y.shape)
    result = error.by_input(X_test=x, y_test=y, predict=lambda xx: y_hat)
    assert result.status is vc.Status.PASS
    assert "feature 3" not in result.details


def test_by_input_skips_when_no_feature_varies():
    x, y, _ = _data(7)
    result = error.by_input(X_test=np.full_like(x, 7.0), y_test=y, predict=lambda xx: y)
    assert result.status is vc.Status.SKIP


def test_by_input_names_the_feature_when_told():
    x, y, rng = _data(8)
    y_hat = y + rng.normal(0.0, 0.05, size=y.shape)
    y_hat[x[:, 2] > np.quantile(x[:, 2], 0.9)] += 2.0
    meta = {"feature_names": ["pressure", "temperature", "log10 dt"]}
    result = error.by_input(X_test=x, y_test=y, predict=lambda xx: y_hat, metadata=meta)
    assert result.status is vc.Status.FAIL
    assert "log10 dt in [" in result.summary


def test_by_input_bins_a_flag_by_value_and_finds_its_failing_regime():
    n = 1000
    flag = np.zeros(n)
    flag[::20] = 1.0  # 50 rows with error 100, the rest with error 1
    x = np.stack([np.arange(n, dtype=float), flag], axis=1)
    y = np.zeros((n, 1))
    y_pred = y + np.where(flag[:, None] == 1.0, 100.0, 1.0)
    result = error.by_input(X_test=x, y_test=y, y_pred=y_pred)
    assert result.status is vc.Status.FAIL, result.summary
    assert "feature 1 = 1" in result.summary


def test_by_input_does_not_judge_a_bin_that_tied_edges_left_nearly_empty():
    # Ties put two rows alone in the lowest quantile bin; their error alone must not FAIL.
    col = np.r_[-2.0, -1.9, np.full(91, -1.3), np.full(31, 0.33), np.full(29, 0.82),
                np.linspace(1.0, 6.0, 10)]
    y = np.zeros((col.size, 1))
    y_pred = y + 1.0
    y_pred[:2] = 100.0
    result = error.by_input(X_test=col[:, None], y_test=y, y_pred=y_pred)
    assert result.status is not vc.Status.FAIL, result.summary
    assert "not judged" in result.details


def test_by_input_skip_still_says_which_bins_were_too_thin():
    col = np.r_[-5.0, np.zeros(95), 1.0, 2.0, 3.0, 4.0]
    y = np.zeros((col.size, 1))
    y_pred = y + 1.0
    y_pred[0] = 100.0
    result = error.by_input(X_test=col[:, None], y_test=y, y_pred=y_pred)
    assert result.status is vc.Status.SKIP
    assert "not judged" in result.details
