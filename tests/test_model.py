"""Tests for the model.determinism check."""

from __future__ import annotations

import numpy as np

import vibecheck as vc
from vibecheck.checks import model


def _linear(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(300, 4)), rng.normal(size=(4, 2))


def test_determinism_pass_for_a_repeatable_model():
    x, w = _linear()
    result = model.determinism(X_test=x, predict=lambda xx: xx @ w)
    assert result.status is vc.Status.PASS
    assert result.metrics["repeat_fraction_mismatched"] == 0.0
    assert result.metrics["batch_fraction_mismatched"] == 0.0


def test_determinism_fail_when_predict_draws_noise():
    # Dropout left on: every call gives a different answer.
    x, w = _linear(1)
    rng = np.random.default_rng(1)
    result = model.determinism(
        X_test=x, predict=lambda xx: xx @ w + rng.normal(size=(len(xx), 2))
    )
    assert result.status is vc.Status.FAIL
    assert "repeated call" in result.summary
    assert result.action


def test_determinism_fail_when_output_depends_on_the_batch():
    # Batch-norm in training mode: the output shifts with the batch it is given.
    x, w = _linear(2)

    def predict(xx):
        return (xx - xx.mean(axis=0)) @ w

    result = model.determinism(X_test=x, predict=predict)
    assert result.status is vc.Status.FAIL
    assert "half batch" in result.summary
    assert "repeated call" not in result.summary


def test_determinism_warn_on_a_few_differing_outputs():
    x, w = _linear(3)
    calls = []

    def predict(xx):
        out = xx @ w
        if calls:
            out[0, 0] += 1.0  # one value drifts after the first call
        calls.append(1)
        return out

    result = model.determinism(X_test=x, predict=predict)
    assert result.status is vc.Status.WARN


def test_determinism_fail_when_predict_raises():
    x, _ = _linear(4)

    def bad(xx):
        raise RuntimeError("boom")

    result = model.determinism(X_test=x, predict=bad)
    assert result.status is vc.Status.FAIL
    assert "predict raised" in result.summary


def test_determinism_skips_with_saved_predictions_only():
    x, w = _linear(5)
    assert model.determinism(X_test=x, y_pred=x @ w).status is vc.Status.SKIP


def test_determinism_compares_the_predictive_std_too():
    x = np.random.default_rng(0).normal(size=(50, 2))
    calls = [0]

    def predict(xx):
        calls[0] += 1
        mean = np.asarray(xx)[:, :1]
        return mean, np.full_like(mean, 0.1 * calls[0])  # the mean is stable, the std is not

    result = model.determinism(predict=predict, X_test=x)
    assert result.status is vc.Status.FAIL, result.summary
    assert result.metrics["warn_frac"] == 0.01


def test_determinism_takes_a_live_baseline_beside_saved_predictions():
    x = np.random.default_rng(1).normal(size=(50, 2))
    predict = lambda xx: np.asarray(xx)[:, :1] * 2.0  # noqa: E731
    stale = predict(x) + 1.0  # saved from another run
    report = vc.check(predict, X_test=x, y_pred=stale)
    status = {r.name: r.status for r in report.results}["model.determinism"]
    assert status is vc.Status.PASS


def test_determinism_called_on_its_own_with_stale_saved_predictions_takes_a_live_baseline():
    x = np.random.default_rng(4).normal(size=(30, 2))
    predict = lambda xx: np.asarray(xx)[:, :1] * 2.0  # noqa: E731
    result = model.determinism(predict=predict, X_test=x, y_pred=predict(x) + 1.0)
    assert result.status is vc.Status.PASS
