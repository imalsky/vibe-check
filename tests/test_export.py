"""Tests for the export.roundtrip check."""

from __future__ import annotations

import numpy as np

import vibecheck as vc
from vibecheck.checks import export


def _base_predict(w):
    return lambda xx: np.asarray(xx) @ w


def test_export_pass_when_paths_agree():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 4))
    w = rng.normal(size=(4, 2))
    predict = _base_predict(w)
    result = export.roundtrip(
        X_test=x, predict=predict, metadata={"exported_predict": predict}
    )
    assert result.status is vc.Status.PASS


def test_export_pass_within_tolerance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 4))
    w = rng.normal(size=(4, 2))
    predict = _base_predict(w)

    def exported(xx):
        return predict(xx) + 1e-8  # tiny, within atol

    result = export.roundtrip(
        X_test=x, predict=predict, metadata={"exported_predict": exported}
    )
    assert result.status is vc.Status.PASS


def test_export_fail_when_paths_diverge():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 4))
    w = rng.normal(size=(4, 2))
    predict = _base_predict(w)

    def exported(xx):
        return predict(xx) + 0.1  # large, everywhere

    result = export.roundtrip(
        X_test=x, predict=predict, metadata={"exported_predict": exported}
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["fraction_mismatched"] > 0.01


def test_export_warn_on_small_fraction():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 5))
    w = rng.normal(size=(5, 5))  # 200 x 5 = 1000 outputs
    predict = _base_predict(w)

    def exported(xx):
        out = predict(xx).copy()
        out[0, 0] += 1.0  # 1 of 1000 outputs differs -> 0.1%
        return out

    result = export.roundtrip(
        X_test=x, predict=predict, metadata={"exported_predict": exported}
    )
    assert result.status is vc.Status.WARN


def test_export_fail_on_shape_mismatch():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(50, 4))
    w = rng.normal(size=(4, 2))
    predict = _base_predict(w)
    result = export.roundtrip(
        X_test=x, predict=predict, metadata={"exported_predict": lambda xx: xx}
    )
    assert result.status is vc.Status.FAIL


def test_export_fail_names_in_memory_path_when_it_raises():
    x = np.zeros((10, 4))

    def bad(xx):
        raise RuntimeError("boom")

    result = export.roundtrip(
        X_test=x, predict=bad, metadata={"exported_predict": lambda xx: xx}
    )
    assert result.status is vc.Status.FAIL
    assert "in-memory predict raised" in result.summary


def test_export_fail_names_exported_path_when_it_raises():
    x = np.zeros((10, 4))

    def bad(xx):
        raise RuntimeError("boom")

    result = export.roundtrip(
        X_test=x, predict=lambda xx: xx, metadata={"exported_predict": bad}
    )
    assert result.status is vc.Status.FAIL
    assert "exported predict raised" in result.summary


def test_export_skips_without_exported_model():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(10, 4))
    result = export.roundtrip(X_test=x, predict=lambda xx: xx)
    assert result.status is vc.Status.SKIP


def test_export_mismatch_at_exactly_warn_frac_is_a_warn():
    # One of 100 outputs differs: 1% is the documented WARN line, not a FAIL.
    x = np.arange(100.0)[:, None]
    predict = _base_predict(np.ones((1, 1)))

    def exported(xx):
        out = predict(xx).copy()
        out[0, 0] += 1.0
        return out

    result = export.roundtrip(X_test=x, predict=predict, metadata={"exported_predict": exported})
    assert result.status is vc.Status.WARN, result.summary
    assert result.metrics["warn_frac"] == 0.01


def test_export_unpacks_mean_and_std_on_both_paths():
    x = np.random.default_rng(2).normal(size=(50, 3))

    def predict(xx):
        mean = np.asarray(xx)[:, :1]
        return mean, np.full_like(mean, 0.1)

    result = export.roundtrip(X_test=x, predict=predict, metadata={"exported_predict": predict})
    assert result.status is vc.Status.PASS, result.summary
    assert "predicted std is not compared" in result.summary


def test_export_runs_against_saved_predictions_without_predict():
    x = np.random.default_rng(3).normal(size=(40, 2))
    exported = _base_predict(np.ones((2, 1)))
    report = vc.check(X_test=x, y_pred=exported(x), metadata={"exported_predict": exported})
    status = {r.name: r.status for r in report.results}["export.roundtrip"]
    assert status is vc.Status.PASS
