"""Tests for the speed.inference check. Budgets are trivially met or impossible, so the
verdicts do not depend on the machine."""

from __future__ import annotations

import numpy as np

import vibecheck as vc
from vibecheck.checks import speed


def _identity(xx):
    return np.asarray(xx)


def test_speed_pass_with_easy_budget():
    x = np.zeros((100, 4))
    result = speed.inference(
        X_test=x, predict=_identity, metadata={"speed": {"min_throughput": 1.0}}
    )
    assert result.status is vc.Status.PASS
    assert result.metrics["throughput_samples_per_s"] > 1.0


def test_speed_fail_with_impossible_throughput():
    x = np.zeros((100, 4))
    result = speed.inference(
        X_test=x, predict=_identity, metadata={"speed": {"min_throughput": 1e15}}
    )
    assert result.status is vc.Status.FAIL


def test_speed_fail_with_zero_latency_budget():
    x = np.zeros((100, 4))
    result = speed.inference(
        X_test=x, predict=_identity, metadata={"speed": {"max_latency_s": 0.0}}
    )
    assert result.status is vc.Status.FAIL


def test_speed_skips_without_budget_but_reports_numbers():
    x = np.zeros((100, 4))
    result = speed.inference(X_test=x, predict=_identity)
    assert result.status is vc.Status.SKIP
    assert result.metrics["throughput_samples_per_s"] > 0.0
    assert "min_throughput" not in result.metrics
    assert "max_latency_s" not in result.metrics


def test_speed_skips_without_inputs():
    result = speed.inference(predict=_identity)
    assert result.status is vc.Status.SKIP


def test_speed_latency_budget_is_on_one_call_with_one_input():
    # A predict with a fixed cost per call: cheap per sample in a big batch, but
    # one call still takes the fixed cost. The old check divided the batch time by
    # the sample count and called that latency.
    import time

    def predict(xx):
        time.sleep(0.02)
        return np.asarray(xx)

    x = np.zeros((1000, 4))
    result = speed.inference(
        X_test=x, predict=predict,
        metadata={"speed": {"max_latency_s": 0.01, "warmup": 0, "repeats": 1}},
    )
    assert result.metrics["batch_seconds_per_sample"] < 0.01
    assert result.metrics["latency_single_s"] >= 0.02
    assert result.status is vc.Status.FAIL
    assert "single-input latency" in result.summary


def test_speed_materializes_lazy_outputs_and_names_the_machine():
    class Lazy:
        """Stands in for a framework tensor whose work finishes on conversion."""

        def __init__(self, data):
            self.data = data
            self.converted = False

        def __array__(self, dtype=None, copy=None):
            self.converted = True
            return np.asarray(self.data, dtype=dtype)

    made = []

    def predict(xx):
        made.append(Lazy(xx))
        return made[-1]

    result = speed.inference(X_test=np.zeros((10, 2)), predict=predict)
    assert all(out.converted for out in made)
    assert "Timed on" in result.details and "Python" in result.details


def test_speed_fails_a_predict_that_returns_nothing_on_the_timed_calls():
    x = np.random.default_rng(0).normal(size=(50, 2))
    budget = {"speed": {"max_latency_s": 10.0}}

    def none_on_one_row(xx):
        return None if len(xx) == 1 else np.asarray(xx)[:, :1]

    assert speed.inference(predict=none_on_one_row, X_test=x, metadata=budget).status is (
        vc.Status.FAIL
    )
    # Beside saved predictions the shared call never runs, so only the timing sees it.
    report = vc.check(lambda xx: None, X_test=x, y_pred=x[:, :1], metadata=budget)
    assert {r.name: r.status for r in report.results}["speed.inference"] is vc.Status.FAIL


def test_speed_checks_each_timed_output_on_its_own():
    x = np.random.default_rng(1).normal(size=(50, 2))
    budget = {"speed": {"max_latency_s": 10.0}}
    saved = x[:, :1]

    def run(predict):
        report = vc.check(predict, X_test=x, y_pred=saved, metadata=budget)
        return {r.name: r for r in report.results}["speed.inference"]

    assert "predict returned None" in run(lambda xx: None).summary
    assert run(lambda xx: np.asarray(xx)[:-1, :1]).status is vc.Status.FAIL  # a row short
    complex_std = run(lambda xx: (np.asarray(xx)[:, :1], np.asarray(xx)[:, :1] + 1j))
    assert complex_std.status is vc.Status.FAIL
    # A squeezed output is one row for one input, so it is timed, not failed.
    squeezed = run(lambda xx: np.asarray(xx)[:, 0].squeeze())
    assert squeezed.status is vc.Status.PASS, squeezed.summary
