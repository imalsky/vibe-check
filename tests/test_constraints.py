"""Tests for the constraints.physical check."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck.checks import constraints


def _const_predict(y):
    return lambda xx: y


def test_positivity_pass():
    rng = np.random.default_rng(0)
    y = np.abs(rng.normal(size=(200, 3)))
    result = constraints.physical(
        X_test=np.zeros((200, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "positivity"}]},
    )
    assert result.status is vc.Status.PASS


def test_positivity_fail():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(200, 3))  # about half negative
    result = constraints.physical(
        X_test=np.zeros((200, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "positivity"}]},
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["max_violation_fraction"] > 0.01


def test_conservation_sum_pass_and_fail():
    n = 100
    good = np.full((n, 3), 1.0 / 3.0)  # rows sum to 1
    bad = np.ones((n, 3))  # rows sum to 3
    spec = {"constraints": [{"type": "sum", "value": 1.0, "axis": -1}]}
    r_good = constraints.physical(
        X_test=np.zeros((n, 1)), predict=_const_predict(good), metadata=spec
    )
    r_bad = constraints.physical(
        X_test=np.zeros((n, 1)), predict=_const_predict(bad), metadata=spec
    )
    assert r_good.status is vc.Status.PASS
    assert r_bad.status is vc.Status.FAIL


def test_monotonic_pass():
    rng = np.random.default_rng(2)
    y = np.cumsum(np.abs(rng.normal(size=(50, 10))), axis=-1)  # increasing rows
    result = constraints.physical(
        X_test=np.zeros((50, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "monotonic", "axis": -1}]},
    )
    assert result.status is vc.Status.PASS


def test_monotonic_fail_on_decreasing_rows():
    y = -np.cumsum(np.ones((50, 10)), axis=-1)  # strictly decreasing rows
    result = constraints.physical(
        X_test=np.zeros((50, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "monotonic", "axis": -1}]},
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["max_violation_fraction"] > 0.01


def test_bounds_pass_when_within_bounds():
    y = np.full((100, 2), 0.5)
    result = constraints.physical(
        X_test=np.zeros((100, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "bounds", "low": 0.0, "high": 1.0}]},
    )
    assert result.status is vc.Status.PASS


def test_bounds_fail_on_large_out_of_bounds_fraction():
    y = np.full((100, 2), 5.0)  # every value above the upper bound
    result = constraints.physical(
        X_test=np.zeros((100, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "bounds", "low": 0.0, "high": 1.0}]},
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["max_violation_fraction"] == 1.0


def test_constraint_named_max_does_not_collide_with_aggregate():
    y = np.full((100, 2), 0.5)
    y[0, 0] = 2.0  # small bounds violation on channel 0 ("max" constraint)
    y[:, 1] = -1.0  # large positivity violation on channel 1
    result = constraints.physical(
        X_test=np.zeros((100, 1)),
        predict=_const_predict(y),
        metadata={
            "constraints": [
                {
                    "type": "bounds",
                    "low": 0.0,
                    "high": 1.0,
                    "channels": [0],
                    "name": "max",
                },
                {"type": "positivity", "channels": [1]},
            ]
        },
    )
    assert result.metrics["constraint_max_violation_fraction"] == 0.01
    assert result.metrics["max_violation_fraction"] == 1.0


def test_bounds_warn_on_small_fraction():
    y = np.full((1000, 1), 0.5)
    y[0, 0] = 2.0  # single value out of bounds -> fraction 0.001
    result = constraints.physical(
        X_test=np.zeros((1000, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "bounds", "low": 0.0, "high": 1.0}]},
    )
    assert result.status is vc.Status.WARN


def test_constraints_skip_without_specs():
    result = constraints.physical(
        X_test=np.zeros((10, 1)), predict=_const_predict(np.zeros((10, 1)))
    )
    assert result.status is vc.Status.SKIP


def test_unknown_constraint_type_raises_and_the_report_records_error():
    # A misspelled type next to a satisfied one used to report "all declared
    # physical constraints satisfied".
    specs = [{"type": "positivity"}, {"type": "positivty"}]
    with pytest.raises(ValueError, match="positivty"):
        constraints.physical(
            X_test=np.zeros((10, 1)), predict=_const_predict(np.ones((10, 1))),
            metadata={"constraints": specs},
        )
    report = vc.check(
        _const_predict(np.ones((10, 1))), X_test=np.zeros((10, 1)),
        metadata={"constraints": specs},
    )
    result = next(r for r in report.results if r.name == "constraints.physical")
    assert result.status is vc.Status.ERROR
    assert report.failed


def test_nan_outputs_violate_every_constraint():
    # NaN compares False with everything, so all-NaN outputs used to PASS.
    types = ("positivity", "bounds", "sum", "monotonic", "symmetry")
    result = constraints.physical(
        X_test=np.zeros((10, 1)), predict=_const_predict(np.full((10, 3), np.nan)),
        metadata={"constraints": [{"type": t, "low": 0.0, "high": 1.0} for t in types]},
    )
    assert result.status is vc.Status.FAIL
    for i, spec_type in enumerate(types):
        assert result.metrics[f"constraint_{spec_type}_{i}_violation_fraction"] == 1.0
    assert "NaN or inf" in result.details


def test_constraint_tolerances_are_recorded():
    y = np.abs(np.random.default_rng(0).normal(size=(10, 3)))
    result = constraints.physical(
        X_test=np.zeros((10, 1)), predict=_const_predict(y),
        metadata={"constraints": [{"type": "positivity", "name": "pos", "tol": 1e-4}]},
    )
    assert result.metrics["constraint_pos_tol"] == 1e-4
    assert result.metrics["fail_frac"] == 0.01
    assert "tolerance 0.0001" in result.details


def test_sum_default_tolerance_allows_learned_rounding():
    rng = np.random.default_rng(3)
    y = np.full((200, 3), 1.0 / 3.0) + rng.normal(0.0, 1e-5, size=(200, 3))
    result = constraints.physical(
        X_test=np.zeros((200, 1)),
        predict=_const_predict(y),
        metadata={"constraints": [{"type": "sum", "value": 1.0}]},
    )
    assert result.status is vc.Status.PASS


def test_symmetry_pass_and_fail():
    rng = np.random.default_rng(4)
    half = rng.normal(size=(50, 5))
    symmetric = np.concatenate([half, half[:, ::-1]], axis=1)  # each row reads the same backwards
    spec = {"constraints": [{"type": "symmetry", "axis": -1}]}
    r_good = constraints.physical(
        X_test=np.zeros((50, 1)), predict=_const_predict(symmetric), metadata=spec
    )
    r_bad = constraints.physical(
        X_test=np.zeros((50, 1)), predict=_const_predict(rng.normal(size=(50, 10))), metadata=spec
    )
    assert r_good.status is vc.Status.PASS
    assert r_bad.status is vc.Status.FAIL


def test_bounds_without_limits_pass_finite_outputs_and_fail_infinite_ones():
    # Open bounds give an excess of -inf, which must count as satisfied.
    y = np.array([[1.0, -5.0], [np.inf, 0.0]])
    result = constraints.physical(
        y_pred=y, metadata={"constraints": [{"type": "bounds", "name": "open"}]}
    )
    assert result.metrics["constraint_open_violation_fraction"] == 0.25


def test_positivity_counts_positive_infinity_as_a_violation():
    result = constraints.physical(
        y_pred=np.array([[1.0, np.inf]]), metadata={"constraints": [{"type": "positivity"}]}
    )
    assert result.metrics["constraint_positivity_0_violation_fraction"] == 0.5


def test_monotonic_along_a_single_value_still_flags_nan():
    result = constraints.physical(
        y_pred=np.array([[np.nan]]), metadata={"constraints": [{"type": "monotonic"}]}
    )
    assert result.status is vc.Status.FAIL


def test_sum_on_scalar_outputs_is_per_sample_not_across_samples():
    # Two samples 0.25 and 0.75 sum to 1 across samples, but each must sum to 1 on its own.
    meta = {"constraints": [{"type": "sum"}]}
    result = constraints.physical(y_pred=np.array([0.25, 0.75]), metadata=meta)
    assert result.status is vc.Status.FAIL, result.summary
