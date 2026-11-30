"""Tests for the distribution checks."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck.checks import distribution


def test_coverage_fail_when_test_outside_training_domain():
    rng = np.random.default_rng(0)
    x_train = rng.uniform(0.0, 1.0, size=(500, 3))
    x_test = rng.uniform(2.0, 3.0, size=(100, 3))  # entirely outside train range
    result = distribution.coverage(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL
    assert result.metrics["frac_test_out_of_domain"] > 0.9


def test_coverage_pass_when_test_inside_training_domain():
    rng = np.random.default_rng(1)
    x_train = rng.uniform(0.0, 1.0, size=(1000, 3))
    x_test = rng.uniform(0.2, 0.8, size=(200, 3))  # strictly inside
    result = distribution.coverage(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.PASS
    assert result.metrics["frac_test_out_of_domain"] == 0.0


def test_coverage_warn_on_small_extrapolating_fraction():
    rng = np.random.default_rng(2)
    x_train = rng.uniform(0.0, 1.0, size=(1000, 3))
    x_test = rng.uniform(0.2, 0.8, size=(100, 3))
    x_test[:6] = 5.0  # 6% of points extrapolate: above warn, below fail
    result = distribution.coverage(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.WARN
    assert "above warn threshold" in result.summary


def test_coverage_skips_without_test():
    rng = np.random.default_rng(3)
    result = distribution.coverage(X_train=rng.uniform(size=(50, 3)))
    assert result.status is vc.Status.SKIP


def test_coverage_attaches_figure_when_requested():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(4)
    x_train = rng.uniform(0.0, 1.0, size=(200, 3))
    x_test = rng.uniform(0.0, 1.0, size=(50, 3))
    result = distribution.coverage(
        X_train=x_train, X_test=x_test, metadata={"make_figures": True}
    )
    assert len(result.figures) == 1


def test_coverage_map_marks_the_points_outside():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(5)
    x_train = rng.uniform(0.0, 1.0, size=(500, 3))
    x_test = rng.uniform(0.2, 0.8, size=(100, 3))
    x_test[:4, 1] = 3.0
    result = distribution.coverage(
        X_train=x_train, X_test=x_test, metadata={"make_figures": True}
    )
    ax = result.figures[0].axes[0]
    labels = [line.get_label() for line in ax.lines]
    assert labels == ["train", "test, inside", "test, outside", "envelope"]
    outside = ax.lines[labels.index("test, outside")]
    assert len(outside.get_xdata()) == 4
    assert ax.get_title() == ""


def test_drift_fail_on_shifted_test_marginal():
    rng = np.random.default_rng(10)
    x_train = rng.normal(0.0, 1.0, size=(2000, 3))
    x_test = rng.normal(5.0, 1.0, size=(2000, 3))  # far-shifted marginals
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL
    assert result.metrics["max_ks_distance"] > 0.2


def test_drift_pass_on_matched_marginals():
    rng = np.random.default_rng(11)
    x_train = rng.normal(0.0, 1.0, size=(4000, 3))
    x_test = rng.normal(0.0, 1.0, size=(4000, 3))  # same distribution
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.PASS
    assert result.metrics["max_ks_distance"] < 0.1


def test_drift_warn_on_moderate_shift():
    rng = np.random.default_rng(12)
    x_train = rng.normal(0.0, 1.0, size=(4000, 2))
    x_test = rng.normal(0.3, 1.0, size=(4000, 2))  # ~0.12 KS, between thresholds
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.WARN


def test_drift_skips_without_heldout():
    rng = np.random.default_rng(13)
    result = distribution.drift(X_train=rng.normal(size=(100, 3)))
    assert result.status is vc.Status.SKIP


def test_drift_attaches_one_figure_of_three_panels_when_requested():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(14)
    x_train = rng.normal(size=(300, 3))
    x_test = rng.normal(size=(150, 3))
    result = distribution.drift(
        X_train=x_train, X_test=x_test,
        metadata={"make_figures": True, "feature_names": ["a", "b", "c"]},
    )
    assert len(result.figures) == 1
    ks_axes, hist_axes, qq_axes = result.figures[0].axes
    ticks = [t.get_text() for t in ks_axes.get_xticklabels()]
    assert ticks == ["a", "b", "c"]
    assert qq_axes.get_xlabel().startswith("train quantiles")


def test_defaults_do_not_warn_on_iid_data_across_seeds():
    # Regression test for the fixed defaults that warned on healthy iid data
    # in most seeds. The adaptive defaults must PASS all of these.
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x_train = rng.normal(size=(400, 4))
        x_test = rng.normal(size=(200, 4))
        cov = distribution.coverage(X_train=x_train, X_test=x_test)
        dr = distribution.drift(X_train=x_train, X_test=x_test)
        assert cov.status is vc.Status.PASS, f"coverage not PASS at seed {seed}"
        assert dr.status is vc.Status.PASS, f"drift not PASS at seed {seed}"


def test_drift_still_fails_on_genuine_shift_at_small_sample_size():
    rng = np.random.default_rng(42)
    x_train = rng.normal(0.0, 1.0, size=(400, 4))
    x_test = rng.normal(3.0, 1.0, size=(200, 4))  # shifted by 3 std
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL


def test_explicit_metadata_thresholds_are_used_verbatim():
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(50, 2))
    x_test = rng.normal(size=(30, 2))
    dr = distribution.drift(
        X_train=x_train,
        X_test=x_test,
        metadata={"drift": {"warn_ks": 0.01, "fail_ks": 0.02}},
    )
    assert dr.metrics["warn_ks"] == 0.01
    assert dr.metrics["fail_ks"] == 0.02
    assert dr.status is vc.Status.FAIL  # tiny iid samples exceed a 0.02 KS bar
    cov = distribution.coverage(
        X_train=x_train,
        X_test=x_test,
        metadata={"coverage": {"warn_frac": 0.5, "fail_frac": 0.9}},
    )
    assert cov.metrics["warn_frac"] == 0.5
    assert cov.metrics["fail_frac"] == 0.9


def _wide_inputs(seed, scale=1.0):
    # Field-shaped inputs with more features (6144) than training rows (400).
    rng = np.random.default_rng(seed)
    x_train = rng.normal(size=(400, 3, 32, 64))
    x_test = scale * rng.normal(size=(100, 3, 32, 64))
    return x_train, x_test


def test_coverage_nearest_neighbour_mode_passes_on_iid_wide_inputs():
    x_train, x_test = _wide_inputs(seed=20)
    result = distribution.coverage(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.PASS
    assert "nearest" in result.summary
    assert result.metrics["fail_frac"] < 1.0


def test_coverage_nearest_neighbour_mode_fails_on_amplified_test_inputs():
    x_train, x_test = _wide_inputs(seed=21, scale=5.0)
    result = distribution.coverage(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL
    assert result.metrics["frac_test_out_of_domain"] > 0.9


def test_drift_passes_on_iid_wide_inputs():
    x_train, x_test = _wide_inputs(seed=22)
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.PASS


def test_drift_names_the_worst_feature_when_told():
    rng = np.random.default_rng(30)
    x_train = rng.normal(0.0, 1.0, size=(2000, 3))
    x_test = x_train[:1000].copy()
    x_test[:, 1] += 5.0
    meta = {"feature_names": ["pressure", "temperature", "log10 dt"]}
    result = distribution.drift(X_train=x_train, X_test=x_test, metadata=meta)
    assert result.status is vc.Status.FAIL
    assert "at temperature" in result.summary
    assert "at temperature" in result.details
    short = distribution.drift(
        X_train=x_train, X_test=x_test, metadata={"feature_names": ["pressure"]}
    )
    assert "at feature 1" in short.summary
    assert "using indices" in short.details


def test_coverage_names_the_features_that_extrapolate():
    rng = np.random.default_rng(31)
    x_train = rng.uniform(0.0, 1.0, size=(1000, 3))
    x_test = rng.uniform(0.2, 0.8, size=(100, 3))
    x_test[:6, 2] = 5.0
    meta = {"feature_names": ["pressure", "temperature", "log10 dt"]}
    result = distribution.coverage(X_train=x_train, X_test=x_test, metadata=meta)
    assert result.details.splitlines()[0] == "- log10 dt: 6.0% of test points out of range"


def test_coverage_fails_when_features_nearly_match_rows():
    # 49 features for 100 rows: the old formula put the warn line above 100% just
    # before its nearest-neighbour switch, so a test set entirely outside passed.
    rng = np.random.default_rng(40)
    x_train = rng.uniform(0.0, 1.0, size=(100, 49))
    result = distribution.coverage(X_train=x_train, X_test=x_train + 10.0)
    assert result.status is vc.Status.FAIL
    assert result.metrics["frac_test_out_of_domain"] == 1.0


def _smooth_rows(rng, n, size=64):
    """Smooth periodic profiles, like the Burgers initial conditions."""
    k = np.fft.rfftfreq(size, d=1.0 / size)
    coeffs = rng.normal(size=(n, k.size)) + 1j * rng.normal(size=(n, k.size))
    return np.fft.irfft(coeffs / (1.0 + k) ** 2, n=size, axis=1)


def test_coverage_catches_amplified_fields_inside_a_margin():
    # 64 grid points with a 10% margin. The old thresholds came from a formula
    # that ignored the margin and the correlation between grid points, and
    # passed a test set at 1.3 times the training amplitude.
    rng = np.random.default_rng(41)
    x_train = _smooth_rows(rng, 500)
    x_test = 1.3 * _smooth_rows(rng, 200)
    result = distribution.coverage(
        X_train=x_train, X_test=x_test, metadata={"coverage": {"margin": 0.1}}
    )
    assert result.status is not vc.Status.PASS
    healthy = distribution.coverage(
        X_train=x_train, X_test=_smooth_rows(rng, 200), metadata={"coverage": {"margin": 0.1}}
    )
    assert healthy.status is vc.Status.PASS


def test_coverage_counts_nan_test_rows_as_outside():
    rng = np.random.default_rng(42)
    x_train = rng.uniform(0.0, 1.0, size=(1000, 3))
    x_test = rng.uniform(0.2, 0.8, size=(100, 3))
    x_test[:20, 0] = np.nan
    result = distribution.coverage(X_train=x_train, X_test=x_test)
    assert result.metrics["frac_test_out_of_domain"] == 0.2
    assert result.status is vc.Status.FAIL
    assert "NaN or inf" in result.details


def test_coverage_fails_on_nonfinite_training_inputs():
    rng = np.random.default_rng(43)
    x_train = rng.uniform(size=(100, 3))
    x_train[5, 1] = np.inf
    result = distribution.coverage(X_train=x_train, X_test=rng.uniform(size=(20, 3)))
    assert result.status is vc.Status.FAIL
    assert "NaN or inf" in result.summary


def test_leave_one_out_rate_matches_the_iid_rate():
    rng = np.random.default_rng(44)
    x = rng.uniform(size=(2000, 5))
    expected = 1.0 - (1.0 - 2.0 / 2001) ** 5
    assert abs(distribution._loo_out_fraction(x, 0.0) - expected) < 0.002
    # A tied extreme is never outside, and a wide margin leaves nothing outside.
    assert distribution._loo_out_fraction(np.zeros((50, 2)), 0.0) == 0.0
    assert distribution._loo_out_fraction(x, 0.5) == 0.0


def test_drift_skips_when_too_few_rows_to_detect_anything():
    # Two rows per split: the warn line would exceed 1, so disjoint samples used to PASS.
    result = distribution.drift(
        X_train=np.array([[0.0], [1.0]]), X_test=np.array([[100.0], [101.0]])
    )
    assert result.status is vc.Status.SKIP
    assert "too few rows" in result.summary


def test_drift_warns_on_a_broad_shift_below_the_corrected_line():
    # Every one of 200 features moves by 0.15 standard deviations: each stays
    # under the warn line, but together they are drift.
    rng = np.random.default_rng(45)
    x_train = rng.normal(size=(5000, 200))
    x_test = rng.normal(0.15, 1.0, size=(5000, 200))
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.metrics["max_ks_distance"] < result.metrics["warn_ks"]
    assert result.metrics["frac_features_shifted"] >= 0.5
    assert result.status is vc.Status.WARN
    assert "broad" in result.summary


def test_coverage_skips_when_too_few_test_rows_to_judge():
    # One test point against a 10% iid rate: the default warn line used to sit at
    # 100%, so even a point far outside passed.
    result = distribution.coverage(X_train=np.arange(20.0)[:, None], X_test=[[1000.0]])
    assert result.status is vc.Status.SKIP
    assert "too few" in result.summary
    told = distribution.coverage(
        X_train=np.arange(20.0)[:, None], X_test=[[1000.0]],
        metadata={"coverage": {"warn_frac": 0.5}},
    )
    assert told.status is vc.Status.WARN


def test_coverage_skips_an_empty_test_split():
    rng = np.random.default_rng(46)
    result = distribution.coverage(X_train=rng.normal(size=(50, 2)), X_test=np.empty((0, 2)))
    assert result.status is vc.Status.SKIP


def test_explicit_fail_threshold_is_used_even_with_few_rows():
    # The default lines would SKIP these comparisons as too small; a given FAIL line judges them.
    drift = distribution.drift(
        X_train=np.zeros((2, 1)), X_test=np.ones((2, 1)), metadata={"drift": {"fail_ks": 0.2}}
    )
    assert drift.status is vc.Status.FAIL, drift.summary
    x_train, x_test = np.linspace(0.0, 1.0, 20)[:, None], np.array([[5.0]])
    assert distribution.coverage(X_train=x_train, X_test=x_test).status is vc.Status.SKIP
    coverage = distribution.coverage(
        X_train=x_train, X_test=x_test, metadata={"coverage": {"fail_frac": 0.5}}
    )
    assert coverage.status is vc.Status.FAIL, coverage.summary


def test_drift_fails_a_feature_with_no_finite_values_and_ignores_scattered_nan():
    nan = np.full((50, 1), np.nan)
    assert distribution.drift(X_train=nan, X_test=nan).status is vc.Status.FAIL
    rng = np.random.default_rng(0)
    x_train, x_test = rng.normal(size=(500, 2)), rng.normal(size=(500, 2))
    x_test[::50, 0] = np.nan  # ten missing values in an otherwise identical distribution
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.PASS, result.summary
    assert "NaN or inf value(s) left out" in result.details


def test_one_sparse_feature_does_not_hide_drift_in_the_others():
    rng = np.random.default_rng(1)
    x_train = rng.normal(size=(1000, 2))
    x_test = rng.normal(size=(1000, 2))
    x_test[:, 0] += 5.0  # strong drift in feature 0
    x_test[1:, 1] = np.nan  # feature 1 keeps a single finite value
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL, result.summary
    assert "feature 0" in result.summary


def test_drift_figure_leaves_nan_out():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(2)
    x_train, x_test = rng.normal(size=(500, 1)), rng.normal(size=(500, 1)) + 3.0
    x_test[0, 0] = np.nan
    result = distribution.drift(X_train=x_train, X_test=x_test, metadata={"make_figures": True})
    assert result.status is vc.Status.FAIL, result.summary
    assert result.figures


def test_features_left_out_for_too_few_values_do_not_count_as_shifted():
    rng = np.random.default_rng(2)
    x_train, x_test = rng.normal(size=(1000, 10)), rng.normal(size=(1000, 10))
    x_test[:, 0] += 0.2  # a small shift in the one feature that can be judged
    x_test[3:, 1:] = np.nan  # the other nine keep three finite values each
    result = distribution.drift(X_train=x_train, X_test=x_test)
    assert "broad" not in result.summary, result.summary
