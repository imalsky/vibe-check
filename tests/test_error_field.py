"""Tests for the error.field check."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck.checks import error


def _fields(seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(40, 8, 8))


def test_field_pass_for_accurate_surrogate():
    y = _fields(0)
    x = np.zeros((y.shape[0], 2))
    result = error.field(X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4)
    assert result.status is vc.Status.PASS


def test_field_fail_without_skill():
    y = _fields(1)
    x = np.zeros((y.shape[0], 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: np.zeros_like(y)
    )
    assert result.status is vc.Status.FAIL


def test_field_fail_on_large_percent_error():
    y = _fields(2)
    x = np.zeros((y.shape[0], 2))
    result = error.field(X_test=x, y_test=y, y_train=y, predict=lambda xx: y * 1.5)
    assert result.status is vc.Status.FAIL
    assert result.metrics["mean_abs_percent_error"] > 20.0


def test_field_warn_on_moderate_percent_error():
    y = _fields(3)
    x = np.zeros((y.shape[0], 2))
    result = error.field(X_test=x, y_test=y, y_train=y, predict=lambda xx: y * 1.10)
    assert result.status is vc.Status.WARN


def test_field_skips_small_tabular_output():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(40, 3))  # one trailing axis: not a field unless is_field says so
    x = np.zeros((40, 2))
    result = error.field(X_test=x, y_test=y, predict=lambda xx: y)
    assert result.status is vc.Status.SKIP


def test_field_skips_without_targets():
    result = error.field(X_test=np.zeros((4, 2)), predict=lambda xx: xx)
    assert result.status is vc.Status.SKIP


def test_field_figure_for_2d_field():
    pytest.importorskip("matplotlib")
    y = _fields(5)
    x = np.zeros((y.shape[0], 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4,
        metadata={"make_figures": True},
    )
    assert len(result.figures) == 4  # true, predicted, and percent-error maps, then spectrum
    assert all(fig.axes[0].images for fig in result.figures[:3])


def test_field_figure_for_1d_field():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(6)
    y = rng.normal(size=(30, 32))  # 1-D spatial field
    x = np.zeros((30, 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4,
        metadata={"make_figures": True, **_FIELD_1D},
    )
    assert len(result.figures) == 2  # field panel and spectrum


def test_field_fail_on_nonfinite_predictions_with_figures():
    pytest.importorskip("matplotlib")
    y = _fields(7)
    x = np.zeros((y.shape[0], 2))

    def predict(xx):
        out = y.copy()
        out[0, 0, 0] = np.nan
        return out

    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=predict,
        metadata={"make_figures": True},
    )
    assert result.status is vc.Status.FAIL
    assert result.figures == []


def test_field_fail_on_transposed_predictions():
    y = _fields(8)  # (40, 8, 8)
    x = np.zeros((y.shape[0], 2))

    def predict(xx):
        return np.transpose(y, (1, 2, 0))  # (8, 8, 40): same size, wrong layout

    result = error.field(X_test=x, y_test=y, y_train=y, predict=predict)
    assert result.status is vc.Status.FAIL
    assert "shape" in result.summary
    assert "skill" not in result.summary


def test_field_falls_back_when_y_train_shape_mismatches():
    y = _fields(9)
    x = np.zeros((y.shape[0], 2))
    y_train = np.zeros((30, 5))  # cannot be pooled into (8, 8) fields
    result = error.field(
        X_test=x, y_test=y, y_train=y_train, predict=lambda xx: y + 1e-4
    )
    assert result.status is vc.Status.PASS
    assert "derived from y_test instead" in result.details


def test_field_worst_sample_matches_reported_percent_error():
    # Sample 0 has the larger absolute error, sample 1 the larger percent error.
    y = np.stack([np.full((8, 8), 100.0), np.full((8, 8), 1.0)])
    y_hat = y.copy()
    y_hat[0] += 5.0  # MAE 5, percent error 5
    y_hat[1] += 0.5  # MAE 0.5, percent error 50
    x = np.zeros((2, 2))
    result = error.field(X_test=x, y_test=y, y_train=y, predict=lambda xx: y_hat)
    assert result.metrics["worst_sample_index"] == 1.0
    assert abs(result.metrics["max_abs_percent_error"] - 50.0) < 1e-6



def test_field_figure_for_multichannel_2d_field():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(10)
    y = rng.normal(size=(20, 3, 8, 8))  # (n, channels, H, W)
    x = np.zeros((20, 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4,
        metadata={"make_figures": True},
    )
    assert len(result.figures) == 4  # three maps of the first channel, then spectrum
    assert all(fig.axes[0].images for fig in result.figures[:3])


_FIELD_1D = {"error_field": {"is_field": True}}  # a (n, L) output is a field only when said so


def test_field_needs_is_field_for_a_single_trailing_axis():
    # Twenty columns could be species, not grid points: the check does not guess.
    rng = np.random.default_rng(11)
    y = np.abs(rng.normal(size=(300, 20)))
    x = np.zeros((300, 2))
    result = error.field(X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4)
    assert result.status is vc.Status.SKIP
    assert "is_field" in result.summary
    forced = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4, metadata=_FIELD_1D
    )
    assert forced.status is vc.Status.PASS


def _smooth_fields(seed, n=40, size=64, exponent=3.0):
    # Power-law fields: most of the energy sits at low wavenumbers.
    rng = np.random.default_rng(seed)
    k = np.abs(np.fft.fftfreq(size, d=1.0 / size))
    coeffs = rng.normal(size=(n, size)) + 1j * rng.normal(size=(n, size))
    coeffs = coeffs / (k + 1.0) ** exponent
    coeffs[:, 0] = 0.0
    return np.fft.ifft(coeffs, axis=1).real


def _low_pass(y, keep_below):
    k = np.abs(np.fft.fftfreq(y.shape[1], d=1.0 / y.shape[1]))
    return np.fft.ifft(np.fft.fft(y, axis=1) * (k <= keep_below), axis=1).real


def test_field_reports_spectral_bands_and_warns_on_smoothing():
    # The high third of wavenumbers holds a small but real share of the energy
    # (about 2e-4); a surrogate that drops it keeps a low RMSE.
    y = _smooth_fields(20, exponent=1.75)
    y_smooth = _low_pass(y, 2.0 * y.shape[1] / 6.0)  # drop the high third
    x = np.zeros((y.shape[0], 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y_smooth, metadata=_FIELD_1D
    )
    assert result.status is vc.Status.WARN
    assert "smoothed away" in result.summary
    assert result.metrics["spectral_rel_error_high"] > 0.9
    assert result.metrics["spectral_rel_error_low"] < 0.1
    assert 1e-4 <= result.metrics["spectral_energy_share_high"] < 1e-2
    assert result.metrics["mean_abs_percent_error"] < 5.0
    assert "share of true energy" in result.details
    assert result.action


def test_field_ignores_spurious_energy_in_an_empty_band():
    # The true fields have no energy at high wavenumbers (like a diffused
    # solution); prediction noise there gives a huge band-relative error that
    # must not become a verdict.
    y = _smooth_fields(23, exponent=4.0)
    rng = np.random.default_rng(24)
    y_hat = y + 1e-3 * y.std() * rng.normal(size=y.shape)
    x = np.zeros((y.shape[0], 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y_hat, metadata=_FIELD_1D
    )
    assert result.status is vc.Status.PASS
    assert result.metrics["spectral_rel_error_high"] > 1.0
    assert result.metrics["spectral_energy_share_high"] < 1e-4


def test_field_spectral_bands_are_small_for_an_accurate_surrogate():
    y = _smooth_fields(21)
    x = np.zeros((y.shape[0], 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y * 1.001, metadata=_FIELD_1D
    )
    assert result.status is vc.Status.PASS
    for band in ("low", "mid", "high"):
        assert result.metrics[f"spectral_rel_error_{band}"] < 0.01


def test_field_spectrum_panel_for_2d_field():
    pytest.importorskip("matplotlib")
    y = _fields(22)
    x = np.zeros((y.shape[0], 2))
    result = error.field(
        X_test=x, y_test=y, y_train=y, predict=lambda xx: y + 1e-4,
        metadata={"make_figures": True},
    )
    assert len(result.figures) == 4
    assert result.figures[-1].axes[0].get_xscale() == "log"  # the spectrum comes last


def test_field_percent_error_is_not_swamped_in_small_units():
    # Fields near 1e-9 with a 10% error. A fixed 1e-8 epsilon in the denominator
    # used to report about 1%; the floor is now relative to the data.
    y = 1e-9 * (2.0 + _fields(23))
    x = np.zeros((y.shape[0], 2))
    result = error.field(X_test=x, y_test=y, y_train=y, predict=lambda xx: 1.1 * y)
    assert abs(result.metrics["mean_abs_percent_error"] - 10.0) < 0.5
    assert result.status is vc.Status.WARN


def test_field_figures_for_a_single_point_grid_leave_out_the_spectrum():
    pytest.importorskip("matplotlib")
    y = np.ones((5, 1, 1))
    result = error.field(y_test=y, y_pred=y, metadata={"make_figures": True})
    assert result.status is vc.Status.PASS
    assert len(result.figures) == 3  # the three maps, and no spectrum without wavenumbers


def test_field_declared_not_a_field_skips_even_when_predict_fails():
    y = np.zeros((20, 8, 8))

    def broken(xx):
        raise RuntimeError("boom")

    meta = {"error_field": {"is_field": False}}
    result = error.field(predict=broken, X_test=y, y_test=y, metadata=meta)
    assert result.status is vc.Status.SKIP
