"""Tests for the shared helpers in vibecheck._utils."""

from __future__ import annotations

import numpy as np
import pytest

from vibecheck._utils import as_2d, match_shape, nn_distances, run_predict, to_numpy, varies


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((5, 2, 3), (5, 6)),  # trailing axes are flattened
        ((7,), (7, 1)),  # a 1-D array is one feature
        # Empty inputs: reshape(0, -1) is ambiguous in numpy, so these are explicit.
        ((0, 3), (0, 3)),
        ((0, 2, 3), (0, 6)),
        ((0,), (0, 1)),
    ],
)
def test_as_2d(shape, expected):
    assert as_2d(np.zeros(shape)).shape == expected


class _FakeTensor:
    """Stands in for a torch tensor: numpy conversion only works after detach().cpu()."""

    def __init__(self, data, detached=False, on_cpu=False):
        self._data = np.asarray(data)
        self._detached, self._on_cpu = detached, on_cpu

    def detach(self):
        return _FakeTensor(self._data, detached=True, on_cpu=self._on_cpu)

    def cpu(self):
        return _FakeTensor(self._data, detached=self._detached, on_cpu=True)

    def __array__(self, dtype=None, copy=None):
        if not (self._detached and self._on_cpu):
            raise RuntimeError("Can't call numpy() on Tensor that requires grad")
        return self._data.astype(dtype) if dtype else self._data


def test_to_numpy_detaches_tensor_like_objects():
    out = to_numpy(_FakeTensor([[1.0, 2.0]]))
    assert out.dtype == float
    assert out.tolist() == [[1.0, 2.0]]


def test_to_numpy_passes_arrays_through():
    assert to_numpy([1, 2]).tolist() == [1.0, 2.0]


def test_run_predict_splits_mean_std_and_catches_errors():
    x = np.zeros((3, 2))
    mean, std, err = run_predict(lambda xx: (np.ones((3, 1)), 0.5), x)
    assert mean.shape == (3, 1) and float(std) == 0.5 and err is None

    def bad(xx):
        raise ValueError("boom")

    mean, std, err = run_predict(bad, x)
    assert mean is None and std is None and "predict raised" in err


def test_nn_distances_match_brute_force():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 3))
    b = rng.normal(size=(11, 3))
    full = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    dist, index = nn_distances(a, b)
    assert np.allclose(dist, full.min(axis=1))
    assert np.array_equal(index, full.argmin(axis=1))
    # Blocks smaller than the input give the same answer.
    dist_blocked, index_blocked = nn_distances(a, b, block=5)
    assert np.allclose(dist_blocked, dist) and np.array_equal(index_blocked, index)


def test_nn_distances_exclude_self_skips_the_zero_match():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 2))
    dist, index = nn_distances(a, a, exclude_self=True)
    assert np.all(dist > 0) and np.all(index != np.arange(6))
    full = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(full, np.inf)
    assert np.allclose(dist, full.min(axis=1))


def test_match_shape_accepts_size_one_axes_but_not_a_transpose():
    a = np.zeros((10, 1))
    assert match_shape(a, (10,)).shape == (10,)
    assert match_shape(np.zeros((2, 10)), (10, 2)) is None


def test_varies_is_relative_to_the_mean():
    assert varies(np.array([1e-21]), np.array([1e-20]))[0]  # small units still vary
    assert not varies(np.array([1e-12]), np.array([1e4]))[0]  # rounding noise of a constant
    assert not varies(np.array([0.0]), np.array([0.0]))[0]
