"""``vibecheck.check`` on arguments a first-time user gets wrong: each gets a plain message."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc


def _data(n_train=60, n_test=40):
    rng = np.random.default_rng(0)
    x_train, x_test = rng.normal(size=(n_train, 3)), rng.normal(size=(n_test, 3))
    return dict(
        X_train=x_train, y_train=x_train.sum(axis=1, keepdims=True),
        X_test=x_test, y_test=x_test.sum(axis=1, keepdims=True),
    )


def _predict(x):
    return np.asarray(x).sum(axis=1, keepdims=True)


def test_predict_with_no_return_statement_fails_every_check_that_calls_it():
    def predict(x):
        np.asarray(x).sum(axis=1, keepdims=True)  # the return was forgotten

    metadata = {"constraints": [{"type": "positivity"}], "speed": {"min_throughput": 1.0}}
    results = {r.name: r for r in vc.check(predict, metadata=metadata, **_data()).results}
    uses_predict = (
        "error.pointwise", "error.field", "error.by_input", "calibration.coverage",
        "constraints.physical", "model.determinism", "speed.inference",
    )
    for name in uses_predict:
        assert results[name].status is vc.Status.FAIL, (name, results[name].summary)
        assert "predict returned None" in results[name].summary, results[name].summary
    assert not [r.name for r in results.values() if r.status is vc.Status.ERROR]


def test_skip_takes_one_name_as_a_string():
    report = vc.check(_predict, skip="speed.inference", **_data())
    names = [r.name for r in report.results]
    assert "speed.inference" not in names
    assert len(names) == len(vc.core._REGISTERED_CHECKS) - 1


def test_metadata_that_is_not_a_dict_is_refused():
    with pytest.raises(TypeError, match="metadata must be a dict of settings, got list"):
        vc.check(_predict, metadata=["make_figures"], **_data())


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_split_whose_inputs_and_targets_differ_in_rows_is_refused(split):
    data = _data()
    data[f"X_{split}"] = np.zeros((30, 3))
    data[f"y_{split}"] = np.zeros((20, 1))
    with pytest.raises(ValueError, match=f"X_{split} has 30 rows but y_{split} has 20"):
        vc.check(_predict, **data)
