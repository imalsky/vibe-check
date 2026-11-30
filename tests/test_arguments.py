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
        "error.pointwise", "error.by_input", "calibration.coverage",
        "constraints.physical", "model.determinism", "speed.inference",
    )
    for name in uses_predict:
        assert results[name].status is vc.Status.FAIL, (name, results[name].summary)
        assert "predict returned None" in results[name].summary, results[name].summary
    # A (n, 1) output is not a field, so error.field has no input of its own to judge.
    assert results["error.field"].status is vc.Status.SKIP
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


@pytest.mark.parametrize(
    "bad_output",
    [
        lambda x: _predict(x) + 1000j,  # complex: a float cast would drop the error
        lambda x: [[1.0], [2.0, 3.0]] * (len(x) // 2),  # ragged
        lambda x: _predict(x)[:5],  # too few rows
        lambda x: [1.0, 2.0],  # a list is one output, not (mean, std)
        lambda x: np.array([np.complex128(v) for v in _predict(x)[:, 0] + 1j], dtype=object),
        lambda x: [10**1000] * len(x),  # too large for a float
    ],
)
def test_predict_output_that_is_not_one_real_row_per_input_fails_every_output_check(bad_output):
    data = _data()
    report = vc.check(bad_output, metadata={"constraints": [{"type": "positivity"}]}, **data)
    statuses = {r.name: r.status for r in report.results}
    for name in ("error.pointwise", "constraints.physical", "model.determinism"):
        assert statuses[name] is vc.Status.FAIL, (name, statuses[name])
    assert vc.Status.ERROR not in statuses.values()


def test_complex_array_argument_is_refused_by_name():
    data = _data()
    data["y_test"] = data["y_test"] + 0j
    with pytest.raises(TypeError, match="y_test holds complex values"):
        vc.check(_predict, **data)


@pytest.mark.parametrize("nan", [float("nan"), np.float32("nan"), np.array(np.nan)])
def test_nan_threshold_is_refused_by_name(nan):
    with pytest.raises(ValueError, match=r"metadata\['coverage'\]\['fail_frac'\] is NaN"):
        vc.check(_predict, metadata={"coverage": {"fail_frac": nan}}, **_data())


def test_nan_scaler_statistics_stay_a_check_error_not_a_refusal():
    data = _data()
    meta = {"normalization": {"mean": float("nan"), "std": 1.0}}
    report = vc.check(_predict, metadata=meta, **data)
    assert {r.name: r.status for r in report.results}["leakage.normalization"] is vc.Status.ERROR


def test_predict_that_reuses_its_output_buffer_is_caught_by_determinism():
    data = _data()
    buffer = np.zeros((len(data["X_test"]), 1))
    calls = [0]

    def predict(x):
        calls[0] += 1
        out = buffer[: len(x)]
        out[:] = _predict(x) + calls[0]  # every call changes, and overwrites the last result
        return out

    statuses = {r.name: r.status for r in vc.check(predict, **data).results}
    assert statuses["model.determinism"] is vc.Status.FAIL


def test_failed_predict_does_not_fail_checks_whose_other_inputs_are_missing():
    report = vc.check(lambda x: None, X_test=_data()["X_test"])  # no y_test, constraints, budget
    statuses = {r.name: r.status for r in report.results}
    for name in ("error.pointwise", "calibration.coverage", "constraints.physical",
                 "speed.inference"):
        assert statuses[name] is vc.Status.SKIP, (name, statuses[name])
    assert statuses["model.determinism"] is vc.Status.FAIL  # it uses predict and has its inputs


class _TensorThatRequiresGrad:
    """Stands in for a torch tensor with requires_grad: numpy may read it only after detach()."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape, self.ndim = self.values.shape, self.values.ndim

    def detach(self):
        return self.values

    def __array__(self, dtype=None, copy=None):
        raise RuntimeError("Can't call numpy() on Tensor that requires grad")


def test_saved_predictions_that_need_detach_are_read():
    data = _data()
    report = vc.check(y_pred=_TensorThatRequiresGrad(_predict(data["X_test"])), **data)
    assert {r.name: r.status for r in report.results}["error.pointwise"] is vc.Status.PASS


def test_complex_objects_in_saved_predictions_are_refused():
    data = _data()
    y_pred = np.array([np.complex128(v) for v in data["y_test"][:, 0] + 1e4j], dtype=object)
    with pytest.raises(TypeError, match="y_pred holds complex values"):
        vc.check(y_pred=y_pred[:, None], **data)


def test_a_two_item_list_is_one_output_for_two_rows_not_a_mean_and_std():
    x = np.array([[1.0], [2.0]])
    report = vc.check(lambda xx: [float(v) for v in np.asarray(xx)[:, 0]], X_test=x, y_test=x)
    assert {r.name: r.status for r in report.results}["error.pointwise"] is not vc.Status.FAIL


def test_scalar_split_arguments_are_refused():
    with pytest.raises(ValueError, match="y_test is a single number"):
        vc.check(y_test=1.0, y_pred=1.0)


def test_test_inputs_and_predicted_std_that_need_detach_are_read():
    data = _data()
    data["X_test"] = _TensorThatRequiresGrad(data["X_test"])
    meta = {"predicted_std": _TensorThatRequiresGrad(np.full((40, 1), 1e-3))}
    statuses = {r.name: r.status for r in vc.check(_predict, metadata=meta, **data).results}
    assert statuses["error.pointwise"] is vc.Status.PASS
    assert statuses["calibration.coverage"] is not vc.Status.ERROR


def test_empty_saved_predictions_fail_constraints_beside_a_non_empty_test_split():
    data = _data()
    meta = {"constraints": [{"type": "positivity"}]}
    report = vc.check(X_test=data["X_test"], y_pred=np.empty((0, 1)), metadata=meta)
    assert {r.name: r.status for r in report.results}["constraints.physical"] is vc.Status.FAIL
