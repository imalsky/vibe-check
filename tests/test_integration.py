"""End-to-end tests: ``vibecheck.check`` over a small fitted surrogate, plus both renderers."""

from __future__ import annotations

import numpy as np
import pytest

import vibecheck as vc
from vibecheck import core


def _fitted_surrogate():
    rng = np.random.default_rng(0)
    d_in, d_out = 4, 2
    weight = rng.normal(size=(d_in, d_out))

    def sample(n):
        x = rng.normal(size=(n, d_in))
        y = x @ weight + rng.normal(0.0, 0.1, size=(n, d_out))
        return x, y

    x_train, y_train = sample(400)
    x_val, y_val = sample(100)
    x_test, y_test = sample(200)
    fit, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)

    def predict(x):
        return np.asarray(x) @ fit

    resid = predict(x_val) - y_val
    sigma = float(resid.std())
    data = dict(
        X_train=x_train, y_train=y_train,
        X_val=x_val, y_val=y_val,
        X_test=x_test, y_test=y_test,
    )
    return predict, data, sigma


def _clean_metadata(predict, data, sigma):
    return {
        "normalization": {
            "mean": data["X_train"].mean(axis=0),
            "std": data["X_train"].std(axis=0),
        },
        "predicted_std": np.full_like(data["y_test"], sigma),
        "constraints": [{"type": "bounds", "low": -1e6, "high": 1e6}],
        "exported_predict": predict,
        "speed": {"min_throughput": 1.0},
    }


def test_check_runs_every_registered_check():
    predict, data, sigma = _fitted_surrogate()
    report = vc.check(predict, metadata=_clean_metadata(predict, data, sigma), **data)
    assert len(report.results) == len(core._REGISTERED_CHECKS) == 12
    names = {r.name for r in report.results}
    assert "leakage.normalization" in names
    assert "speed.inference" in names


def test_clean_surrogate_has_no_failures():
    predict, data, sigma = _fitted_surrogate()
    report = vc.check(predict, metadata=_clean_metadata(predict, data, sigma), **data)
    statuses = {r.name: r.status for r in report.results}
    bad = {n: s for n, s in statuses.items() if s in (vc.Status.FAIL, vc.Status.ERROR)}
    assert not report.failed, f"unexpected failures or errors: {bad}"
    assert statuses["error.field"] is vc.Status.SKIP


def test_leaked_normalization_makes_report_fail():
    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)
    x_all = np.concatenate([data["X_train"], data["X_val"], data["X_test"]], axis=0)
    meta["normalization"] = {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0)}
    report = vc.check(predict, metadata=meta, **data)
    assert report.summary() is vc.Status.FAIL
    norm = next(r for r in report.results if r.name == "leakage.normalization")
    assert norm.status is vc.Status.FAIL


def test_report_renders_markdown_and_html_with_figures():
    pytest.importorskip("matplotlib")
    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)
    meta["make_figures"] = True
    report = vc.check(predict, metadata=meta, **data)

    md = report.to_markdown()
    assert "vibe-check report" in md
    assert "leakage.normalization" in md

    html = report.to_html()
    assert "<!doctype html>" in html
    assert "data:image/png;base64," in html


def test_orchestrator_wraps_check_exceptions_as_error():
    def broken(**context):
        raise ValueError("boom")

    broken.check_name = "test.broken"
    core._REGISTERED_CHECKS.append(broken)
    try:
        report = vc.check(lambda x: x, X_test=np.zeros((3, 2)))
    finally:
        core._REGISTERED_CHECKS.remove(broken)
    errored = [r for r in report.results if r.name == "test.broken"]
    assert errored and errored[0].status is vc.Status.ERROR


def test_predict_is_called_once_for_the_shared_pass():
    predict, data, sigma = _fitted_surrogate()
    calls = []

    def counted(x):
        calls.append(1)
        return predict(x)

    meta = _clean_metadata(predict, data, sigma)
    meta["speed"] = {"min_throughput": 1.0, "warmup": 0, "repeats": 1}
    vc.check(counted, metadata=meta, **data)
    # One shared pass for the output checks, two determinism calls, and two timed calls
    # (the full batch and a single input).
    assert len(calls) == 5


def test_tensor_like_predictions_flow_through_every_output_check():
    from test_utils import _FakeTensor

    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)
    report = vc.check(lambda x: _FakeTensor(predict(x)), metadata=meta, **data)
    statuses = {r.name: r.status for r in report.results}
    for name in ("error.pointwise", "calibration.coverage", "constraints.physical",
                 "export.roundtrip"):
        assert statuses[name] is vc.Status.PASS, (name, statuses[name])


def test_mean_std_tuple_feeds_every_output_check():
    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)
    del meta["predicted_std"]
    report = vc.check(lambda x: (predict(x), sigma), metadata=meta, **data)
    statuses = {r.name: r.status for r in report.results}
    assert statuses["error.pointwise"] is vc.Status.PASS
    assert statuses["calibration.coverage"] is vc.Status.PASS
    assert statuses["constraints.physical"] is vc.Status.PASS
    assert statuses["export.roundtrip"] is vc.Status.PASS


def test_saved_predictions_run_the_output_checks_without_a_model():
    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)
    del meta["exported_predict"]
    report = vc.check(y_pred=predict(data["X_test"]), metadata=meta, **data)
    statuses = {r.name: r.status for r in report.results}
    assert statuses["error.pointwise"] is vc.Status.PASS
    assert statuses["calibration.coverage"] is vc.Status.PASS
    assert statuses["constraints.physical"] is vc.Status.PASS
    assert statuses["speed.inference"] is vc.Status.SKIP
    assert statuses["export.roundtrip"] is vc.Status.SKIP
    assert statuses["model.determinism"] is vc.Status.SKIP


def test_raising_predict_fails_the_output_checks_instead_of_erroring():
    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)

    def bad(x):
        raise RuntimeError("boom")

    report = vc.check(bad, metadata=meta, **data)
    statuses = {r.name: r.status for r in report.results}
    for name in ("error.pointwise", "calibration.coverage", "constraints.physical",
                 "model.determinism", "export.roundtrip", "speed.inference"):
        assert statuses[name] is vc.Status.FAIL, (name, statuses[name])
    assert vc.Status.ERROR not in statuses.values()
    assert all(r.action for r in report.results if r.status is vc.Status.FAIL)


def test_misshapen_predictions_fail_with_an_action():
    predict, data, sigma = _fitted_surrogate()
    meta = _clean_metadata(predict, data, sigma)
    y_pred = np.zeros((len(data["X_test"]), 7))  # wrong number of outputs
    report = vc.check(y_pred=y_pred, metadata=meta, **data)
    failed = [r for r in report.results if r.status is vc.Status.FAIL]
    assert {r.name for r in failed} >= {"error.pointwise", "error.by_input"}
    assert all(r.action for r in failed), [r.name for r in failed if not r.action]


def test_one_missing_target_fails_the_checks_that_compare_with_y_test():
    # A NaN in y_test makes every pooled error NaN, and NaN compares False with every
    # threshold, so the checks must fail and blame the target, not pass or blame the model.
    rng = np.random.default_rng(0)
    y_test = rng.normal(3.0, 1.0, size=(200, 16, 16))  # a 2-D field, so error.field runs
    y_pred = y_test + rng.normal(0.0, 0.01, size=y_test.shape)
    data = dict(
        X_test=y_test.reshape(200, -1), y_test=y_test, y_train=y_test, y_pred=y_pred,
        metadata={"predicted_std": 0.01},
    )
    names = ("error.pointwise", "error.field", "error.by_input", "calibration.coverage")
    clean = {r.name: r for r in vc.check(**data).results}
    data["y_test"] = y_test.copy()
    data["y_test"][7, 3, 3] = np.nan  # one value of 51200
    missing = {r.name: r for r in vc.check(**data).results}
    for name in names:
        assert clean[name].status is vc.Status.PASS, (name, clean[name].summary)
        assert missing[name].status is vc.Status.FAIL, (name, missing[name].summary)
        assert "y_test has 1 NaN or inf" in missing[name].summary, missing[name].summary


def test_skip_leaves_named_checks_out():
    predict, data, sigma = _fitted_surrogate()
    report = vc.check(predict, skip=["speed.inference"], **data)
    names = [r.name for r in report.results]
    assert "speed.inference" not in names
    assert len(names) == len(core._REGISTERED_CHECKS) - 1


def test_skip_rejects_unknown_check_names():
    predict, data, sigma = _fitted_surrogate()
    with pytest.raises(ValueError, match="speed.inferance"):
        vc.check(predict, skip=["speed.inferance"], **data)


def test_every_warn_or_fail_carries_an_action():
    predict, data, sigma = _fitted_surrogate()
    x_all = np.concatenate([data["X_train"], data["X_val"], data["X_test"]], axis=0)
    meta = {
        "normalization": {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0)},
        "predicted_std": 0.1 * sigma,
        "constraints": [{"type": "positivity"}],
        "exported_predict": lambda x: predict(x) + 1.0,
        "speed": {"min_throughput": 1e12},
        "coverage": {"warn_frac": 0.0, "fail_frac": 0.0},
        "drift": {"warn_ks": 0.0, "fail_ks": 0.0},
        "error": {"max_rmse": 1e-9},
    }
    data["X_test"] = data["X_test"].copy()
    data["X_test"][:3] = data["X_train"][:3]  # duplicated rows
    report = vc.check(predict, metadata=meta, **data)
    flagged = [r for r in report.results if r.status in (vc.Status.WARN, vc.Status.FAIL)]
    assert {r.name for r in flagged} >= {
        "leakage.normalization", "leakage.split_overlap", "distribution.coverage",
        "distribution.drift", "error.pointwise", "calibration.coverage",
        "constraints.physical", "export.roundtrip", "speed.inference",
    }
    missing = [r.name for r in flagged if not r.action]
    assert not missing, missing


def test_run_block_records_saved_predictions_even_beside_predict():
    predict, data, sigma = _fitted_surrogate()
    report = vc.check(predict, y_pred=predict(data["X_test"]), **data)
    assert report.run["y_pred_supplied"] is True
    assert "from saved predictions" in report.to_markdown()


def test_empty_test_split_skips_the_test_row_checks_and_never_calls_predict():
    rng = np.random.default_rng(0)
    train, empty = rng.normal(size=(30, 8, 8)), np.zeros((0, 8, 8))

    batch_sizes = []

    def predict(x):
        batch_sizes.append(len(x))
        return np.asarray(x)

    meta = {"constraints": [{"type": "positivity"}], "exported_predict": predict,
            "speed": {"min_throughput": 1.0}, "predicted_std": 0.1}
    for kwargs in ({"predict": predict}, {"y_pred": empty}):
        report = vc.check(X_train=train, y_train=train, X_val=train[:10],
                          X_test=empty, y_test=empty, metadata=meta, **kwargs)
        statuses = {r.name: r.status for r in report.results}
        test_row_checks = ("error.pointwise", "error.field", "error.by_input",
                           "calibration.coverage", "constraints.physical",
                           "model.determinism", "export.roundtrip", "speed.inference",
                           "distribution.coverage")
        for name in test_row_checks:
            assert statuses[name] is vc.Status.SKIP, (kwargs.keys(), name, statuses[name])
        assert statuses["leakage.split_overlap"] is not vc.Status.ERROR
    assert 0 not in batch_sizes, "predict was called on an empty batch"
    # Empty saved predictions beside a non-empty test split are a mismatch, not an empty split.
    report = vc.check(X_train=train, X_test=train, y_test=train, y_pred=empty)
    statuses = {r.name: r.status for r in report.results}
    assert statuses["error.pointwise"] is vc.Status.FAIL
    assert statuses["distribution.coverage"] is not vc.Status.SKIP
    # A scaler cannot be judged against an empty held-out split.
    meta = {"normalization": {"mean": train.mean(axis=0), "std": train.std(axis=0)}}
    report = vc.check(X_train=train, X_test=empty, metadata=meta)
    assert {r.name: r.status for r in report.results}["leakage.normalization"] is vc.Status.SKIP
