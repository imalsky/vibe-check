"""Tests for Report.to_json and the run block that check() records."""

from __future__ import annotations

import json

import numpy as np

import vibecheck as vc


def _small_run():
    rng = np.random.default_rng(0)
    x_train, y_train = rng.normal(size=(50, 4)), rng.normal(size=(50, 2))
    x_test, y_test = rng.normal(size=(20, 4)), rng.normal(size=(20, 2))
    return vc.check(
        lambda x: np.zeros((len(x), 2)),
        X_train=x_train, y_train=y_train, X_test=x_test, y_test=y_test,
    )


def test_to_json_round_trips_statuses_metrics_and_actions(tmp_path):
    report = vc.Report()
    report.add(
        vc.CheckResult(
            name="demo.fail", status=vc.Status.FAIL, summary="bad",
            metrics={"x": 1.5, "n": 3.0, "undefined": float("nan")},
            details="why", action="fix it",
        )
    )
    report.add(vc.CheckResult(name="demo.skip", status=vc.Status.SKIP, summary="skipped"))
    path = tmp_path / "report.json"
    text = report.to_json(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == json.loads(text)
    assert data["overall"] == "fail"
    assert data["run"] == {}
    assert data["counts"] == {"skip": 1, "pass": 0, "warn": 0, "fail": 1, "error": 0}
    assert data["checks"][0] == {
        "name": "demo.fail", "status": "fail", "summary": "bad", "action": "fix it",
        "assumes": "", "metrics": {"x": 1.5, "n": 3.0, "undefined": None}, "details": "why",
    }
    assert data["checks"][1]["status"] == "skip"


def test_check_records_the_run_block():
    report = _small_run()
    run = report.run
    assert run["vibecheck"] == vc.__version__
    assert run["numpy"] == np.__version__
    assert "T" in run["timestamp"]
    assert run["splits"] == {"train": 50, "test": 20}
    assert run["input_shape"] == [4]
    assert run["output_shape"] == [2]
    assert run["y_pred_supplied"] is False
    assert json.loads(report.to_json())["run"]["splits"]["train"] == 50


def test_run_block_appears_in_markdown_and_html():
    report = _small_run()
    for text in (report.to_markdown(), report.to_html()):
        assert f"vibecheck {vc.__version__}" in text
        assert "train 50" in text and "test 20" in text
