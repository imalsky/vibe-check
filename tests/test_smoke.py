"""Smoke tests: the package imports and the core types behave."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import vibecheck as vc


def test_imports_and_version():
    assert isinstance(vc.__version__, str)
    assert hasattr(vc, "check")


def test_empty_report_is_skip():
    report = vc.Report()
    assert report.summary() is vc.Status.SKIP


def test_status_ranking():
    assert vc.Status.FAIL.rank > vc.Status.WARN.rank > vc.Status.PASS.rank
    assert vc.Status.ERROR.rank > vc.Status.FAIL.rank
    assert vc.Status.PASS.rank > vc.Status.SKIP.rank


def _report_with(*statuses: vc.Status) -> vc.Report:
    report = vc.Report()
    for i, status in enumerate(statuses):
        report.add(vc.CheckResult(name=f"demo.{i}", status=status, summary="x"))
    return report


def test_summary_pass_beats_skip_regardless_of_order():
    # PASS outranks SKIP regardless of order.
    assert _report_with(vc.Status.SKIP, vc.Status.PASS).summary() is vc.Status.PASS
    assert _report_with(vc.Status.PASS, vc.Status.SKIP).summary() is vc.Status.PASS
    assert _report_with(vc.Status.SKIP, vc.Status.SKIP).summary() is vc.Status.SKIP


def test_report_str_lists_checks():
    text = str(_report_with(vc.Status.PASS, vc.Status.WARN))
    assert text.startswith("vibe-check: WARN (2 of 2 checks ran)")
    assert "demo.0: PASS" in text
    assert "demo.1: WARN" in text


def test_unknown_metadata_key_warns():
    def predict(x):
        return np.asarray(x)

    with pytest.warns(UserWarning, match="normalisation"):
        vc.check(predict=predict, X_test=np.zeros((4, 2)), metadata={"normalisation": {}})
    # Known keys stay silent.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vc.check(predict=predict, X_test=np.zeros((4, 2)), metadata={"make_figures": False})


def test_unknown_nested_metadata_key_warns():
    def predict(x):
        return np.asarray(x)

    with pytest.warns(UserWarning, match=r"metadata\['drift'\].*'warn'.*fail_ks, warn_ks"):
        vc.check(predict=predict, X_test=np.zeros((4, 2)), metadata={"drift": {"warn": 0.1}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vc.check(predict=predict, X_test=np.zeros((4, 2)), metadata={"drift": {"warn_ks": 0.1}})


def test_report_failed_covers_fail_and_error():
    assert _report_with(vc.Status.PASS, vc.Status.WARN).failed is False
    assert _report_with(vc.Status.SKIP).failed is False
    assert _report_with(vc.Status.PASS, vc.Status.FAIL).failed is True
    assert _report_with(vc.Status.PASS, vc.Status.ERROR).failed is True


def test_overall_line_says_how_many_checks_were_skipped():
    # "Overall: PASS" with most checks skipped read as a clean bill of health.
    report = _report_with(vc.Status.PASS, vc.Status.SKIP, vc.Status.SKIP)
    assert "Overall: **PASS** (1 of 3 checks ran, 2 skipped)" in report.to_markdown()
    assert "(1 of 3 checks ran, 2 skipped)" in report.to_html()


def test_every_check_states_an_assumption_and_the_report_shows_it():
    from vibecheck import core

    for check_fn in core._REGISTERED_CHECKS:
        assert check_fn.assumes.endswith("."), check_fn.check_name
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 2))
    report = vc.check(X_train=x, X_test=x + 0.01)
    ran = [r for r in report.results if r.status is not vc.Status.SKIP]
    assert ran and all(r.assumes for r in ran)
    assert all(not r.assumes for r in report.results if r.status is vc.Status.SKIP)
    assert "Assumes: " in report.to_markdown()
