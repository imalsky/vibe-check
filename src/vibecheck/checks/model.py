"""Model check: ``predict`` gives the same outputs on a repeated call and on a smaller batch."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import no_test_rows, predict_failed, run_predict, skip
from ..core import CheckResult, Status


def determinism(**context: Any) -> CheckResult:
    """Call ``predict`` again on ``X_test``, and on its first half, and compare with the first call.

    A model left in training mode (dropout, batch-norm), a random draw inside
    ``predict``, or a wrapper whose output depends on the batch it is given
    all show up here, before they confuse the error, calibration, and export
    checks. Elements are compared with numpy's ``isclose`` at absolute
    tolerance ``atol`` (default 1e-4) and relative tolerance ``rtol`` (default
    1e-3), both under ``metadata['determinism']``.

    When ``predict`` returns ``(mean, std)``, the std is compared the same way
    and the worse of the two fractions counts; a std that appears or vanishes
    between calls is a FAIL. The first call is the shared one, unless saved
    predictions were passed as ``y_pred`` (or the check is called on its own):
    then ``predict`` is called once more for a live baseline, since saved
    values may come from another run.

    Verdict: every element within tolerance on both calls -> PASS; a fraction
    differing at or below ``warn_frac`` (default 0.01) -> WARN; more -> FAIL.
    The summary names the call that differed. A raised ``predict`` or a
    changed output shape is a FAIL. Needs ``predict`` and a non-empty
    ``X_test``; with saved predictions only there is nothing to repeat, so it
    SKIPs.
    """
    name = "model.determinism"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("determinism") or {}
    predict, x_test = context.get("predict"), context.get("X_test")
    if predict is None or x_test is None:
        return skip(name, "need predict and X_test")
    x = np.asarray(x_test)
    if x.ndim == 0 or x.shape[0] == 0:
        return skip(name, "X_test is empty")
    if "y_pred" in context and context.get("y_pred_supplied") is False:  # from check()
        first, first_std, error = (
            context["y_pred"], context.get("y_pred_std"), context.get("predict_error")
        )
    else:
        first, first_std, error = run_predict(predict, x)
    if error:
        return predict_failed(name, error)

    atol = float(cfg.get("atol", 1e-4))
    rtol = float(cfg.get("rtol", 1e-3))
    warn_frac = float(cfg.get("warn_frac", 0.01))
    half = max(1, x.shape[0] // 2)
    metrics = {"atol": atol, "rtol": rtol, "warn_frac": warn_frac}
    differing = []
    for key, label, batch, rows in (
        ("repeat", "repeated call", x, slice(None)),
        ("batch", "half batch", x[:half], slice(0, half)),
    ):
        again, again_std, error = run_predict(predict, batch)
        if error:
            return predict_failed(name, f"{label}: {error}")
        pairs = [(again, first[rows])]
        if (again_std is None) != (first_std is None):
            return CheckResult(
                name=name, status=Status.FAIL,
                summary=f"{label} returned a predictive std where the first call did not, "
                "or the reverse",
                action=_ACTION,
            )
        if again_std is not None:
            pairs.append((again_std, first_std if first_std.ndim == 0 else first_std[rows]))
        frac = max_abs = 0.0
        for new, ref in pairs:
            if new.shape != ref.shape:
                return CheckResult(
                    name=name,
                    status=Status.FAIL,
                    summary=(
                        f"{label} returned shape {new.shape} where the first call "
                        f"gave {ref.shape}"
                    ),
                    action=_ACTION,
                )
            close = np.isclose(new, ref, atol=atol, rtol=rtol, equal_nan=True)
            frac = max(frac, float((~close).sum() / close.size) if close.size else 0.0)
            if ref.size:
                max_abs = max(max_abs, float(np.nanmax(np.abs(new - ref), initial=0.0)))
        metrics[f"{key}_fraction_mismatched"] = frac
        metrics[f"{key}_max_abs_difference"] = max_abs
        if frac > 0:
            differing.append((label, frac))

    if not differing:
        return CheckResult(
            name=name,
            status=Status.PASS,
            summary="predict is repeatable and independent of the batch size",
            metrics=metrics,
        )
    worst = max(frac for _, frac in differing)
    max_abs = max(metrics["repeat_max_abs_difference"], metrics["batch_max_abs_difference"])
    summary = (
        f"outputs differ on the {' and the '.join(label for label, _ in differing)}: "
        f"{worst:.1%} of values beyond tolerance (max abs diff {max_abs:.3g})"
    )
    status = Status.WARN if worst <= warn_frac else Status.FAIL
    return CheckResult(name=name, status=status, summary=summary, metrics=metrics, action=_ACTION)


_ACTION = (
    "Put the model in inference mode (model.eval(): dropout and batch-norm off), remove any "
    "random draw inside predict, and make predict independent of the batch it is given."
)


determinism.check_name = "model.determinism"
determinism.assumes = (
    "Repeat calls in this process stand in for repeat runs; differences across machines "
    "or library versions are not seen."
)
