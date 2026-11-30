"""Export check: the exported model against the in-memory one."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import no_test_rows, predict_failed, predictions, run_predict, skip
from ..core import CheckResult, Status


def roundtrip(**context: Any) -> CheckResult:
    """Compare an exported model's outputs against the in-memory model.

    Provide the exported model as a second callable in
    ``metadata['exported_predict']`` (wrap ONNXRuntime, TorchScript, or a
    reloaded checkpoint so it maps ``X -> y_hat`` like ``predict``). The check
    runs ``X_test`` through both and compares them elementwise with numpy's
    ``isclose`` at absolute tolerance ``atol`` (default 1e-4) and relative
    tolerance ``rtol`` (default 1e-3), both under ``metadata['export']``.

    Verdict: every element within tolerance -> PASS; a small fraction differing
    (at or below ``warn_frac``, default 0.01) -> WARN; more than that -> FAIL. A
    shape mismatch between the two paths is a FAIL, and a raised call on either
    path is a FAIL naming which path raised. Needs ``X_test``,
    ``metadata['exported_predict']``, and the in-memory predictions: from
    ``predict``, or saved as ``y_pred``; SKIPs otherwise.
    """
    name = "export.roundtrip"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("export") or {}
    exported = metadata.get("exported_predict")
    x_test = context.get("X_test")
    if exported is None or x_test is None:
        return skip(name, "need X_test and metadata['exported_predict']")
    a, _, error = predictions(context)
    if error:
        return predict_failed(name, f"in-memory {error}")
    if a is None:
        return skip(name, "need predictions (predict, or y_pred) to compare against")

    atol = float(cfg.get("atol", 1e-4))
    rtol = float(cfg.get("rtol", 1e-3))
    warn_frac = float(cfg.get("warn_frac", 0.01))

    # A (mean, std) return is unpacked as for predict, and the means are compared.
    b, b_std, error = run_predict(exported, x_test)
    if error:
        return predict_failed(name, f"exported {error}")

    if a.shape != b.shape:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=(
                f"in-memory output shape {a.shape} does not match exported "
                f"output shape {b.shape}"
            ),
            action="Make the exported model return the same layout as predict.",
        )

    diff = np.abs(a - b)
    close = np.isclose(a, b, atol=atol, rtol=rtol)
    # Counted, not 1 - mean: rounding in the mean would put exactly warn_frac above it.
    frac_fail = float((~close).sum() / close.size) if close.size else 0.0
    max_abs = float(diff.max()) if diff.size else 0.0
    scale = np.abs(b) + atol
    max_rel = float((diff / scale).max()) if diff.size else 0.0

    metrics = {
        "max_abs_difference": max_abs,
        "max_rel_difference": max_rel,
        "fraction_mismatched": frac_fail,
        "atol": atol,
        "rtol": rtol,
        "warn_frac": warn_frac,
    }

    action = (
        "Compare dtypes and preprocessing on the two paths; a float32 cast or a "
        "missing normalization step is the usual cause."
    )
    if frac_fail <= 0.0:
        status = Status.PASS
        summary = f"exported model matches in-memory model (max abs diff {max_abs:.3g})"
        if b_std is not None:
            summary = (
                f"exported predicted means match the in-memory ones (max abs diff "
                f"{max_abs:.3g}); the predicted std is not compared"
            )
        action = ""
    elif frac_fail <= warn_frac:
        status = Status.WARN
        summary = (
            f"{frac_fail:.2%} of outputs differ beyond tolerance "
            f"(max abs diff {max_abs:.3g})"
        )
    else:
        status = Status.FAIL
        summary = (
            f"exported model diverges from in-memory model: "
            f"{frac_fail:.1%} of outputs differ (max abs diff {max_abs:.3g})"
        )

    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics, action=action
    )


roundtrip.check_name = "export.roundtrip"
roundtrip.assumes = (
    "The exported callable takes the same raw inputs as predict and applies its own "
    "preprocessing."
)
