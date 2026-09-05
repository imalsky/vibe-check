"""Error checks: pointwise metrics and field-level error maps."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import as_2d, get_array, names, predictions, skip, want_figures
from ..core import CheckResult, Status


def _squeezed(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return ``shape`` with size-1 axes removed, e.g. ``(n, 1)`` -> ``(n,)``."""
    return tuple(d for d in shape if d != 1)


def pointwise(**context: Any) -> CheckResult:
    """Predicted-vs-true error, with a skill score against a mean baseline.

    Runs ``predict`` on ``X_test`` and compares to ``y_test``, reporting RMSE,
    MAE, max absolute error, R^2, and a skill score relative to the naive
    baseline of always predicting the (per-channel) training mean.

    Verdict:

    - predictions with NaN/inf, a shape mismatch, or a raised ``predict`` -> FAIL;
    - skill at or below zero (no better than predicting the mean) -> FAIL;
    - an RMSE budget ``metadata['error']['max_rmse']`` that is exceeded -> FAIL;
    - skill undefined because the target is constant -> WARN;
    - positive but low skill (below ``warn_skill``, default 0.5) -> WARN;
    - otherwise PASS.

    A prediction is reshaped to ``y_test``'s shape only when the two shapes
    agree after dropping size-1 axes. The training-mean baseline is used only
    when ``y_train`` has the same per-sample shape as ``y_test``; otherwise
    skill falls back to R^2 and the details say so. A per-channel RMSE table
    follows for a vector output (every channel up to 20, else the ten worst)
    and for the channel axis of a ``(n, C, H, W)`` output; a ``(n, L)`` output
    declared a field with ``metadata['error_field']['is_field']`` gets none,
    since its columns are grid points.

    Needs ``predict``, ``X_test``, and ``y_test``; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` for a predicted-vs-true scatter and a
    residual histogram (built from the finite values only).
    """
    name = "error.pointwise"
    metadata = context.get("metadata") or {}
    cfg = metadata.get("error") or {}
    y_test = get_array(context, "y_test")
    y_hat, _, error = predictions(context)
    if error:
        return CheckResult(name=name, status=Status.FAIL, summary=error)
    if y_hat is None or y_test is None:
        return skip(name, "need y_test and predictions (predict with X_test, or y_pred)")

    y_true = y_test
    if y_hat.shape != y_true.shape:
        if _squeezed(y_hat.shape) == _squeezed(y_true.shape):
            y_hat = y_hat.reshape(y_true.shape)
        else:
            return CheckResult(
                name=name,
                status=Status.FAIL,
                summary=(
                    f"prediction shape {y_hat.shape} does not match "
                    f"y_test shape {y_true.shape}"
                ),
            )

    all_finite = bool(np.isfinite(y_hat).all())
    yt = y_true.ravel()
    yp = y_hat.ravel()
    resid = yp - yt
    rmse = float(np.sqrt(np.mean(resid**2)))
    mae = float(np.mean(np.abs(resid)))
    max_abs = float(np.max(np.abs(resid))) if resid.size else 0.0
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")

    detail_lines = []
    y_train = get_array(context, "y_train")
    if y_train is not None and _squeezed(y_train.shape[1:]) == _squeezed(
        y_true.shape[1:]
    ):
        base = y_train.reshape(-1, *y_true.shape[1:]).mean(axis=0)
        rmse_base = float(np.sqrt(np.mean((y_true - base) ** 2)))
        skill = 1.0 - rmse / rmse_base if rmse_base > 0 else float("nan")
    else:
        if y_train is not None:
            detail_lines.append(
                f"y_train per-sample shape {y_train.shape[1:]} does not match "
                f"y_test per-sample shape {y_true.shape[1:]}; skill falls back "
                "to R^2 instead of the training-mean baseline"
            )
        skill = r2

    max_rmse = cfg.get("max_rmse")
    warn_skill = float(cfg.get("warn_skill", 0.5))
    metrics = {
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_abs,
        "r2": r2,
        "skill_vs_mean_baseline": skill,
        "warn_skill": warn_skill,
    }
    if max_rmse is not None:
        metrics["max_rmse"] = float(max_rmse)

    if y_true.ndim >= 4:
        # (n, C, H, W, ...): axis 1 holds the channels, the grid axes follow.
        n_ch = y_true.shape[1]
        grid_axes = (0, *range(2, y_true.ndim))
        per_ch = np.sqrt(((y_hat - y_true) ** 2).mean(axis=grid_axes))
    else:
        n_ch = int(np.prod(y_true.shape[1:])) if y_true.ndim >= 2 else 1
        per_ch = np.sqrt(
            ((y_hat.reshape(y_true.shape[0], -1) - y_true.reshape(y_true.shape[0], -1)) ** 2)
            .mean(axis=0)
        )
    # Columns of a (n, C) output are channels unless it is declared a 1-D field (grid
    # points, which error.field covers); a (n, C, H, W) output has its channels on axis 1.
    vector = y_true.ndim == 2 and not (metadata.get("error_field") or {}).get("is_field", False)
    if n_ch > 1 and (vector or y_true.ndim >= 4):
        # Every channel when there are few; for a wide vector output, the ten worst.
        channels, note = names(context, "output_names", n_ch, "channel")
        order = range(n_ch) if n_ch <= 20 else np.argsort(-per_ch)[:10]
        detail_lines.append(
            "Per-channel RMSE:" if n_ch <= 20 else f"Worst 10 of {n_ch} channels by RMSE:"
        )
        detail_lines += [f"- {channels[i]}: {per_ch[i]:.4g}" for i in order]
        if note:
            detail_lines.append(note)
    details = "\n".join(detail_lines)

    figures = []
    plt = want_figures(context)
    if plt is not None and resid.size:
        finite = np.isfinite(yt) & np.isfinite(yp)
        yt_f, yp_f, resid_f = yt[finite], yp[finite], resid[finite]
        if yt_f.size:
            rng = np.random.default_rng(0)
            idx = (
                rng.choice(yt_f.size, size=2000, replace=False)
                if yt_f.size > 2000
                else slice(None)
            )
            fig1, ax1 = plt.subplots(figsize=(4, 4))
            ax1.scatter(yt_f[idx], yp_f[idx], s=6, alpha=0.4, color="C0")
            lims = [
                float(min(yt_f.min(), yp_f.min())),
                float(max(yt_f.max(), yp_f.max())),
            ]
            ax1.plot(lims, lims, "--", color="#888888", lw=1)
            ax1.set_xlabel("true")
            ax1.set_ylabel("predicted")
            ax1.set_title("error.pointwise: predicted vs true")
            fig1.tight_layout()
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            ax2.hist(resid_f, bins=40, color="C0")
            ax2.set_xlabel("residual (predicted - true)")
            ax2.set_ylabel("count")
            ax2.set_title("error.pointwise: residuals")
            fig2.tight_layout()
            figures += [fig1, fig2]

    skill_val = skill if np.isfinite(skill) else r2

    action = ""
    if not all_finite:
        status = Status.FAIL
        summary = "predictions contain NaN or inf"
        action = _ACTION_NONFINITE
    elif max_rmse is not None and rmse > float(max_rmse):
        status = Status.FAIL
        summary = f"RMSE {rmse:.4g} exceeds the budget {float(max_rmse):.4g}"
        action = _ACTION_BUDGET
    elif not np.isfinite(skill_val):
        status = Status.WARN
        summary = f"RMSE {rmse:.4g}; skill undefined (constant target)"
        action = (
            "The target is constant on the test split, so the error says little; "
            "test on a wider set."
        )
    elif skill_val <= 0:
        status = Status.FAIL
        summary = f"no skill: RMSE {rmse:.4g} is no better than predicting the mean"
        action = _ACTION_NO_SKILL
    elif skill_val < warn_skill:
        status = Status.WARN
        summary = f"low skill {skill_val:.2f} (RMSE {rmse:.4g})"
        action = "Look at the worst channels in the table; add data or capacity where they fail."
    else:
        status = Status.PASS
        summary = f"RMSE {rmse:.4g}, skill {skill_val:.2f}"

    return CheckResult(
        name=name,
        status=status,
        summary=summary,
        metrics=metrics,
        details=details,
        figures=figures,
        action=action,
    )


_ACTION_NONFINITE = (
    "Find the inputs that give non-finite outputs; clip or renormalize them, or "
    "restrict the domain."
)
_ACTION_BUDGET = "Train longer or enlarge the model, or revise the budget if it was a guess."
_ACTION_NO_SKILL = (
    "The surrogate is not learning the mapping: check that inputs and outputs are "
    "aligned, the normalization is applied on both paths, and the training loss fell."
)


pointwise.check_name = "error.pointwise"


def field(**context: Any) -> CheckResult:
    """Field-level error for spatial-field surrogates: percent-error maps.

    For surrogates whose output is a spatial field (a 1-D profile, a 2-D map,
    etc.) this check reports the field RMSE, the mean and max
    absolute percent error (per sample, normalized by that sample's mean
    magnitude), the worst sample, and a skill score against the mean-field
    baseline. Multi-channel fields ``(n, C, H, W)`` are pooled across
    channels here; ``error.pointwise`` reports the per-channel RMSE.

    An output with two or more trailing axes, ``(n, H, W)`` or ``(n, C, H, W)``,
    is taken as a field. A single trailing axis ``(n, L)`` is not, since it may
    hold unrelated quantities; set ``metadata['error_field']['is_field']`` to
    ``True`` when it is a 1-D field (a profile or a line), or to ``False`` to
    turn the check off. Tabular outputs SKIP here (``error.pointwise`` covers
    them).

    The check also splits the error by wavenumber. The power of the error
    field, summed over samples and channels, is compared with the power of
    the true field in the low, mid, and high thirds of wavenumber magnitude
    (the PDEBench fRMSE bands). The square root of each ratio is reported as
    ``spectral_rel_error_{low,mid,high}``, and each band's share of the true
    energy as ``spectral_energy_share_{low,mid,high}``. A surrogate that
    smooths the fine scales keeps a low RMSE while the high band's relative
    error goes to 1; a band that holds almost none of the true energy gets a
    large relative error from any output noise, so the verdict only looks at
    the high band when its share is at least ``min_band_share`` (default
    1e-4).

    Verdict: NaN/inf or shape mismatch -> FAIL; no skill vs the mean field ->
    FAIL; mean percent error above ``fail_pct`` (default 20) -> FAIL; above
    ``warn_pct`` (default 5) -> WARN; high-band relative error above
    ``warn_high_band`` (default 0.5) on a band that carries energy -> WARN,
    worded as smoothed away or as spurious energy; otherwise PASS. Shapes are
    handled as in ``pointwise``. The mean-field baseline uses ``y_train``
    only when its per-sample shape matches ``y_test``; otherwise it is
    derived from ``y_test`` and the details say so. With
    ``metadata['make_figures'] = True`` a side-by-side true / predicted /
    percent-error panel for the worst sample (largest per-sample percent
    error) and a power-spectrum panel are attached; both are skipped when
    predictions are not finite.
    """
    name = "error.field"
    metadata = context.get("metadata") or {}
    cfg = metadata.get("error_field") or {}
    y_test = get_array(context, "y_test")
    y_hat, _, error = predictions(context)
    if error:
        return CheckResult(name=name, status=Status.FAIL, summary=error)
    if y_hat is None or y_test is None:
        return skip(name, "need y_test and predictions (predict with X_test, or y_pred)")

    y_true = y_test
    field_shape = y_true.shape[1:]
    if not cfg.get("is_field", y_true.ndim >= 3):
        return skip(
            name,
            f"output with per-sample shape {field_shape} is not treated as a spatial "
            "field; set metadata['error_field']['is_field'] = True if it is one (a 1-D "
            "profile, say)",
        )

    if y_hat.shape != y_true.shape:
        if _squeezed(y_hat.shape) == _squeezed(y_true.shape):
            y_hat = y_hat.reshape(y_true.shape)
        else:
            return CheckResult(
                name=name,
                status=Status.FAIL,
                summary=(
                    f"prediction shape {y_hat.shape} does not match "
                    f"y_test shape {y_true.shape}"
                ),
            )

    all_finite = bool(np.isfinite(y_hat).all())
    axes = tuple(range(1, y_true.ndim))
    per_sample_mae = np.abs(y_hat - y_true).mean(axis=axes)
    denom = np.abs(y_true).mean(axis=axes) + 1e-8
    per_sample_pct = 100.0 * per_sample_mae / denom
    mean_abs_pct = float(np.mean(per_sample_pct))
    max_abs_pct = float(np.max(per_sample_pct))
    worst = int(np.argmax(per_sample_pct))
    rmse = float(np.sqrt(np.mean((y_hat - y_true) ** 2)))

    detail_lines = []
    y_train = get_array(context, "y_train")
    if y_train is not None and _squeezed(y_train.shape[1:]) == _squeezed(field_shape):
        ref = y_train
    else:
        if y_train is not None:
            detail_lines.append(
                f"y_train per-sample shape {y_train.shape[1:]} does not match "
                f"the field shape {field_shape}; the mean-field baseline is "
                "derived from y_test instead"
            )
        ref = y_true
    base = ref.reshape(-1, *field_shape).mean(axis=0)
    rmse_base = float(np.sqrt(np.mean((y_true - base) ** 2)))
    skill = 1.0 - rmse / rmse_base if rmse_base > 0 else float("nan")

    warn_pct = float(cfg.get("warn_pct", 5.0))
    fail_pct = float(cfg.get("fail_pct", 20.0))
    warn_high_band = float(cfg.get("warn_high_band", 0.5))
    min_band_share = float(cfg.get("min_band_share", 1e-4))
    max_rmse = cfg.get("max_rmse")

    metrics = {
        "field_rmse": rmse,
        "mean_abs_percent_error": mean_abs_pct,
        "max_abs_percent_error": max_abs_pct,
        "worst_sample_index": float(worst),
        "skill_vs_mean_field": skill,
        "warn_pct": warn_pct,
        "fail_pct": fail_pct,
        "warn_high_band": warn_high_band,
        "min_band_share": min_band_share,
    }
    judge_high = False
    smoothed = False
    spectrum = None
    if all_finite:
        rel, share, pred_over_true, *spectrum = _spectral_bands(y_true, y_hat)
        metrics.update({f"spectral_rel_error_{band}": v for band, v in rel.items()})
        metrics.update({f"spectral_energy_share_{band}": v for band, v in share.items()})
        bands = ("low", "mid", "high")
        detail_lines.append(
            "Wavenumber bands, low to high: share of true energy "
            + ", ".join(f"{share[b]:.2g}" for b in bands)
            + "; relative error "
            + ", ".join(f"{rel[b]:.2g}" for b in bands)
        )
        rel_high, share_high = rel["high"], share["high"]
        judge_high = (
            np.isfinite(rel_high) and share_high >= min_band_share and rel_high > warn_high_band
        )
        smoothed = pred_over_true["high"] < 1.0

    figures = []
    plt = want_figures(context)
    if plt is not None and all_finite:
        figures = _field_figures(plt, y_true[worst], y_hat[worst])
        figures.append(_spectrum_figure(plt, *spectrum))

    action = ""
    if not all_finite:
        status, summary = Status.FAIL, "field predictions contain NaN or inf"
        action = _ACTION_NONFINITE
    elif max_rmse is not None and rmse > float(max_rmse):
        status = Status.FAIL
        summary = f"field RMSE {rmse:.4g} exceeds budget {float(max_rmse):.4g}"
        action = _ACTION_BUDGET
    elif np.isfinite(skill) and skill <= 0:
        status = Status.FAIL
        summary = "no skill: field error is no better than the mean field"
        action = _ACTION_NO_SKILL
    elif mean_abs_pct > fail_pct:
        status = Status.FAIL
        summary = f"mean field error {mean_abs_pct:.1f}% exceeds {fail_pct:.0f}%"
        action = _ACTION_FIELD
    elif mean_abs_pct > warn_pct:
        status = Status.WARN
        summary = f"mean field error {mean_abs_pct:.1f}%"
        action = _ACTION_FIELD
    elif judge_high:
        status = Status.WARN
        what = "is smoothed away" if smoothed else "carries spurious energy"
        summary = (
            f"mean field error {mean_abs_pct:.1f}%, but the top third of wavenumbers "
            f"{what} (relative error {rel_high:.2f} on {100 * share_high:.2g}% of the "
            "true energy)"
        )
        action = (
            "The surrogate smooths the finest scales; if your use needs them, weight "
            "the loss toward high wavenumbers or raise the model's resolution."
            if smoothed
            else "The surrogate adds fine-scale energy the true fields do not have; look "
            "for aliasing or noise in the output layer, or filter the output if the fine "
            "scales are not used."
        )
    else:
        status = Status.PASS
        summary = f"mean field error {mean_abs_pct:.1f}%, skill {skill:.2f}"

    return CheckResult(
        name=name,
        status=status,
        summary=summary,
        metrics=metrics,
        details="\n".join(detail_lines),
        figures=figures,
        action=action,
    )


_ACTION_FIELD = (
    "Look at the worst-sample panel: error concentrated in one region wants "
    "training data there; error everywhere means the model is underfitting."
)


def _spectral_bands(y_true: np.ndarray, y_hat: np.ndarray):
    """Relative error energy in the low, mid, and high thirds of wavenumber.

    Transforms over the field axes (the trailing axes; axis 1 is treated as
    channels when the per-sample output has three or more axes) and sums the
    power over samples and channels. Returns the per-band relative errors,
    each band's share of the true energy, the predicted-to-true energy ratio
    per band, then the integer wavenumbers, the true and predicted spectra,
    and the largest wavenumber, for the spectrum panel.
    """
    field_axes = (
        tuple(range(2, y_true.ndim)) if y_true.ndim >= 4 else tuple(range(1, y_true.ndim))
    )
    other = tuple(a for a in range(y_true.ndim) if a not in field_axes)
    p_true = (np.abs(np.fft.fftn(y_true, axes=field_axes)) ** 2).sum(axis=other)
    p_pred = (np.abs(np.fft.fftn(y_hat, axes=field_axes)) ** 2).sum(axis=other)
    p_err = (np.abs(np.fft.fftn(y_hat - y_true, axes=field_axes)) ** 2).sum(axis=other)
    grids = np.meshgrid(
        *[np.abs(np.fft.fftfreq(y_true.shape[a], d=1.0 / y_true.shape[a])) for a in field_axes],
        indexing="ij",
    )
    kmag = np.sqrt(sum(g**2 for g in grids))
    kmax = float(kmag.max())
    band = np.minimum((3.0 * kmag / kmax).astype(int), 2) if kmax > 0 else np.zeros_like(kmag, int)
    total = float(p_true.sum())
    rel, share, pred_over_true = {}, {}, {}
    for b, label in enumerate(("low", "mid", "high")):
        e_true = float(p_true[band == b].sum())
        share[label] = e_true / total if total > 0 else float("nan")
        if e_true > 0:
            rel[label] = float(np.sqrt(p_err[band == b].sum() / e_true))
            pred_over_true[label] = float(p_pred[band == b].sum() / e_true)
        else:
            rel[label] = pred_over_true[label] = float("nan")
    k_int = np.rint(kmag).astype(int).ravel()
    spec_true = np.bincount(k_int, weights=p_true.ravel())
    spec_pred = np.bincount(k_int, weights=p_pred.ravel())
    return rel, share, pred_over_true, np.arange(spec_true.size), spec_true, spec_pred, kmax


def _spectrum_figure(plt, k, spec_true, spec_pred, kmax):
    """True and predicted power against wavenumber, with the band edges marked."""
    fig, ax = plt.subplots(figsize=(5, 3.2))
    m = k > 0
    ax.plot(k[m], spec_true[m], color="#222222", lw=1, label="true")
    ax.plot(k[m], spec_pred[m], color="C0", lw=1, ls="--", label="predicted")
    for edge in (kmax / 3.0, 2.0 * kmax / 3.0):
        ax.axvline(edge, ls=":", lw=1, color="#57606a")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("wavenumber")
    ax.set_ylabel("power")
    ax.set_title("error.field: power spectrum")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def by_input(**context: Any) -> CheckResult:
    """Where in input space the error concentrates.

    Aggregate error can hide a surrogate that fails in one region. This
    check bins the per-sample test error along each input feature into
    ``n_bins`` quantile bins (default 10, fewer so that each bin holds at
    least 20 samples) and finds the bin whose RMSE is furthest above the
    RMSE of every other sample. When the inputs have at least half as many
    features as test rows (a field, say), the features are replaced by four
    per-sample summaries: mean, std, min, max.

    Verdict: worst-bin RMSE above ``fail_ratio`` (default 3) times the rest
    -> FAIL; above ``warn_ratio`` (default 2) -> WARN; otherwise PASS. A ratio
    near 1 means the error is spread evenly. Keys live under
    ``metadata['error_by_input']``. Needs ``X_test``, ``y_test``, and
    predictions, and at least 40 test samples; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` for the per-bin RMSE of the worst
    feature.
    """
    name = "error.by_input"
    metadata = context.get("metadata") or {}
    cfg = metadata.get("error_by_input") or {}
    y_test = get_array(context, "y_test")
    x_test = get_array(context, "X_test")
    y_hat, _, error = predictions(context)
    if error:
        return CheckResult(name=name, status=Status.FAIL, summary=error)
    if y_hat is None or y_test is None or x_test is None:
        return skip(name, "need X_test, y_test, and predictions (predict with X_test, or y_pred)")
    if y_hat.shape != y_test.shape:
        if _squeezed(y_hat.shape) != _squeezed(y_test.shape):
            return CheckResult(
                name=name,
                status=Status.FAIL,
                summary=(
                    f"prediction shape {y_hat.shape} does not match "
                    f"y_test shape {y_test.shape}"
                ),
            )
        y_hat = y_hat.reshape(y_test.shape)
    n = y_test.shape[0]
    x2 = as_2d(x_test)
    if x2.shape[0] != n:
        return CheckResult(
            name=name, status=Status.FAIL,
            summary=f"X_test has {x2.shape[0]} rows but y_test has {n}",
        )
    if n < 40:
        return skip(name, f"need at least 40 test samples to bin the error, got {n}")
    sq = ((y_hat - y_test) ** 2).reshape(n, -1).mean(axis=1)
    if not np.isfinite(sq).all():
        return CheckResult(
            name=name, status=Status.FAIL, summary="predictions contain NaN or inf",
            action=_ACTION_NONFINITE,
        )
    overall = float(np.sqrt(sq.mean()))

    detail_lines = []
    if 2 * x2.shape[1] >= n + 1:
        feats = np.column_stack([x2.mean(axis=1), x2.std(axis=1), x2.min(axis=1), x2.max(axis=1)])
        labels = ["input mean", "input std", "input min", "input max"]
        detail_lines.append(
            f"Inputs have {x2.shape[1]} features for {n} rows, so the error is binned by "
            "four per-sample summaries (mean, std, min, max) instead."
        )
    else:
        feats = x2
        labels, note = names(context, "feature_names", x2.shape[1], "feature")
        if note:
            detail_lines.append(note)
    n_bins = max(2, min(int(cfg.get("n_bins", 10)), n // 20))
    warn_ratio = float(cfg.get("warn_ratio", 2.0))
    fail_ratio = float(cfg.get("fail_ratio", 3.0))

    worst = None  # (ratio, feature, low, high, rmse_bin, rmse_rest)
    curves = {}
    for j in range(feats.shape[1]):
        col = feats[:, j]
        edges = np.quantile(col, np.linspace(0.0, 1.0, n_bins + 1))
        which = np.clip(np.searchsorted(edges[1:-1], col, side="right"), 0, n_bins - 1)
        best = None
        centers, curve = [], []
        for b in range(n_bins):
            m = which == b
            if not m.any() or m.all():  # a bin holding every row is not a region
                continue
            rmse_bin = float(np.sqrt(sq[m].mean()))
            rmse_rest = float(np.sqrt(sq[~m].mean()))
            if rmse_rest > 0:
                ratio = rmse_bin / rmse_rest
            else:
                ratio = float("inf") if rmse_bin > 0 else 1.0
            centers.append(float(col[m].mean()))
            curve.append(rmse_bin)
            if best is None or ratio > best[0]:
                best = (ratio, j, float(edges[b]), float(edges[b + 1]), rmse_bin, rmse_rest)
        curves[j] = (centers, curve)
        if best is None:
            continue
        if j < 20:
            detail_lines.append(
                f"- {labels[j]}: worst bin [{best[2]:.3g}, {best[3]:.3g}], "
                f"RMSE {best[4]:.3g}, {best[0]:.1f}x the rest"
            )
        if worst is None or best[0] > worst[0]:
            worst = best
    if worst is None:
        return skip(name, "no input feature varies enough to bin the error")
    ratio, j, low, high, rmse_bin, rmse_rest = worst
    label = labels[j]
    metrics = {
        "overall_rmse": overall,
        "worst_bin_rmse": rmse_bin,
        "rest_rmse": rmse_rest,
        "worst_ratio": ratio,
        "worst_feature_index": float(j),
        "worst_bin_low": low,
        "worst_bin_high": high,
        "n_bins": float(n_bins),
        "warn_ratio": warn_ratio,
        "fail_ratio": fail_ratio,
    }

    figures = []
    plt = want_figures(context)
    if plt is not None:
        centers, curve = curves[j]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(centers, curve, "o-", color="C0", ms=4, lw=1, label="RMSE per bin")
        ax.axhline(overall, ls="--", lw=1, color="#57606a", label="overall")
        ax.set_ylim(bottom=0)
        ax.set_xlabel(label)
        ax.set_ylabel("RMSE")
        ax.set_title(f"error.by_input: RMSE by {label}")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        figures.append(fig)

    action = "Add training data in that input region, or state it as outside the valid domain."
    where = f"{label} in [{low:.3g}, {high:.3g}]"
    if ratio > fail_ratio:
        status = Status.FAIL
        summary = f"error concentrates in {where}: RMSE {rmse_bin:.3g}, {ratio:.1f}x the rest"
    elif ratio > warn_ratio:
        status = Status.WARN
        summary = f"error is uneven: {where} has RMSE {rmse_bin:.3g}, {ratio:.1f}x the rest"
    else:
        status = Status.PASS
        summary = (
            f"error is spread evenly across the inputs (worst bin {ratio:.1f}x the rest, "
            f"overall RMSE {overall:.3g})"
        )
        action = ""

    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics,
        details="\n".join(detail_lines), figures=figures, action=action,
    )


by_input.check_name = "error.by_input"


field.check_name = "error.field"


def _field_figures(plt, true_field: np.ndarray, pred_field: np.ndarray) -> list:
    """Build the true / predicted / percent-error panel for one field sample.

    A ``(C, H, W)`` sample is shown through its first channel.
    """
    true_field = np.asarray(true_field)
    pred_field = np.asarray(pred_field)
    if true_field.ndim == 3:
        true_field, pred_field = true_field[0], pred_field[0]
    pct = 100.0 * (pred_field - true_field) / (np.abs(true_field).mean() + 1e-8)

    if true_field.ndim == 2:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
        span = float(np.abs(pct).max()) or 1.0  # diverging map centred on zero
        panels = [
            (axs[0], true_field, "true", "viridis", {}),
            (axs[1], pred_field, "predicted", "viridis", {}),
            (axs[2], pct, "percent error", "coolwarm", {"vmin": -span, "vmax": span}),
        ]
        for ax, data, title, cmap, limits in panels:
            im = ax.imshow(data, aspect="auto", cmap=cmap, **limits)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle("error.field: worst sample")
        fig.tight_layout()
        return [fig]

    grid = np.arange(true_field.size)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    axs[0].plot(grid, true_field.ravel(), color="#222222", lw=1, label="true")
    axs[0].plot(grid, pred_field.ravel(), color="C0", lw=1, ls="--", label="predicted")
    axs[0].set_title("true vs predicted")
    axs[0].legend()
    axs[1].plot(grid, pct.ravel(), color="#cf222e", lw=1)
    axs[1].set_title("percent error")
    fig.suptitle("error.field: worst sample")
    fig.tight_layout()
    return [fig]
