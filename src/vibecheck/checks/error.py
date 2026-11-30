"""Error checks: pointwise metrics and field-level error maps."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._plot import CYC, INK, MS, RED, colorbar, legend, map_panel, panels
from .._utils import (
    ACTION_NONFINITE,
    NEED_PREDICTIONS,
    as_2d,
    get_array,
    match_shape,
    names,
    no_test_rows,
    nonfinite_targets,
    predict_failed,
    predictions,
    same_sample_shape,
    shape_mismatch,
    skip,
    want_figures,
)
from ..core import CheckResult, Status


def pointwise(**context: Any) -> CheckResult:
    """Predicted-vs-true error, with a skill score against a mean baseline.

    Runs ``predict`` on ``X_test`` and compares to ``y_test``, reporting RMSE,
    MAE, max absolute error, R^2, and a skill score: ``1 - RMSE / RMSE_base``,
    where the baseline always predicts the training mean of each output value.
    Skill is 1 for a perfect surrogate and 0 for one no better than the mean.

    Skill is also computed per output channel, and the verdict uses the worst
    channel, or the overall skill when that is lower. A pooled score is
    dominated by the channels with the largest values, so a surrogate can
    score 0.99 overall while one channel, in small units, has no skill at
    all. Channels are the columns of a ``(n, C)`` output and axis 1 of a
    ``(n, C, H, W)`` output. A ``(n, L)`` output declared a field with
    ``metadata['error_field']['is_field']`` has no channels, since its
    columns are grid points, and is judged on the pooled skill.

    Verdict:

    - predictions or ``y_test`` with NaN/inf, a shape mismatch, or a raised
      ``predict`` -> FAIL;
    - an RMSE budget ``metadata['error']['max_rmse']`` that is exceeded -> FAIL;
    - skill at or below zero on any channel or overall (no better than
      predicting the mean) -> FAIL;
    - skill undefined because the target is constant -> WARN;
    - positive but low skill on any channel (below ``warn_skill``, default 0.5)
      -> WARN;
    - otherwise PASS.

    A prediction is reshaped to ``y_test``'s shape only when the sample
    axes match and the other axes agree after dropping size-1 axes. The
    baseline is the training mean only when ``y_train`` has the same
    per-sample shape as ``y_test``; otherwise it is the test-set mean and the
    details say so. A per-channel table of RMSE and skill follows (every
    channel up to 20, else the ten worst by skill). A channel whose target is
    constant has no skill of its own; its error still counts through the
    overall skill, which is why the verdict takes the lower of the two.

    Needs ``predict``, ``X_test``, and ``y_test``; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` for a predicted-vs-true scatter and a
    residual histogram (built from the finite values only).
    """
    name = "error.pointwise"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("error") or {}
    y_test = get_array(context, "y_test")
    if y_test is None:
        return skip(name, NEED_PREDICTIONS)
    y_hat, _, error = predictions(context)
    if error:
        return predict_failed(name, error)
    if y_hat is None:
        return skip(name, NEED_PREDICTIONS)

    y_true = y_test
    aligned = match_shape(y_hat, y_true.shape)
    if aligned is None:
        return shape_mismatch(name, y_hat.shape, y_true.shape)
    y_hat = aligned
    if not np.isfinite(y_true).all():
        return nonfinite_targets(name, y_true)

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
    if y_train is not None and same_sample_shape(y_train.shape, y_true.shape):
        base = y_train.reshape(-1, *y_true.shape[1:]).mean(axis=0)
    else:
        if y_train is not None:
            detail_lines.append(
                f"y_train per-sample shape {y_train.shape[1:]} does not match "
                f"y_test per-sample shape {y_true.shape[1:]}; the skill baseline is "
                "the test-set mean instead of the training mean"
            )
        base = y_true.mean(axis=0)
    rmse_base = float(np.sqrt(np.mean((y_true - base) ** 2)))
    skill = 1.0 - rmse / rmse_base if rmse_base > 0 else float("nan")

    # Per-channel RMSE and skill. A (n, C, H, W) output has its channels on axis 1;
    # the columns of a (n, C) output are channels unless it is declared a 1-D field.
    if y_true.ndim >= 4:
        n_ch = y_true.shape[1]
        pool = (0, *range(2, y_true.ndim))
        per_ch = np.sqrt(((y_hat - y_true) ** 2).mean(axis=pool))
        per_ch_base = np.sqrt(((y_true - base) ** 2).mean(axis=pool))
    else:
        n_ch = int(np.prod(y_true.shape[1:])) if y_true.ndim >= 2 else 1
        flat = y_true.reshape(y_true.shape[0], -1)
        per_ch = np.sqrt(((y_hat.reshape(flat.shape) - flat) ** 2).mean(axis=0))
        per_ch_base = np.sqrt(((flat - np.ravel(base)) ** 2).mean(axis=0))
    is_field = (metadata.get("error_field") or {}).get("is_field", False)
    has_channels = n_ch > 1 and ((y_true.ndim == 2 and not is_field) or y_true.ndim >= 4)
    channels, note = names(context, "output_names", n_ch, "channel")
    worst_ch = None
    if has_channels:
        with np.errstate(divide="ignore", invalid="ignore"):
            per_ch_skill = np.where(per_ch_base > 0, 1.0 - per_ch / per_ch_base, np.nan)
        if np.isfinite(per_ch_skill).any():
            worst_ch = int(np.nanargmin(per_ch_skill))
        by_skill = np.argsort(np.nan_to_num(per_ch_skill, nan=np.inf))  # constant channels last
        order = range(n_ch) if n_ch <= 20 else by_skill[:10]
        detail_lines.append(
            "Per-channel RMSE and skill:" if n_ch <= 20
            else f"Worst 10 of {n_ch} channels by skill:"
        )
        detail_lines += [
            f"- {channels[i]}: RMSE {per_ch[i]:.4g}, skill {per_ch_skill[i]:.3f}"
            if np.isfinite(per_ch_skill[i])
            else f"- {channels[i]}: RMSE {per_ch[i]:.4g}, skill undefined (constant target)"
            for i in order
        ]
        if note:
            detail_lines.append(note)
    details = "\n".join(detail_lines)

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
    if worst_ch is not None:
        metrics["worst_channel_skill"] = float(per_ch_skill[worst_ch])
        metrics["worst_channel_index"] = float(worst_ch)
    if max_rmse is not None:
        metrics["max_rmse"] = float(max_rmse)

    figures = []
    plt = want_figures(context)
    if plt is not None and resid.size:
        finite = np.isfinite(yt) & np.isfinite(yp)
        if finite.any():
            figures = _pointwise_figures(plt, yt[finite], yp[finite])

    # The worst channel, unless the pooled skill is lower: a channel with a constant
    # target has no skill of its own, and only the pooled score sees its error.
    judged, where, by_channel = skill, "", False
    if worst_ch is not None and not skill < per_ch_skill[worst_ch]:  # NaN: the channel decides
        judged, where, by_channel = (
            float(per_ch_skill[worst_ch]), f" on {channels[worst_ch]}", True
        )
    elif worst_ch is not None:
        where = " overall"
    action = ""
    if not all_finite:
        status = Status.FAIL
        summary = "predictions contain NaN or inf"
        action = ACTION_NONFINITE
    elif max_rmse is not None and rmse > float(max_rmse):
        status = Status.FAIL
        summary = f"RMSE {rmse:.4g} exceeds the budget {float(max_rmse):.4g}"
        action = _ACTION_BUDGET
    elif np.isnan(judged):  # -inf, from an overflowing error, is no skill: a FAIL below
        status = Status.WARN
        summary = f"RMSE {rmse:.4g}; skill undefined (constant target)"
        action = (
            "The target is constant on the test split, so the error says little; "
            "test on a wider set."
        )
    elif judged <= 0:
        status = Status.FAIL
        summary = f"no skill{where}: its error is no better than predicting the mean"
        if by_channel:
            summary += f" (overall skill {skill:.2f})"
        action = _ACTION_NO_SKILL
    elif judged < warn_skill:
        status = Status.WARN
        summary = f"low skill {judged:.2f}{where} (overall RMSE {rmse:.4g}, skill {skill:.2f})"
        action = "Look at the worst channels in the table; add data or capacity where they fail."
    else:
        status = Status.PASS
        summary = f"RMSE {rmse:.4g}, skill {skill:.2f}"
        if by_channel:
            summary += f" (worst channel {channels[worst_ch]}, {judged:.2f})"

    return CheckResult(
        name=name,
        status=status,
        summary=summary,
        metrics=metrics,
        details=details,
        figures=figures,
        action=action,
    )


_ACTION_BUDGET = "Train longer or enlarge the model, or revise the budget if it was a guess."
_ACTION_NO_SKILL = (
    "The surrogate is not learning the mapping: check that inputs and outputs are "
    "aligned, the normalization is applied on both paths, and the training loss fell."
)


pointwise.check_name = "error.pointwise"
pointwise.assumes = (
    "The skill baseline predicts the training mean of each output, and a channel's error "
    "pools all of its values."
)


def field(**context: Any) -> CheckResult:
    """Field-level error for spatial-field surrogates: percent-error maps.

    For surrogates whose output is a spatial field (a 1-D profile, a 2-D map,
    etc.) this check reports the field RMSE, the mean and max
    absolute percent error (per sample, normalized by that sample's mean
    magnitude; a sample whose mean magnitude is below 1e-8 of the dataset's
    is normalized by that floor instead), the worst sample, and a skill score
    against the mean-field baseline. Multi-channel fields ``(n, C, H, W)`` are pooled across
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

    Verdict: NaN/inf in predictions or ``y_test``, or a shape mismatch ->
    FAIL; field RMSE above the budget
    ``max_rmse``, when one is set -> FAIL; no skill vs the mean field ->
    FAIL; mean percent error above ``fail_pct`` (default 20) -> FAIL; above
    ``warn_pct`` (default 5) -> WARN; high-band relative error above
    ``warn_high_band`` (default 0.5) on a band that carries energy -> WARN,
    worded as smoothed away or as spurious energy; otherwise PASS. Shapes are
    handled as in ``pointwise``. The mean-field baseline uses ``y_train``
    only when its per-sample shape matches ``y_test``; otherwise it is
    derived from ``y_test`` and the details say so. With
    ``metadata['make_figures'] = True`` the worst sample (largest per-sample
    percent error) is drawn: for a 2-D field, three maps (true, predicted on
    the same colour scale, and percent error); for a 1-D field, true and
    predicted profiles beside the percent error. A power-spectrum panel
    follows. A ``(C, H, W)`` sample is drawn through its first channel. No
    figures are drawn when predictions are not finite.
    """
    name = "error.field"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("error_field") or {}
    y_test = get_array(context, "y_test")
    if y_test is None:
        return skip(name, NEED_PREDICTIONS)
    y_true = y_test
    field_shape = y_true.shape[1:]
    if not cfg.get("is_field", y_true.ndim >= 3):
        return skip(
            name,
            f"output with per-sample shape {field_shape} is not treated as a spatial "
            "field; set metadata['error_field']['is_field'] = True if it is one (a 1-D "
            "profile, say)",
        )
    y_hat, _, error = predictions(context)
    if error:
        return predict_failed(name, error)
    if y_hat is None:
        return skip(name, NEED_PREDICTIONS)

    aligned = match_shape(y_hat, y_true.shape)
    if aligned is None:
        return shape_mismatch(name, y_hat.shape, y_true.shape)
    y_hat = aligned
    if not np.isfinite(y_true).all():
        return nonfinite_targets(name, y_true)

    all_finite = bool(np.isfinite(y_hat).all())
    axes = tuple(range(1, y_true.ndim))
    per_sample_mae = np.abs(y_hat - y_true).mean(axis=axes)
    # Percent of each sample's mean magnitude. The floor is relative to the data, so a
    # field in small units (values near 1e-9, say) is not swamped by a fixed epsilon.
    magnitude = np.abs(y_true).mean(axis=axes)
    floor = max(1e-8 * float(magnitude.mean()), np.finfo(float).tiny)
    per_sample_pct = 100.0 * per_sample_mae / np.maximum(magnitude, floor)
    mean_abs_pct = float(np.mean(per_sample_pct))
    max_abs_pct = float(np.max(per_sample_pct))
    worst = int(np.argmax(per_sample_pct))
    rmse = float(np.sqrt(np.mean((y_hat - y_true) ** 2)))

    detail_lines = []
    y_train = get_array(context, "y_train")
    if y_train is not None and same_sample_shape(y_train.shape, y_true.shape):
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
        figures = _field_figures(plt, y_true[worst], y_hat[worst], floor)
        if spectrum[0].size > 1:  # a grid of one point has no wavenumber above zero
            figures.append(_spectrum_figure(plt, *spectrum))

    action = ""
    if not all_finite:
        status, summary = Status.FAIL, "field predictions contain NaN or inf"
        action = ACTION_NONFINITE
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
    fig, ax = panels(plt)
    m = k > 0
    ax.plot(k[m], spec_true[m], color=INK, lw=2.0, label="true")
    ax.plot(k[m], spec_pred[m], color=RED, lw=1.2, ls="--", label="predicted")
    for i, edge in enumerate((kmax / 3.0, 2.0 * kmax / 3.0)):
        ax.axvline(edge, color=INK, lw=0.8, ls=":", label="band edges" if i == 0 else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(float(k[m].min()), float(k[m].max()))
    ax.set_xlabel("wavenumber (cycles per domain)")
    ax.set_ylabel("spectral power")
    legend(ax)
    return fig


def by_input(**context: Any) -> CheckResult:
    """Where in input space the error concentrates.

    Aggregate error can hide a surrogate that fails in one region. This
    check bins the per-sample test error along each input feature into
    ``n_bins`` quantile bins (default 10, fewer so that each bin holds at
    least 20 samples) and finds the bin whose RMSE is furthest above the
    RMSE of every other sample. A feature with no more distinct values than
    bins (a flag, a category) is binned by value instead, since its quantile
    edges would tie; a value is judged only when it and the rest each hold at
    least 20 samples. Tied edges can also leave a quantile bin nearly empty;
    one with under half its share of rows is not judged. The details count
    the bins left out. When the inputs have at least half as many
    features as test rows (a field, say), the features are replaced by four
    per-sample summaries: mean, std, min, max.

    Verdict: worst-bin RMSE above ``fail_ratio`` (default 3) times the rest
    -> FAIL; above ``warn_ratio`` (default 2) -> WARN; otherwise PASS. A ratio
    near 1 means the error is spread evenly. NaN/inf in predictions or
    ``y_test`` -> FAIL. Keys live under
    ``metadata['error_by_input']``. Needs ``X_test``, ``y_test``, and
    predictions, and at least 40 test samples; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` for the per-bin RMSE of the worst
    feature.
    """
    name = "error.by_input"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("error_by_input") or {}
    y_test = get_array(context, "y_test")
    x_test = get_array(context, "X_test")
    need = "need X_test, y_test, and predictions (predict with X_test, or y_pred)"
    if y_test is None or x_test is None:
        return skip(name, need)
    y_hat, _, error = predictions(context)
    if error:
        return predict_failed(name, error)
    if y_hat is None:
        return skip(name, need)
    aligned = match_shape(y_hat, y_test.shape)
    if aligned is None:
        return shape_mismatch(name, y_hat.shape, y_test.shape)
    y_hat = aligned
    n = y_test.shape[0]
    x2 = as_2d(x_test)
    if x2.shape[0] != n:
        return CheckResult(
            name=name, status=Status.FAIL,
            summary=f"X_test has {x2.shape[0]} rows but y_test has {n}",
            action="Pass X_test and y_test with one row per sample, in the same order.",
        )
    if n < 40:
        return skip(name, f"need at least 40 test samples to bin the error, got {n}")
    if not np.isfinite(y_test).all():
        return nonfinite_targets(name, y_test)
    sq = ((y_hat - y_test) ** 2).reshape(n, -1).mean(axis=1)
    if not np.isfinite(sq).all():
        return CheckResult(
            name=name, status=Status.FAIL, summary="predictions contain NaN or inf",
            action=ACTION_NONFINITE,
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
    n_bins = max(2, min(int(cfg.get("n_bins", 10)), n // _MIN_BIN_ROWS))
    warn_ratio = float(cfg.get("warn_ratio", 2.0))
    fail_ratio = float(cfg.get("fail_ratio", 3.0))

    worst = None  # (ratio, feature, low, high, rmse_bin, rmse_rest)
    curves = {}
    for j in range(feats.shape[1]):
        col = feats[:, j]
        values = np.unique(col)
        if values.size <= n_bins:
            # A flag or a category: quantile edges would tie and put its values in one
            # bin, so each value is a bin, judged only with enough rows on both sides.
            which = np.searchsorted(values, col)
            bounds = [(float(v), float(v)) for v in values]
            min_rows = _MIN_BIN_ROWS
        else:
            edges = np.quantile(col, np.linspace(0.0, 1.0, n_bins + 1))
            which = np.clip(np.searchsorted(edges[1:-1], col, side="right"), 0, n_bins - 1)
            bounds = [(float(edges[b]), float(edges[b + 1])) for b in range(n_bins)]
            min_rows = max(1, n // (2 * n_bins))  # tied edges can leave a bin a row or two
        best = None
        centers, curve = [], []
        n_thin = 0
        for b in range(len(bounds)):
            m = which == b
            if m.sum() < min_rows or (~m).sum() < min_rows:  # every row is not a region
                n_thin += int(0 < m.sum() < min_rows)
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
                best = (ratio, j, *bounds[b], rmse_bin, rmse_rest)
        curves[j] = (centers, curve)
        if n_thin and j < 20:
            detail_lines.append(
                f"- {labels[j]}: {n_thin} bin(s) with fewer than {min_rows} rows not judged"
            )
        if best is None:
            continue
        if j < 20:
            detail_lines.append(
                f"- {labels[j]}: worst bin "
                + (f"at {best[2]:.3g}" if best[2] == best[3] else f"[{best[2]:.3g}, {best[3]:.3g}]")
                + f", RMSE {best[4]:.3g}, {best[0]:.1f}x the rest"
            )
        if worst is None or best[0] > worst[0]:
            worst = best
    if worst is None:
        if any("not judged" in line for line in detail_lines):
            return CheckResult(
                name=name, status=Status.SKIP,
                summary="skipped: no bin holds enough rows to be judged",
                details="\n".join(detail_lines),
            )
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
        fig, ax = panels(plt)
        ax.plot(centers, curve, "o-", color=CYC[0], ms=MS, lw=1.5, label="RMSE per bin")
        ax.axhline(overall, color=INK, lw=1.0, ls="--", label="overall RMSE")
        ax.set_xlabel(f"{label} (bin mean)")
        ax.set_ylabel("RMSE")
        legend(ax)
        figures.append(fig)

    action = "Add training data in that input region, or state it as outside the valid domain."
    where = f"{label} {_bin_text(low, high)}"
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


_MIN_BIN_ROWS = 20  # rows a bin needs for its RMSE to be judged; sets the default bin count


def _bin_text(low: float, high: float) -> str:
    """``= v`` for a single-value bin, else ``in [low, high]``."""
    return f"= {low:.3g}" if low == high else f"in [{low:.3g}, {high:.3g}]"


by_input.check_name = "error.by_input"
by_input.assumes = (
    "Error is binned along one input feature (or one input summary) at a time, so error "
    "that depends on a combination of features can be missed."
)


field.check_name = "error.field"
field.assumes = (
    "The output is a field on a uniform periodic grid for the wavenumber bands; percent "
    "error is relative to each sample's mean magnitude."
)


def _field_figures(plt, true_field: np.ndarray, pred_field: np.ndarray, floor: float) -> list:
    """Figures of one field sample: true, predicted, and percent error.

    A 2-D sample gives three square maps, each with its own colorbar; the true
    and predicted maps share one colour scale so they can be compared by eye.
    A 1-D sample gives one figure of two panels. A ``(C, H, W)`` sample is
    drawn through its first channel. ``floor`` is the check's lower bound on
    the mean magnitude, so the percent error matches the reported numbers.
    """
    true_field = np.asarray(true_field)
    pred_field = np.asarray(pred_field)
    if true_field.ndim == 3:
        true_field, pred_field = true_field[0], pred_field[0]
    pct = 100.0 * (pred_field - true_field) / max(float(np.abs(true_field).mean()), floor)
    pct_label = "error (% of mean |true|)"

    if true_field.ndim == 2:
        low = float(min(true_field.min(), pred_field.min()))
        high = float(max(true_field.max(), pred_field.max()))
        span = float(np.abs(pct).max()) or 1.0  # a diverging scale centred on zero
        figures = []
        for data, label, style in (
            (true_field, "true value", {"cmap": "cividis", "vmin": low, "vmax": high}),
            (pred_field, "predicted value", {"cmap": "cividis", "vmin": low, "vmax": high}),
            (pct, pct_label, {"cmap": "RdBu_r", "vmin": -span, "vmax": span}),
        ):
            fig, ax = map_panel(plt)
            image = ax.imshow(data, origin="lower", aspect="auto", **style)
            ax.set_xlabel("grid index, last axis")
            ax.set_ylabel("grid index, first axis")
            colorbar(fig, image, ax, label)
            figures.append(fig)
        return figures

    grid = np.arange(true_field.size)
    fig, (ax_val, ax_err) = panels(plt, 2)
    ax_val.plot(grid, true_field.ravel(), color=INK, lw=2.0, label="true")
    ax_val.plot(grid, pred_field.ravel(), color=RED, lw=1.2, ls="--", label="predicted")
    ax_val.set_xlabel("grid index")
    ax_val.set_ylabel("value")
    legend(ax_val)
    ax_err.plot(grid, pct.ravel(), color=CYC[0], lw=1.5)
    ax_err.set_xlabel("grid index")
    ax_err.set_ylabel(pct_label)
    return [fig]


def _pointwise_figures(plt, yt: np.ndarray, yp: np.ndarray) -> list:
    """Predicted against true values, and the residual histogram, from finite values only."""
    rng = np.random.default_rng(0)
    idx = rng.choice(yt.size, size=2000, replace=False) if yt.size > 2000 else slice(None)
    fig1, ax1 = panels(plt)
    ax1.plot(yt[idx], yp[idx], "o", ms=MS, color=INK, alpha=0.4, ls="", label="test values")
    lims = [float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))]
    ax1.plot(lims, lims, color=RED, lw=1.2, ls="--", label="predicted = true")
    ax1.set_xlim(*lims)
    ax1.set_ylim(*lims)
    ax1.set_xlabel("true value")
    ax1.set_ylabel("predicted value")
    legend(ax1)
    fig2, ax2 = panels(plt)
    ax2.hist(yp - yt, bins=40, histtype="step", color=CYC[0], lw=1.5)
    ax2.set_xlabel("residual (predicted - true)")
    ax2.set_ylabel("count")
    return [fig1, fig2]
