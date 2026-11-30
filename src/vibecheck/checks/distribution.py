"""Distribution checks: training-domain coverage and drift between splits."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._plot import CYC, INK, MS, RED, legend, panels, pastel
from .._utils import (
    as_2d,
    get_array,
    ks_distance,
    names,
    nn_distances,
    no_test_rows,
    skip,
    standardizer,
    subsample_rows,
    want_figures,
)
from ..core import CheckResult, Status

# Above this iid out-of-envelope rate the per-feature envelope cannot separate
# extrapolation from chance, and coverage switches to nearest-neighbour mode.
_ENVELOPE_LIMIT = 0.1


def coverage(**context: Any) -> CheckResult:
    """Flag test inputs that fall outside the training domain (extrapolation).

    For each input feature the check takes the ``[min, max]`` envelope of the
    training data, widened on each side by ``margin`` times the feature's
    range (default 0), and counts the fraction of test points that fall
    outside it in any feature. A NaN or inf test input counts as outside.
    Assumes the train and test splits share the same feature columns. The
    envelope treats features one at a time: a point inside every feature's
    range can still be far from the training data in the joint space.

    Even iid test points land outside the envelope sometimes, more often with
    more features and fewer training rows. The check estimates that rate
    from the training data itself: the fraction of training rows that fall
    outside the envelope of the other rows (leave-one-out), which accounts
    for the margin and for correlated features. When ``warn_frac`` and
    ``fail_frac`` (under ``metadata['coverage']``) are not given, WARN is
    three binomial standard deviations above that rate (at least 1%) and FAIL
    is twice the WARN line (at least 10%). With too few test rows the
    default WARN line passes 100% and the check SKIPs, unless either
    threshold is given.

    When the leave-one-out rate is above 10%, the envelope cannot tell
    extrapolation from chance (a spatial field, or few rows for many
    features), and the check switches to nearest-neighbour mode: a test point
    is out of domain when its distance to the nearest training point, in
    standardized feature space, exceeds the 99th percentile of the training
    points' own nearest-neighbour distances. Default ``warn_frac`` 0.05 and
    ``fail_frac`` 0.2 in this mode (iid data gives about 0.01); splits larger
    than ``max_rows`` (default 3000) are subsampled with a fixed seed.

    FAIL also covers NaN or inf in ``X_train``. Needs ``X_train`` (two rows
    or more) and ``X_test``; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` for a coverage map: the test points
    over the training points in the two features that extrapolate most, with
    the envelope drawn (envelope mode), or in the first two principal
    components of the training inputs, beside the neighbour-distance
    histogram (nearest-neighbour mode).
    """
    name = "distribution.coverage"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("coverage") or {}
    user_warn = cfg.get("warn_frac")
    user_fail = cfg.get("fail_frac")
    margin = float(cfg.get("margin", 0.0))

    x_train = get_array(context, "X_train")
    x_test = get_array(context, "X_test")
    if x_train is None or x_test is None:
        return skip(name, "need both X_train and X_test")
    x_train = as_2d(x_train)
    x_test = as_2d(x_test)
    if x_train.shape[1] != x_test.shape[1]:
        return skip(name, "X_train and X_test have differing feature dimensions")
    if x_train.shape[0] < 2:
        return skip(name, "need at least two training rows to define a domain")
    if x_test.shape[0] == 0:
        return skip(name, "X_test has no rows")
    n_bad = int(np.sum(~np.isfinite(x_train)))
    if n_bad:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=f"X_train has {n_bad} NaN or inf value(s), so its domain is undefined",
            action="Remove or impute the non-finite training inputs, then retrain.",
        )

    n_train, n_features = x_train.shape
    m = x_test.shape[0]
    expected = _loo_out_fraction(x_train, margin)
    if expected > _ENVELOPE_LIMIT:
        return _coverage_nn(name, x_train, x_test, cfg, context, expected)
    if user_warn is not None:
        warn_frac = float(user_warn)
    else:
        spread = np.sqrt(expected * (1.0 - expected) / max(m, 1))
        warn_frac = max(0.01, expected + 3.0 * float(spread))
        if warn_frac >= 1.0 and user_fail is None:
            return skip(
                name,
                f"{m} test row(s) are too few to tell extrapolation from chance: iid points "
                f"leave the envelope {expected:.0%} of the time, so the default warn line "
                "is above 100%; set metadata['coverage']['warn_frac'] or 'fail_frac' "
                "to judge them",
            )
    if user_fail is not None:
        fail_frac = float(user_fail)
    else:
        fail_frac = max(0.10, 2.0 * warn_frac)

    lo = x_train.min(axis=0)
    hi = x_train.max(axis=0)
    span = hi - lo
    lo = lo - margin * span
    hi = hi + margin * span

    # Written as "not inside" so that NaN and inf test inputs count as outside.
    out = ~((x_test >= lo) & (x_test <= hi))
    per_feature_frac = out.mean(axis=0)
    out_rows = out.any(axis=1)
    frac_out = float(out_rows.mean())

    safe_span = np.where(span > 0, span, 1.0)
    with np.errstate(invalid="ignore"):
        excursion = np.maximum(lo - x_test, x_test - hi) / safe_span
    finite_exc = excursion[np.isfinite(excursion)]
    max_excursion = float(np.maximum(finite_exc, 0.0).max()) if finite_exc.size else 0.0

    metrics = {
        "frac_test_out_of_domain": frac_out,
        "expected_frac_iid": expected,
        "n_features_with_extrapolation": float(int((per_feature_frac > 0).sum())),
        "max_feature_out_of_domain_frac": (
            float(per_feature_frac.max()) if per_feature_frac.size else 0.0
        ),
        "max_excursion_in_feature_ranges": max_excursion,
        "margin": margin,
        "warn_frac": float(warn_frac),
        "fail_frac": float(fail_frac),
    }
    labels, note = names(context, "feature_names", n_features, "feature")
    detail_lines = [
        f"- {labels[j]}: {per_feature_frac[j]:.1%} of test points out of range"
        for j in np.argsort(-per_feature_frac)[:10]
        if per_feature_frac[j] > 0
    ]
    n_nonfinite = int(np.sum(~np.isfinite(x_test).all(axis=1)))
    if n_nonfinite:
        detail_lines.append(f"{n_nonfinite} test row(s) hold NaN or inf and count as outside.")
    detail_lines.append(
        f"iid test points would fall outside the envelope at about {expected:.1%} "
        "(leave-one-out estimate on the training rows)."
    )
    if note:
        detail_lines.append(note)

    figures = []
    plt = want_figures(context)
    if plt is not None:
        figures.append(
            _envelope_map(plt, x_train, x_test, out_rows, per_feature_frac, lo, hi, labels)
        )

    action = (
        "Add training data that spans the flagged feature ranges, or state the "
        "narrower domain the surrogate is valid on."
    )
    if frac_out > fail_frac:
        status = Status.FAIL
        summary = (
            f"{frac_out:.1%} of test points are outside the training domain "
            f"(above fail threshold {fail_frac:.1%})"
        )
    elif frac_out > warn_frac:
        status = Status.WARN
        summary = (
            f"{frac_out:.1%} of test points outside the training domain "
            f"(above warn threshold {warn_frac:.1%})"
        )
    else:
        status = Status.PASS
        summary = (
            f"{frac_out:.1%} of test points outside the training domain "
            f"(within tolerance, warn threshold {warn_frac:.1%})"
        )
        action = ""

    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics,
        details="\n".join(detail_lines), figures=figures, action=action,
    )


coverage.check_name = "distribution.coverage"
coverage.assumes = (
    "The envelope judges one feature at a time, so a point inside every range can still "
    "be far from the training data jointly; nearest-neighbour mode weighs every "
    "standardized feature equally."
)


def _loo_out_fraction(x: np.ndarray, margin: float) -> float:
    """Fraction of rows of ``x`` outside the margin-widened envelope of the other rows.

    By exchangeability, this estimates how often an iid test point falls
    outside the training envelope. Only the row holding a feature's minimum
    or maximum can be outside the others' envelope, so each feature needs its
    two smallest and two largest values; a tied extreme is never outside.
    """
    n = x.shape[0]
    part = np.partition(x, sorted({0, 1, n - 2, n - 1}), axis=0)
    lo1, lo2, hi2, hi1 = part[0], part[1], part[n - 2], part[n - 1]
    out_low = lo1 < lo2 - margin * (hi1 - lo2)  # the others span [lo2, hi1]
    out_high = hi1 > hi2 + margin * (hi2 - lo1)  # the others span [lo1, hi2]
    rows = np.concatenate([np.argmin(x, axis=0)[out_low], np.argmax(x, axis=0)[out_high]])
    return np.unique(rows).size / n


def _envelope_map(plt, x_train, x_test, out_rows, per_feature_frac, lo, hi, labels):
    """Test points over training points in the two features that extrapolate most.

    One feature gives histograms of the training and test values with the
    envelope edges marked instead.
    """
    fig, ax = panels(plt)
    finite = np.isfinite(x_test).all(axis=1)
    if x_train.shape[1] == 1:
        bins = np.histogram_bin_edges(np.concatenate([x_train[:, 0], x_test[finite, 0]]), 30)
        ax.hist(x_train[:, 0], bins=bins, density=True, histtype="step", color=INK, lw=1.5,
                label="train")
        ax.hist(x_test[finite, 0], bins=bins, density=True, histtype="step", color=CYC[0],
                lw=1.5, ls="--", label="test")
        for i, edge in enumerate((lo[0], hi[0])):
            ax.axvline(edge, color=RED, lw=1.0, ls=":", label="envelope" if i == 0 else None)
        ax.set_xlabel(labels[0])
        ax.set_ylabel("density")
        legend(ax)
        return fig
    j, k = np.argsort(-per_feature_frac, kind="stable")[:2]
    ax.plot(x_train[:, j], x_train[:, k], "o", ms=MS - 1, color=pastel(INK, 0.35), ls="",
            label="train")
    inside = ~out_rows & finite
    ax.plot(x_test[inside, j], x_test[inside, k], "o", ms=MS, color=CYC[0], ls="",
            label="test, inside")
    outside = out_rows & finite
    if outside.any():
        ax.plot(x_test[outside, j], x_test[outside, k], "s", ms=MS, color=RED, ls="",
                label="test, outside")
    ax.plot([lo[j], hi[j], hi[j], lo[j], lo[j]], [lo[k], lo[k], hi[k], hi[k], lo[k]],
            color=INK, lw=1.0, ls="--", label="envelope")
    ax.set_xlabel(labels[j])
    ax.set_ylabel(labels[k])
    legend(ax)
    return fig


def _coverage_nn(name, x_train, x_test, cfg, context, expected) -> CheckResult:
    """Nearest-neighbour coverage, for inputs the per-feature envelope cannot judge."""
    n_train, n_features = x_train.shape
    cap = int(cfg.get("max_rows", 3000))
    rng = np.random.default_rng(0)
    x_train = x_train[subsample_rows(x_train.shape[0], cap, rng)]
    x_test = x_test[subsample_rows(x_test.shape[0], cap, rng)]
    mu, sd = standardizer(x_train)
    train_std = (x_train - mu) / sd
    test_std = (x_test - mu) / sd
    d_train, _ = nn_distances(train_std, train_std, exclude_self=True)
    d_test, _ = nn_distances(test_std, train_std)
    limit = float(np.quantile(d_train, 0.99))
    out_rows = ~(d_test <= limit)  # NaN distances, from non-finite inputs, count as outside
    frac_out = float(np.mean(out_rows))

    warn_frac = float(cfg.get("warn_frac", 0.05))
    fail_frac = float(cfg.get("fail_frac", 0.2))
    metrics = {
        "frac_test_out_of_domain": frac_out,
        "nn_distance_p99_train": limit,
        "nn_distance_median_test": float(np.nanmedian(d_test)) if d_test.size else 0.0,
        "warn_frac": warn_frac,
        "fail_frac": fail_frac,
    }
    details = (
        f"Nearest-neighbour mode: {n_features} features for {n_train} training rows, "
        f"so iid points would leave the per-feature envelope about {expected:.0%} of the "
        "time. A test point is out of domain when its distance to the nearest training "
        "point exceeds the 99th percentile of the training points' own nearest-neighbour "
        "distances."
    )

    figures = []
    plt = want_figures(context)
    if plt is not None:
        figures.append(_nn_figure(plt, train_std, test_std, d_train, d_test, limit, out_rows))

    beyond = "beyond the training set's 99th-percentile neighbour distance"
    action = (
        "Add training cases near the flagged test inputs, or state the narrower "
        "domain the surrogate is valid on."
    )
    if frac_out > fail_frac:
        status = Status.FAIL
        summary = f"nearest-neighbour mode: {frac_out:.1%} of test points {beyond}"
        summary += f" (above fail threshold {fail_frac:.0%})"
    elif frac_out > warn_frac:
        status = Status.WARN
        summary = f"nearest-neighbour mode: {frac_out:.1%} of test points {beyond}"
        summary += f" (above warn threshold {warn_frac:.0%})"
    else:
        status = Status.PASS
        summary = f"nearest-neighbour mode: {frac_out:.1%} of test points {beyond}"
        summary += " (within tolerance)"
        action = ""
    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics, details=details,
        figures=figures, action=action,
    )


def _nn_figure(plt, train_std, test_std, d_train, d_test, limit, out_rows):
    """Neighbour-distance histograms, and a map in the first two principal components.

    The map is left out when the inputs have a single feature.
    """
    with_map = train_std.shape[1] >= 2
    fig, axs = panels(plt, 2 if with_map else 1)
    ax_hist = axs[0] if with_map else axs
    finite = np.isfinite(d_test)
    bins = np.histogram_bin_edges(np.concatenate([d_train, d_test[finite]]), bins=30)
    ax_hist.hist(d_train, bins=bins, density=True, histtype="step", color=INK, lw=1.5,
                 label="train, to other train")
    ax_hist.hist(d_test[finite], bins=bins, density=True, histtype="step", color=CYC[0],
                 lw=1.5, ls="--", label="test, to train")
    ax_hist.axvline(limit, color=RED, lw=1.0, ls=":", label="train 99th percentile")
    ax_hist.set_xlabel("distance to nearest training point (standardized)")
    ax_hist.set_ylabel("density")
    legend(ax_hist)
    if not with_map:
        return fig

    # Principal axes of at most 1000 training rows keep the SVD cheap on wide inputs.
    ax_map = axs[1]
    rows = subsample_rows(train_std.shape[0], 1000, np.random.default_rng(1))
    _, _, vt = np.linalg.svd(train_std[rows], full_matrices=False)
    axes = vt[:2].T
    keep = np.isfinite(test_std).all(axis=1)
    p_train = train_std @ axes
    p_test = test_std[keep] @ axes
    out = out_rows[keep]
    ax_map.plot(p_train[:, 0], p_train[:, 1], "o", ms=MS - 1, color=pastel(INK, 0.35), ls="",
                label="train")
    ax_map.plot(p_test[~out, 0], p_test[~out, 1], "o", ms=MS, color=CYC[0], ls="",
                label="test, inside")
    if out.any():
        ax_map.plot(p_test[out, 0], p_test[out, 1], "s", ms=MS, color=RED, ls="",
                    label="test, outside")
    ax_map.set_xlabel("first principal component")
    ax_map.set_ylabel("second principal component")
    legend(ax_map)
    return fig


# Per-feature significance level behind the default drift thresholds.
_DRIFT_ALPHA = 1e-3


def drift(**context: Any) -> CheckResult:
    """Compare train/val/test marginals with the Kolmogorov-Smirnov distance.

    For each input feature the check computes the two-sample KS distance
    between the training marginal and each held-out marginal (validation and
    test). The KS distance is in ``[0, 1]``; larger means the distributions
    differ more. Assumes each column is the same feature across splits, and
    compares marginals only: two splits with the same marginals can still
    differ in how the features vary together.

    The verdict is on the worst feature across comparisons: above ``fail_ks``
    -> FAIL, above ``warn_ks`` -> WARN. Both live under ``metadata['drift']``.
    When not given, they scale with sample size and feature count: WARN is
    the two-sample KS critical value at level 0.001 divided by the number of
    features (a Bonferroni correction, since the verdict takes the maximum
    over features), ``sqrt(ln(2 n_features / 0.001) / 2) * sqrt((n + m) /
    (n m))``, with a floor of 0.1; FAIL is twice that, with a floor of 0.2.

    A shift spread over many features can stay under the corrected line on
    each one. So the check also counts the features whose KS distance exceeds
    the uncorrected critical value at level 0.001; when half of them or more
    do, the verdict is at least WARN. Under no drift each feature crosses
    that line with probability 0.001, so half of them crossing by chance has
    probability below 0.002, however the features are correlated.

    With both thresholds at their defaults and very few rows, the WARN line
    can reach 1, the largest possible KS distance, and no drift could be
    detected; such a comparison is left out and named in the details, and
    when every comparison is left out the check SKIPs. A threshold that is
    given is used as given, however few the rows.

    NaN and inf inputs are left out of each feature's KS distance and its
    plots, and the details count them. Each feature's lines use the finite
    values it has in both splits, so a sparse feature is left out when it has
    too few to judge rather than loosening the others. A split with no finite
    value for a feature is a FAIL. Drift does not by itself mean the
    surrogate is wrong, but it is often why the coverage and error checks
    then fail. Needs ``X_train`` and at least one of ``X_val`` / ``X_test``;
    SKIPs otherwise. Set ``metadata['make_figures'] = True`` for the KS
    distance of every feature, plus histograms and a quantile-quantile view
    of the worst-drifting feature.
    """
    name = "distribution.drift"
    metadata = context.get("metadata") or {}
    cfg = metadata.get("drift") or {}
    user_warn = cfg.get("warn_ks")
    user_fail = cfg.get("fail_ks")

    x_train = get_array(context, "X_train")
    if x_train is None:
        return skip(name, "no X_train")
    x_train = as_2d(x_train)
    n_train, n_feat = x_train.shape
    labels, note = names(context, "feature_names", n_feat, "feature")

    others = {
        key: as_2d(get_array(context, key))
        for key in ("X_val", "X_test")
        if context.get(key) is not None
    }
    others = {key: x for key, x in others.items() if x.shape[1] == n_feat}
    if not others:
        return skip(name, "need X_val or X_test with matching feature dimensions")

    # NaN and inf are left out of each feature's KS distance, and each feature's lines
    # use the finite rows it has, so one sparse feature neither loosens the lines of the
    # others nor is judged on too few values. A feature with no finite value is a FAIL.
    detail_lines = []
    counts = {}
    for label, x in {"X_train": x_train, **others}.items():
        counts[label] = np.isfinite(x).sum(axis=0)
        if x.shape[0] and (counts[label] == 0).any():
            j = int(np.argmin(counts[label]))
            return CheckResult(
                name=name, status=Status.FAIL,
                summary=f"{label} has no finite values for {labels[j]}",
                action="Fix how the inputs are loaded; a feature with no finite value "
                "cannot be compared.",
            )
        if counts[label].sum() < x.size:
            detail_lines.append(
                f"- {label}: {int(x.size - counts[label].sum())} NaN or inf value(s) left out"
            )

    thresholds, single = {}, {}
    bonferroni = float(np.sqrt(np.log(2.0 * n_feat / _DRIFT_ALPHA) / 2.0))
    uncorrected = float(np.sqrt(np.log(2.0 / _DRIFT_ALPHA) / 2.0))
    n_tr = counts["X_train"].astype(float)
    for label in list(others):
        m = counts[label].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.where((n_tr > 0) & (m > 0), np.sqrt((n_tr + m) / (n_tr * m)), np.inf)
        warn_eff = (np.full(n_feat, float(user_warn)) if user_warn is not None
                    else np.maximum(0.1, bonferroni * size))
        fail_eff = (np.full(n_feat, float(user_fail)) if user_fail is not None
                    else np.maximum(0.2, 2.0 * bonferroni * size))
        given = user_warn is not None or user_fail is not None
        judged = np.isfinite(size) & (given | (warn_eff < 1.0))
        if not judged.any():
            detail_lines.append(
                f"- train vs {label} left out: too few rows; the warn line would be above "
                "the largest possible KS distance of 1"
            )
            del others[label]
            continue
        if not judged.all():
            detail_lines.append(
                f"- train vs {label}: {int((~judged).sum())} feature(s) left out, with too "
                "few finite values to judge"
            )
        thresholds[label] = (np.where(judged, warn_eff, np.nan), np.where(judged, fail_eff, np.nan))
        single[label] = np.where(judged, uncorrected * size, np.nan)
    if not others:
        return skip(name, "too few rows for any comparison to detect drift")

    comparisons = {
        label: np.where(
            np.isnan(single[label]),
            np.nan,
            [ks_distance(x_train[:, j], x[:, j]) for j in range(n_feat)],
        )
        for label, x in others.items()
    }
    # Over every feature: one left out for too few values counts as not shifted.
    with np.errstate(invalid="ignore"):
        broad = {label: float(np.mean(ks > single[label])) for label, ks in comparisons.items()}

    ranked = []
    for label, ks in comparisons.items():
        warn_eff, fail_eff = thresholds[label]
        rank = np.where(ks > fail_eff, 2, np.where(ks > warn_eff, 1, 0))
        rank = np.where(np.isnan(ks), -1, rank)
        j = int(np.lexsort((np.nan_to_num(ks, nan=-1.0), rank))[-1])
        comp_rank = max(int(rank[j]), 1 if broad[label] >= 0.5 else 0)
        ranked.append((comp_rank, float(ks[j]), label, j))
    rank, worst, worst_label, worst_feature = max(ranked, key=lambda r: (r[0], r[1]))
    warn_ks = float(thresholds[worst_label][0][worst_feature])
    fail_ks = float(thresholds[worst_label][1][worst_feature])
    frac_shifted = broad[worst_label]

    all_ks = np.concatenate(list(comparisons.values()))
    metrics = {
        "max_ks_distance": worst,
        "worst_feature_index": float(worst_feature),
        "mean_ks_distance": float(np.nanmean(all_ks)),
        "frac_features_shifted": frac_shifted,
        "warn_ks": warn_ks,
        "fail_ks": fail_ks,
    }
    detail_lines = [
        f"- train vs {label}: max KS {np.nanmax(ks):.3f} at {labels[int(np.nanargmax(ks))]}; "
        f"{broad[label]:.0%} of features above {_line_text(single[label])}"
        for label, ks in comparisons.items()
    ] + detail_lines
    if user_warn is None:
        detail_lines.append(
            f"The warn line {warn_ks:.3f} is the KS critical value corrected for "
            f"{n_feat} feature(s) and these sample sizes."
        )
    if note:
        detail_lines.append(note)
    details = "\n".join(detail_lines)

    figures = []
    plt = want_figures(context)
    if plt is not None:
        figures.append(_drift_figure(
            plt, x_train, others, comparisons, thresholds, worst_label, worst_feature,
            labels, show_names=note is None and "feature_names" in metadata,
        ))

    action = (
        f"Check whether {worst_label} was drawn from the same population as the "
        "training split; if the shift is intended, expect the coverage and error "
        "checks to move with it."
    )
    breadth = f"; {frac_shifted:.0%} of features shifted" if frac_shifted >= 0.05 else ""
    if rank == 2:
        status = Status.FAIL
        summary = (
            f"strong marginal drift (max KS {worst:.2f}, fail line {fail_ks:.2f}) between "
            f"train and {worst_label} at {labels[worst_feature]}{breadth}"
        )
    elif rank == 1 and worst > warn_ks:
        status = Status.WARN
        summary = (
            f"moderate marginal drift (max KS {worst:.2f}, warn line {warn_ks:.2f}) vs "
            f"{worst_label} at {labels[worst_feature]}{breadth}"
        )
    elif rank == 1:
        status = Status.WARN
        summary = (
            f"broad marginal drift vs {worst_label}: {frac_shifted:.0%} of features "
            f"shifted, each below the warn line {warn_ks:.2f} (max KS {worst:.2f})"
        )
    else:
        status = Status.PASS
        summary = (
            f"no marginal drift detected: max KS {worst:.2f} is under the warn line "
            f"{warn_ks:.2f}"
        )
        action = ""

    return CheckResult(
        name=name,
        status=status,
        summary=summary,
        metrics=metrics,
        details=details,
        figures=figures,
        action=action,
    )


drift.check_name = "distribution.drift"
drift.assumes = (
    "Each column is the same feature in every split; one feature is compared at a time, "
    "so a change in how features vary together is not seen."
)


def _line_text(line: np.ndarray) -> str:
    """The single-feature line, named by its value when every judged feature shares it."""
    lo, hi = np.nanmin(line), np.nanmax(line)
    return f"the single-feature line {hi:.3f}" if lo == hi else "their single-feature lines"


def _drift_figure(
    plt, x_train, others, comparisons, thresholds, worst_label, worst_feature, labels,
    show_names,
):
    """KS distance per feature, then histograms and a Q-Q view of the worst feature."""
    fig, (ax_ks, ax_hist, ax_qq) = panels(plt, 3)

    # KS per feature for the test split when there is one, with its warn and fail lines.
    fig_label = "X_test" if "X_test" in comparisons else next(iter(comparisons))
    ks = comparisons[fig_label]
    n_feat = ks.size
    idx = np.arange(n_feat)
    if n_feat <= 100:
        ax_ks.plot(idx, ks, "o", ms=MS, color=CYC[0], ls="", label=f"train vs {fig_label}")
        ax_ks.set_xlim(-0.5, n_feat - 0.5)  # features are categories: keep the end markers in view
    else:
        ax_ks.plot(idx, ks, color=CYC[0], lw=0.7, label=f"train vs {fig_label}")
    for line, color, ls, kind in zip(thresholds[fig_label], (INK, RED), ("--", ":"),
                                     ("warn", "fail"), strict=True):
        lo, hi = np.nanmin(line), np.nanmax(line)
        if lo == hi:
            ax_ks.axhline(hi, color=color, lw=1.0, ls=ls, label=f"{kind} line {hi:.2f}")
        else:  # lines differ where features have different numbers of finite values
            ax_ks.step(idx, line, where="mid", color=color, lw=1.0, ls=ls, label=f"{kind} line")
    if n_feat <= 30:
        ax_ks.set_xticks(idx)
        if show_names:
            ax_ks.set_xticklabels(labels, rotation=45, ha="right")
    ax_ks.set_xlabel("input feature")
    ax_ks.set_ylabel("KS distance")
    legend(ax_ks)

    # Histograms of the worst feature in every split.
    columns = {"train": x_train[:, worst_feature]}
    columns.update({label: x[:, worst_feature] for label, x in others.items()})
    columns = {label: col[np.isfinite(col)] for label, col in columns.items()}
    bins = np.histogram_bin_edges(np.concatenate(list(columns.values())), bins=30)
    styles = {"train": (INK, "-"), "X_val": (CYC[0], "--"), "X_test": (CYC[1], ":")}
    for label, col in columns.items():
        color, ls = styles[label]
        ax_hist.hist(col, bins=bins, density=True, histtype="step", color=color, ls=ls,
                     lw=1.5, label=label)
    ax_hist.set_xlabel(labels[worst_feature])
    ax_hist.set_ylabel("density")
    legend(ax_hist)

    # Quantiles of the worst comparison against the training quantiles.
    qs = np.linspace(0.01, 0.99, 99)
    q_train = np.quantile(columns["train"], qs)
    q_other = np.quantile(columns[worst_label], qs)
    lims = [float(min(q_train.min(), q_other.min())), float(max(q_train.max(), q_other.max()))]
    ax_qq.plot(lims, lims, color=INK, lw=1.0, ls="--", label="same distribution")
    ax_qq.plot(q_train, q_other, "o", ms=MS, color=styles[worst_label][0], ls="",
               label=f"{worst_label} quantiles")
    ax_qq.set_xlim(*lims)
    ax_qq.set_ylim(*lims)
    ax_qq.set_xlabel(f"train quantiles of {labels[worst_feature]}")
    ax_qq.set_ylabel(f"{worst_label} quantiles")
    legend(ax_qq)
    return fig
