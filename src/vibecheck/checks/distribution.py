"""Distribution checks: training-domain coverage and drift between splits."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import as_2d, get_array, ks_distance, names, nn_distances, skip, want_figures
from ..core import CheckResult, Status


def coverage(**context: Any) -> CheckResult:
    """Flag test inputs that fall outside the training domain (extrapolation).

    For each input feature the check takes the ``[min, max]`` envelope of the
    training data and counts the fraction of test points that fall outside it.
    Assumes the train and test splits share the same feature columns.

    Verdict is on the fraction of test points that are out of domain: above
    ``fail_frac`` -> FAIL, above ``warn_frac`` -> WARN, otherwise PASS. Both
    live under ``metadata['coverage']``. When not given, the thresholds scale
    with sample size (iid draws fall outside the training envelope at a rate
    of about ``2 * n_features / (n_train + 1)``). An optional ``margin``
    (fraction of each feature range added to the envelope, default 0) lives
    there too.

    When there are at least half as many features as training rows (a
    spatial field, say), the per-feature envelope is uninformative, and the
    check switches to nearest-neighbour mode: a test point is out of domain
    when its distance to the nearest training point, in standardized
    feature space, exceeds the 99th percentile of the training points' own
    nearest-neighbour distances. Default ``warn_frac`` 0.05 and ``fail_frac``
    0.2 in this mode (iid data gives about 0.01); splits larger than
    ``max_rows`` (default 3000) are subsampled with a fixed seed.

    Needs ``X_train`` and ``X_test``; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` to attach a per-feature bar chart
    (envelope mode) or a histogram of neighbour distances (nearest-neighbour
    mode).
    """
    name = "distribution.coverage"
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

    n_train, n_features = x_train.shape
    m = x_test.shape[0]
    if 2 * n_features >= n_train + 1:
        return _coverage_nn(name, x_train, x_test, cfg, context)
    expected = min(1.0, 2.0 * n_features / (n_train + 1))
    if user_warn is not None:
        warn_frac = float(user_warn)
    else:
        spread = np.sqrt(expected * (1.0 - expected) / max(m, 1))
        warn_frac = max(0.01, expected + 3.0 * float(spread))
    if user_fail is not None:
        fail_frac = float(user_fail)
    else:
        fail_frac = max(0.10, 2.0 * warn_frac)

    lo = x_train.min(axis=0)
    hi = x_train.max(axis=0)
    span = hi - lo
    lo = lo - margin * span
    hi = hi + margin * span

    out = (x_test < lo) | (x_test > hi)
    per_feature_frac = out.mean(axis=0)
    frac_out = float(out.any(axis=1).mean())

    safe_span = np.where(span < 1e-12, 1.0, span)
    excursion = np.maximum(lo - x_test, x_test - hi) / safe_span
    max_excursion = float(np.maximum(excursion, 0.0).max()) if excursion.size else 0.0

    metrics = {
        "frac_test_out_of_domain": frac_out,
        "n_features_with_extrapolation": float(int((per_feature_frac > 0).sum())),
        "max_feature_out_of_domain_frac": (
            float(per_feature_frac.max()) if per_feature_frac.size else 0.0
        ),
        "max_excursion_in_feature_ranges": max_excursion,
        "warn_frac": float(warn_frac),
        "fail_frac": float(fail_frac),
    }
    labels, note = names(context, "feature_names", n_features, "feature")
    detail_lines = [
        f"- {labels[j]}: {per_feature_frac[j]:.1%} of test points out of range"
        for j in np.argsort(-per_feature_frac)[:10]
        if per_feature_frac[j] > 0
    ]
    if note:
        detail_lines.append(note)

    figures = []
    plt = want_figures(context)
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(np.arange(per_feature_frac.size), per_feature_frac, color="C1")
        ax.set_ylim(bottom=0)
        if per_feature_frac.size and per_feature_frac.max() == 0:
            ax.text(
                0.5,
                0.5,
                "no out-of-domain points detected",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        if per_feature_frac.size <= 30:
            ax.set_xticks(np.arange(per_feature_frac.size))
        ax.set_xlabel("input feature")
        ax.set_ylabel("fraction out of domain")
        ax.set_title("distribution.coverage: per-feature extrapolation")
        fig.tight_layout()
        figures.append(fig)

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
            f"(within tolerance)"
        )
        action = ""

    return CheckResult(
        name=name, status=status, summary=summary, metrics=metrics,
        details="\n".join(detail_lines), figures=figures, action=action,
    )


coverage.check_name = "distribution.coverage"


def _coverage_nn(name, x_train, x_test, cfg, context) -> CheckResult:
    """Nearest-neighbour coverage, for inputs with about as many features as rows."""
    n_train, n_features = x_train.shape
    cap = int(cfg.get("max_rows", 3000))
    rng = np.random.default_rng(0)
    if x_train.shape[0] > cap:
        x_train = x_train[rng.choice(x_train.shape[0], size=cap, replace=False)]
    if x_test.shape[0] > cap:
        x_test = x_test[rng.choice(x_test.shape[0], size=cap, replace=False)]
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    train_std = (x_train - mu) / sd
    d_train, _ = nn_distances(train_std, train_std, exclude_self=True)
    d_test, _ = nn_distances((x_test - mu) / sd, train_std)
    limit = float(np.quantile(d_train, 0.99))
    frac_out = float(np.mean(d_test > limit))

    warn_frac = float(cfg.get("warn_frac", 0.05))
    fail_frac = float(cfg.get("fail_frac", 0.2))
    metrics = {
        "frac_test_out_of_domain": frac_out,
        "nn_distance_p99_train": limit,
        "nn_distance_median_test": float(np.median(d_test)),
        "warn_frac": warn_frac,
        "fail_frac": fail_frac,
    }
    details = (
        f"Nearest-neighbour mode: {n_features} features for {n_train} training rows, "
        "so the per-feature envelope is not informative. A test point is out of "
        "domain when its distance to the nearest training point exceeds the 99th "
        "percentile of the training points' own nearest-neighbour distances."
    )

    figures = []
    plt = want_figures(context)
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 3))
        bins = np.histogram_bin_edges(np.concatenate([d_train, d_test]), bins=30)
        ax.hist(d_train, bins=bins, density=True, alpha=0.5, color="C0", label="train")
        ax.hist(d_test, bins=bins, density=True, alpha=0.5, color="C1", label="test")
        ax.axvline(limit, ls="--", lw=1, color="#cf222e", label="train 99th percentile")
        ax.set_xlabel("distance to nearest training point")
        ax.set_ylabel("density")
        ax.set_title("distribution.coverage: nearest-neighbour distances")
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        fig.tight_layout()
        figures.append(fig)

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


def drift(**context: Any) -> CheckResult:
    """Compare train/val/test marginals with the Kolmogorov-Smirnov distance.

    For each input feature the check computes the two-sample KS distance
    between the training marginal and each held-out marginal (validation and
    test). The KS distance is in ``[0, 1]``; larger means the distributions
    differ more. Assumes each column is the same feature across splits. The
    verdict is on the worst feature across comparisons: above ``fail_ks`` ->
    FAIL, above ``warn_ks`` -> WARN, otherwise PASS. Both live under
    ``metadata['drift']``. When not given, the thresholds scale with sample
    size and feature count: the two-sample KS critical value
    ``sqrt(ln(2 n_features / 0.001) / 2) * sqrt((n + m) / (n * m))``, which
    is a Bonferroni correction over the features the max is taken over, with
    floors of 0.1 (warn) and 0.2 (fail).

    Drift does not by itself mean the surrogate is wrong, but it is often why
    the coverage and error checks then fail. Needs ``X_train`` and at least one
    of ``X_val`` / ``X_test``; SKIPs otherwise. Set
    ``metadata['make_figures'] = True`` for a per-feature KS bar chart plus a
    histogram and quantile-quantile view of the worst-drifting feature.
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
    comparisons = {
        label: np.array([ks_distance(x_train[:, j], x[:, j]) for j in range(n_feat)])
        for label, x in others.items()
        if x.shape[1] == n_feat
    }
    if not comparisons:
        return skip(name, "need X_val or X_test with matching feature dimensions")

    thresholds = {}
    # The verdict is on the max KS over n_feat features, so the critical value
    # is Bonferroni-corrected: a single test at level 1e-3 / n_feat.
    scale = float(np.sqrt(np.log(2.0 * n_feat / 1e-3) / 2.0))
    for label in comparisons:
        m = others[label].shape[0]
        crit = scale * float(np.sqrt((n_train + m) / (n_train * m)))
        warn_eff = float(user_warn) if user_warn is not None else max(0.1, crit)
        fail_eff = float(user_fail) if user_fail is not None else max(0.2, 2.0 * crit)
        thresholds[label] = (warn_eff, fail_eff)

    ranked = []
    for label, ks in comparisons.items():
        j = int(np.nanargmax(ks))
        value = float(ks[j])
        warn_eff, fail_eff = thresholds[label]
        if value > fail_eff:
            rank = 2
        elif value > warn_eff:
            rank = 1
        else:
            rank = 0
        ranked.append((rank, value, label, j))
    rank, worst, worst_label, worst_feature = max(ranked, key=lambda r: (r[0], r[1]))
    warn_ks, fail_ks = thresholds[worst_label]

    all_ks = np.concatenate(list(comparisons.values()))
    metrics = {
        "max_ks_distance": worst,
        "worst_feature_index": float(worst_feature),
        "mean_ks_distance": float(np.nanmean(all_ks)),
        "warn_ks": warn_ks,
        "fail_ks": fail_ks,
    }
    detail_lines = [
        f"- train vs {label}: max KS {np.nanmax(ks):.3f} at {labels[int(np.nanargmax(ks))]}"
        for label, ks in comparisons.items()
    ]
    if note:
        detail_lines.append(note)
    details = "\n".join(detail_lines)

    figures = []
    plt = want_figures(context)
    if plt is not None:
        fig_label = "X_test" if "X_test" in comparisons else next(iter(comparisons))
        ks = comparisons[fig_label]
        warn_line, fail_line = thresholds[fig_label]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(np.arange(n_feat), ks, color="C0")
        ax.axhline(
            warn_line, ls="--", lw=1, color="#9a6700", label=f"warn {warn_line:g}"
        )
        ax.axhline(
            fail_line, ls="--", lw=1, color="#cf222e", label=f"fail {fail_line:g}"
        )
        if n_feat <= 30:
            ax.set_xticks(np.arange(n_feat))
            if note is None and "feature_names" in metadata:
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, max(fail_line * 1.35, float(np.nanmax(ks)) * 1.2))
        ax.set_xlabel("input feature")
        ax.set_ylabel("KS distance")
        ax.set_title(f"distribution.drift: train vs {fig_label}")
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        fig.tight_layout()
        figures.append(fig)

        # Histogram and quantile-quantile view of the worst-drifting feature.
        train_col = x_train[:, worst_feature]
        other_col = others[worst_label][:, worst_feature]
        fig2, (ax_hist, ax_qq) = plt.subplots(1, 2, figsize=(8, 3))
        bins = np.histogram_bin_edges(
            np.concatenate([train_col, other_col]), bins=30
        )
        ax_hist.hist(
            train_col, bins=bins, density=True, alpha=0.5, color="C0",
            label="train",
        )
        ax_hist.hist(
            other_col, bins=bins, density=True, alpha=0.5, color="C1",
            label=worst_label,
        )
        ax_hist.set_xlabel(labels[worst_feature])
        ax_hist.set_ylabel("density")
        ax_hist.legend(frameon=False, fontsize=8)
        qs = np.linspace(0.01, 0.99, 99)
        q_train = np.quantile(train_col, qs)
        q_other = np.quantile(other_col, qs)
        ax_qq.plot(q_train, q_other, "o", ms=3, color="C0")
        lims = [
            min(float(q_train.min()), float(q_other.min())),
            max(float(q_train.max()), float(q_other.max())),
        ]
        ax_qq.plot(lims, lims, ls="--", lw=1, color="#57606a", label="y = x")
        ax_qq.set_xlabel("train quantiles")
        ax_qq.set_ylabel(f"{worst_label} quantiles")
        ax_qq.legend(loc="upper left", frameon=False, fontsize=8)
        fig2.suptitle(
            f"distribution.drift: {labels[worst_feature]} (train vs {worst_label})",
            fontsize=10,
        )
        fig2.tight_layout(rect=(0, 0, 1, 0.93))
        figures.append(fig2)

    action = (
        f"Check whether {worst_label} was drawn from the same population as the "
        "training split; if the shift is intended, expect the coverage and error "
        "checks to move with it."
    )
    if rank == 2:
        status = Status.FAIL
        summary = (
            f"strong marginal drift (max KS {worst:.2f}) between train and "
            f"{worst_label} at {labels[worst_feature]}"
        )
    elif rank == 1:
        status = Status.WARN
        summary = f"moderate marginal drift (max KS {worst:.2f}) vs {worst_label}"
    else:
        status = Status.PASS
        summary = f"train and held-out marginals are close (max KS {worst:.2f})"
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
