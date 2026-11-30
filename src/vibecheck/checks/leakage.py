"""Leakage checks: normalization statistics and train/test overlap."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import (
    as_2d,
    get_array,
    nn_distances,
    skip,
    standardizer,
    subsample_rows,
    varies,
)
from ..core import CheckResult, Status


def normalization(**context: Any) -> CheckResult:
    """Detect normalization statistics that were not fit on train-only data.

    The user passes the statistics they applied: the input scaler via
    ``metadata['normalization'] = {'mean': ..., 'std': ...}`` and, when the
    targets are scaled too, the target scaler via
    ``metadata['target_normalization']`` in the same form. For each, the
    check recomputes the train-only statistics and the full-data statistics
    (train plus any validation/test split) and reports which the provided
    statistics match:

    - match the full-data statistics more closely than the train-only ones
      -> FAIL (the scaler saw held-out data);
    - match the train-only statistics -> PASS;
    - match neither -> WARN.

    The verdict is the worse of the two scalers. Statistics may be per
    feature (one entry per input column, or the per-sample shape) or per
    channel: any shape that broadcasts against one sample, e.g. ``(C,)`` or
    ``(C, 1, 1)`` for inputs of shape ``(n, C, H, W)``. The reference
    statistics are then computed over the same axes.

    For each entry of the statistics, the mean gap is scaled by the reference
    standard deviation and the std gap is relative to the reference std; the
    entry's distance is the average of the two. The distance of a scaler is
    the largest over its entries, so a leak in one feature is not averaged
    away by many clean ones, and the details name that entry. An entry that
    is constant in the training data but varies in the full data is compared
    on its mean alone, scaled by the full-data std, since a train-only scaler
    sets its std to 1 or 0 by convention; a held-out shift then shows in the
    mean. Entries whose reference std is within rounding of zero (relative to
    the mean) are otherwise left out. Statistics with NaN or inf raise
    ``ValueError``, recorded as ERROR. The provided statistics count as a
    match when the distance is under
    ``rtol`` (default ``1e-3``, under each scaler's metadata key). A std
    computed with ddof 0 or 1 both count.

    SKIPs when no statistics are given, when ``X_train`` (or ``y_train``, for
    the targets) is missing, when the statistics do not fit the arrays, when
    every entry is constant, or when there is no held-out split to compare
    against.
    """
    name = "leakage.normalization"
    metadata = context.get("metadata") or {}
    scalers = [
        ("input", "normalization", "X", "feature_names"),
        ("target", "target_normalization", "y", "output_names"),
    ]
    given = [s for s in scalers if isinstance(metadata.get(s[1]), dict)]
    if not given:
        return skip(name, "no metadata['normalization'] or ['target_normalization']")

    outcomes, skipped, metrics, detail_lines = [], [], {}, []
    for kind, key, prefix, names_key in given:
        outcome = _judge_scaler(context, key, prefix, names_key)
        if isinstance(outcome, str):
            skipped.append(f"{kind} scaler: {outcome}")
            continue
        status, d_train, d_full, rtol, worst = outcome
        metric_prefix = "" if kind == "input" else "target_"
        metrics[f"{metric_prefix}rel_distance_to_train_stats"] = d_train
        metrics[f"{metric_prefix}rel_distance_to_full_stats"] = d_full
        metrics[f"{metric_prefix}rtol"] = rtol
        outcomes.append((kind, status))
        if status is not Status.PASS:
            detail_lines.append(
                f"- {kind} scaler: largest gap to the train-only statistics at {worst} "
                f"(distance {d_train:.3g}; to the full-data statistics {d_full:.3g})"
            )
    detail_lines += [f"- {line} (skipped)" for line in skipped]
    if not outcomes:
        return skip(name, "; ".join(skipped))
    details = "\n".join(detail_lines)

    failed = [kind for kind, status in outcomes if status is Status.FAIL]
    neither = [kind for kind, status in outcomes if status is Status.WARN]
    checked = " and ".join(kind for kind, _ in outcomes)
    if failed:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=(
                f"{' and '.join(failed)} normalization statistics match full-data "
                "statistics, not train-only: preprocessing leaked held-out data"
            ),
            metrics=metrics,
            details=details,
            action=(
                "Refit the scaler on the training split only, then retrain and "
                "re-evaluate the test error."
            ),
        )
    if neither:
        return CheckResult(
            name=name,
            status=Status.WARN,
            summary=(
                f"{' and '.join(neither)} normalization statistics match neither "
                "train-only nor full-data statistics"
            ),
            metrics=metrics,
            details=details,
            action=(
                "Recompute the statistics from the training split and pass those; a "
                "scaler fit on another dataset or an earlier split will not reproduce."
            ),
        )
    return CheckResult(
        name=name,
        status=Status.PASS,
        summary=f"{checked} normalization statistics match the train-only statistics",
        metrics=metrics,
        details=details,
    )


normalization.check_name = "leakage.normalization"
normalization.assumes = (
    "The statistics given in metadata are the ones the model's pipeline applied to its "
    "inputs (and targets)."
)


def _judge_scaler(context: dict, key: str, prefix: str, names_key: str):
    """Compare one scaler's statistics with the train-only and full-data statistics.

    ``key`` is the metadata key holding the statistics, and ``prefix`` is
    ``"X"`` for the input scaler and ``"y"`` for the target scaler. Returns
    ``(status, d_train, d_full, rtol, worst_entry)``, or a string saying why
    the scaler cannot be judged. Raises ``ValueError`` on non-finite
    statistics, which the orchestrator records as ERROR.
    """
    norm = (context.get("metadata") or {})[key]
    if "mean" not in norm or "std" not in norm:
        return "needs 'mean' and 'std'"
    train = get_array(context, f"{prefix}_train")
    if train is None:
        return f"no {prefix}_train to recompute train-only statistics"
    held_out = [
        get_array(context, f"{prefix}_{split}")
        for split in ("val", "test")
        if context.get(f"{prefix}_{split}") is not None
    ]
    held_out = [h for h in held_out if h.shape[:1] != (0,)]  # an empty split adds nothing
    if not held_out:
        return f"no {prefix}_val or {prefix}_test to compare against"
    if train.ndim == 1:
        train = train.reshape(-1, 1)
        held_out = [h.reshape(-1, 1) for h in held_out]
    if any(h.shape[1:] != train.shape[1:] for h in held_out):
        return "the splits have differing per-sample shapes"
    full = np.concatenate([train, *held_out], axis=0)

    mean_p = np.asarray(norm["mean"], dtype=float)
    std_p = np.asarray(norm["std"], dtype=float)
    axes = _stat_axes(mean_p.shape, train.shape[1:])
    if axes is None or axes != _stat_axes(std_p.shape, train.shape[1:]):
        return (
            f"statistics of shape {mean_p.shape} do not fit per-sample shape "
            f"{train.shape[1:]}"
        )
    if not (np.isfinite(mean_p).all() and np.isfinite(std_p).all()):
        raise ValueError(
            f"metadata['{key}'] holds NaN or inf; a scaler with such entries turns its "
            "inputs into NaN, so fix the statistics before checking them"
        )
    rtol = float(norm.get("rtol", 1e-3))
    mean_p, std_p = mean_p.ravel(), std_p.ravel()

    def gaps(x):
        # Per-entry distance, for the std computed with ddof 0 (numpy, sklearn) and
        # with ddof 1 (torch, pandas), keeping whichever matches better overall.
        mean_ref = x.mean(axis=axes).ravel()
        per_ddof = [
            _entry_distance(mean_p, std_p, mean_ref, x.std(axis=axes, ddof=ddof).ravel())
            for ddof in (0, 1)
        ]
        return min(per_ddof, key=lambda d: np.nanmax(d) if np.isfinite(d).any() else np.inf)

    gap_train, gap_full = gaps(train), gaps(full)
    # An entry constant in train but varying in the full data has no train scale. Its
    # mean is compared on the full-data scale, and its std not at all: a train-only
    # scaler sets such a std to 1 or 0 by convention.
    mean_full, std_full = full.mean(axis=axes).ravel(), full.std(axis=axes).ravel()
    lone = ~np.isfinite(gap_train) & varies(std_full, mean_full)
    mean_gap = np.abs(mean_p - train.mean(axis=axes).ravel()) / np.where(lone, std_full, 1.0)
    gap_train = np.where(lone, mean_gap, gap_train)
    if not np.isfinite(gap_train).any():
        return "every entry of the statistics is constant"
    d_train, d_full = float(np.nanmax(gap_train)), float(np.nanmax(gap_full))
    worst = int(np.nanargmax(gap_train))
    labels = (context.get("metadata") or {}).get(names_key)
    entry = (
        str(labels[worst]) if axes == (0,) and labels is not None and len(labels) == gap_train.size
        else f"entry {worst} of {gap_train.size}"
    )
    # When both are within tolerance, the closer one decides: a leak with a small
    # held-out split moves the statistics by less than rtol but still toward the full data.
    if d_full <= rtol and d_full < d_train:
        status = Status.FAIL
    elif d_train <= rtol:
        status = Status.PASS
    else:
        status = Status.WARN
    return status, d_train, d_full, rtol, entry


def _stat_axes(stat_shape: tuple[int, ...], sample_shape: tuple[int, ...]):
    """Axes of ``(n, *sample_shape)`` to reduce so the result has ``stat_shape``.

    Per-feature statistics (one entry per input value) reduce over axis 0
    only. Otherwise the statistics must broadcast against one sample, either
    on its leading axes (``(C,)`` for ``(C, H, W)``) or on its trailing axes
    with size-1 placeholders (``(C, 1, 1)``); every other axis is reduced.
    Returns None when neither fits.
    """
    stat_size = int(np.prod(stat_shape)) if stat_shape else 1
    if stat_size == int(np.prod(sample_shape)):
        return (0,)
    nd = len(sample_shape)
    if stat_shape == sample_shape[: len(stat_shape)]:
        padded = tuple(stat_shape) + (1,) * (nd - len(stat_shape))
    elif len(stat_shape) <= nd:
        padded = (1,) * (nd - len(stat_shape)) + tuple(stat_shape)
    else:
        return None
    if any(p not in (1, s) for p, s in zip(padded, sample_shape, strict=True)):
        return None
    return (0,) + tuple(i + 1 for i, p in enumerate(padded) if p == 1 and sample_shape[i] != 1)


def _entry_distance(mean_p, std_p, mean_ref, std_ref) -> np.ndarray:
    """Distance of each provided entry from the reference; NaN where the reference is constant."""
    keep = varies(std_ref, mean_ref)
    safe = np.where(keep, std_ref, 1.0)
    distance = 0.5 * (np.abs(mean_p - mean_ref) + np.abs(std_p - std_ref)) / safe
    return np.where(keep, distance, np.nan)


def split_overlap(**context: Any) -> CheckResult:
    """Detect duplicate / near-duplicate samples shared across data splits.

    Rows are standardized by the training statistics and, for every pair of
    available splits, each row's nearest neighbor in the other split is found.
    A distance of zero is an exact duplicate; a small non-zero distance is a
    near-duplicate. The verdict:

    - any exact duplicate across splits -> FAIL;
    - only near-duplicates -> WARN;
    - neither -> PASS.

    Needs at least two of ``X_train`` / ``X_val`` / ``X_test``; SKIPs otherwise.
    The near-duplicate threshold on the per-feature standardized distance is
    ``metadata['split_overlap']['atol']`` (default ``1e-3``). Rows with NaN or
    inf have no distance to anything; they are left out, and the summary and
    details count them. Exact duplicates (rows identical value for value) are
    counted over every other row. The
    near-duplicate search compares distances, so splits larger than
    ``metadata['split_overlap']['max_rows']`` (default 3000) are subsampled
    for it with a fixed seed, and the report says so.
    """
    name = "leakage.split_overlap"
    metadata = context.get("metadata") or {}
    cfg = metadata.get("split_overlap") or {}
    atol = float(cfg.get("atol", 1e-3))
    cap = int(cfg.get("max_rows", 3000))

    raw = {
        key: as_2d(get_array(context, key))
        for key in ("X_train", "X_val", "X_test")
        if context.get(key) is not None
    }
    # A row with NaN or inf has no distance to anything, so it is left out and counted;
    # an empty split shares nothing.
    dropped = {}
    for key, x in raw.items():
        finite = np.isfinite(x).all(axis=1)
        dropped[key] = int((~finite).sum())
        raw[key] = x[finite]
    raw = {key: x for key, x in raw.items() if x.shape[0] > 0}
    if len(raw) < 2:
        n_dropped = sum(dropped.values())
        note = f" ({n_dropped} row(s) with NaN or inf left out)" if n_dropped else ""
        return skip(
            name, f"need at least two non-empty splits of X_train / X_val / X_test{note}"
        )

    ref = raw.get("X_train")
    if ref is None:
        ref = np.concatenate(list(raw.values()), axis=0)
    n_feat = ref.shape[1]
    if any(s.shape[1] != n_feat for s in raw.values()):
        return skip(name, "splits have differing feature dimensions")

    mu, sd = standardizer(ref)
    rng = np.random.default_rng(0)
    sample = {key: subsample_rows(x.shape[0], cap, rng) for key, x in raw.items()}
    subsampled = any(x.shape[0] > cap for x in raw.values())

    keys = list(raw)
    total_exact = 0
    total_near = 0
    overall_min = float("inf")
    detail_lines = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a_key, b_key = keys[i], keys[j]
            a, b = raw[a_key], raw[b_key]
            identical = _identical_rows(a, b)
            n_exact = int(identical.sum())
            d_norm = _nearest_standardized(
                (a[sample[a_key]] - mu) / sd, (b[sample[b_key]] - mu) / sd, atol
            )
            n_near = int(np.sum((d_norm < atol) & ~identical[sample[a_key]]))
            total_exact += n_exact
            total_near += n_near
            if n_exact:
                overall_min = 0.0
            elif d_norm.size:
                overall_min = min(overall_min, float(d_norm.min()))
            detail_lines.append(
                f"- {a_key} vs {b_key}: {n_exact} exact, {n_near} near-duplicate rows"
            )
    n_dropped = sum(dropped.values())
    if n_dropped:
        detail_lines.append(
            "- left out for NaN or inf: "
            + ", ".join(f"{n} row(s) of {key}" for key, n in dropped.items() if n)
        )
    if subsampled:
        detail_lines.append(
            f"- note: exact duplicates were counted on every row; the near-duplicate "
            f"search used at most {cap} rows per split"
        )

    metrics = {
        "exact_duplicate_rows": float(total_exact),
        "near_duplicate_rows": float(total_near),
        "min_standardized_distance": (
            overall_min if overall_min != float("inf") else float("nan")
        ),
        "atol": atol,
        "rows_left_out_nonfinite": float(n_dropped),
    }
    details = "\n".join(detail_lines)
    note = f"; {n_dropped} row(s) with NaN or inf left out" if n_dropped else ""

    if total_exact > 0:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=f"{total_exact} row(s) appear in more than one split{note}",
            metrics=metrics,
            details=details,
            action=(
                "Deduplicate before splitting, or split by trajectory, run, or "
                "parameter set rather than by row."
            ),
        )
    if total_near > 0:
        return CheckResult(
            name=name,
            status=Status.WARN,
            summary=(
                f"{total_near} near-duplicate row(s) across splits "
                f"(standardized distance < {atol}){note}"
            ),
            metrics=metrics,
            details=details,
            action=(
                "Split by trajectory, run, or parameter set rather than by row, so "
                "neighbouring states do not straddle the splits. If the splits already "
                "are, the shared states are where the trajectories converge; say so in "
                "the model's documentation."
            ),
        )
    return CheckResult(
        name=name,
        status=Status.PASS,
        summary=f"no duplicate or near-duplicate rows detected across splits{note}",
        metrics=metrics,
        details=details,
    )


split_overlap.check_name = "leakage.split_overlap"
split_overlap.assumes = (
    "Rows are independent samples; related rows that are not near-identical, such as "
    "neighbouring states of one trajectory, are not seen unless the split is made by "
    "trajectory or group."
)


def _identical_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mask over the rows of ``a`` that also appear, value for value, in ``b``.

    Rows are hashed by their bytes, and a hash match is confirmed by
    comparing the values, so the cost is one pass over each split rather than
    a distance per pair of rows. Adding 0.0 turns -0.0 into 0.0 so the two
    hash alike. A row holding NaN never matches.
    """
    a = np.ascontiguousarray(a + 0.0)
    b = np.ascontiguousarray(b + 0.0)
    buckets: dict[int, list[int]] = {}
    for k, row in enumerate(b):
        buckets.setdefault(hash(row.tobytes()), []).append(k)
    return np.array(
        [
            any(np.array_equal(row, b[k]) for k in buckets.get(hash(row.tobytes()), ()))
            for row in a
        ],
        dtype=bool,
    )


def _nearest_standardized(a: np.ndarray, b: np.ndarray, atol: float) -> np.ndarray:
    """Per-feature RMS distance from each row of ``a`` to its nearest row of ``b``.

    Both arrays are already standardized. The fast distance expansion is only
    good to about 1e-7, so the candidates below the near-duplicate threshold
    ``atol`` are recomputed exactly.
    """
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros(0)
    n_feat = a.shape[1]
    dist, index = nn_distances(a, b)
    close = dist < atol * np.sqrt(n_feat)
    dist[close] = np.sqrt(((a[close] - b[index[close]]) ** 2).sum(axis=1))
    return dist / np.sqrt(n_feat)
