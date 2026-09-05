"""Leakage checks: normalization statistics and train/test overlap."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import as_2d, get_array, nn_distances, skip
from ..core import CheckResult, Status


def normalization(**context: Any) -> CheckResult:
    """Detect normalization statistics that were not fit on train-only data.

    The user passes the per-feature statistics they applied via
    ``metadata['normalization'] = {'mean': ..., 'std': ...}``. The check
    recomputes the train-only statistics and the full-data statistics (train
    plus any validation/test split) and reports which the provided statistics
    match:

    - match the train-only statistics -> PASS;
    - match the full-data statistics instead -> FAIL (the scaler saw held-out data);
    - match neither -> WARN.

    The provided statistics may be per feature (one entry per input column,
    or the per-sample shape) or per channel: any shape that broadcasts
    against one sample, e.g. ``(C,)`` or ``(C, 1, 1)`` for inputs of shape
    ``(n, C, H, W)``. The reference statistics are then computed over the
    same axes. Features whose reference std is zero are left out of the
    comparison. SKIPs when the statistics or the training split are missing,
    when the statistics do not fit the inputs, or when there is no held-out
    split to compare against. The mean gap is scaled by the reference
    standard deviation and the std gap is relative to the reference std; the
    provided statistics count as a match when the combined distance is under
    ``metadata['normalization']['rtol']`` (default ``1e-3``). A std computed
    with ddof 0 or 1 both count.
    """
    name = "leakage.normalization"
    metadata = context.get("metadata") or {}
    norm = metadata.get("normalization")
    if not isinstance(norm, dict) or "mean" not in norm or "std" not in norm:
        return skip(name, "no metadata['normalization'] with 'mean' and 'std'")

    x_train = get_array(context, "X_train")
    if x_train is None:
        return skip(name, "no X_train to recompute train-only statistics")

    held_out = [
        get_array(context, key) for key in ("X_val", "X_test") if context.get(key) is not None
    ]
    if not held_out:
        return skip(name, "no validation/test split to compare against")
    if x_train.ndim == 1:
        x_train = x_train.reshape(-1, 1)
        held_out = [h.reshape(-1, 1) for h in held_out]
    if any(h.shape[1:] != x_train.shape[1:] for h in held_out):
        return skip(name, "splits have differing per-sample shapes")
    x_all = np.concatenate([x_train, *held_out], axis=0)

    mean_provided = np.asarray(norm["mean"], dtype=float)
    std_provided = np.asarray(norm["std"], dtype=float)
    axes = _stat_axes(mean_provided.shape, x_train.shape[1:])
    if axes is None or axes != _stat_axes(std_provided.shape, x_train.shape[1:]):
        return skip(
            name,
            f"provided statistics of shape {mean_provided.shape} do not fit inputs "
            f"with per-sample shape {x_train.shape[1:]}",
        )

    rtol = float(norm.get("rtol", 1e-3))
    mean_provided, std_provided = mean_provided.ravel(), std_provided.ravel()

    def distance(x):
        # The std may have been computed with ddof 0 (numpy, sklearn) or 1 (torch, pandas).
        return min(
            _stat_distance(
                mean_provided, std_provided,
                x.mean(axis=axes).ravel(), x.std(axis=axes, ddof=ddof).ravel(),
            )
            for ddof in (0, 1)
        )

    d_train, d_full = distance(x_train), distance(x_all)
    metrics = {
        "rel_distance_to_train_stats": d_train,
        "rel_distance_to_full_stats": d_full,
        "rtol": rtol,
    }

    if d_train <= rtol:
        return CheckResult(
            name=name,
            status=Status.PASS,
            summary="normalization statistics match the train-only statistics",
            metrics=metrics,
        )
    if d_full <= rtol and d_full < d_train:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=(
                "normalization statistics match full-data statistics, not "
                "train-only: preprocessing leaked held-out data"
            ),
            metrics=metrics,
            details=(
                "The provided mean/std match statistics computed over train plus "
                "held-out data, not the training split alone."
            ),
            action="Refit the scaler on X_train only, then re-evaluate the test error.",
        )
    return CheckResult(
        name=name,
        status=Status.WARN,
        summary="normalization statistics match neither train-only nor full-data statistics",
        metrics=metrics,
        details="The provided statistics match neither the training split nor the full dataset.",
        action=(
            "Recompute the statistics from X_train and pass those; a scaler fit on "
            "another dataset or an earlier split will not reproduce."
        ),
    )


normalization.check_name = "leakage.normalization"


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


def _stat_distance(mean_p, std_p, mean_ref, std_ref) -> float:
    """Combined gap between provided and reference statistics over non-constant features."""
    keep = std_ref > 1e-12
    if not keep.any():
        return float("nan")
    mean_gap = np.abs(mean_p[keep] - mean_ref[keep]) / std_ref[keep]
    std_gap = np.abs(std_p[keep] - std_ref[keep]) / std_ref[keep]
    return 0.5 * float(mean_gap.mean() + std_gap.mean())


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
    ``metadata['split_overlap']['atol']`` (default ``1e-3``). Splits larger than
    ``metadata['split_overlap']['max_rows']`` (default 3000) are subsampled with
    a fixed seed and the subsampling is noted in the report.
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
    if len(raw) < 2:
        return skip(name, "need at least two of X_train / X_val / X_test")

    ref = raw.get("X_train")
    if ref is None:
        ref = np.concatenate(list(raw.values()), axis=0)
    n_feat = ref.shape[1]
    if any(s.shape[1] != n_feat for s in raw.values()):
        return skip(name, "splits have differing feature dimensions")

    mu = ref.mean(axis=0)
    sd = ref.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)

    rng = np.random.default_rng(0)

    def prep(x: np.ndarray) -> np.ndarray:
        if x.shape[0] > cap:
            idx = rng.choice(x.shape[0], size=cap, replace=False)
            x = x[idx]
        return (x - mu) / sd

    subsampled = any(v.shape[0] > cap for v in raw.values())
    std_splits = {k: prep(v) for k, v in raw.items()}

    keys = list(std_splits)
    total_exact = 0
    total_near = 0
    overall_min = float("inf")
    detail_lines = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a_key, b_key = keys[i], keys[j]
            n_exact, n_near, min_d = _cross_overlap(
                std_splits[a_key], std_splits[b_key], atol
            )
            total_exact += n_exact
            total_near += n_near
            if not np.isnan(min_d):
                overall_min = min(overall_min, min_d)
            detail_lines.append(
                f"- {a_key} vs {b_key}: {n_exact} exact, {n_near} near-duplicate rows"
            )
    if subsampled:
        detail_lines.append(f"- note: splits over {cap} rows were subsampled")

    metrics = {
        "exact_duplicate_rows": float(total_exact),
        "near_duplicate_rows": float(total_near),
        "min_standardized_distance": (
            overall_min if overall_min != float("inf") else float("nan")
        ),
        "atol": atol,
    }
    details = "\n".join(detail_lines)

    if total_exact > 0:
        return CheckResult(
            name=name,
            status=Status.FAIL,
            summary=f"{total_exact} row(s) appear in more than one split",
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
                f"(standardized distance < {atol})"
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
        summary="no duplicate or near-duplicate rows detected across splits",
        metrics=metrics,
        details=details,
    )


split_overlap.check_name = "leakage.split_overlap"


def _cross_overlap(a: np.ndarray, b: np.ndarray, atol: float) -> tuple[int, int, float]:
    """Nearest-neighbor overlap of the rows of ``a`` against ``b``.

    Both arrays are already standardized. Returns the number of rows of ``a``
    that are exact duplicates of some row of ``b``, the number that are
    near-duplicates (per-feature standardized distance below ``atol``), and the
    smallest such distance.
    """
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0, 0, float("nan")
    n_feat = a.shape[1]
    dist, index = nn_distances(a, b)
    # The fast distance is only good to about 1e-7; recompute the candidates exactly.
    close = dist < atol * np.sqrt(n_feat)
    dist[close] = np.sqrt(((a[close] - b[index[close]]) ** 2).sum(axis=1))
    d_norm = dist / np.sqrt(n_feat)
    n_exact = int(np.sum(d_norm <= 1e-9))
    n_near = int(np.sum((d_norm > 1e-9) & (d_norm < atol)))
    return n_exact, n_near, float(d_norm.min())
