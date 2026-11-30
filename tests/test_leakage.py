"""Tests for the leakage checks."""

from __future__ import annotations

import numpy as np

import vibecheck as vc
from vibecheck.checks import leakage


def _split():
    rng = np.random.default_rng(0)
    # Train and test have different means, so train-only and full-data
    # statistics differ and leakage is detectable.
    x_train = rng.normal(0.0, 1.0, size=(200, 3))
    x_test = rng.normal(5.0, 2.0, size=(200, 3))
    return x_train, x_test


def test_normalization_pass_when_fit_on_train_only():
    x_train, x_test = _split()
    norm = {"mean": x_train.mean(axis=0), "std": x_train.std(axis=0)}
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm}
    )
    assert result.status is vc.Status.PASS


def test_normalization_fail_when_fit_on_full_data():
    x_train, x_test = _split()
    x_all = np.concatenate([x_train, x_test], axis=0)
    norm = {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0)}
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm}
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["rel_distance_to_full_stats"] < result.metrics[
        "rel_distance_to_train_stats"
    ]


def test_normalization_warn_when_stats_match_neither():
    x_train, x_test = _split()
    norm = {"mean": x_train.mean(axis=0) + 3.0, "std": x_train.std(axis=0) * 2.0}
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm}
    )
    assert result.status is vc.Status.WARN


def test_normalization_handles_zero_mean_features():
    # Regression test: centered features have a near-zero mean, and a mean gap
    # normalized by the mean itself would blow up for correct train-only stats.
    rng = np.random.default_rng(5)
    x_train = rng.normal(size=(200, 3))
    x_train = (x_train - x_train.mean(axis=0)) / x_train.std(axis=0)
    x_test = rng.normal(size=(100, 3))
    x_test = (x_test - x_test.mean(axis=0)) / x_test.std(axis=0) * 2.0

    # Train-only statistics recomputed in float32 arithmetic: absolutely tiny
    # discrepancies, huge relative to the near-zero mean. Must PASS.
    norm_train = {
        "mean": x_train.astype(np.float32).mean(axis=0),
        "std": x_train.astype(np.float32).std(axis=0),
    }
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm_train}
    )
    assert result.status is vc.Status.PASS

    # Full-data statistics must still be caught as leakage.
    x_all = np.concatenate([x_train, x_test], axis=0)
    norm_full = {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0)}
    result_full = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm_full}
    )
    assert result_full.status is vc.Status.FAIL


def test_normalization_skips_without_stats():
    x_train, x_test = _split()
    result = leakage.normalization(X_train=x_train, X_test=x_test, metadata={})
    assert result.status is vc.Status.SKIP


def test_normalization_skips_without_heldout_split():
    x_train, _ = _split()
    norm = {"mean": x_train.mean(axis=0), "std": x_train.std(axis=0)}
    result = leakage.normalization(X_train=x_train, metadata={"normalization": norm})
    assert result.status is vc.Status.SKIP


def test_split_overlap_fail_on_exact_duplicates():
    rng = np.random.default_rng(1)
    x_train = rng.normal(size=(120, 4))
    x_test = rng.normal(size=(60, 4))
    x_test[:5] = x_train[:5]  # five rows leaked verbatim into the test split
    result = leakage.split_overlap(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL
    assert result.metrics["exact_duplicate_rows"] >= 5


def test_split_overlap_pass_on_disjoint_splits():
    rng = np.random.default_rng(2)
    x_train = rng.normal(size=(120, 4))
    x_test = rng.normal(size=(60, 4)) + 100.0  # far apart, no overlap
    result = leakage.split_overlap(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.PASS
    assert result.metrics["exact_duplicate_rows"] == 0
    assert result.metrics["near_duplicate_rows"] == 0


def test_split_overlap_warn_on_near_duplicates():
    rng = np.random.default_rng(3)
    x_train = rng.normal(size=(120, 4))
    x_test = rng.normal(size=(60, 4)) + 100.0
    x_test[:5] = x_train[:5] + 1e-5  # near-duplicates, not exact
    result = leakage.split_overlap(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.WARN
    assert result.metrics["near_duplicate_rows"] >= 5
    assert result.metrics["exact_duplicate_rows"] == 0


def test_split_overlap_skips_with_one_split():
    rng = np.random.default_rng(4)
    result = leakage.split_overlap(X_train=rng.normal(size=(30, 4)))
    assert result.status is vc.Status.SKIP


def test_split_overlap_detects_duplicates_in_wide_inputs():
    # Field-shaped inputs: many more features than rows. Exact duplicates must
    # still register as exact after the distance expansion's rounding.
    rng = np.random.default_rng(6)
    x_train = rng.normal(size=(200, 8, 8, 64))
    x_test = rng.normal(size=(50, 8, 8, 64))
    x_test[:3] = x_train[:3]
    result = leakage.split_overlap(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.FAIL
    assert result.metrics["exact_duplicate_rows"] == 3
    x_test[:3] = x_train[:3] + 1e-5
    result = leakage.split_overlap(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.WARN
    assert result.metrics["near_duplicate_rows"] == 3


def test_normalization_accepts_per_channel_statistics():
    rng = np.random.default_rng(7)
    x_train = rng.normal(0.0, 1.0, size=(200, 3, 8, 8))
    x_test = rng.normal(5.0, 2.0, size=(200, 3, 8, 8))
    axes = (0, 2, 3)  # one mean and std per channel, as field emulators do
    norm = {"mean": x_train.mean(axis=axes), "std": x_train.std(axis=axes)}
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm}
    )
    assert result.status is vc.Status.PASS
    x_all = np.concatenate([x_train, x_test], axis=0)
    norm_full = {"mean": x_all.mean(axis=axes), "std": x_all.std(axis=axes)}
    result_full = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm_full}
    )
    assert result_full.status is vc.Status.FAIL


def test_normalization_ignores_constant_features():
    x_train, x_test = _split()
    x_train = np.column_stack([x_train, np.ones(len(x_train))])
    x_test = np.column_stack([x_test, np.ones(len(x_test))])
    std = x_train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)  # the usual guard against dividing by zero
    result = leakage.normalization(
        X_train=x_train, X_test=x_test,
        metadata={"normalization": {"mean": x_train.mean(axis=0), "std": std}},
    )
    assert result.status is vc.Status.PASS
    x_all = np.concatenate([x_train, x_test], axis=0)
    std_full = np.where(x_all.std(axis=0) < 1e-12, 1.0, x_all.std(axis=0))
    result_full = leakage.normalization(
        X_train=x_train, X_test=x_test,
        metadata={"normalization": {"mean": x_all.mean(axis=0), "std": std_full}},
    )
    assert result_full.status is vc.Status.FAIL


def test_normalization_accepts_unbiased_std():
    # torch.std and pandas default to ddof=1; at small n that differs from numpy's ddof=0.
    rng = np.random.default_rng(8)
    x_train = rng.normal(0.0, 1.0, size=(100, 3))
    x_test = rng.normal(0.5, 1.2, size=(200, 3))
    norm = {"mean": x_train.mean(axis=0), "std": x_train.std(axis=0, ddof=1)}
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm}
    )
    assert result.status is vc.Status.PASS
    x_all = np.concatenate([x_train, x_test], axis=0)
    norm_full = {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0, ddof=1)}
    result_full = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": norm_full}
    )
    assert result_full.status is vc.Status.FAIL


def test_normalization_accepts_channel_statistics_with_placeholder_axes():
    # (C, 1, 1) statistics, as torch broadcasting code keeps them.
    rng = np.random.default_rng(9)
    x_train = rng.normal(0.0, 1.0, size=(200, 3, 8, 8))
    x_test = rng.normal(5.0, 2.0, size=(200, 3, 8, 8))
    axes = (0, 2, 3)

    def stats(x):
        return {"mean": x.mean(axis=axes)[:, None, None], "std": x.std(axis=axes)[:, None, None]}

    result = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": stats(x_train)}
    )
    assert result.status is vc.Status.PASS
    x_all = np.concatenate([x_train, x_test], axis=0)
    result_full = leakage.normalization(
        X_train=x_train, X_test=x_test, metadata={"normalization": stats(x_all)}
    )
    assert result_full.status is vc.Status.FAIL


def test_normalization_catches_a_leak_in_one_feature_of_many():
    # One of 50 features was scaled with full-data statistics. Averaged over the
    # features, the gap fell under rtol and the check passed; the worst entry does not.
    rng = np.random.default_rng(10)
    x_train = rng.normal(size=(2000, 50))
    x_test = rng.normal(size=(2000, 50))
    x_test[:, 7] += 0.05
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    x_all = np.concatenate([x_train, x_test])
    mean[7], std[7] = x_all[:, 7].mean(), x_all[:, 7].std()
    result = leakage.normalization(
        X_train=x_train, X_test=x_test,
        metadata={"normalization": {"mean": mean, "std": std}},
    )
    assert result.status is not vc.Status.PASS
    assert "entry 7 of 50" in result.details


def test_normalization_checks_the_target_scaler():
    x_train, x_test = _split()
    rng = np.random.default_rng(11)
    y_train, y_test = rng.normal(size=(200, 2)), rng.normal(3.0, 1.0, size=(200, 2))
    y_all = np.concatenate([y_train, y_test])
    x_norm = {"mean": x_train.mean(axis=0), "std": x_train.std(axis=0)}
    leaky = leakage.normalization(
        X_train=x_train, X_test=x_test, y_train=y_train, y_test=y_test,
        metadata={
            "normalization": x_norm,
            "target_normalization": {"mean": y_all.mean(axis=0), "std": y_all.std(axis=0)},
        },
    )
    assert leaky.status is vc.Status.FAIL
    assert leaky.summary.startswith("target normalization statistics match full-data")
    clean = leakage.normalization(
        X_train=x_train, X_test=x_test, y_train=y_train, y_test=y_test,
        metadata={
            "normalization": x_norm,
            "target_normalization": {"mean": y_train.mean(axis=0), "std": y_train.std(axis=0)},
        },
    )
    assert clean.status is vc.Status.PASS
    assert clean.summary.startswith("input and target normalization")
    assert "target_rel_distance_to_train_stats" in clean.metrics


def test_normalization_target_scaler_alone_needs_y_train():
    x_train, x_test = _split()
    result = leakage.normalization(
        X_train=x_train, X_test=x_test, y_test=np.zeros((200, 1)),
        metadata={"target_normalization": {"mean": [0.0], "std": [1.0]}},
    )
    assert result.status is vc.Status.SKIP
    assert "y_train" in result.summary


def test_normalization_catches_a_leak_through_a_small_test_split():
    # 20 test rows against 5000 train rows move the statistics by less than
    # rtol, but the provided ones still sit closer to the full data.
    rng = np.random.default_rng(12)
    x_train = rng.normal(size=(5000, 3))
    x_test = rng.normal(0.2, 1.0, size=(20, 3))
    x_all = np.concatenate([x_train, x_test])
    result = leakage.normalization(
        X_train=x_train, X_test=x_test,
        metadata={"normalization": {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0)}},
    )
    assert result.metrics["rel_distance_to_train_stats"] <= result.metrics["rtol"]
    assert result.status is vc.Status.FAIL


def test_normalization_judges_features_in_small_units():
    # Values near 1e-15: an absolute 1e-12 cutoff on the std used to drop every
    # feature, so a full-data scaler matched "neither" instead of failing.
    x_train, x_test = _split()
    x_train, x_test = 1e-15 * x_train, 1e-15 * x_test
    x_all = np.concatenate([x_train, x_test])
    result = leakage.normalization(
        X_train=x_train, X_test=x_test,
        metadata={"normalization": {"mean": x_all.mean(axis=0), "std": x_all.std(axis=0)}},
    )
    assert result.status is vc.Status.FAIL


def test_split_overlap_counts_exact_duplicates_outside_the_subsample():
    # The near-duplicate search sees 100 rows per split; the exact count sees all 5000.
    rng = np.random.default_rng(13)
    x_train = rng.normal(size=(5000, 4))
    x_test = rng.normal(size=(5000, 4))
    x_test[[10, 2000, 4999]] = x_train[[4000, 5, 77]]
    result = leakage.split_overlap(
        X_train=x_train, X_test=x_test, metadata={"split_overlap": {"max_rows": 100}}
    )
    assert result.status is vc.Status.FAIL
    assert result.metrics["exact_duplicate_rows"] == 3
    assert result.metrics["min_standardized_distance"] == 0.0
    assert "counted on every row" in result.details


def test_normalization_raises_on_nan_statistics():
    # nanmax used to skip the NaN entry, so the remaining entries could PASS.
    import pytest

    x_train, x_test = _split()
    std = x_train.std(axis=0)
    std[0] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        leakage.normalization(
            X_train=x_train, X_test=x_test,
            metadata={"normalization": {"mean": x_train.mean(axis=0), "std": std}},
        )


def test_normalization_catches_a_full_data_scaler_on_a_feature_constant_in_train():
    # Feature 1 is 0 throughout train and 4 throughout test: the full-data mean is 2.
    alternating = np.tile([0.0, 1.0], 50)
    x_train = np.stack([alternating, np.zeros(100)], axis=1)
    x_test = np.stack([alternating, np.full(100, 4.0)], axis=1)
    full = np.concatenate([x_train, x_test])

    def judge(mean, std):
        meta = {"normalization": {"mean": mean, "std": std}}
        return leakage.normalization(X_train=x_train, X_test=x_test, metadata=meta).status

    assert judge(full.mean(axis=0), full.std(axis=0)) is vc.Status.FAIL
    # The train-only scaler, with the usual std of 1 for a constant feature, still passes.
    assert judge(x_train.mean(axis=0), np.array([x_train[:, 0].std(), 1.0])) is vc.Status.PASS


def test_split_overlap_still_finds_near_duplicates_beside_a_nan_row():
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(50, 2))
    x_test = x_train[:10] + 1e-4  # near-duplicates of the first ten training rows
    x_train[20, 0] = np.nan
    result = leakage.split_overlap(X_train=x_train, X_test=x_test)
    assert result.status is vc.Status.WARN, result.summary
    assert result.metrics["rows_left_out_nonfinite"] == 1.0


def test_split_overlap_skip_counts_the_rows_it_left_out():
    x_train = np.random.default_rng(1).normal(size=(10, 2))
    result = leakage.split_overlap(X_train=x_train, X_test=np.full((5, 2), np.nan))
    assert result.status is vc.Status.SKIP
    assert "5 row(s) with NaN or inf left out" in result.summary
