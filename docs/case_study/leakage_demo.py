"""Demo for the normalization-leakage case study.

The same surrogate is fit twice. The only difference is the input scaler: fit
on the training split, or fit on train plus test. One input feature is nearly
constant in training but varies at test time.

    python docs/case_study/leakage_demo.py
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor

import vibecheck as vc

SEED = 0


def target(x):
    # x0 does not enter the target; x1 and x2 do.
    return (np.tanh(1.5 * x[:, 1]) - np.tanh(1.5 * x[:, 2])).reshape(-1, 1)


def fit_and_predict(x_train, y_train, mean, std):
    model = MLPRegressor(
        hidden_layer_sizes=(64, 64), activation="relu", solver="adam",
        max_iter=1500, early_stopping=True, random_state=SEED,
    )
    model.fit((x_train - mean) / std, y_train.ravel())

    def predict(x):
        return model.predict((np.asarray(x) - mean) / std).reshape(-1, 1)

    return predict


def main():
    rng = np.random.default_rng(SEED)
    # x0 has std 0.03 in training and std 1.0 at test time.
    x_train = np.column_stack([
        rng.normal(0.0, 0.03, 2000),
        rng.normal(0.0, 1.0, 2000),
        rng.normal(0.0, 1.0, 2000),
    ])
    x_test = np.column_stack([
        rng.normal(0.0, 1.0, 1000),
        rng.normal(0.0, 1.0, 1000),
        rng.normal(0.0, 1.0, 1000),
    ])
    y_train, y_test = target(x_train), target(x_test)

    train_mean, train_std = x_train.mean(0), x_train.std(0)
    full = np.concatenate([x_train, x_test], axis=0)
    full_mean, full_std = full.mean(0), full.std(0)

    def rmse(predict):
        return float(np.sqrt(np.mean((predict(x_test) - y_test) ** 2)))

    train_only = fit_and_predict(x_train, y_train, train_mean, train_std)
    full_data = fit_and_predict(x_train, y_train, full_mean, full_std)
    rmse_train_only, rmse_full_data = rmse(train_only), rmse(full_data)

    print(f"train per-feature std: {np.round(train_std, 3)}")
    print(f"full  per-feature std: {np.round(full_std, 3)}")
    print(f"train-only scaler: test RMSE {rmse_train_only:.4f}")
    print(f"full-data scaler:  test RMSE {rmse_full_data:.4f}")
    print(f"the full-data scaler appears {rmse_train_only / rmse_full_data:.1f}x more accurate")

    for label, predict, (mean, std) in [
        ("train-only", train_only, (train_mean, train_std)),
        ("full-data", full_data, (full_mean, full_std)),
    ]:
        report = vc.check(
            predict, X_train=x_train, X_test=x_test, y_test=y_test,
            metadata={"normalization": {"mean": mean, "std": std}},
        )
        result = next(r for r in report.results if r.name == "leakage.normalization")
        print(f"{label}: leakage.normalization -> {result.status.value.upper()}")


if __name__ == "__main__":
    main()
