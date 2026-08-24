"""Smallest complete run: a linear least-squares surrogate checked by vibe-check.

    python examples/quickstart.py

Writes report.md, report.html, and predicted_vs_true.png to the current directory.
"""

import pathlib

import matplotlib.style
import numpy as np

import vibecheck as vc

matplotlib.style.use(pathlib.Path(__file__).with_name("science.mplstyle"))

rng = np.random.default_rng(0)
w_true = rng.normal(size=(4, 2))


def sample(n):
    x = rng.normal(size=(n, 4))
    y = x @ w_true + rng.normal(0.0, 0.1, size=(n, 2))
    return x, y


x_train, y_train = sample(400)
x_test, y_test = sample(200)
w_fit, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)


def predict(x):
    return np.asarray(x) @ w_fit


report = vc.check(
    predict,
    X_train=x_train, y_train=y_train,
    X_test=x_test, y_test=y_test,
    metadata={
        "normalization": {"mean": x_train.mean(0), "std": x_train.std(0)},
        "speed": {"min_throughput": 1e4},
        "make_figures": True,
    },
)
print(report)
report.to_markdown("report.md")
report.to_html("report.html")

error = next(r for r in report.results if r.name == "error.pointwise")
error.figures[0].savefig("predicted_vs_true.png")
