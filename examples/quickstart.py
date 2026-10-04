"""Smallest complete run: a linear surrogate for 1-D diffusion, checked by vibe-check.

    python examples/quickstart.py

Writes report.md, report.html, report.json, and quickstart.png to the current
directory.
"""

import pathlib

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np

import vibecheck as vc

matplotlib.style.use(pathlib.Path(__file__).with_name("science.mplstyle"))

GRID = 64  # grid points on the periodic domain [0, 1)
ALPHA, T_FINAL = 0.01, 0.5  # diffusivity, and the time the surrogate steps over

x_grid = np.linspace(0.0, 1.0, GRID, endpoint=False)
modes = np.fft.fftfreq(GRID, d=1.0 / GRID)
k = 2.0 * np.pi * modes
decay = np.exp(-ALPHA * k**2 * T_FINAL)  # heat kernel, one factor per Fourier mode
rng = np.random.default_rng(0)


def sample(n):
    """Smooth random initial fields and the fields they diffuse into by T_FINAL."""
    coeffs = rng.normal(size=(n, GRID)) + 1j * rng.normal(size=(n, GRID))
    coeffs *= (np.abs(modes) + 1.0) ** -2.0
    coeffs[:, 0] = 0.0  # zero mean, so the fields are offsets about u = 0
    u0 = np.fft.ifft(coeffs, axis=1).real
    u_t = np.fft.ifft(coeffs * decay, axis=1).real
    scale = u0.std(axis=1, keepdims=True)
    return u0 / scale, u_t / scale + rng.normal(0.0, 0.008, size=u_t.shape)


u0_train, ut_train = sample(400)
u0_test, ut_test = sample(200)
w_fit, *_ = np.linalg.lstsq(u0_train, ut_train, rcond=None)


def predict(u0):
    return np.asarray(u0) @ w_fit


report = vc.check(
    predict,
    X_train=u0_train, y_train=ut_train,
    X_test=u0_test, y_test=ut_test,
    metadata={
        "normalization": {"mean": u0_train.mean(0), "std": u0_train.std(0)},
        "speed": {"min_throughput": 1e4},
        "error_field": {"is_field": True},  # the 64 output values are a 1-D field
        "make_figures": True,
    },
)
print(report)
report.to_markdown("report.md")
report.to_html("report.html")
report.to_json("report.json")

# The README figure: one test field before and after diffusion with the surrogate
# over it, and predicted against true over the whole test set.
ut_pred = predict(u0_test)
fig, (ax_field, ax_scatter) = plt.subplots(1, 2, figsize=(9, 4.5))
ax_field.plot(x_grid, u0_test[0], color="#a3a3a3", lw=1.5, label="initial, $u(x,\\,0)$")
ax_field.plot(x_grid, ut_test[0], color="#2b2b2b", lw=2.0, label="true, $u(x,\\,T)$")
ax_field.plot(x_grid, ut_pred[0], color="#CC3311", lw=1.2, ls="--", label="surrogate")
ax_field.set_xlabel("position $x$")
ax_field.set_ylabel("field $u$")
ax_field.legend(loc="upper left")
ax_scatter.plot(ut_test.ravel()[::8], ut_pred.ravel()[::8], "o", ms=3.5, alpha=0.3,
                color="#2b2b2b", ls="", label="test values")
lims = [ut_test.min(), ut_test.max()]
ax_scatter.plot(lims, lims, color="#CC3311", lw=1.2, ls="--", label="predicted = true")
ax_scatter.set_xlim(*lims)
ax_scatter.set_ylim(*lims)
ax_scatter.set_xlabel("true $u(x,\\,T)$")
ax_scatter.set_ylabel("predicted $u(x,\\,T)$")
ax_scatter.legend(loc="upper left")
for ax in (ax_field, ax_scatter):
    ax.set_box_aspect(1)
fig.tight_layout()
fig.savefig("quickstart.png", dpi=150)
