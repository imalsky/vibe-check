"""Darcy flow on a 32 x 32 grid: a 2-D spatial-field emulator.

Solves -div(a grad u) = 1 on the unit square with u = 0 on the boundary for
random log-normal permeability fields a, trains a small 2-D Fourier neural
operator to map a to u, and runs vibe-check. The output is a 2-D field, so
this example exercises the true / predicted / percent-error maps and the
spectrum panel of error.field, the nearest-neighbour mode of
distribution.coverage, error.by_input on per-sample input summaries, and a
positivity constraint (the pressure is positive by the maximum principle).
Writes report.md, report.html, and report.json next to this file. Needs
scipy and torch (see requirements.txt).

    python examples/darcy_2d/run.py
"""

from __future__ import annotations

import pathlib
import warnings

import matplotlib
import matplotlib.style
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn
import torch.nn.functional as F

import vibecheck as vc

HERE = pathlib.Path(__file__).resolve().parent

# Figure style for the report; remove these two lines to use your own defaults.
matplotlib.use("Agg")
matplotlib.style.use(HERE.parent / "science.mplstyle")
SEED = 0
GRID = 32  # interior grid points per side; u = 0 on the boundary
N_SAMPLES = 600


def make_permeability(n, rng):
    """Smooth log-normal permeability fields on the GRID x GRID interior."""
    freqs = np.fft.fftfreq(GRID, d=1.0 / GRID)
    kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
    amplitude = (np.sqrt(kx**2 + ky**2) + 1.0) ** -2.5
    coeffs = rng.normal(size=(n, GRID, GRID)) + 1j * rng.normal(size=(n, GRID, GRID))
    coeffs = coeffs * amplitude
    coeffs[:, 0, 0] = 0.0  # zero mean, so the permeability level is the same for every field
    field = np.fft.ifft2(coeffs, axes=(1, 2)).real
    field = field / field.std(axis=(1, 2), keepdims=True)
    return np.exp(0.5 * field)


def solve_darcy(a):
    """Finite-difference solution of -div(a grad u) = 1 with u = 0 on the boundary.

    Five-point stencil; the conductance of a face between two cells is the
    harmonic mean of their permeabilities, and a boundary face takes the
    boundary cell's value.
    """
    h = 1.0 / (GRID + 1)
    idx = np.arange(GRID * GRID).reshape(GRID, GRID)
    ax = 2.0 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :])  # faces along the first axis
    ay = 2.0 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:])  # faces along the second axis
    diag = np.zeros((GRID, GRID))
    diag[:-1, :] += ax
    diag[1:, :] += ax
    diag[:, :-1] += ay
    diag[:, 1:] += ay
    diag[0, :] += a[0, :]
    diag[-1, :] += a[-1, :]
    diag[:, 0] += a[:, 0]
    diag[:, -1] += a[:, -1]
    rows = np.concatenate([idx[:-1, :].ravel(), idx[1:, :].ravel(),
                           idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx.ravel()])
    cols = np.concatenate([idx[1:, :].ravel(), idx[:-1, :].ravel(),
                           idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx.ravel()])
    vals = np.concatenate([-ax.ravel(), -ax.ravel(), -ay.ravel(), -ay.ravel(), diag.ravel()])
    system = sp.csr_matrix((vals / h**2, (rows, cols)), shape=(GRID * GRID, GRID * GRID))
    return spla.spsolve(system, np.ones(GRID * GRID)).reshape(GRID, GRID)


class SpectralConv2d(nn.Module):
    """One FNO spectral convolution: keep the lowest ``modes`` Fourier modes per axis."""

    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.out_ch = out_ch
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        shape = (in_ch, out_ch, modes, modes)
        self.w_low = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.w_high = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))

    def forward(self, x):
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.out_ch, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m = self.modes
        out_ft[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m, :m], self.w_low)
        out_ft[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m:, :m], self.w_high)
        return torch.fft.irfft2(out_ft, s=(h, w))


class FNO2d(nn.Module):
    """A small 2-D Fourier Neural Operator."""

    def __init__(self, modes=8, width=24, layers=4):
        super().__init__()
        self.fc0 = nn.Linear(3, width)
        self.spectral = nn.ModuleList([SpectralConv2d(width, width, modes) for _ in range(layers)])
        self.pointwise = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.fc0(x).permute(0, 3, 1, 2)
        for spectral, pointwise in zip(self.spectral, self.pointwise, strict=True):
            x = F.gelu(spectral(x) + pointwise(x))
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        return self.fc2(x).squeeze(-1)


def _features(a_std, grid):
    b = a_std.shape[0]
    return torch.cat([a_std.unsqueeze(-1), grid.unsqueeze(0).expand(b, -1, -1, -1)], dim=-1)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    a = make_permeability(N_SAMPLES, rng)
    u = np.stack([solve_darcy(ai) for ai in a])
    x_train, y_train = a[:400], u[:400]
    x_val, y_val = a[400:500], u[400:500]
    x_test, y_test = a[500:], u[500:]

    # Standardize per grid point with training statistics only.
    x_mu, x_sd = x_train.mean(axis=0), x_train.std(axis=0)
    y_mu, y_sd = y_train.mean(axis=0), y_train.std(axis=0)
    x_sd = np.where(x_sd < 1e-12, 1.0, x_sd)
    y_sd = np.where(y_sd < 1e-12, 1.0, y_sd)

    coords = torch.linspace(0.0, 1.0, GRID)
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1)
    model = FNO2d()

    x_tr = torch.tensor((x_train - x_mu) / x_sd, dtype=torch.float32)
    y_tr = torch.tensor((y_train - y_mu) / y_sd, dtype=torch.float32)
    feats_tr = _features(x_tr, grid)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    batch = 20
    for _ in range(40):
        perm = torch.randperm(x_tr.shape[0])
        for start in range(0, x_tr.shape[0], batch):
            idx = perm[start : start + batch]
            opt.zero_grad()
            loss = loss_fn(model(feats_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
    model.eval()

    def predict(x_raw):
        a_std = torch.tensor((np.asarray(x_raw, dtype=float) - x_mu) / x_sd, dtype=torch.float32)
        with torch.no_grad():
            out = model(_features(a_std, grid))
        return out.numpy() * y_sd + y_mu

    # Export round-trip: TorchScript trace vs the eager model.
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        traced = torch.jit.trace(model, feats_tr[:4])

    def exported_predict(x_raw):
        a_std = torch.tensor((np.asarray(x_raw, dtype=float) - x_mu) / x_sd, dtype=torch.float32)
        with torch.no_grad():
            out = traced(_features(a_std, grid))
        return out.numpy() * y_sd + y_mu

    resid_val = predict(x_val) - y_val
    predicted_std = np.broadcast_to(resid_val.std(axis=0), y_test.shape).copy()

    metadata = {
        "normalization": {"mean": x_mu, "std": x_sd},
        "target_normalization": {"mean": y_mu, "std": y_sd},
        "predicted_std": predicted_std,
        # The solution of -div(a grad u) = 1 with u = 0 on the boundary is positive.
        "constraints": [{"type": "positivity", "name": "pressure_nonneg", "tol": 1e-4}],
        "exported_predict": exported_predict,
        "speed": {"min_throughput": 1.0e2},
        "make_figures": True,
    }

    report = vc.check(
        predict,
        X_train=x_train, y_train=y_train,
        X_val=x_val, y_val=y_val,
        X_test=x_test, y_test=y_test,
        metadata=metadata,
    )
    title = "vibe-check report: FNO on 2-D Darcy flow"
    report.to_markdown(str(HERE / "report.md"), title=title)
    report.to_html(str(HERE / "report.html"), title=title)
    report.to_json(str(HERE / "report.json"))
    # The worst sample's true, predicted, and percent-error maps are the README figures.
    field = next(r for r in report.results if r.name == "error.field")
    figures_dir = HERE.parent.parent / "docs" / "figures"
    for fig, part in zip(field.figures[:3], ("true", "predicted", "error"), strict=True):
        fig.savefig(figures_dir / f"darcy_{part}.png", dpi=150)
    print(f"Darcy: overall {report.summary().value.upper()} "
          f"over {len(report.results)} checks. Wrote report.md, report.html, report.json.")


if __name__ == "__main__":
    main()
