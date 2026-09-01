# Examples

Three small surrogates, one per common shape of scientific ML model. Each
directory has a self-contained `run.py` that generates its data, trains the
surrogate, runs vibe-check, and writes `report.md`, `report.html`, and
`report.json` next to the script. The reports are committed. The data and
trained weights are not; the scripts regenerate them from a fixed seed.
Results are reproducible on a given machine. On other platforms the error
metrics can differ in the last digits, and the timing numbers and the date
line vary by run.

## Running

From the repository root, install the package with the plotting extra and the
example's requirements, then run its script:

```
pip install -e ".[viz]"
pip install -r examples/robertson/requirements.txt
python examples/robertson/run.py
```

The same pattern applies to `examples/lorenz`, `examples/fno_burgers`, and
`examples/darcy_2d` (the two FNO examples need PyTorch).

Report figures use the matplotlib style in `examples/science.mplstyle`. Each
script applies it near the top; remove those lines to use your own defaults.

## robertson: local state-to-state emulator

The Robertson stiff chemical-kinetics problem, a three-species ODE with widely
separated timescales. An MLP maps a state plus log step size to the next
state. The data is many trajectories, split by whole trajectory, which is the
correct hold-out for sequential data. The example exercises the
normalization, mass-conservation, and positivity checks. The export
round-trip is simulated by passing the inputs through float32. Committed
report: overall WARN (skill 0.99). It flags near-duplicate states across the
trajectory splits, moderate drift (max KS 0.19, under the 0.2 fail line),
and error that concentrates at the largest time steps: `error.by_input`
finds the top bin of log step size at 2.3 times the RMSE of the rest.

## lorenz: ordered-output trajectory emulator

The Lorenz system. An MLP predicts the next several states on a fixed time
grid. A per-channel predictive standard deviation is estimated from
validation residuals, so this example also exercises `calibration.coverage`.
The export round-trip is simulated as in Robertson. Committed report: overall
WARN (skill 0.98). It flags the constant per-channel uncertainty as too wide
and moderate drift between trajectory segments (max KS 0.12).

## fno_burgers: spatial-field emulator

A Fourier neural operator that learns the 1-D viscous Burgers solution
operator (initial condition to solution at a fixed time). The output is a
spatial field, so this example exercises the field-level error maps and
wavenumber bands (`error.field`) and a TorchScript export round-trip (traced
vs eager model). Committed report: overall WARN (0.6% mean field error,
skill 0.99, with a calibration warning). The diffused solution has almost no
energy in the top third of wavenumbers, so the band's relative error is
large but carries no verdict; the report says so.

## darcy_2d: 2-D spatial-field emulator

Darcy flow on a 32 x 32 grid: a finite-difference solve of
`-div(a grad u) = 1` with `u = 0` on the boundary for smooth log-normal
permeability fields `a`, and a 2-D FNO that maps `a` to `u`. Both input and
output are 2-D fields, so this example exercises the true / predicted /
percent-error maps and the spectrum panel of `error.field`, the
nearest-neighbour mode of `distribution.coverage` (1024 grid points for
400 training fields), `error.by_input` on per-sample input summaries, and a
positivity constraint, since the pressure is positive by the maximum
principle. The README figure is this report's worst-sample panel. Committed
report: overall PASS (skill 0.88, mean field error 1.5%, calibration gap
0.02, no positivity violations). Training takes about a minute on a laptop
CPU.
