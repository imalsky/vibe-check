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

The same pattern applies to `examples/lorenz` and `examples/fno_burgers` (the
FNO example needs PyTorch).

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
trajectory splits and moderate drift (max KS 0.19, under the 0.2 fail line).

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
spatial field, so this example exercises the field-level error maps
(`error.field`) and a TorchScript export round-trip (traced vs eager model).
Committed report: overall WARN (0.6% mean field error, skill 0.99, with a
calibration warning).
