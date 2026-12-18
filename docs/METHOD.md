# Method

The quantity each check computes, the function that computes it, and the
source where there is one. What WARN and FAIL mean, and the edge cases, are
in each check's docstring. Default thresholds are in
[`SETTINGS.md`](SETTINGS.md).

## Normalization leakage

`leakage.normalization` compares the scaler statistics the user applied,
$(\mu^{p}, \sigma^{p})$, with reference statistics $(\mu, \sigma)$ computed
twice: over the training split, and over every split given. For entry $j$
of the statistics the distance is

$$d_j = \frac{|\mu^{p}_j - \mu_j| + |\sigma^{p}_j - \sigma_j|}{2\,\sigma_j},$$

computed by `_entry_distance`, and the distance of a scaler is
$\max_j d_j$. The reference std is taken with ddof 0 and with ddof 1, and
the closer of the two is kept. With $d_\mathrm{train}$ and
$d_\mathrm{full}$ the two distances, the verdict is FAIL when
$d_\mathrm{full} \le$ `rtol` and $d_\mathrm{full} < d_\mathrm{train}$, PASS
when $d_\mathrm{train} \le$ `rtol`, and WARN otherwise.

Preprocessing fit on held-out data is one of the leakage types in the
survey of Kapoor and Narayanan (2023). The distance and the verdict rule
are this package's own. A worked case is in
[`CASE_STUDY_normalization_leakage.md`](CASE_STUDY_normalization_leakage.md).

## Split overlap

`leakage.split_overlap` standardizes every row by the training mean and
std (those of all rows when there is no training split). For two rows $a$ and $b$ with $F$ features the distance is the
per-feature RMS difference,

$$d(a, b) = \lVert a - b \rVert_2 / \sqrt{F},$$

computed by `_nearest_standardized` on top of `_utils.nn_distances`. A row
is a near-duplicate when the distance to its nearest row in another split
is under `atol`. Exact duplicates are counted separately, value for value,
by `_identical_rows`.

## Training-domain coverage

`distribution.coverage` counts the fraction of test rows outside the
per-feature $[\min, \max]$ envelope of the training rows. The fraction an
iid test set would give, $p$, is estimated by leave-one-out on the
training rows (`_loo_out_fraction`). With $m$ test rows the default lines
are

$$\mathrm{warn} = \max\left(0.01,\; p + 3\sqrt{p(1-p)/m}\right), \qquad
\mathrm{fail} = \max(0.10,\; 2\,\mathrm{warn}).$$

When $p > 0.1$ the envelope is not used (`_coverage_nn`). Inputs are
standardized by the training statistics, and a test row is out of domain
when its distance to the nearest training row exceeds the 99th percentile
of the training rows' own nearest-neighbour distances.

## Drift

`distribution.drift` computes, for each feature, the two-sample
Kolmogorov-Smirnov distance between the training marginal and a held-out
marginal,

$$D = \sup_x \left| F_n(x) - G_m(x) \right|,$$

with $F_n$ and $G_m$ the empirical distribution functions of the $n$
training and $m$ held-out values (`_utils.ks_distance`). The default lines
use the large-sample critical value of the two-sample test at level
$\alpha$,

$$D_\alpha = c(\alpha)\sqrt{\frac{n + m}{n\,m}}, \qquad
c(\alpha) = \sqrt{\tfrac{1}{2}\ln\frac{2}{\alpha}}.$$

With $F$ features and $\alpha = 10^{-3}$, the level is divided by $F$ (a
Bonferroni correction, since the verdict takes the largest distance over
the features):

$$\mathrm{warn} = \max\left(0.1,\; D_{\alpha/F}\right), \qquad
\mathrm{fail} = \max\left(0.2,\; 2\,D_{\alpha/F}\right).$$

The check also counts the features with $D > D_\alpha$, uncorrected. When
half of them or more cross that line the verdict is at least WARN.

## Pointwise error

`error.pointwise` reports RMSE, MAE, the largest absolute error, $R^2$,
and a skill score against a baseline that predicts the mean of each output
value over the training targets:

$$\mathrm{skill} = 1 - \frac{\mathrm{RMSE}}{\mathrm{RMSE}_\mathrm{base}}.$$

Skill is computed over all outputs and per output channel. The verdict
uses the lowest.

## Field error

For a field output, `error.field` reports the absolute percent error of
each sample $i$, normalized by that sample's mean magnitude:

$$e_i = 100\,\frac{\mathrm{mean}\,|\hat{y}_i - y_i|}
{\max\left(\mathrm{mean}\,|y_i|,\; \epsilon\right)},$$

where the means run over the grid points and channels of the sample and
$\epsilon$ is $10^{-8}$ of the mean magnitude over the test set. The
verdict uses the mean of $e_i$ over samples.

`_spectral_bands` splits the error by wavenumber. With $P$ the power of
the discrete Fourier transform over the field axes, summed over samples
and channels, and $k_{\max}$ the largest wavenumber magnitude on the grid,
each mode goes to band

$$b(\mathbf{k}) = \min\left(\left\lfloor 3\,|\mathbf{k}| / k_{\max} \right\rfloor,\; 2\right),$$

so the bands are the low, mid, and high thirds of $|\mathbf{k}|$. The
relative error of band $b$ is

$$r_b = \sqrt{\frac{\sum_{\mathbf{k} \in b} P_\mathrm{err}(\mathbf{k})}
{\sum_{\mathbf{k} \in b} P_\mathrm{true}(\mathbf{k})}}.$$

## Error by input

`error.by_input` bins the test rows along each input feature into quantile
bins and reports, for the worst bin,

$$\mathrm{ratio} = \frac{\mathrm{RMSE}_\mathrm{bin}}{\mathrm{RMSE}_\mathrm{rest}},$$

the RMSE of the rows in the bin over the RMSE of every other row.

## Calibration

`calibration.coverage` reads the predicted std as a Gaussian. For
$k \in \{1, 2, 3\}$ the empirical coverage is the fraction of values with
$|y - \hat{y}| \le k\,\hat{\sigma}$, and the nominal coverage is
$\mathrm{erf}(k / \sqrt{2})$. The verdict is on the largest gap between
the two.

The tail is judged by count. With $N$ values, the expected number beyond
$3\hat{\sigma}$ is $E = N\,(1 - \mathrm{erf}(3/\sqrt{2}))$, and the
observed number is in excess when it is above
$\max(5,\; 2E,\; E + 4\sqrt{E})$.

## Constraints

`constraints.physical` evaluates each declared constraint on the
predictions and reports the fraction of places it is tested (each value,
or each sum for `sum`) where it is violated by more than the
constraint's `tol` (`_eval_constraint`). The verdict is on the
largest fraction over the constraints.

## Determinism and export round trip

`model.determinism` and `export.roundtrip` compare two sets of outputs
element by element with `numpy.isclose`: $a$ and $b$ agree when
$|a - b| \le$ `atol` $+$ `rtol` $\cdot\,|b|$. The verdict is on the
fraction of elements that do not agree.

## Speed

`speed.inference` reports the median wall time of `repeats` calls to
`predict` after `warmup` calls, on all of `X_test` and on one row. Each
timed call includes the conversion of the output to numpy.

## Where the code departs from its sources

- PDEBench (Takamoto et al. 2022, Appendix B) defines its Fourier-space
  RMSE on fixed wavenumber bands (0 to 4, 5 to 12, and 13 and above) and
  divides by the number of modes in the band. This code splits at thirds
  of $k_{\max}$, so the bands follow the grid, and divides by the true
  energy in the band, so $r_b$ is a relative error.
- The drift thresholds use the large-sample form of the KS critical
  value at every sample size, not exact small-sample tables. A comparison
  whose line would reach 1 is left out.

## References

Kapoor, S. and Narayanan, A. Leakage and the reproducibility crisis in
machine-learning-based science. Patterns, 4, 100804, 2023.

Takamoto, M., Praditia, T., Leiteritz, R., MacKinlay, D., Alesiani, F.,
Pflüger, D., and Niepert, M. PDEBench: an extensive benchmark for
scientific machine learning. NeurIPS 2022 Datasets and Benchmarks.
[arXiv:2210.07182](https://arxiv.org/abs/2210.07182).
