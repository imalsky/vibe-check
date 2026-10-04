# Case study: normalization leakage inflates a surrogate's apparent accuracy

This is the URSSI case study deliverable: one common failure mode in
scientific machine learning, reproduced in a short script, and the check that
catches it. Kapoor and Narayanan (2023) list preprocessing leakage among the
most frequent causes of inflated results across scientific ML.

## The failure mode

Surrogates almost always normalize their inputs, usually by subtracting a
per-feature mean and dividing by a per-feature standard deviation. Those
statistics must come from the training split only. If they are computed on
the full dataset, train plus test, the held-out data enters the pipeline
before evaluation. The reported test error then depends on a scaler that has
seen the test set. A team that builds the same surrogate before its test
data exist can fit the scaler only on the training split, so following the
stated protocol does not reproduce that number.

The bug is easy to introduce: fit a `StandardScaler` on all the data, then
split. The model still trains, the plots still look reasonable, and the
headline error can improve.

## Demonstration

`docs/case_study/leakage_demo.py` sets up a small regression surrogate. One
input feature, `x0`, is nearly constant in the training data (standard
deviation 0.03) but varies at test time (standard deviation 1.0). This
happens in practice when a control knob was held fixed while collecting
training data and moves freely in deployment. The target does not depend on
`x0`; the feature matters only through how it is scaled.

The same model is fit twice. The only difference is how the input scaler is
estimated: on the training split only (train-only), or on train plus test
(full-data). With a fixed seed the script prints:

```
train per-feature std: [0.03  0.996 0.99 ]
full  per-feature std: [0.588 1.008 0.986]
train-only scaler: test RMSE 0.8674
full-data scaler:  test RMSE 0.2478
the full-data scaler appears 3.5x more accurate
train-only: leakage.normalization -> PASS
full-data: leakage.normalization -> FAIL
```

The mechanism is entirely in the scaler. The train-only standard deviation of
`x0` is 0.03, so the train-only scaler divides the varying test values by
0.03 and maps them to a scale of about thirty, far outside anything the model
saw in training. The full-data standard deviation is 0.59, inflated by the
test set's own spread, so the full-data scaler keeps the test inputs in a
normal range and the model looks accurate.

The 0.25 RMSE describes a pipeline that used the test inputs to set its
input scale. A pipeline built before those inputs exist has only the
training statistics, and on the same test set it gives 0.87. The lower
number also hides a real limitation: this surrogate is not ready for inputs
where `x0` varies, and the aggregate test error called it good because the
leak hid that.

The direction of the effect varies. In other setups leakage leaves the number
roughly unchanged or makes it slightly worse. What stays the same is that the
reported metric was computed with knowledge of the held-out data, so it does
not describe the model that would be deployed.

## How vibe-check catches it

`leakage.normalization` takes the statistics you applied, recomputes the
train-only and the full-data statistics, and reports which set the provided
ones match. Here it passes the train-only pipeline and fails the full-data
one with the summary "input normalization statistics match full-data
statistics, not train-only: preprocessing leaked held-out data." The check
runs in the same report as the accuracy checks, so the leak appears next to
the error number it inflated. A scaler on the targets can leak the same way;
pass its statistics as `metadata["target_normalization"]` and the check
judges both.

Fit every preprocessing step on the training split only, then apply it to
validation and test. Report the test error next to a leakage check. Watch
features with small training variance: dividing by a tiny standard deviation
is where train-only and full-data scalers differ most.

## Reproduce

```
pip install -e .
pip install scikit-learn
python docs/case_study/leakage_demo.py
```

## Reference

Kapoor, S. and Narayanan, A. Leakage and the reproducibility crisis in
machine-learning-based science. Patterns, 4, 100804, 2023.
