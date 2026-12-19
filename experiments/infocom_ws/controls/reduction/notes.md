# Notes: the two controls of the learned suppressor

Formed by `scripts/ws_controls.py reduce` behind the frozen record `experiments/infocom_ws/controls/controls.json` with the seal `ba46ec328f82e7a1`, which stands behind the seal `89e612844232472d` of the addendum and `bbea9c4d8c3cad00` of protocol W version 1. Every record carries the label `control` and grades nothing. Neither control is an arm or a row of F15.

## The control of a mover: the released checkpoint on a synthetic target

Verdict: **holds**. With the stage on the detector of the pin evaluates path lengths of 57.3 to 72.0 m.

| Member | Strongest cell behind the network | Reported, svd_neural_mti | Reported, svd |
|---|---|---|---|
| inside_the_band | 63.4 to 63.4 m | 2 of 2 (2 above_the_threshold) | 2 of 2 |
| outside_the_band | 26.8 to 28.1 m | 0 of 2 (2 outside_the_evaluated_band) | 2 of 2 |
| no_mover | 20.7 to 119.5 m | 0 of 2 (2 outside_the_evaluated_band) | 0 of 2 |


## The matched detector: one detector on the map before the network and on the map behind it

The CFAR of the shipped detection file with no window along range: guard [10, 0] and training [12, 0] bins along Doppler and range, 24 training cells, every cell of the cropped map evaluated. A threshold is the score of the validation negative that the rule of 5 in 128 names; nothing was thresholded on a held-out entry. The primary region is `whole`.

### validation (the thresholds were formed here: the alerts are theirs by construction)

| Region | Condition | Threshold before, dB | Threshold behind, dB | Before the network | Behind the network | Detected share, behind minus before | Claimed | Alert share, behind minus before | Claimed |
|---|---|---|---|---|---|---|---|---|---|
| whole | as_estimated | 8.37 | 5.05 | 128 of 128, 5 of 128 alerts | 123 of 128, 5 of 128 alerts | -0.039 [-0.094, +0.000] | none | +0.000 [-0.039, +0.039] | none |
| whole | rx_drift | 20.25 | 17.30 | 17 of 128, 5 of 128 alerts | 27 of 128, 5 of 128 alerts | +0.078 [-0.023, +0.180] | none | +0.000 [-0.047, +0.047] | none |
| outside_the_notch | as_estimated | 8.37 | 3.81 | 104 of 128, 5 of 128 alerts | 93 of 128, 5 of 128 alerts | -0.086 [-0.156, -0.023] | difference | +0.000 [-0.047, +0.047] | none |
| outside_the_notch | rx_drift | 7.83 | 13.85 | 83 of 128, 5 of 128 alerts | 33 of 128, 5 of 128 alerts | -0.391 [-0.500, -0.289] | difference | +0.000 [-0.055, +0.055] | none |

The area under the curve of the ratio, with no threshold:

| Region | Condition | Before the network | Behind the network | Behind minus before | Claimed |
|---|---|---|---|---|---|
| whole | as_estimated | 1.000 [1.000, 1.000] | 0.980 [0.949, 0.999] | -0.020 [-0.051, -0.001] | difference |
| whole | rx_drift | 0.780 [0.718, 0.837] | 0.633 [0.579, 0.691] | -0.148 [-0.229, -0.058] | difference |
| outside_the_notch | as_estimated | 0.938 [0.902, 0.970] | 0.843 [0.776, 0.906] | -0.096 [-0.160, -0.039] | difference |
| outside_the_notch | rx_drift | 0.883 [0.834, 0.926] | 0.638 [0.581, 0.699] | -0.245 [-0.303, -0.186] | difference |

### held_out (behind the freeze)

| Region | Condition | Threshold before, dB | Threshold behind, dB | Before the network | Behind the network | Detected share, behind minus before | Claimed | Alert share, behind minus before | Claimed |
|---|---|---|---|---|---|---|---|---|---|
| whole | as_estimated | 8.37 | 5.05 | 64 of 64, 4 of 64 alerts | 57 of 64, 2 of 64 alerts | -0.109 [-0.219, -0.031] | difference | -0.031 [-0.109, +0.047] | none |
| whole | rx_drift | 20.25 | 17.30 | 12 of 64, 1 of 64 alerts | 13 of 64, 3 of 64 alerts | +0.016 [-0.141, +0.156] | none | +0.031 [-0.031, +0.094] | none |
| outside_the_notch | as_estimated | 8.37 | 3.81 | 54 of 64, 4 of 64 alerts | 47 of 64, 6 of 64 alerts | -0.109 [-0.234, +0.000] | none | +0.031 [-0.078, +0.141] | none |
| outside_the_notch | rx_drift | 7.83 | 13.85 | 47 of 64, 3 of 64 alerts | 19 of 64, 4 of 64 alerts | -0.438 [-0.578, -0.297] | difference | +0.016 [-0.062, +0.094] | none |

The area under the curve of the ratio, with no threshold:

| Region | Condition | Before the network | Behind the network | Behind minus before | Claimed |
|---|---|---|---|---|---|
| whole | as_estimated | 1.000 [1.000, 1.000] | 0.975 [0.952, 0.994] | -0.025 [-0.048, -0.006] | difference |
| whole | rx_drift | 0.861 [0.790, 0.922] | 0.619 [0.550, 0.690] | -0.242 [-0.317, -0.163] | difference |
| outside_the_notch | as_estimated | 0.920 [0.863, 0.972] | 0.835 [0.762, 0.911] | -0.085 [-0.151, -0.021] | difference |
| outside_the_notch | rx_drift | 0.901 [0.837, 0.956] | 0.612 [0.531, 0.696] | -0.289 [-0.367, -0.214] | difference |

## What this does not say

- anything about the released chain: the matched detector is not the detector of the release, and the rows of F15 stand as the addendum froze them
- that the network is better or worse than the chain without it in general: one detector, one room, and walkers of whom most move within the first Doppler cell, slower than the speeds that the release names for its training
- anything about another detector: a window along range, another estimator or another region may rank the two maps otherwise
- anything about the path that the checkpoint was trained on, which the release says its results describe
