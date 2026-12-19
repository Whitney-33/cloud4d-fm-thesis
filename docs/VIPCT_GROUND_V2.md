# VIP-CT ground-camera adaptation, v2

The task is the Cloud4D six-camera LWC reconstruction task.
Keep the fixed 1,598 real evaluation IDs, all six original cameras, the
published `.npy` calibration and the four radar-adjacent columns. The 239 profiles
selected by Cloud4D test error are descriptive only, not the main benchmark.

## Changes in this experiment

1. Use the official implementation's supported `L2` loss option. The first run
   used `mean(error²)/(norm(target)+0.01)`. With LWC in g/m³, a cloud-free target
   multiplies MSE by 100, whereas cloudy targets receive much smaller weights.
   This sample weighting is a plausible contributor to systematic underprediction;
   the new experiment tests it rather than assuming causality.
2. Clip the global gradient norm at 1. The first run had logged gradient norms up
   to about 84, and a small plumbing test produced a much larger empty-scene spike.
3. Normalize RGB using mean/std from **300 synthetic training scenes only**
   (100 Terragen and 200 LES, uniformly spaced through each training list; every
   eighth pixel). The original VIP-CT paper uses training-data normalization.
   The first adaptation used ImageNet statistics despite training the encoder from
   scratch. No real test images or observations fit these statistics.
4. Require at least 10,000 attempted updates before early stopping, with patience
   of 12 validation checks. Keep the 20,000 Terragen / 40,000 LES caps, six-camera
   official network, 1,000 training queries, optimizer LR 5e-5 and weight decay 1e-5.
   The first adaptation's half-uniform/half-positive training query distribution
   remains fixed, so this is still a documented local adaptation.
5. After choosing the best LES checkpoint, select an optional LWC noise floor on
   the synthetic LES validation split. The predefined candidates in g/m³ are
   `[0, .0001, .0005, .001, .002, .005, .01, .02, .05, .1, .2]`. Maximize pooled
   voxel F1 on the fixed **uniform-domain** validation queries, breaking ties toward
   the smaller floor. Positive-oversampled queries do not fit this cutoff.
   Values at or below the chosen floor become zero **before** the four-column
   average. This is explicit model postprocessing, not a change in observation
   filtering or a cutoff fitted to real test errors.

   **Update (2026-12-19):** this grid selected 0.2 and has no value between 0.1 and 0.2. After the real evaluation at
   0.2, a refined grid `[.05, .075, .1, .15, .2]` was scored on the same LES queries with the same rule. It selects
   **0.15 g/m³** (voxel F1 0.393, against 0.384 at 0.2), which is now the main setting. All six real-data
   results, including no floor, are in `results/vipct_sweep/`.

The real evaluation writes both `real_eval_strict_raw` (nonnegative regression,
same zero occupancy threshold as v1) and `real_eval_strict` (validation-selected
density floor). It uses one forward pass and saves both sets of predictions. The
comparison includes v1, v2 raw, v2 filtered and both existing Cloud4D versions.
Thus any benefit of the new training can be distinguished from postprocessing.
The calibration checkpoint hash is checked before evaluating the real data.

## Space-carving audit: unresolved limitation

The [VIP-CT paper](https://webee.technion.ac.il/people/yoav/publications/VIP_CT_complete.pdf),
Figure 3 and Section 4.3, uses a liberal image-derived space-carving mask during
training and inference. The first adaptation omitted this. No matching six-ground-
camera support mask was found in the public Cloud4D release.

We tested a simple image-only ground-sky rule: dilated red/blue ratio, requiring
agreement among visible views, with parameters fitted only on synthetic training
scenes. Its selected rule retained every clear-space query in the LES validation
set (false-positive rate **100%**). Terragen cloud recall was about 93.65%, while
clear-space false-positive rate was about 85.33%. This is not a useful general
cloud-support estimator, so **the rule is not enabled in v2**.

The diagnostic and all candidates are retained in
`runs/vipct_ground_v2_calibration/calibration.json`; only its training-image
statistics are exported to `image_statistics.json` for the actual run.
The noise floor above is **not** space carving and should not be described as
restoring the original paper's support-mask pipeline. A reliable image segmentation
and support estimator remains a separate task. Do not use radar cloud labels or
ground-truth volumes as inference masks.

## Reporting and use of the 1,598 samples

Use all 1,598 for the main comparison, preserving the sample list and reference
quality-control rules. Fit parameters and select weights on synthetic training /
validation data. Report all five Table 1 quantities, both LWC reductions, detection
counts and valid cloud-height counts. Differences in height counts matter.

These real data have already been inspected repeatedly, so comparisons are
development-benchmark results, not evidence from a newly blinded final test set.
For a final generalization claim, an additional untouched period would strengthen
the evidence. No new split or real-data exclusion is introduced in this experiment.

## Commands and artifacts

```bash
source scripts/env.sh
bash scripts/train_vipct_ground_v2.sh
```

The launcher stores the directory in `logs/latest_vipct_v2_run.txt`. Each run
includes a source snapshot, frozen protocol, data split IDs, validation history,
checkpoints, `noise_floor.json`, raw/filtered real metrics, and an exit code.
The original run and its results remain in `runs/vipct_20261121T224138Z`.

Neither the new raw results nor the filtered results are claimed to be an exact
reproduction of Cloud4D Table 1's unpublished VIP-CT baseline configuration.
