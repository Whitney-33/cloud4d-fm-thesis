# VIP-CT on the fixed Cloud4D dataset

The first run below is preserved at `runs/vipct_20261121T224138Z`. For the
subsequent ground-camera training corrections and the separately reported
validation-selected density cutoff, see [VIPCT_GROUND_V2.md](VIPCT_GROUND_V2.md).

This experiment uses the **official VIP-CT neural network**, retrained on the local
Cloud4D synthetic data and evaluated on the same 1,598 real samples as the existing
Cloud4D runs. It is a **local adaptation**, not a claim to reproduce the unpublished
VIP-CT configuration behind Cloud4D Table 1 exactly.

## Sources and provenance

- Official implementation: <https://github.com/ronenroi/VIPCT>, pinned to
  `0436315629d15f1a1e9c0955a4c1ac21cb9dd432` in `.cache/VIPCT`.
- Original paper: *Variable Imaging Projection Cloud Scattering Tomography*,
  <https://webee.technion.ac.il/people/yoav/publications/VIP_CT_complete.pdf>.
- Cloud4D paper: <https://arxiv.org/html/2511.19431v2>.
- Imported without editing upstream: `CTnet`, ResNet50-FPN image encoder,
  learned ROI sampling, coordinate/camera-center MLPs and `FixCTv4` decoder.
- The official pretrained weights use different observations/geometries. This run
  initializes the official network from scratch, as in its default training config.

## Frozen local protocol

| Item | Setting |
|---|---|
| Synthetic data | Existing Terragen and LES files; no new simulated dataset |
| Train/validation split | Existing `CloudDataset` every-tenth-image split: Terragen 900/100; LES 1370/153 |
| Cameras | Six; p1/p2/p3 left, then p1/p2/p3 right |
| Images | Original 640×480 RGB, no crop or resize; ImageNet mean/std, matching Cloud4D's normalization |
| Synthetic preprocessing | Existing EXR tonemapping, training augmentations and LWC conversion from `src/data.py` |
| LWC target | Direct regression in g/m³; convert predictions to kg/m³ before the existing scorer |
| Coordinates | Existing `.npy` calibration; voxel centers, meters converted to km for VIP-CT geometry MLPs |
| Projection | Pixel `u,v = K inv(cam2world) X`; no SHDOM axis swap or second screen-space conversion |
| Network | Official ResNet50-FPN with 512 channels per level; first conv changed from one to three input channels; six-camera decoder |
| Queries | 1,000 per training sample: 500 uniform-domain and 500 from positive training voxels; all uniform if cloud-free |
| Loss | Official default formula: `mean((prediction-target)^2) / (norm(target)+0.01)` |
| Optimizer | Adam, LR 5e-5, weight decay 1e-5, batch size 1; bfloat16 autocast, float32 projection and loss |
| Training cap | Terragen 20,000 updates, then LES 40,000 updates; fresh optimizer per phase |
| Selection | Synthetic validation only, every 1,000 updates; eight checks without improvement stop the phase after at least 5,000 updates |
| Seed | 3 |
| Real samples | Exact IDs frozen from `runs/stage2_lwp_20261117T023147Z/real_eval_strict/config.json` |
| Excluded period | `20230923_10` stays excluded; no new selection based on prediction quality |
| Radar | `(x,y)=(0,0)`; average columns `(99,99),(99,100),(100,99),(100,100)` |
| Height | Existing 25 m grid centers from 12.5 to 3987.5 m AGL and existing Cloudnet AGL profile |
| Postprocessing | Clamp individual predicted voxel LWC to nonnegative, then average four columns |
| Scoring | Existing `evaluate_real.score/summarize`, occupancy threshold 0 kg/m³ |

Validation queries use a fixed seed per validation sample: 1,000 uniform-domain
points plus 500 positive points when present. Model selection minimizes one half
the uniform-point MSE plus one half the positive-point MSE, pooled over validation
samples. Both uniform and positive-cloud MAE are also logged. This is an explicitly
chosen local validation rule; it is not claimed to be the Cloud4D authors' rule.
The best Terragen checkpoint initializes LES, and the best LES checkpoint is tested.

### Why this is an adaptation

VIP-CT originally regresses optical extinction from its own image data. Here the
scalar output is trained directly against the supplied LWC, without inventing an
effective droplet radius to convert extinction to LWC. RGB normalization, six
ground-camera calibration, target units and training schedule differ from the
official satellite configuration.

The official default uses a precomputed space-carving support mask stored with its
dataset. A corresponding six-ground-camera mask and baseline-specific training
recipe have not been identified in the public Cloud4D resources. This experiment
therefore uses **no cloud-support mask at inference**. Positive training voxels are
oversampled to keep a very sparse volume from providing almost exclusively clear-air
training queries. This changes the sampling distribution from the original masked
VIP-CT setup and can affect false positives, OCC F1 and cloud-height estimates.
It must be disclosed when reporting the baseline.

No real radar LWC, cloud-base/top label or observed occupancy enters model inference,
query selection, checkpoint selection, coordinate adjustment or threshold tuning.
All 640 radar-adjacent query points are predicted regardless of observations. VIP-CT
decodes each point independently, so querying these columns avoids reconstructing
the whole volume without changing the model architecture.

## Execution and output

```bash
source scripts/env.sh
python scripts/vipct_baseline.py check
bash scripts/train_vipct.sh
```

The launcher records its output directory in `logs/latest_vipct_run.txt`.
Each run contains the frozen protocol, source snapshot and hashes, train/validation
IDs, status, validation history, best checkpoints and log. After training, the same
process automatically evaluates all 1,598 test samples and writes:

- `real_eval_strict/metrics.json`: OCC, both all-valid-bin and positive-reference-bin
  LWC MAE, LWP, CBH, CTH, and the sample/bin counts.
- `real_eval_strict/comparison.md` and `.json`: side-by-side comparison with the
  original local Cloud4D run and the LWP-conserving run, checking identical test IDs,
  thresholds and valid reference bin counts.
- `real_eval_strict/radar_columns.npz` and `predictions.jsonl`: per-sample evidence.

The existing scorer reports cloud-height error only where prediction and reference
both provide a height. Its associated sample counts must accompany those errors.
An all-valid-bin LWC MAE must not be confused with the positive-reference-bin MAE.

The small `vipct_smoke_*` run tests code plumbing only; its weights and metrics are
not scientific results and are not used to initialize the formal experiment.

## Verification

The camera adapter checks optical-axis projection and compares random 3-D points
against an independent NumPy projection using the original meter-based files.
The verified maximum discrepancies were below 0.001 pixels. Radar corner-column
centers are checked against ±12.5 m, and all image/volume filenames are checked for
alignment. An actual official-network forward/backward test at full image resolution
produced finite gradients and outputs, with approximately 42 GB peak GPU memory.

The run is not a pretrained model evaluation: meaningful results require training
to finish. Completion is recorded by `training_complete.json`, then by the real
evaluation metrics; failures are recorded by a nonzero `exit_code.txt`.
