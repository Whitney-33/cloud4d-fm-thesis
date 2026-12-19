# VIP-CT density-floor sweep

One forward pass of the released VIP-CT checkpoint over the 1,598 strict real samples, scored at six density floors.
The main comparison uses **0.15 g/m³**.

Rule: in each of the four radar-adjacent columns, voxels with LWC ≤ floor are set to zero. The four columns are then
averaged. Occupancy, CBH and CTH use LWC > 0 on that average, as for every other model.

## Choice of the floor (LES validation only)

153 LES validation scenes, 153,000 uniform-domain query points. The floor with the highest pooled voxel F1 is used.

| Floor (g/m³) | Voxel F1 | Precision | Recall |
|---:|---:|---:|---:|
| 0.05 | 0.299 | 0.180 | 0.881 |
| 0.075 | 0.343 | 0.217 | 0.816 |
| 0.10 | 0.369 | 0.245 | 0.753 |
| **0.15** | **0.393** | 0.293 | 0.597 |
| 0.20 | 0.384 | 0.327 | 0.465 |

The first candidate grid (`results/vipct/noise_floor.json`) had no value between 0.1 and 0.2 and gave 0.2. The refined grid
was added after the real-test results at 0.2 had been computed. The choice itself uses LES data only.

## Real-test results

| Floor (g/m³) | LWC MAE (g/m³) | LWP MAE (kg/m²) | F1 | CBH MAE (m) | CTH MAE (m) | TP / FP / FN |
|---:|---:|---:|---:|---:|---:|---:|
| none | 0.0436 | 0.0743 | 0.622 | 1106.9 | 2581.2 | 721 / 877 / 0 |
| 0.05 | 0.0387 | 0.0712 | 0.706 | 474.6 | 824.3 | 661 / 490 / 60 |
| 0.075 | 0.0374 | 0.0769 | 0.731 | 395.8 | 758.0 | 573 / 274 / 148 |
| 0.10 | 0.0364 | 0.0800 | 0.700 | 382.3 | 714.7 | 482 / 175 / 239 |
| **0.15 (main)** | 0.0373 | 0.0832 | 0.541 | 422.8 | 707.6 | 295 / 75 / 426 |
| 0.20 | 0.0388 | 0.0821 | 0.374 | 426.4 | 650.9 | 173 / 30 / 548 |

LWC and LWP are author-style (README section 2). The other rows are a sensitivity analysis and were not used to choose the floor.

## Files

| File | Content |
|---|---|
| `four_columns.npz` | signed model output in the four radar columns (sample × column × height) |
| `vipct_<floor>/` | radar column, metrics and config for each floor; `vipct_raw` has no floor |
| `vipct_thresholds.csv` | all metrics and sample counts per floor |
| `vipct_main.csv` | all metrics for every model in the main comparison |
| `vipct_tables.md`, `vipct_tables.json` | the same comparison with paired bootstrap intervals (Chinese) |
| `les_validation.json` | LES validation scores of the candidate floors |
| `summary.json` | checksums, sample list and metrics |

## Reproduce

```bash
# rescore the released columns: no GPU, weights or data needed
python -m stage2_3dgs_fm_v2.scripts.vipct_real_sweep

# one new GPU pass (needs the weights, the real-world images, the test manifest and the official VIP-CT code)
python -m stage2_3dgs_fm_v2.scripts.vipct_real_sweep --infer

# repeat the LES choice of the floor (needs the weights and the LES data)
python -m stage2_3dgs_fm_v2.scripts.vipct_threshold_les
```

Output goes to `stage2_3dgs_fm_v2/runs/vipct_real_sweep/`. The rescoring checks that every column and metric equals the released one.
