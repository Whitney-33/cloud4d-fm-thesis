# FM v2 协议：标准 Flow Matching + 3D 高斯场 vs 单步 3D 高斯

本文件在任何 v2 训练开始前固定。`stage2_3dgs/` 与 `stage2_3dgs_fm/` 只读复用。
训练、调参、早停、选模与阈值标定只使用 LES（`LES_val`、`LES_val_shifted`）。
`real_eval_strict`（1,598 样本）只在最终锁定后评测一次。

## 1. 研究问题

在完全相同的骨干、数据、增强与训练步数下，标准 simulation-free Flow Matching
（速度回归到离线拟合的高斯参数目标）是否优于单步 3D 高斯回归。

## 2. 四组对照（共享同一骨干，只改输出头/目标）

| 组 | 输出头 / 目标 | 作用 |
|---|---|---|
| G-phys | 单步预测高斯参数，物理 LWC L1 等损失（revision3 式） | 纯 3D 高斯基线 |
| G-param | 单步回归离线目标 Θ₁* + 相同物理约束 | 排除“提升来自 Θ₁* 监督” |
| FM | 速度匹配 ‖v(z_t,t;c) − (z₁* − z₀)‖²，ODE 推理 | 主方法 |
| FM S=1 | 同一 FM 权重，单步积分 | 内置消融：流本身的贡献 |

基线增加与 FM 速度网络等量的参数。历史 revision3 / cand_03 仅作参考列。

## 3. 预登记假设

- H1 结构保真：强云柱峰值、云厚比、垂直梯度优于 G-param 与 G-phys。
- H2 概率预测：N 样本 CRPS、spread-skill、80% 区间覆盖（LES 与 Cloudnet）。
- H3 点预测不劣：逐体素样本中位数的 LWC MAE ≤ G-phys。
- H4 推理时物理引导：Stage 1 LWP 守恒与视觉外壳约束，无需重训，降低 LWP MAE 与误报柱。
- H5 效率：S = 1/2/4/8 质量-耗时曲线。

## 4. 阶段与熔断

1. 阶段 1：20 个 LES 训练场景离线拟合 Θ₁*（见第 5 节）。未达标立即停止，不做全量拟合。
2. 阶段 2：四组各 50 步冒烟（显存、NaN、各项梯度）。
3. 阶段 3：5,000 步，四组各 2 个种子，每 1,000 步在 `LES_val` 与 `LES_val_shifted` 评估。
   revision3 与 cand_03 的 5,000 步权重在 `LES_val_shifted` 上重放作为同阶段参考。
   熔断：FM 在 `LES_val_shifted` 上未在 H1 或 H2 显著优于 G-param，且 H3 劣于 G-phys，则停止并报告负结果。
4. 阶段 4：仅 FM 与 G-phys 等步数长训，按 `LES_val_shifted` 锁定唯一权重与阈值，
   `real_eval_strict` 只评测一次，按观测日配对 bootstrap 报告差值及置信区间。

## 5. 阶段 1：离线目标拟合测试

- 槽位：编码器输出的 100 m 单元（50×50×40 格），中心 4c+2 体素；
  状态 11 维，解码与 FM v1 完全一致（偏移 tanh ±1.6 体素、σ 1–2.6 体素、
  softplus 幅值、门控、旋转向量）。目标存于完整格点，不依赖锚点集合。
- 场景：仅 `train_ids`，固定种子分层抽取 20 个有云场景（ARM/Cabauw/RICO 按比例），
  至少 5 个含强云柱（2×2 平均柱峰值 > 1 g/m³）。
- 拟合：只优化含真值云的单元（主设置）；全体积 L1 + 柱峰值 + LWP + 原始值越界惩罚
  + 弱先验回拉；结束后幅值低于阈值的槽位门控置 0。
- 评估（截断阈值 0 / 0.0025 / 0.005 / 0.01 g/m³，全场景 2×2 柱汇总）：
  - T1 解码器上限：全部槽位。
  - T2 Stage 1 锚点可达：干净图像上冻结 Stage 1 的锚点单元内的槽位；并在该集合上重拟合。
  - T2-aug：4 次光度增强下锚点单元重合度与真值云覆盖率。
  - T0：Stage 1 先验（均匀分布 LWP）体素场；revision3 锁定模型在同 20 场景上的预测。
- 消融：主设置（含旋转）；去旋转；拟合支撑外扩 1 个单元。
- 判定：T1 云内 2×2 柱 LWC MAE ≤ 0.035 g/m³ 且强云峰值还原（预测均值/真值均值）≥ 0.85 为通过；
  T1 通过而 T2 明显不达标判为锚点问题；T1 不通过判为解码器问题。任一失败即停止并出诊断。

## 6. 最终目标（2026-12-07 用户确认）

真实测试集 `real_eval_strict`（1,598 样本、6,824 个观测有云高度格）上，三组（FM、G-phys、G-param）
下表 5 项指标都必须优于 Cloud4D LWP 守恒版（`MAIN_COMPARISON.json`，
`runs/stage2_lwp_20261117T023147Z/real_eval_strict`），预期排序 FM > G-phys / G-param > 守恒版。

| 指标 | 守恒版（需超过） | revision3（参考） | revision3 是否已超过 |
|---|---:|---:|---|
| 有云高度 LWC MAE（g/m³） | 0.22962 | 0.22456 | 是（用户目标 < 0.21） |
| 柱占据 F1 | 0.62174 | 0.66253 | 是 |
| LWP MAE（kg/m²） | 0.030252 | 0.031698 | 否 |
| CBH MAE（m） | 322.4 | 253.2 | 是 |
| CTH MAE（m） | 312.4 | 335.7 | 否 |

- 全体素 LWC MAE 与强云柱峰值 MAE 不作为达标要求（2026-12-07 用户确认）。
- 各组的推理后处理（LWP 守恒、截断阈值、gate 阈值、垂直压缩等）对三组一视同仁，
  且只依据 `LES_val` / `LES_val_shifted` 选定；不得依据真实测试结果调整。
- 阶段 4 扩展为三组等步数长训（上限 30,000 步，每 1,000 步验证，早停规则相同）。
- 报告每项指标相对守恒版及 FM 相对 G-phys / G-param 的观测日配对 bootstrap 置信区间。
- FM 组自 2026-12-07 起为 `fmpc`（速度网络显式输入 Stage 1 先验状态，源噪声 0.3，
  验证用确定性推理）；原 `fm`（源噪声 1.0、无先验输入）的第 1,000 / 1,500 步权重保留为消融。

### 6.x FM-R (added 2026-12-07, before any FM-R result)
Observation (LES_val only): fmpc / fmpc_pa switch on 11k -> 83k / 97k Gaussians between steps 1000 and 5000
(target ~15k), precision 0.40, while the training state loss keeps falling. Gate diagnostic:
`scripts/diag_fm_gate.py` (inference only, LES_val clean).
FM-R (`configs/fmr_pa.json`, arm fmpc) supervises the multi-step sampler with LES:
FM velocity MSE on z1* (kept, w_state 1) + G-phys physics (w 1.0) + gate focal (w 1.0) on the final state of a
4-step Euler rollout from z_prior + 0.3 N(0,1) (gradients through all 4 steps). Everything else equals gphys_pa
(seed, LR, accumulation, physics coefficients, locked proposal head sha256 dd01f5..., tau 0.2, 5,000 updates).
Validation = one seeded 0.3-noise sample (matches training). Planned ablation: same without the FM loss (w_state 0).

### 6.y Long runs and the cutoff rule (added 2026-12-08, before any long-run update)
Note: written after the 5,000-update LES results of all arms were seen (LES only; `real_eval_strict` untouched).
- Order: FM-R (`fmr_pa`) and G-phys (`gphys_pa`, single-step: same revision3-style sparse transformer backbone
  predicting the Gaussian state in one pass) first, in parallel; G-param later under the same rule.
- Each long run continues its own 5,000-update screen (`resume.pt`: same deterministic visit order, constant LR,
  optimizer/RNG state) to at most 30,000 updates; LES_val / LES_val_shifted validation every 1,000 updates.
- Cutoff (operating point) per checkpoint, identical for every arm (`scripts/train.py:operating_point`):
  among LWC cutoffs with F1 >= conserved-baseline LES F1 (0.655), keep those within 0.001 g/m3 of the lowest
  column MAE, pick the highest F1 (ties: smaller cutoff). Reason: with cutoff 0 FM-R keeps faint (<0.0025 g/m3)
  residual LWC in clear columns; the old rule (pure min column MAE) chose cutoff 0 on a 1e-4 MAE difference.
  Under the new rule gphys_pa's 5,000 choice is unchanged (cutoff 0).
- Checkpoint score = column MAE at the LES_val_shifted operating point. Best = lowest score; early stop when
  5,000 updates pass without a new best (`long_selection.json`). The locked model = best checkpoint + its cutoff.
- LWP partial-conservation post-processing is chosen afterwards on LES for the locked checkpoints, same for all arms.

### 6.z Final lock and the single real evaluation (added 2026-12-09, before either long run finished; `real_eval_strict` untouched)
- Trigger: a long run is finished when its training process has exited and `long_selection.json` says stop
  (or the last validation is 30,000). A run that exits otherwise is a failure: nothing is locked, report instead.
- Locked checkpoint = `long_selection.json` best step (no other choice is made).
- Post-processing, chosen on LES only, one inference pass per scene on `LES_val_shifted` (and `LES_val` for the report),
  FM with the validation sampler (seeded 0.3-noise sample, 4 Euler steps, hard gate 0.5):
  variants = none, and partial LWP conservation {both, down} x alpha {0.25, 0.5, 0.75, 1.0}
  (`scripts/postproc_eval.py:conserve`, only in columns with Stage 1 LWP > 1e-4; applied before the cutoff).
  For each variant its cutoff is the 6.y operating point on the `LES_val_shifted` grid.
  Variant rule (identical for every arm): keep variants whose operating-point column MAE is within 0.001 g/m3
  of the lowest; among them take the lowest `LES_val_shifted` LWP MAE (ties: none, then smaller alpha, then both).
  The `none` variant must reproduce the training-time validation of the locked step (column MAE within 2e-4; was 1e-4, see amendment below).
- Lock file `runs/final/<name>/locked.json`: weight path + sha256, step, variant, alpha, cutoff (kg/m3), LES rows.
- Real evaluation: unchanged `src/evaluate_real.py` (sha256 checked against the strict reference), strict QC,
  `--occ-threshold-kg-m3 0`, the locked cutoff applied inside the exported volume (as revision3 does);
  FM sample seed = crc32(sample_id). Each locked arm is evaluated exactly once into `runs/final/<name>/real_eval_strict`.
- Report: the 5 target metrics vs the conserved model (and revision3 as reference) with observation-day paired
  percentile bootstrap (10,000 replicates, seed 6419) of every pairwise difference, including FM-R vs G-phys.

### 6.z.1 G-param long run (added 2026-12-10, before any G-param long-run update; `real_eval_strict` untouched)
- Purpose: control for the offline Gaussian-parameter supervision (z1*) that FM-R has and G-phys lacks.
- `gparam_pa` continues its own 5,000-update screen (`resume.pt`) with its pre-registered config, unchanged
  (single step; w_state 1.0 masked MSE to z1*; physics w 0.2; no gate focal; same backbone, seed, LR,
  accumulation, locked proposal head sha256 dd01f5..., tau 0.2), alone on the GPU, to at most 30,000 updates.
- Selection, early stop, cutoff and post-processing: exactly 6.y and 6.z (`scripts/final_one.sh gparam_pa`:
  lock on LES -> smoke test on non-strict 20230705_100215 -> one `real_eval_strict` -> `real_compare`).
- Known confound, stated in advance: its loss differs from FM-R not only by the flow (physics weight 0.2 vs 1.0,
  no gate focal). FM-R vs G-param therefore tests "flow + heavier physics/gate" against "Θ₁* regression alone".

### 6.z.2 G-param-R: matched no-flow ablation of FM-R (added 2026-12-10, replaces 6.z.1; `real_eval_strict` untouched by it)
- User decision (2026-12-10): G-param must be the ablation of FM-R that removes only the flow-matching framework.
  The 6.z.1 run (`gparam_pa`, pre-registered light-physics config) was stopped at ~update 5,603 before its first
  long-run validation; it is not locked or evaluated.
- `gparam_r` (`configs/gparam_r.json`) = `fmr_pa` with the flow removed: the single-step head (same backbone,
  Stage 1 prior input, locked proposal head sha256 dd01f5..., tau 0.2, seed 6419, LR 3e-5, accumulation 4)
  predicts the slot state in one pass. Objective = the three FM-R terms with the same weights:
  w_state 1.0 masked MSE to z1* (state regression in place of velocity regression; same masking: geometry on
  target-active slots, gate +-1 on every reachable slot), physics w 1.0 (same coefficients), gate focal w 1.0.
  Code: `models/losses.py` adds the gate focal term to the gparam branch only when w_gate > 0
  (`gparam_pa` has w_gate 0, `gphys_pa` / `fmr_pa` untouched).
- Schedule identical to the other arms: 50-update pilot, 5,000-update screen, long run to <= 30,000 with the
  6.y selection / early stop; then 6.z lock (LES only), smoke test, one `real_eval_strict`, `real_compare`.
- Primary contrast for the flow: FM-R vs G-param-R (observation-day paired bootstrap).

### 6.z.3 Final model rule and the thesis ablations (added 2026-12-11, before `gparam_r` finished training; no `gparam_r` real result exists)
- **Final model (user decision 2026-12-10/11).**
  - The thesis model is the v2 arm with the lowest 6.y score: LES_val_shifted column MAE at the operating point of its `long_selection.json` best.
  - Candidates: FM-R (`fmr_pa`, 0.13683), G-phys (`gphys_pa`, 0.13611), G-param-R (`gparam_r`, at the end of its run).
  - If two scores differ by < 0.001 (CUT_TOL), the cheaper inference wins (single-step before multi-step).
  - The rule uses LES only. The real results of the arms are reported, not used to choose.
- **Ablations (user decision 2026-12-11: 3-4 key groups, not a full leave-one-out).**
  - Each new arm follows the 6.y/6.z schedule: same seed 6419, LR 3e-5, accumulation 4, 50-update pilot, 5,000-update screen, long run <= 30,000 with patience 5,000, LES-only lock, one `real_eval_strict`.
  - Ablation results never change the final model.
  - A1 Gaussian field -> voxel field: `gvox_pa` vs `gphys_pa` (new; design below). Run in the G-phys setting because a voxel field has no Gaussian-parameter labels (z1*), so both sides see only the LES physics targets.
  - A2 learned proposal head removed: the final model's config with `proposal: null` (rule anchors only). New; launched after the final model is fixed.
  - A3 Gaussian-parameter supervision removed: `gphys_pa` (exists).
    - It differs from `gparam_r` only by `arm`.
    - If the final model is FM-R, it also removes the flow; this confound is stated, no extra arm.
  - A4 flow matching: FM-R vs G-param-R (exists, 6.z.2).
- **A1 design, `gvox_pa` = `gphys_pa` with only the output representation changed.**
  - Unchanged: backbone, P1, Stage 1 prior input (`prior_input` on the same 88-d prior state), proposal head, two refine window blocks, MLP head shape, physics loss, gate focal on the same 50 m slot labels, hard gate 0.5.
  - Gaussian (cs2): each 50 m slot predicts 11 state channels and is splatted as a rotated Gaussian.
    - Centre ±0.4 slot, sigma 12.5-65 m, so it can extend into neighbouring slots.
  - Voxel: each 50 m slot predicts 8 sub-voxel values plus 1 gate logit (72 outputs per 100 m cell instead of 88).
    - Each value is written into its own 25 m voxel: piecewise-constant, no overlap.
    - Value = softplus(zn * std6 + mean6) / 1000 kg/m3 × sigmoid(gate), where std6 and mean6 are the Gaussian log-amplitude normalisation.
    - At initialisation a voxel value equals a Gaussian peak amplitude.
  - Physics sparse term: mean |gated value| per primitive (per voxel here, per kernel for Gaussians).
  - Training starts after `gparam_r`'s chain has exited (GPU otherwise shared); the 50-update pilot may run earlier.

### 6.z.4 Supplementary height metrics with a cloud-LWC threshold (added 2026-12-11, before the `gparam_r` and `gvox_pa` real evaluations)
- **Why.**
  - The pre-registered CBH/CTH use "lowest / highest predicted voxel with LWC > 0". The paper does not define its height metric and the official code has no evaluator.
  - A post-hoc sensitivity check on the already-evaluated models (2026-12-11) showed that the conserved baseline's CBH is dominated by a sub-0.001 g/m3 tail below the cloud: 322 m at > 0 vs 246 m at > 0.001.
  - So most of the CBH advantage over it depends on that definition.
- **Supplementary definition (user decision 2026-12-11).**
  - A height bin is cloudy if LWC >= 0.01 g/m3. This is the order of the LWC thresholds commonly used for cloud boundaries in in-situ observations. It is about 1% of a cumulus peak and below 14% of the positive Cloudnet bins.
  - The same threshold is applied to the observation (Cloudnet profile on its own bins) and to the prediction (25 m model column).
  - CBH / CTH = lowest / highest cloudy bin centre. A sample is scored when both have a cloudy bin.
  - It was chosen by this physical criterion, not by which model wins; at this threshold the v2 arms lose most of their CBH margin over the conserved baseline.
- **Reporting.**
  - The 5 pre-registered metrics (threshold 0) stay the primary result and the 6.z.3 selection rule is unchanged.
  - `real_compare` adds "CBH / CTH (>= 0.01 g/m3, symmetric)" with the same observation-day paired bootstrap.
  - The 0 / 0.001 / 0.01 / 0.03 sensitivity is reported for all models.

### 6.z.5 Final model FM-R and its ablations (added 2026-12-11, user decision; before any A2/A3/A4 training)

- **Final model: FM-R** (`fmr_pa`, locked step 13000, variant none, cutoff 0). This replaces the LES-score rule of 6.z.3 by user decision.
- **Main table metrics:**
  - LWC and LWP use the author definitions (inferred from the paper's Table 1 / footnote 3): LWC = MAE over all valid bins of the samples where both radar and model are cloudy (TP); LWP = MAE over predicted-cloudy samples.
  - F1, CBH and CTH as in 6.z (threshold LWC > 0).
  - The 0.01 g/m³ symmetric heights of 6.z.4 stay supplementary.
- **Readout:** every model is scored with the 6.z grid readout (25 m render, 2×2 central columns, interpolation to the Cloudnet gates).
  - Exploratory continuous readouts of FM-R on `real_eval_strict` are recorded in `runs/final/fmr_pa/continuous_compare.md` (point) and `runs/final/fmr_pa/native_compare.md` (Cloudnet-gate point query / gate volume mean).
  - They changed every metric by at most a few metres or a few percent in both directions and none met the rule "at least one significantly better, none significantly worse", so they are not adopted.
  - FM-R's advantages over Cloud4D hold under all three readouts (robustness note for the appendix).
- **Ablations of FM-R.** Each removes one module from `fmr_pa` with everything else identical: same seed, schedule (pilot → screen → long, 6.y early stopping), LES-only lock (6.z), smoke test, one real evaluation, and day-paired comparison against FM-R.
  - **A1** flow matching removed: `gparam_r` (exists, 6.z.2).
  - **A2** 3D Gaussian representation removed: `fmr_vox`.
    - Each 50 m slot is 8 piecewise-constant 25 m voxel values + gate (9 channels, 72 per cell) instead of an 11-dim Gaussian; the flow runs in this voxel state.
    - z_prior has the same Stage 1 information as the Gaussian prior: every sub-voxel = the slot's mean prior LWC, floor 1e-3 g/m³; gate ±1.
    - z1* = the slot's LES voxels (floor 1e-3 g/m³; 3.8% of positive LES voxels and 0.007% of the LWC mass lie below it) + gate ±1 from any LES voxel > 0.
    - Values share the Gaussian amplitude normalization.
    - Code: `models/field.py` (decoder `voxel`), `models/losses.py` (`voxel_target`).
    - The Gaussian FM-R path is unchanged: the loss and head gradients match the pre-edit code within run-to-run GPU nondeterminism.
  - **A3** learned proposal head removed: `fmr_noprop` (rule anchors only).
  - **A4** rollout supervision removed: `fmr_noroll` (defined 2026-12-18, user decision to run; before any A4 training,
    after the real results of FM-R, A1, A2 and A3 were known).
    - FM-R's terminal objective (physics w 1.0 + gate focal w 1.0) is kept with the same weights on every sample, but it is
      applied to the one-step endpoint estimate z_t + (1-t) v of the flow-loss forward, not to the 4-step rollout state.
      `t_phys` is unused. Inference stays the 4-step Euler sample from z_prior + 0.3 N(0,1).
    - This differs from the earlier `fmpc_pa` screen, which also had physics w 0.2, t > 0.7 only, and no gate focal.
    - Code: `models/losses.py` (cfg `endpoint` = `one_step`). Checked on two LES train scenes: FM-R loss unchanged within GPU
      nondeterminism (relative 6e-5), A4 flow-loss terms equal to FM-R's.
  - Order: A2 first, the rest only after the user says to start.
- The G-phys-based `gvox_pa` was stopped at update ~7125 (weights to 7000) and is not reported.
- Ablation results never change the final model.
- Amendment 2026-12-13 (reproduction tolerance, user decision): the A2 `fmr_vox` lock (best step 28000) failed the
  reproduction check with clean 1.05e-4 / shifted 5.2e-5 (tolerance 1e-4). Earlier locks: gphys_pa 3.8e-5/2.3e-5,
  fmr_pa 2.5e-5/6.3e-5, gparam_r 4.5e-5/3.6e-5. The gap (0.07 % of the score) matches the measured run-to-run GPU
  nondeterminism (~5e-4 relative on losses); a wrong weight/config/pipeline gives errors of order 1e-2. The tolerance
  is raised to 2e-4 for every arm (all earlier locks pass it unchanged); the lock was rerun once with no other change.
  The locked step is fixed by the training-time LES record and is not affected.
