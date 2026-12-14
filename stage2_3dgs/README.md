# stage2_3dgs (reused modules)

Modules from the author's first 3D Gaussian Stage 2, kept here **only because FM-R imports them**. They are copied
unchanged from the version that produced the thesis results; the earlier models of this package are not included.

| File | Used by FM-R for |
|---|---|
| `models/field.py` (`OnlineGaussian`) | base class of `OnlineV2`: loads and freezes the Cloud4D Stage 1 (FM-R replaces its output head and evidence step) |
| `ops/anchors.py` | rule-based anchors from the Stage 1 maps |
| `ops/splat.py`, `losses/whole_field.py` | helpers imported by the modules above |
| `revision3/losses.py` | physics LWC loss applied to the rendered rollout state |
| `revision3/field.py` | relative-height features |
| `revision3/les_selection.py`, `scripts/les_metrics.py` | LES validation metrics and F1-floor operating point (model selection) |
| `scripts/data.py` | LES data loading, camera geometry, augmentation, scene sampling |
| `scripts/train.py`, `scripts/protocol.py` | RNG-state helpers |
| `paths.py`, `runs/reference/` | project paths, LES split plan, real-test sample ids, reference configuration |
