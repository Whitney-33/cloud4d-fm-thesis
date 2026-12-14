# stage2_3dgs_fm (reused modules)

Modules from the author's first flow-matching experiment, kept here **only because FM-R imports them**, unchanged.

| File | Used by FM-R for |
|---|---|
| `ops/splat.py` | Triton kernel that renders rotated 3D Gaussians to the 25 m grid (also used to fit the offline targets z1*) |
| `scripts/metrics.py` | LES metric wrapper used in validation and locking |

The `flow_matching` / `torchdiffeq` packages that this experiment vendored are installed with pip instead
(see the top-level README).
