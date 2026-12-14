"""FM v2: simulation-free flow matching over anchored 3D Gaussian cloud fields.

Existing stage2_3dgs/ and stage2_3dgs_fm/ trees are imported read-only.
"""
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
RUNS = PACKAGE / 'runs'
# Reuse the flow_matching / torchdiffeq copies already installed for FM v1 (read-only).
DEPENDENCIES = ROOT / 'stage2_3dgs_fm' / 'dependencies'
for p in (DEPENDENCIES, ROOT / 'src'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
