from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
RUNS = PACKAGE/'runs'
REFERENCE = RUNS/'reference'
LES = ROOT/'data/synthetic/large_eddy_simulations'
BASELINE = ROOT/'runs/stage2_lwp_20261117T023147Z'
S1 = ROOT/'runs/full_20261106T182824Z/stage1_les/stage1_model_40000.pth'
S2 = BASELINE/'stage2_les/stage2_model_30000.pth'
SEED = 6419
if str(ROOT/'src') not in sys.path:
    sys.path.insert(0,str(ROOT/'src'))
