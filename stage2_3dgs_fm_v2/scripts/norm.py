"""Per-channel normalization of active target slots from the train split of the z1* cache."""
import json
import sys

import numpy as np

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs.paths import REFERENCE

TARGETS = RUNS / 'targets_cs2'

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else TARGETS / 'norm.json'
    ids = json.loads((REFERENCE / 'les_plan.json').read_text())['train_ids']
    s = s2 = n = 0
    used = 0
    for sid in ids:
        p = TARGETS / f'{sid}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        x = d['state'][d['active']].astype(np.float64)
        s, s2, n, used = s + x.sum(0), s2 + (x ** 2).sum(0), n + len(x), used + 1
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    std = np.maximum(std, 1e-3)
    json.dump(dict(mean=mean.tolist(), std=std.tolist(), slots=int(n), scenes=used, total_train=len(ids)),
              open(out, 'w'), indent=2)
    print(json.dumps(dict(mean=np.round(mean, 3).tolist(), std=np.round(std, 3).tolist(), slots=int(n), scenes=used)))
