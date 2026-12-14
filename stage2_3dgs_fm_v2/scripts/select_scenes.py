"""Fixed-seed stratified choice of 20 cloudy LES *training* scenes for the Stage 1 fit test."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs.paths import LES, REFERENCE
from data import CloudDataset
from evaluate_real import GRID, RANGES
from stage2_3dgs_fm_v2.targets.metrics import columns

SEED = 20261206
QUOTA = dict(arm=9, cabauw=6, rico=5)
MIN_STRONG_SCENES = 5


class Volumes(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds.files)

    def __getitem__(self, i):
        v = self.ds._load_volume(i) * 1000.
        col = columns(v)
        peak = col.amax(-1)
        return dict(sid=Path(self.ds.files[i]).stem, cloud_frac=float((v > 0).float().mean()),
                    max_col_peak=float(peak.max()), strong_cols=int((peak > 1.).sum()),
                    lwc_max=float(v.max()))


def scan(out):
    if out.exists():
        return json.loads(out.read_text())
    ds = CloudDataset(GRID, (25,) * 3, LES / 'volumes', LES, split='train', augmentations=False,
                      exr_images=True, grid_ranges=RANGES)
    plan = json.loads((REFERENCE / 'les_plan.json').read_text())
    if [Path(f).stem for f in ds.files] != plan['train_ids']:
        raise RuntimeError('Train scene list differs from the frozen LES plan')
    rows = []
    for batch in DataLoader(Volumes(ds), batch_size=None, num_workers=8):
        rows.append(batch)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))
    return rows


def choose(rows):
    rng = np.random.default_rng(SEED)
    cloudy = [r for r in rows if r['cloud_frac'] > 0]
    picked = []
    for site, n in QUOTA.items():
        pool = [r for r in cloudy if r['sid'].startswith(site)]
        strong = [r for r in pool if r['strong_cols'] > 0]
        weak = [r for r in pool if r['strong_cols'] == 0]
        # Strong-cloud scenes in proportion to the site's share of the strong quota (at least 1 if any).
        k = min(len(strong), max(1 if strong else 0, round(MIN_STRONG_SCENES * n / 20 + .5)))
        sel = list(rng.choice(len(strong), k, replace=False)) if k else []
        chosen = [strong[i] for i in sel]
        rest = [r for r in pool if r not in chosen]
        chosen += [rest[i] for i in rng.choice(len(rest), n - k, replace=False)]
        picked += chosen
    if sum(r['strong_cols'] > 0 for r in picked) < MIN_STRONG_SCENES:
        raise RuntimeError('Not enough strong-cloud scenes selected')
    return sorted(r['sid'] for r in picked)


if __name__ == '__main__':
    out = RUNS / 'stage1_fit20'
    rows = scan(out / 'train_scene_stats.json')
    ids = choose(rows)
    stats = {r['sid']: r for r in rows}
    summary = dict(seed=SEED, quota=QUOTA, ids=ids, rows=[stats[i] for i in ids],
                   train_scenes=len(rows), cloudy_train_scenes=sum(r['cloud_frac'] > 0 for r in rows),
                   train_with_strong=sum(r['strong_cols'] > 0 for r in rows),
                   train_lwc_max_quantiles=np.quantile([r['lwc_max'] for r in rows if r['cloud_frac'] > 0],
                                                       [.5, .9, .99, 1.]).tolist())
    (out / 'scenes.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))
    for r in summary['rows']:
        print(r)
