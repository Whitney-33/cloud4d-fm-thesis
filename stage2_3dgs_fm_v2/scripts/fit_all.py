"""Full offline target cache z1* for LES train + val (cs2 lattice, rotation, cloudy-slot support).

Usage: python -m stage2_3dgs_fm_v2.scripts.fit_all <shard> <num_shards>
Resumable: existing per-scene files are skipped. Only LES volumes are read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs_fm_v2.targets import fit, metrics, param
from stage2_3dgs.paths import LES, REFERENCE
from data import CloudDataset
from evaluate_real import GRID, RANGES

LATTICE = param.Lattice(2, .5, 2.1)
CFG = dict(lat=LATTICE, iters=1500, rotate=True, prune_g_m3=1e-3)
OUT = RUNS / 'targets_cs2'


def scenes():
    plan = json.loads((REFERENCE / 'les_plan.json').read_text())
    out = []
    for split, key in (('train', 'train_ids'), ('val', 'val_ids')):
        ds = CloudDataset(GRID, (25,) * 3, LES / 'volumes', LES, split=split, augmentations=False,
                          exr_images=True, grid_ranges=RANGES)
        if [Path(f).stem for f in ds.files] != plan[key]:
            raise RuntimeError(f'{split} list differs from the frozen LES plan')
        out += [(split, ds, i, Path(f).stem) for i, f in enumerate(ds.files)]
    return out


def main(shard, shards):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'config.json').write_text(json.dumps(dict(lattice=LATTICE.dict(), fit=dict(
        fit.DEFAULT, **{k: v for k, v in CFG.items() if k != 'lat'}, lat=LATTICE.dict()), support='cloudy_slots'),
        indent=2))
    log = open(OUT / f'log_{shard}.jsonl', 'a')
    for n, (split, ds, i, sid) in enumerate(scenes()):
        if n % shards != shard or (OUT / f'{sid}.npz').exists():
            continue
        truth = ds._load_volume(i).cuda()
        cells = param.cloudy_cells(truth, LATTICE).flatten().nonzero()[:, 0]
        row = dict(sid=sid, split=split, slots=len(cells))
        if len(cells):
            state, active, info = fit.fit_scene(truth, cells, CFG)
            m = metrics.FitMetrics((0., .0025))
            m.add(sid, fit.render_target(state, cells, active, CFG), truth)
            g = m.finish()['grid']
            row.update(active=info['active'], seconds=info['seconds'], col_mae=g[0]['cloud_column_mae'],
                       f1_0025=g[1]['f1'], peak_recovery=g[0]['strong_peak_recovery'], strong=g[0]['strong_columns'])
            state, active = state.cpu().numpy(), active.cpu().numpy()
        else:  # clear scene: every slot has gate 0
            state, active = np.zeros((0, param.STATE), np.float32), np.zeros(0, bool)
            row.update(active=0)
        tmp = OUT / f'{sid}.part.npz'
        np.savez_compressed(tmp, cells=cells.int().cpu().numpy(), state=state, active=active,
                            lattice=np.array([LATTICE.cs, LATTICE.smin, LATTICE.span]))
        tmp.replace(OUT / f'{sid}.npz')
        log.write(json.dumps(row) + '\n')
        log.flush()


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
