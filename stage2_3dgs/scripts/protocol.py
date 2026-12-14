"""Build fixed LES queries and loss scales exclusively from training references."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stage2_3dgs.paths import REFERENCE, SEED, PACKAGE
from stage2_3dgs.scripts.data import dataset
from evaluate_real import write_json

FLOORS = [0.,.0025,.005,.01,.025,.05,.075,.1,.15,.2,.3,.5]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    torch.set_num_threads(4)
    train, val = dataset('train'), dataset('val')
    train_ids, val_ids = ([Path(s).stem for s in ds.files] for ds in (train,val))
    assert len(set(train_ids))==1370 and len(set(val_ids))==153 and not set(train_ids)&set(val_ids)
    rng = np.random.default_rng(SEED+1)
    xy = {}
    replacement_rng = np.random.default_rng(SEED+2)
    for key in val_ids:
        tile = rng.integers(0,5,2)
        original = rng.integers(8,31,(32,2))+40*tile
        unique = list(dict.fromkeys(map(tuple,original.tolist())))
        # Preserve the historical unique locations and the original scene-to-tile draw.
        # A separate stream fills only repeats; no metric or model output enters this step.
        while len(unique)<32:
            point = tuple((replacement_rng.integers(8,31,2)+40*tile).tolist())
            if point not in unique:
                unique.append(point)
        xy[key] = [list(point) for point in unique]
    plan = dict(seed=SEED+1,replacement_seed=SEED+2,train_ids=train_ids,val_ids=val_ids,lower_left_xy=xy,
                offsets=[[0,0],[0,1],[1,0],[1,1]],heights_m=((np.arange(160)+.5)*25).tolist(),
                columns=4896,thresholds_g_m3=FLOORS,apply_cutoff='strictly greater, before 2x2 mean',
                score_sha256=digest(PACKAGE/'scripts/les_metrics.py'))
    path=REFERENCE/'les_plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise RuntimeError('Validation plan differs from frozen plan')
    write_json(path,plan)
    scales_file=REFERENCE/'train_scales.json'
    if scales_file.exists():
        scales=json.loads(scales_file.read_text())
        if scales['plan_sha256']!=digest(path):
            raise ValueError('Training normalization belongs to a different manifest')
        return
    mass,positive,total=0.,0,0
    for i in range(len(train)):
        v=train._load_volume(i)
        if not torch.isfinite(v).all() or v.min()<0:
            raise ValueError(train_ids[i])
        mass+=float(v.sum(dtype=torch.float64))
        positive+=int((v>0).sum())
        total+=v.numel()
    write_json(scales_file,dict(cloud_lwc=mass/positive,all_lwc=mass/total,lwp=mass/(total/160)*25,
                                samples=len(train),positive=positive,voxels=total,plan_sha256=digest(path)))
    print(scales_file.read_text(),flush=True)


if __name__=='__main__':
    main()
