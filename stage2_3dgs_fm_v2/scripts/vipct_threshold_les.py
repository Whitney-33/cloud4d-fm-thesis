"""Re-evaluate the visualization cutoffs on the original uniform LES queries.

Run with scripts/env.sh and python -m stage2_3dgs_fm_v2.scripts.vipct_threshold_les.
The calibration output goes into a temporary directory. The locked run is read-only.
"""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from scripts import vipct_baseline as vip
from stage2_3dgs_fm_v2 import ROOT, RUNS
from stage2_3dgs_fm_v2.scripts.vipct_thresholds import THRESHOLDS


def main():
    source = ROOT / 'results/vipct'
    original = json.loads((source / 'noise_floor.json').read_text())
    weights = ROOT / 'runs/vipct_ground_v2_20261122T123839Z/large_eddy_simulations_best.pt'
    if vip.sha256(weights) != original['checkpoint_sha256']:
        raise ValueError('VIP-CT checkpoint differs from calibration')
    torch.manual_seed(json.loads((source / 'protocol.json').read_text())['args']['seed'])
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    with TemporaryDirectory() as tmp, patch.object(vip, 'NOISE_FLOORS_G_M3', THRESHOLDS):
        copyfile(source / 'protocol.json', Path(tmp) / 'protocol.json')
        vip.calibrate_noise_floor(tmp, weights)
        result = json.loads((Path(tmp) / 'noise_floor.json').read_text())
    for key in ('queries', 'samples', 'validation_ids'):
        if result[key] != original[key]:
            raise ValueError(f'Different LES validation split or query count: {key}')
    previous = {c['cutoff_g_m3']: c for c in original['candidates']}
    for row in result['candidates']:
        cutoff = row['cutoff_g_m3']
        # Track any inference variation relative to the archived run. Compare
        # all thresholds on the very same new predictions in this sweep.
        if cutoff in previous:
            row['delta_vs_archive'] = {k: row[k] - previous[cutoff][k] for k in ('tp', 'fp', 'fn', 'voxel_f1')}
        row['recall'] = row['tp'] / (row['tp'] + row['fn'])
        row['precision'] = row['tp'] / (row['tp'] + row['fp'])
        row['background_fpr'] = row['fp'] / (result['queries'] - row['tp'] - row['fn'])
        print(row, flush=True)
    out = RUNS / 'vipct_thresholds'
    out.mkdir(exist_ok=True)
    vip.write_json(out / 'les_validation.json', result)


if __name__ == '__main__':
    main()
