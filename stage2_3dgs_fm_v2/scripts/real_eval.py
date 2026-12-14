"""Single strict real evaluation of one locked v2 arm (PROTOCOL 6.z).

python -m stage2_3dgs_fm_v2.scripts.real_eval <name> [--camera-only SAMPLE_ID --output DIR]
The original src/evaluate_real.py runs unchanged; only its `gaussian_fullfield` import is replaced by
an adapter that loads the locked v2 model (LWP-conservation variant + cutoff from runs/final/<name>/locked.json).
--camera-only: plumbing smoke test on a sample outside the strict cohort (no labels, no metrics).
"""
import argparse
import sys
import time
import types
from pathlib import Path
from unittest.mock import patch

import torch

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs_fm_v2.models.field import OnlineV2
from stage2_3dgs_fm_v2.scripts.lock_final import sha256
from stage2_3dgs_fm_v2.scripts.postproc_eval import conserve
from stage2_3dgs_fm_v2.scripts.train import TARGETS, hash_sid, read
from stage2_3dgs.paths import REFERENCE, S1, ROOT
import evaluate_real

STATE = {}


class LockedV2(OnlineV2):
    """Validation sampler (seeded by sample id) -> LWP conservation variant -> (base forward) cutoff."""

    def configure(self, lock):
        self.cutoff_kg_m3 = lock['cutoff_kg_m3']
        self.conserve_mode, self.alpha = lock['conserve_mode'], lock['alpha']

    def scene(self, images, uv, valid):
        g = torch.Generator(device='cuda').manual_seed(hash_sid(STATE['sid']))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vol, ctx, zn = self.predict(images, uv, valid, generator=g)
        if self.conserve_mode != 'none':
            vol = conserve(vol, ctx['prior'][2], self.alpha, self.conserve_mode)
        torch.cuda.synchronize()
        STATE['seconds'] = time.perf_counter() - t0
        STATE['active_k'] = self.field.active_slots(zn)
        return vol, zn, ctx['coarse']


def adapter(lock):
    def load_best(stage1_path, stage2_path):
        if Path(stage1_path).resolve() != Path(S1).resolve() or Path(stage2_path).resolve() != Path(lock['weights']).resolve():
            raise RuntimeError('unexpected checkpoint paths')
        cfg = lock['config']
        norm = read(TARGETS / 'norm.json')
        w = torch.load(lock['weights'], map_location='cpu', weights_only=False)
        model = LockedV2(cfg['arm'], norm['mean'], norm['std'], source_std=cfg['source_std'],
                         infer_source_std=cfg.get('infer_source_std'), proposal=cfg.get('proposal'), voxel=cfg.get('decoder') == 'voxel')
        model.field.load_state_dict(w['field'])
        model.configure(lock)
        assert model.steps == lock['infer']['steps'] and model.hard_gate == lock['infer']['hard_gate']
        return model
    return types.SimpleNamespace(load_best=load_best)


def main(name, camera_only=None, output=None, lock_path=None):  # lock_path: test lock, smoke test only
    if lock_path and not camera_only:
        raise RuntimeError('a test lock may only be used for the camera-only smoke test')
    lock = read(lock_path or RUNS / 'final' / name / 'locked.json')
    if sha256(lock['weights']) != lock['weight_sha256']:
        raise RuntimeError('locked weight changed')
    cfg = lock['config']
    if cfg.get('proposal') and sha256(cfg['proposal']['path']) != cfg['proposal']['sha256']:
        raise RuntimeError('proposal head changed')
    ident = read(REFERENCE / 'identity.json')
    ref = read(REFERENCE / 'config.json')
    for path, key in ((ROOT / 'src/evaluate_real.py', 'scorer_sha256'), (S1, 'stage1_sha256'),
                      (Path(ref['testset']['path']), 'testset_sha256')):
        if sha256(path) != ident[key]:
            raise RuntimeError(f'strict reference changed: {key}')
    if camera_only:
        if camera_only in ref['sample_ids']:
            raise RuntimeError('smoke test must use a sample outside the strict cohort')
        out = Path(output)
        data = ['--camera-only', camera_only]
    else:
        out = RUNS / 'final' / name / 'real_eval_strict'
        data = ['--testset', ref['testset']['path']]
    args = ['evaluate_real.py', '--gaussian-fullfield', '--stage1-checkpoint', str(S1),
            '--stage2-checkpoint', lock['weights'], *data, '--real-world', ref['real_world'], '--qc', 'strict',
            '--render-first', '0', '--occ-threshold-kg-m3', '0', '--output', str(out)]
    image_batch, score = evaluate_real.image_batch, evaluate_real.score

    def batch_with_id(paths, device):
        STATE['sid'] = Path(paths[0]).stem
        return image_batch(paths, device)

    def scored(sample, column, threshold):
        if sample['sample_id'] != STATE['sid']:
            raise RuntimeError('sample id mismatch')
        row = score(sample, column, threshold)
        row.update(gaussian_active_k=STATE['active_k'], forward_seconds=STATE['seconds'])
        return row

    with patch.dict(sys.modules, {'gaussian_fullfield': adapter(lock)}), patch.object(sys, 'argv', args), \
            patch.object(evaluate_real, 'image_batch', batch_with_id), patch.object(evaluate_real, 'score', scored):
        evaluate_real.main()
    if not camera_only:
        m = read(out / 'metrics.json')
        if not m['complete'] or (m['samples'], m['lwc_cloud_only_n_bins']) != (1598, 6824):
            raise RuntimeError('incomplete strict cohort')
        print('REAL', name, {k: m[k] for k in ('lwc_cloud_only_mae_g_m3', 'occ_f1', 'lwp_mae_kg_m2', 'cbh_mae_m', 'cth_mae_m')})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--camera-only')
    ap.add_argument('--output')
    ap.add_argument('--lock')
    a = ap.parse_args()
    main(a.name, a.camera_only, a.output, a.lock)
