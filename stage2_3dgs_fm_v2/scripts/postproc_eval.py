"""Shared inference post-processing study on LES (no training; never touches real_eval_strict).

python -m stage2_3dgs_fm_v2.scripts.postproc_eval <arm> <step> [--std 0] [--shifted]

One inference per scene, then every variant on the same predicted volume:
  none                 raw prediction (the cutoff grid of LESMetrics is the "cutoff only" option)
  {both,down}_a{α}     partial LWP conservation, ONLY in columns where Stage 1 LWP > 1e-4:
                       target = (1-α)·pred_LWP + α·S1_LWP, column scaled by target / pred_LWP
                       (down: scale clipped to ≤ 1, i.e. only removes water).
                       Columns where Stage 1 LWP = 0 (possible Stage 1 misses) are never touched.
Each variant is scored on the full LESMetrics cutoff grid; the reported operating point is
best_for_floor against the conserved model's LES_val F1 (les_baseline.json, 0.655).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs_fm_v2.domain import shifted
from stage2_3dgs_fm_v2.models.field import OnlineV2
from stage2_3dgs.paths import REFERENCE
from stage2_3dgs.scripts.data import dataset, inputs
from stage2_3dgs.scripts.les_metrics import best_for_floor
from stage2_3dgs_fm.scripts.metrics import LESMetrics

ALPHAS = (0.25, 0.5, 0.75, 1.0)
WET = 1e-4          # kg/m2, the anchor "wet" threshold on Stage 1 LWP
KEYS = ('cutoff_g_m3', 'f1', 'precision', 'recall', 'cloud_column_mae', 'lwp_mae_kg_m2',
        'cbh_detected_mae_m', 'cth_detected_mae_m', 'cth_fixed_mae_m', 'fp', 'fn')


def read(p):
    return json.loads(Path(p).read_text())


def conserve(vol, s1_lwp, alpha, mode):
    pred = vol.sum(-1) * 25.                                   # kg/m2 per 25 m column
    wet = (s1_lwp > WET) & (pred > 0)
    target = (1 - alpha) * pred + alpha * s1_lwp
    scale = torch.where(wet, target / pred.clamp_min(1e-12), torch.ones_like(pred))
    if mode == 'down':
        scale = scale.clamp(max=1.)
    return vol * scale[..., None]


def hash_sid(sid):
    import zlib
    return zlib.crc32(sid.encode())


@torch.inference_mode()
def main(arm, step, std, use_shifted):
    norm = read(RUNS / 'targets_cs2' / 'norm.json')
    plan = read(REFERENCE / 'les_plan.json')
    base = read(REFERENCE / 'les_baseline.json')
    floor = base['grid'][0]['f1']
    w = torch.load(RUNS / 'arms' / arm / f'weights_{step:05d}.pt', map_location='cpu', weights_only=False)
    model = OnlineV2(arm, norm['mean'], norm['std'], infer_source_std=std).cuda().eval()
    model.field.load_state_dict(w['field'])
    cams = dataset('val', True)
    geo = (torch.cat((cams.left_pixel_coords, cams.right_pixel_coords))[None].cuda(),
           torch.cat((cams.left_valid_coords, cams.right_valid_coords))[None].cuda())
    del cams
    val = dataset('val')
    assert [Path(p).stem for p in val.files] == plan['val_ids']
    loader = DataLoader(val, batch_size=1, num_workers=2, prefetch_factor=1, pin_memory=True)
    variants = ['none'] + [f'{m}_a{a}' for m in ('both', 'down') for a in ALPHAS]
    metrics = {v: LESMetrics(plan, plan['thresholds_g_m3'], 'cuda') for v in variants}
    t0 = time.time()
    for i, batch in enumerate(loader):
        images, gt = inputs(batch)
        sid = Path(val.files[i]).stem
        if use_shifted:
            images = shifted(images, sid)
        g = torch.Generator(device='cuda').manual_seed(hash_sid(sid))
        vol, ctx, _ = model.predict(images, *geo, generator=g)
        s1 = ctx['prior'][2]                                    # Stage 1 LWP, kg/m2, (200, 200)
        for v in variants:
            out = vol if v == 'none' else conserve(vol, s1, float(v.split('_a')[1]), v.split('_')[0])
            metrics[v].add(sid, out, gt)
        if i % 25 == 0:
            print(f'{i + 1}/{len(val)} {time.time() - t0:.0f}s', flush=True)
    tag = f'{arm}_{step:05d}_std{std}' + ('_shifted' if use_shifted else '')
    out = RUNS / 'diag' / 'postproc' / f'{tag}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    for v in variants:
        res = metrics[v].finish()
        best = best_for_floor(res['grid'], floor)
        rows[v] = dict(eligible={k: best.get(k) for k in KEYS} if best else None, grid=res['grid'])
    out.write_text(json.dumps(dict(arm=arm, step=step, std=std, shifted=use_shifted, floor=floor,
                                   conserved_les_val=base['grid'][0], variants=rows), indent=1) + '\n')
    b = base['grid'][0]
    print(f'{tag}  conserved LES_val: F1 {b["f1"]:.3f} colMAE {b["cloud_column_mae"]:.4f}')
    print(f'{"variant":12s} {"cut":>6s} {"F1":>6s} {"P":>6s} {"R":>6s} {"colMAE":>7s} {"LWP":>7s} {"CBH":>6s} {"CTH":>6s} {"CTHfix":>7s} {"fp":>5s} {"fn":>5s}')
    for v, r in rows.items():
        e = r['eligible']
        if e is None:
            print(f'{v:12s} no eligible point')
            continue
        print(f'{v:12s} {e["cutoff_g_m3"]:6.3f} {e["f1"]:6.3f} {e["precision"]:6.3f} {e["recall"]:6.3f} '
              f'{e["cloud_column_mae"]:7.4f} {e["lwp_mae_kg_m2"]:7.4f} {e["cbh_detected_mae_m"]:6.0f} '
              f'{e["cth_detected_mae_m"]:6.0f} {e["cth_fixed_mae_m"]:7.0f} {e["fp"]:5d} {e["fn"]:5d}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', choices=['gphys', 'gparam', 'fm', 'fmpc'])
    ap.add_argument('step', type=int)
    ap.add_argument('--std', type=float, default=0.)
    ap.add_argument('--shifted', action='store_true')
    a = ap.parse_args()
    main(a.arm, a.step, a.std, a.shifted)
