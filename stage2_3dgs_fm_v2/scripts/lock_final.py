"""Lock one finished long run on LES only (PROTOCOL 6.z): best checkpoint + LWP-conservation variant + cutoff.

python -m stage2_3dgs_fm_v2.scripts.lock_final <name>
Never reads real_eval_strict. Writes runs/final/<name>/locked.json (refuses to overwrite a different lock).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import PACKAGE, RUNS
from stage2_3dgs_fm_v2.domain import shifted
from stage2_3dgs_fm_v2.models.field import OnlineV2
from stage2_3dgs_fm_v2.scripts.postproc_eval import ALPHAS, conserve
from stage2_3dgs_fm_v2.scripts.train import CUT_TOL, PHASES, TARGETS, hash_sid, operating_point, read, write
from stage2_3dgs.paths import REFERENCE
from stage2_3dgs.scripts.data import dataset, inputs
from stage2_3dgs_fm.scripts.metrics import LESMetrics

VARIANTS = ['none'] + [f'{m}_a{a}' for m in ('both', 'down') for a in ALPHAS]
REPRO_TOL = 2e-4   # PROTOCOL 6.z amendment 2026-12-13 (was 1e-4; GPU nondeterminism)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def parse(v):
    return ('none', 0.) if v == 'none' else (v.split('_a')[0], float(v.split('_a')[1]))


def finished(name):
    sel = read(RUNS / 'arms' / name / 'long_selection.json')
    if not (sel['stop'] or sel['last_step'] >= PHASES['long']):
        raise RuntimeError(f'{name}: long run not finished (last {sel["last_step"]}, stop {sel["stop"]})')
    return sel


def build(cfg, norm, weights):
    w = torch.load(weights, map_location='cpu', weights_only=False)
    model = OnlineV2(cfg['arm'], norm['mean'], norm['std'], source_std=cfg['source_std'],
                     infer_source_std=cfg.get('infer_source_std'), proposal=cfg.get('proposal'), voxel=cfg.get('decoder') == 'voxel').cuda().eval()
    model.field.load_state_dict(w['field'])
    return model, w


def choose(rows):
    """rows: variant -> shifted operating point (or None). Rule of PROTOCOL 6.z."""
    ok = {v: r for v, r in rows.items() if r is not None}
    if not ok:
        return None
    best = min(r['cloud_column_mae'] for r in ok.values())
    near = [v for v, r in ok.items() if r['cloud_column_mae'] <= best + CUT_TOL]
    order = {v: i for i, v in enumerate(['none'] + [f'{m}_a{a}' for a in ALPHAS for m in ('both', 'down')])}
    return min(near, key=lambda v: (ok[v]['lwp_mae_kg_m2'], order[v]))


@torch.inference_mode()
def main(name, test_step=None, test_out=None):
    cfg = read(PACKAGE / 'configs' / f'{name}.json')
    if cfg.get('proposal') and sha256(cfg['proposal']['path']) != cfg['proposal']['sha256']:
        raise RuntimeError('proposal head changed')
    norm = read(TARGETS / 'norm.json')
    plan = read(REFERENCE / 'les_plan.json')
    floor = read(REFERENCE / 'les_baseline.json')['grid'][0]['f1']
    if test_step:   # pipeline test on a non-final checkpoint, written outside runs/final
        sel, step = dict(best=None), test_step
    else:
        sel = finished(name)
        step = sel['best']['step']
    weights = RUNS / 'arms' / name / f'weights_{step:05d}.pt'
    model, w = build(cfg, norm, weights)
    assert w['step'] == step and w['config'] == cfg
    cams = dataset('val', True)
    geo = (torch.cat((cams.left_pixel_coords, cams.right_pixel_coords))[None].cuda(),
           torch.cat((cams.left_valid_coords, cams.right_valid_coords))[None].cuda())
    del cams
    val = dataset('val')
    assert [Path(p).stem for p in val.files] == plan['val_ids']
    loader = DataLoader(val, batch_size=1, num_workers=2, prefetch_factor=1, pin_memory=True)
    metrics = {(mode, v): LESMetrics(plan, plan['thresholds_g_m3'], 'cuda')
               for mode in ('clean', 'shifted') for v in VARIANTS}
    t0 = time.time()
    for i, batch in enumerate(loader):
        images, gt = inputs(batch)
        sid = Path(val.files[i]).stem
        for mode in ('clean', 'shifted'):
            imgs = images if mode == 'clean' else shifted(images, sid)
            g = torch.Generator(device='cuda').manual_seed(hash_sid(sid))
            vol, ctx, _ = model.predict(imgs, *geo, generator=g)
            s1 = ctx['prior'][2]
            for v in VARIANTS:
                m, a = parse(v)
                metrics[mode, v].add(sid, vol if v == 'none' else conserve(vol, s1, a, m), gt)
        if i % 25 == 0:
            print(f'{name} {i + 1}/{len(val)} {time.time() - t0:.0f}s', flush=True)
    grids = {k: m.finish()['grid'] for k, m in metrics.items()}
    ref = read(RUNS / 'arms' / name / f'validation_{step:05d}.json')
    repro = {}
    for mode in ('clean', 'shifted'):
        a = {r['cutoff_g_m3']: r['cloud_column_mae'] for r in grids[mode, 'none']}
        b = {r['cutoff_g_m3']: r['cloud_column_mae'] for r in ref[mode]['grid']}
        repro[mode] = max(abs(a[c] - b[c]) for c in b)
    if max(repro.values()) > REPRO_TOL:
        raise RuntimeError(f'{name}: lock inference does not reproduce validation_{step:05d}: {repro}')
    op = {v: operating_point(grids['shifted', v], floor) for v in VARIANTS}
    chosen = choose(op)
    if chosen is None:
        raise RuntimeError(f'{name}: no variant reaches the F1 floor on LES_val_shifted')
    mode, alpha = parse(chosen)
    cut = op[chosen]['cutoff_g_m3']
    table = {v: dict(shifted=op[v],
                     clean_same_cutoff=next((r for r in grids['clean', v]
                                             if op[v] and r['cutoff_g_m3'] == op[v]['cutoff_g_m3']), None))
             for v in VARIANTS}
    lock = dict(name=name, arm=cfg['arm'], config=cfg, step=step, weights=str(weights), weight_sha256=sha256(weights),
                variant=chosen, conserve_mode=mode, alpha=alpha, cutoff_g_m3=cut, cutoff_kg_m3=cut / 1000.,
                infer=dict(source_std=cfg.get('infer_source_std'), steps=model.steps, hard_gate=model.hard_gate,
                           seed='crc32(sample_id)'),
                rule='PROTOCOL 6.z', floor=floor, reproduction_max_abs_diff=repro, variants=table,
                long_selection_best=sel['best'])
    out = (Path(test_out) if test_step else RUNS / 'final' / name) / 'locked.json'
    if out.exists():
        old = read(out)
        if {k: old[k] for k in ('step', 'weight_sha256', 'variant', 'cutoff_kg_m3')} != \
                {k: lock[k] for k in ('step', 'weight_sha256', 'variant', 'cutoff_kg_m3')}:
            raise RuntimeError(f'{name}: a different lock already exists')
        print('lock unchanged')
        return
    write(out, lock)
    write(out.parent / 'les_grids.json', {f'{m}|{v}': g for (m, v), g in grids.items()})
    print(f'LOCKED {name}: step {step} variant {chosen} cutoff {cut} g/m3  repro {repro}')
    print(f'{"variant":12s} {"cut":>6s} {"F1":>6s} {"colMAE":>7s} {"LWP":>7s} | clean {"F1":>6s} {"colMAE":>7s} {"LWP":>7s}')
    for v, r in table.items():
        s, c = r['shifted'], r['clean_same_cutoff']
        if s is None:
            print(f'{v:12s} no eligible point')
            continue
        print(f'{v:12s} {s["cutoff_g_m3"]:6.4f} {s["f1"]:6.3f} {s["cloud_column_mae"]:7.4f} {s["lwp_mae_kg_m2"]:7.4f} |'
              f' {c["f1"]:12.3f} {c["cloud_column_mae"]:7.4f} {c["lwp_mae_kg_m2"]:7.4f}' + ('  <=' if v == chosen else ''))


if __name__ == '__main__':
    main(sys.argv[1], *(int(sys.argv[2]), sys.argv[3]) if len(sys.argv) > 2 else ())
