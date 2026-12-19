"""Train one FM v2 arm: pilot (50 updates) then screen (to 5,000), LES-only validation.

python -m stage2_3dgs_fm_v2.scripts.train <arm> <pilot|screen>
Same seed, visits, augmentation, optimizer, LR and accumulation for every arm.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import PACKAGE, RUNS
from stage2_3dgs_fm_v2.domain import shifted, train_augment
from stage2_3dgs_fm_v2.models.field import FORMAT, OnlineV2
from stage2_3dgs_fm_v2.models.losses import NAMES, arm_loss, load_target
from stage2_3dgs.paths import REFERENCE
from stage2_3dgs.scripts.data import TrainScenes, Visits, dataset, inputs
from stage2_3dgs.scripts.les_metrics import best_for_floor
from stage2_3dgs.scripts.train import host_rng_state, restore_host_rng
from stage2_3dgs_fm.scripts.metrics import LESMetrics

TARGETS = RUNS / 'targets_cs2'
PROBES = (1, 25, 50)
PHASES = dict(pilot=50, screen=5000, long=30000)
# long phase (PROTOCOL 6.y): continue the screen run; select on LES_val_shifted; stop after PATIENCE
# updates without a new best checkpoint score.
CUT_TOL = .001
PATIENCE = 5000


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.part')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def save(p, value):
    tmp = Path(str(p) + '.part')
    torch.save(value, tmp)
    tmp.replace(p)


class TargetScenes(TrainScenes):
    def __init__(self, data, need_target):
        super().__init__(data)
        self.need_target = need_target

    def __getitem__(self, key):
        ordinal, index = key
        row = super().__getitem__(key)
        sid = Path(self.data.files[index]).stem
        out = dict(row=row, sid=sid, ordinal=ordinal)
        if self.need_target:
            out['target'] = load_target(TARGETS / f'{sid}.npz')
        return out


def collate(items):
    (item,) = items
    row = {k: (v[None] if torch.is_tensor(v) else v) for k, v in item['row'].items()}
    return dict(item, row=row)


def head_params(model):
    f = model.field
    return tuple((f.velocity.head if f.flow else f.head).parameters())


def update(model, opt, batches, geo, cfg, scales, step, probe):
    torch.cuda.synchronize()
    tick = time.monotonic()
    opt.zero_grad(set_to_none=True)
    heads = head_params(model)
    buffers = [[torch.zeros_like(p) for p in heads] for _ in NAMES] if probe else None
    values, slots, active, diags = [], [], [], []
    for _ in range(cfg['accumulation']):
        batch = next(batches)
        images, gt = inputs(batch['row'])
        images = train_augment(images, batch['ordinal'], cfg['seed'])
        g = torch.Generator(device='cuda').manual_seed(cfg['seed'] * 7919 + batch['ordinal'])
        ctx = model.encode(images, *geo)
        raw, weighted, total, diag = arm_loss(model, ctx, gt, batch.get('target'), cfg, scales, g)
        if not torch.isfinite(total):
            raise FloatingPointError(f'Non-finite loss at update {step}')
        if probe:
            for b, term in zip(buffers, weighted.unbind()):
                if term.requires_grad:
                    grads = torch.autograd.grad(term / cfg['accumulation'], heads, retain_graph=True, allow_unused=True)
                    for dst, gr in zip(b, grads):
                        if gr is not None:
                            dst.add_(gr.detach())
        (total / cfg['accumulation']).backward()
        values.append(torch.stack((raw.detach(), weighted.detach())))
        slots.append(len(ctx['cells']))
        diags.append(diag)
        del ctx, raw, weighted, total
    if model.frozen.training or any(p.requires_grad or p.grad is not None for p in model.frozen.parameters()):
        raise RuntimeError('Stage 1 freeze invariant violated')
    grad = torch.nn.utils.clip_grad_norm_(model.field.parameters(), 1., error_if_nonfinite=True)
    out = {}
    if probe:
        out['head_term_grad_norms'] = dict(zip(NAMES, [float(torch.stack([x.norm() for x in b]).norm()) for b in buffers]))
        bb = model.field.backbone
        layers = dict(visual_projection=bb.visual_projection.weight, mv_projection=bb.mv_projection[0].weight,
                      embed=bb.embed.weight, head=heads[-2])
        out['layer_grad_norms'] = {k: float(w.grad.norm()) if w.grad is not None else 0. for k, w in layers.items()}
        if not all(math.isfinite(v) and v > 0 for v in out['layer_grad_norms'].values()):
            raise FloatingPointError(f'Inactive or non-finite gradient: {out["layer_grad_norms"]}')
    opt.step()
    torch.cuda.synchronize()
    raw, weighted = torch.stack(values).mean(0).tolist()
    return dict(step=step, raw=dict(zip(NAMES, raw)), weighted=dict(zip(NAMES, weighted)), total=sum(weighted),
                grad=float(grad), slots=slots, diag=diags, seconds=time.monotonic() - tick,
                peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, **out)


def pilot_report(rows, arm, cfg=None):
    probes = [r for r in rows if 'head_term_grad_norms' in r]
    weighted = {k: statistics.mean(r['weighted'][k] for r in rows) for k in NAMES}
    norms = {k: statistics.mean(r['head_term_grad_norms'][k] for r in probes) for k in NAMES}
    expected = {'gphys': ('L_w_lwc', 'L_lwp_gt', 'L_sparse', 'L_col_max', 'L_gate_focal'),
                'gvox': ('L_w_lwc', 'L_lwp_gt', 'L_sparse', 'L_col_max', 'L_gate_focal'),
                'gparam': ('L_w_lwc', 'L_lwp_gt', 'L_sparse', 'L_col_max', 'L_state_geo', 'L_state_gate'),
                'fm': ('L_w_lwc', 'L_lwp_gt', 'L_sparse', 'L_col_max', 'L_state_geo', 'L_state_gate'),
                'fmpc': ('L_w_lwc', 'L_lwp_gt', 'L_sparse', 'L_col_max', 'L_state_geo', 'L_state_gate')}[arm]
    if cfg and (cfg.get('rollout') or cfg.get('endpoint') == 'one_step' or (arm == 'gparam' and cfg.get('w_gate', 0.) > 0)):
        expected = expected + ('L_gate_focal',)
    active = {k: weighted[k] for k in expected}
    lsum = sum(active.values())
    nsum = sum(norms[k] for k in expected)
    loss_share = {k: v / lsum for k, v in active.items()}
    grad_share = {k: norms[k] / nsum for k in expected} if nsum > 0 else {}
    issues = []
    if min(active.values()) <= 0:
        issues.append('An expected loss term is inactive')
    if max(loss_share.values()) >= .9 or (grad_share and max(grad_share.values()) >= .9):
        issues.append('A loss or head-gradient share reached 90%')
    first, last = statistics.mean(r['total'] for r in rows[:10]), statistics.mean(r['total'] for r in rows[-10:])
    return dict(arm=arm, steps=len(rows), weighted_mean=weighted, loss_share=loss_share, head_grad_mean=norms,
                head_grad_share=grad_share, total_first10=first, total_last10=last,
                slots_range=[min(min(r['slots']) for r in rows), max(max(r['slots']) for r in rows)],
                median_seconds=statistics.median(r['seconds'] for r in rows),
                peak_alloc_gib=max(r['peak_alloc_gib'] for r in rows),
                peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                probes=probes, passed=not issues, issues=issues)


@torch.inference_mode()
def validate(model, loader, geo, plan, floor, step):
    model.eval()
    out = {}
    metrics = {m: LESMetrics(plan, plan['thresholds_g_m3'], 'cuda') for m in ('clean', 'shifted')}
    kept = []
    for i, batch in enumerate(loader):
        images, gt = inputs(batch)
        sid = Path(loader.dataset.files[i]).stem
        for mode, m in metrics.items():
            imgs = images if mode == 'clean' else shifted(images, sid)
            g = torch.Generator(device='cuda').manual_seed(hash_sid(sid))
            vol, ctx, zn = model.predict(imgs, *geo, generator=g)
            m.add(sid, vol, gt)
            if mode == 'clean':
                kept.append(model.field.active_slots(zn))
    model.train()
    for mode, m in metrics.items():
        res = m.finish()
        m.columns.clear()
        for row in res['grid']:
            row['step'] = step
        res.update(step=step, mode=mode, eligible=best_for_floor(res['grid'], floor),
                   eligible_near_floor=best_for_floor(res['grid'], floor - .015))
        out[mode] = res
    out['mean_active_k'] = float(np.mean(kept))
    return out


def operating_point(grid, floor):
    """Pre-registered cutoff rule (LES only): among cutoffs with F1 >= floor, those whose column MAE is
    within CUT_TOL of the best; take the highest F1 (ties: smaller cutoff). None if no cutoff reaches the floor."""
    ok = [r for r in grid if r['f1'] >= floor]
    if not ok:
        return None
    best = min(r['cloud_column_mae'] for r in ok)
    near = [r for r in ok if r['cloud_column_mae'] <= best + CUT_TOL]
    return max(near, key=lambda r: (r['f1'], -r['cutoff_g_m3']))


def long_selection(out, floor):
    """Score every saved validation: shifted operating point, score = its column MAE (lower is better)."""
    rows = []
    for f in sorted(out.glob('validation_*.json')):
        v = read(f)
        sh, cl = operating_point(v['shifted']['grid'], floor), operating_point(v['clean']['grid'], floor)
        rows.append(dict(step=v['shifted']['step'], score=sh['cloud_column_mae'] if sh else None,
                         shifted=sh, clean_same_cutoff=next((r for r in v['clean']['grid'] if sh and
                                                             r['cutoff_g_m3'] == sh['cutoff_g_m3']), None),
                         clean_own=cl, mean_active_k=v.get('mean_active_k')))
    scored = [r for r in rows if r['score'] is not None]
    best = min(scored, key=lambda r: (r['score'], r['step'])) if scored else None
    last = rows[-1]['step'] if rows else 0
    stop = best is not None and last - best['step'] >= PATIENCE
    sel = dict(rule=dict(cut_tol=CUT_TOL, patience=PATIENCE, floor=floor, select_on='LES_val_shifted',
                         score='cloud_column_mae at operating point'),
               best=best, last_step=last, stop=stop, history=rows)
    write(out / 'long_selection.json', sel)
    return sel


def hash_sid(sid):
    import zlib
    return zlib.crc32(sid.encode())


def run(name, phase):
    """`name` is the config / run directory; the model arm is cfg['arm'] (e.g. gphys_pa -> gphys)."""
    cfg = read(PACKAGE / 'configs' / f'{name}.json')
    arm = cfg['arm']
    norm = read(TARGETS / 'norm.json')
    plan = read(REFERENCE / 'les_plan.json')
    scales = read(REFERENCE / 'train_scales.json')
    floor = read(REFERENCE / 'les_baseline.json')['grid'][0]['f1']
    out = RUNS / 'arms' / name
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(config=cfg, norm=norm)
    if (out / 'signature.json').exists() and read(out / 'signature.json') != signature:
        raise RuntimeError('Config or normalization changed across phases')
    write(out / 'signature.json', signature)
    target = PHASES[phase]
    torch.set_num_threads(6)
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    train, val = dataset('train', True), dataset('val')
    assert [Path(f).stem for f in train.files] == plan['train_ids']
    assert [Path(f).stem for f in val.files] == plan['val_ids']
    geo = (torch.cat((train.left_pixel_coords, train.right_pixel_coords))[None].cuda(),
           torch.cat((train.left_valid_coords, train.right_valid_coords))[None].cuda())
    for key in train._projection_data:
        if hasattr(train, key):
            delattr(train, key)
    train._projection_data.clear()
    model = OnlineV2(arm, norm['mean'], norm['std'], source_std=cfg['source_std'],
                     infer_source_std=cfg.get('infer_source_std'), proposal=cfg.get('proposal'), voxel=cfg.get('decoder') == 'voxel').cuda().train()
    opt = torch.optim.Adam(model.field.parameters(), lr=cfg['lr'], fused=True)
    start, history = 0, []
    state_file = out / 'resume.pt'
    if state_file.is_file():
        state = torch.load(state_file, map_location='cpu', weights_only=False)
        model.field.load_state_dict(state['field'])
        opt.load_state_dict(state['optimizer'])
        restore_host_rng(state['host_rng'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        start, history = state['step'], state['history']
    if start >= target:
        print('Already at', start)
        return
    if phase == 'long' and start < PHASES['screen']:
        raise RuntimeError('long phase continues a finished 5,000-update screen')
    if phase == 'long' and (out / 'long_selection.json').exists() and read(out / 'long_selection.json')['stop']:
        print('Early-stopped already'); return
    if phase in ('screen', 'long') and not read(out / 'pilot.json')['passed']:
        raise RuntimeError('Pilot failed')
    acc = cfg['accumulation']
    data = DataLoader(TargetScenes(train, arm not in ('gphys', 'gvox') and cfg.get('decoder') != 'voxel'), batch_size=1, collate_fn=collate,
                      sampler=Visits(len(train), acc * start, acc * target), num_workers=4, prefetch_factor=1,
                      pin_memory=True, generator=torch.Generator().manual_seed(cfg['seed']))
    valid = DataLoader(val, batch_size=1, num_workers=2, prefetch_factor=1, pin_memory=True)
    batches = iter(data)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    with (out / 'updates.jsonl').open('a', buffering=1) as log:
        for step in range(start + 1, target + 1):
            row = update(model, opt, batches, geo, cfg, scales, step, phase == 'pilot' and step in PROBES)
            log.write(json.dumps(row) + '\n')
            rows.append(row)
            if step % 25 == 0 or step == start + 1:
                print('UPDATE', step, f"total={row['total']:.4f}", {k: round(v, 4) for k, v in row['weighted'].items()},
                      f"{row['seconds']:.2f}s {row['peak_alloc_gib']:.1f}GiB", flush=True)
            if step == 50 and phase == 'pilot':
                write(out / 'pilot.json', pilot_report(rows, arm, cfg))
            if step % cfg['validate_every'] == 0:
                res = validate(model, valid, geo, plan, floor, step)
                write(out / f'validation_{step:05d}.json', res)
                history.append(dict(step=step, clean=res['clean']['eligible'], shifted=res['shifted']['eligible'],
                                    mean_active_k=res['mean_active_k']))
                print('VALIDATION', step, json.dumps(history[-1]), flush=True)
                stop_now = False
                if phase == 'long':
                    sel = long_selection(out, floor)
                    print('LONG best', sel['best'] and sel['best']['step'], sel['best'] and sel['best']['score'],
                          'stop', sel['stop'], flush=True)
                    stop_now = sel['stop']
            if step % 500 == 0 or step == target:
                state = dict(format=FORMAT, arm=arm, field=model.field.state_dict(), optimizer=opt.state_dict(),
                             rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                             host_rng=host_rng_state(), step=step, history=history, signature=signature)
                save(state_file, state)
                if step % 1000 == 0:
                    save(out / f'weights_{step:05d}.pt', dict(format=FORMAT, arm=arm, field=model.field.state_dict(),
                                                             step=step, norm=norm, config=cfg))
            if phase == 'long' and step % cfg['validate_every'] == 0 and stop_now:
                print('EARLY STOP at', step, flush=True)
                break


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', choices=sorted(p.stem for p in (PACKAGE / 'configs').glob('*.json')))
    ap.add_argument('phase', choices=list(PHASES))
    a = ap.parse_args()
    run(a.arm, a.phase)
