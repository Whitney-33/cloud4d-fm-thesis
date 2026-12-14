"""Train the anchor proposal head on LES train, then measure coverage vs cost on LES_val.

python -m stage2_3dgs_fm_v2.scripts.train_proposal [--epochs 2] [--limit N] [--eval-only]

Training: frozen Stage 1 (no_grad, bf16) -> dense per-cell evidence -> ProposalHead (fp32),
weighted BCE against "any LWC > 0 in the 100 m cell", training photometric augmentation
(domain.train_augment). Only LES train is used for fitting; LES_val (clean and shifted) only
for the coverage curve and the threshold choice. real_eval_strict is never read.

Pre-registered threshold rule: the largest tau whose union with the rule anchors reaches
>= 95% truth-cloudy 50 m column coverage on clean LES_val (fewest slots at that coverage).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs_fm_v2.domain import shifted, train_augment
from stage2_3dgs_fm_v2.models.proposal import ProposalHead, cell_labels, dense_evidence, rule_cells
from stage2_3dgs_fm_v2.scripts.anchor_coverage import LAT, Stats, truth_terms
from stage2_3dgs.models.field import OnlineGaussian
from stage2_3dgs.scripts.data import TrainScenes, Visits, dataset, inputs

OUT = RUNS / 'proposal'
SEED = 7331
TAUS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
POS_WEIGHT = 4.
TARGET_COL_COV = 0.95


def slots_from_cells(cells):
    r = 4 // LAT.cs
    return cells.repeat_interleave(r, 0).repeat_interleave(r, 1).repeat_interleave(r, 2)


def geometry():
    cams = dataset('val', True)          # fixed cameras shared by all splits
    return (torch.cat((cams.left_pixel_coords, cams.right_pixel_coords))[None].cuda(),
            torch.cat((cams.left_valid_coords, cams.right_valid_coords))[None].cuda())


def collate(items):
    (item,) = items
    return item


class Indexed(TrainScenes):
    def __getitem__(self, key):
        row = super().__getitem__(key)
        return dict(row={k: (v[None] if torch.is_tensor(v) else v) for k, v in row.items()}, ordinal=key[0])


@torch.inference_mode()
def evaluate(stage1, head, geo, tag, use_shifted, limit=None):
    head.eval()
    val = dataset('val')
    loader = DataLoader(val, batch_size=1, num_workers=2, prefetch_factor=1, pin_memory=True)
    schemes = ['rule'] + [f'tau{t}' for t in TAUS]
    stats = {s: Stats() for s in schemes}
    bce, n, t0 = 0., 0, time.time()
    for i, batch in enumerate(loader):
        if limit and i >= limit:
            break
        images, gt = inputs(batch)
        sid = Path(val.files[i]).stem
        if use_shifted:
            images = shifted(images, sid)
        feats, prior = dense_evidence(stage1.frozen, images, *geo)
        prob = head(feats).float().sigmoid()
        label = cell_labels(gt)
        bce += float(F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), label.float()))
        rule = rule_cells(prior)
        truth = truth_terms(gt)
        stats['rule'].add(sid, slots_from_cells(rule), truth)
        for t in TAUS:
            stats[f'tau{t}'].add(sid, slots_from_cells(rule | (prob > t)), truth)
        n += 1
    rows = {s: Stats.summary(st.s, n) for s, st in stats.items()}
    head.train()
    print(f'[{tag}{" shifted" if use_shifted else ""}] scenes {n} bce {bce / max(1, n):.4f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    base = rows['rule']['slots_k']
    for s, a in rows.items():
        print(f'  {s:8s} slotCov {a["slot_cov"]:.3f} lwcCov {a["lwc_cov"]:.3f} colCov {a["col_cov"]:.3f} '
              f'strong {a["strong_cov"]:.3f} slots_k {a["slots_k"]:7.1f} x{a["slots_k"] / base:.2f} '
              f'prec {a["precision"]:.3f}', flush=True)
    return dict(scenes=n, bce=bce / max(1, n), schemes=rows)


def choose(rows):
    ok = [t for t in TAUS if rows['schemes'][f'tau{t}']['col_cov'] >= TARGET_COL_COV]
    return max(ok) if ok else min(TAUS)


def main(epochs, limit, eval_only):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    stage1 = OnlineGaussian().cuda().eval()
    stage1.field = None
    geo = geometry()
    head = ProposalHead().cuda()
    ck = OUT / 'head.pt'
    if eval_only:
        head.load_state_dict(torch.load(ck, map_location='cuda')['head'])
    else:
        train = dataset('train')
        n_total = epochs * (limit or len(train))
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: .02 + .98 * .5 * (1 + math.cos(math.pi * min(1., s / n_total))))
        loader = DataLoader(Indexed(train), batch_size=1, collate_fn=collate, sampler=Visits(len(train), 0, n_total),
                            num_workers=4, prefetch_factor=1, pin_memory=True)
        log = (OUT / 'train.jsonl').open('a', buffering=1)
        t0, run = time.time(), dict(loss=0., tp=0., fp=0., fn=0., k=0)
        pos_w = torch.tensor(POS_WEIGHT, device='cuda')
        for s, item in enumerate(loader, 1):
            images, gt = inputs(item['row'])
            images = train_augment(images, item['ordinal'], SEED)
            feats, _ = dense_evidence(stage1.frozen, images, *geo)
            logit = head(feats)
            label = cell_labels(gt).float()
            loss = F.binary_cross_entropy_with_logits(logit, label, pos_weight=pos_w)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite proposal loss at scene {s}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
            sched.step()
            with torch.no_grad():
                pred, lab = logit > 0, label > 0
                run['loss'] += float(loss)
                run['tp'] += float((pred & lab).sum())
                run['fp'] += float((pred & ~lab).sum())
                run['fn'] += float((~pred & lab).sum())
                run['k'] += 1
            if s % 50 == 0 or s == n_total:
                r = dict(scene=s, loss=run['loss'] / run['k'], recall=run['tp'] / max(1, run['tp'] + run['fn']),
                         precision=run['tp'] / max(1, run['tp'] + run['fp']), lr=sched.get_last_lr()[0],
                         sec_per_scene=(time.time() - t0) / s)
                log.write(json.dumps(r) + '\n')
                print(f'scene {s}/{n_total} loss {r["loss"]:.4f} R@.5 {r["recall"]:.3f} P@.5 {r["precision"]:.3f} '
                      f'{r["sec_per_scene"]:.2f}s/scene', flush=True)
                run = dict(loss=0., tp=0., fp=0., fn=0., k=0)
            if s % 500 == 0 or s == n_total:
                torch.save(dict(head=head.state_dict(), scene=s), ck)
    clean = evaluate(stage1, head, geo, 'LES_val', False, limit)
    shift = evaluate(stage1, head, geo, 'LES_val', True, limit)
    tau = choose(clean)
    report = dict(tau=tau, rule=f'largest tau with clean LES_val column coverage >= {TARGET_COL_COV}',
                  clean=clean, shifted=shift, epochs=epochs, pos_weight=POS_WEIGHT, seed=SEED)
    (OUT / ('report_limit.json' if limit else 'report.json')).write_text(json.dumps(report, indent=1) + '\n')
    print(f'chosen tau {tau}: clean {clean["schemes"][f"tau{tau}"]} | shifted {shift["schemes"][f"tau{tau}"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--eval-only', action='store_true')
    a = ap.parse_args()
    main(a.epochs, a.limit, a.eval_only)
