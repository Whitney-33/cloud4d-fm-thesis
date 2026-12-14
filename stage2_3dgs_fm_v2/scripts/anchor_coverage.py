"""Offline anchor-coverage study on LES_val (frozen Stage 1 forward only; no training).

python -m stage2_3dgs_fm_v2.scripts.anchor_coverage [n_scenes]

How much of the LES truth cloud can Stage 2 reach (have a cs2 slot for) under different
anchor proposals, and at what slot cost. Stage 1 stays frozen; every proposal is a
Stage 2-side change.

  base          current stage2_3dgs.ops.anchors.anchor_ids (Stage 1 LWP > 1e-4 + sparse background)
  occ{t}        + columns where sigmoid(Stage 1 occupancy logit) > t (Stage 1 CBH/thickness, same dilation)
  hull{k}_r{r}  + 50 m seeds seen as cloud by >= k cameras, cloud pixel = red/blue >= r
                  (training-free colour cue; a learned 2D mask would replace it)
  band          + every 100 m encoder cell in 600-2500 m (dense-background cost reference)
  combos        occ0.2 + hull variants

Reported per scheme (pooled over scenes): slot coverage of truth-cloudy 50 m slots,
LWC-weighted coverage, 50 m column coverage, strong-column (peak > 1 g/m3) peak coverage,
mean reachable slots (cost) and anchor precision (reachable slots that are truth-cloudy).
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs_fm_v2.targets import param
from stage2_3dgs.models.field import OnlineGaussian
from stage2_3dgs.scripts.data import dataset, inputs

LAT = param.Lattice(2, .5, 2.1)
OCC = (0.5, 0.3, 0.2, 0.1)
HULL = [(k, r) for k in (2, 3) for r in (0.85, 0.9, 0.95)]
XX = torch.arange(1, 200, 2)
ZZ = torch.arange(1, 160, 2)
Z_M = (ZZ + .5) * 25


def prior_seeds(cbh, thick, wet):
    """anchor_ids' Stage 1 part on the 50 m seed lattice (100, 100, 80), for a given wet mask."""
    bottom = cbh.clamp_min(0) * 1000
    top = bottom + thick.clamp_min(0) * 1000

    def dilate(v):
        return F.max_pool2d(v[None, None], 9, 1, 4)[0, 0, 1::2, 1::2]
    lo = -dilate(torch.where(wet, -bottom, -1e6))
    hi = dilate(torch.where(wet, top, -1e6))
    z = Z_M.to(cbh.device)
    return (lo[..., None] - 150 <= z) & (z <= hi[..., None] + 150)


def background(dev, step):
    xx, zz, z = XX.to(dev), ZZ.to(dev), Z_M.to(dev)
    return (xx[:, None, None] % step == 3 % step) & (xx[None, :, None] % step == 3 % step) & \
           (zz % step == 3 % step) & (z >= 600) & (z <= 2500)


def hull_counts(images, uv, valid, r):
    """Per seed: number of cameras whose pixel is cloud (red/blue >= r) and valid."""
    rb = (images[0, :, 0] / images[0, :, 2].clamp_min(1e-3))[:, None]          # (6, 1, H, W)
    g = uv[0][:, 1::2, 1::2, 1::2]                                                # (6, 100, 100, 80, 2)
    v = valid[0][:, 1::2, 1::2, 1::2]
    s = F.grid_sample(rb, g.reshape(6, -1, 1, 2), align_corners=False)[:, 0, :, 0].reshape(v.shape)
    return ((s >= r) & v).sum(0)


def reach(seeds):
    xyz = seeds.nonzero() * 2 + 1
    return param.anchor_mask(xyz, LAT)


class Stats:
    KEYS = ('cloud', 'hit', 'lwc', 'lwc_hit', 'cols', 'col_hit', 'strong', 'strong_hit', 'slots', 'slot_cloud')

    def __init__(self):
        self.s = dict.fromkeys(self.KEYS, 0.)
        self.site = {}

    def add(self, sid, mask, truth):
        cloud, mass, col, strong_slot = truth
        row = dict(cloud=cloud.sum(), hit=(cloud & mask).sum(), lwc=mass.sum(), lwc_hit=(mass * mask).sum(),
                   cols=col.sum(), col_hit=(col & (cloud & mask).any(-1)).sum(),
                   strong=len(strong_slot), strong_hit=mask[tuple(strong_slot.T)].sum() if len(strong_slot) else 0,
                   slots=mask.sum(), slot_cloud=(cloud & mask).sum())
        row = {k: float(v) for k, v in row.items()}
        site = sid.split('_')[0]
        self.site.setdefault(site, dict.fromkeys(self.KEYS, 0.))
        for k, v in row.items():
            self.s[k] += v
            self.site[site][k] += v

    @staticmethod
    def summary(s, n):
        return dict(slot_cov=s['hit'] / max(1, s['cloud']), lwc_cov=s['lwc_hit'] / max(1e-12, s['lwc']),
                    col_cov=s['col_hit'] / max(1, s['cols']), strong_cov=s['strong_hit'] / max(1, s['strong']),
                    slots_k=s['slots'] / n / 1000, precision=s['slot_cloud'] / max(1, s['slots']))


def truth_terms(gt):
    cloud = param.cloudy_cells(gt, LAT)                                           # (100, 100, 80)
    mass = F.avg_pool3d(gt[None, None], LAT.cs)[0, 0] * 8                          # LWC sum per slot
    col = cloud.any(-1)
    # strong columns on the LES 2x2 convention: 2x2 column peak > 1 g/m3; take the slot holding the peak
    peak2 = F.avg_pool3d(gt[None, None], (2, 2, 1))[0, 0]                         # (100, 100, 160)
    pk, kz = peak2.max(-1)
    strong = (pk > 1e-3).nonzero()
    strong_slot = torch.cat((strong, (kz[strong[:, 0], strong[:, 1]] // 2)[:, None]), 1)
    return cloud, mass, col, strong_slot


@torch.inference_mode()
def main(limit=None):
    out = RUNS / 'diag' / 'anchor_coverage'
    out.mkdir(parents=True, exist_ok=True)
    model = OnlineGaussian().cuda().eval()
    cams = dataset('val', True)
    geo = (torch.cat((cams.left_pixel_coords, cams.right_pixel_coords))[None].cuda(),
           torch.cat((cams.left_valid_coords, cams.right_valid_coords))[None].cuda())
    del cams
    val = dataset('val')
    loader = DataLoader(val, batch_size=1, num_workers=2, prefetch_factor=1, pin_memory=True)
    schemes = ['base'] + [f'occ{t}' for t in OCC] + [f'hull{k}_r{r}' for k, r in HULL] + ['band'] + \
              [f'occ0.2+hull{k}_r{r}' for k, r in HULL] + ['occ0.2+hull2_r0.9+band']
    stats = {s: Stats() for s in schemes}
    t0, n = time.time(), 0
    for i, batch in enumerate(loader):
        if limit and i >= limit:
            break
        images, gt = inputs(batch)
        sid = Path(val.files[i]).stem
        with torch.autocast('cuda', dtype=model.dtype):
            occ, cbh, thick, lwp, _ = model.frozen(*geo[:1], images, geo[1], fp32_sampling=True)
        cbh, thick, lwp, p = cbh.float()[0, 0], thick.float()[0, 0], lwp.float()[0, 0], occ.float()[0, 0].sigmoid()
        dev = gt.device
        bg = background(dev, 8)
        seeds = dict(base=prior_seeds(cbh, thick, lwp > 1e-4) | bg)
        for t in OCC:
            seeds[f'occ{t}'] = seeds['base'] | prior_seeds(cbh, thick, p > t)
        counts = {}
        for k, r in HULL:
            if r not in counts:
                counts[r] = hull_counts(images, *geo, r)
            seeds[f'hull{k}_r{r}'] = seeds['base'] | (counts[r] >= k)
            seeds[f'occ0.2+hull{k}_r{r}'] = seeds['occ0.2'] | (counts[r] >= k)
        seeds['band'] = seeds['base'] | background(dev, 4)
        seeds['occ0.2+hull2_r0.9+band'] = seeds['occ0.2+hull2_r0.9'] | background(dev, 4)
        truth = truth_terms(gt)
        for s in schemes:
            stats[s].add(sid, reach(seeds[s]), truth)
        n += 1
        if i % 25 == 0:
            print(f'{i + 1}/{len(val)} {time.time() - t0:.0f}s', flush=True)
    rows = {s: dict(all=Stats.summary(st.s, n),
                    sites={k: Stats.summary(v, 1) for k, v in st.site.items()}) for s, st in stats.items()}
    (out / 'report.json').write_text(json.dumps(dict(scenes=n, schemes=rows), indent=2) + '\n')
    base = rows['base']['all']['slots_k']
    print(f'scenes {n}')
    print(f'{"scheme":26s} {"slotCov":>7s} {"lwcCov":>7s} {"colCov":>7s} {"strong":>7s} {"slots_k":>8s} {"xbase":>6s} {"prec":>6s}')
    for s, r in rows.items():
        a = r['all']
        print(f'{s:26s} {a["slot_cov"]:7.3f} {a["lwc_cov"]:7.3f} {a["col_cov"]:7.3f} {a["strong_cov"]:7.3f} '
              f'{a["slots_k"]:8.1f} {a["slots_k"] / base:6.2f} {a["precision"]:6.3f}')
    print('per-site slot coverage (base):', {k: round(v['slot_cov'], 3) for k, v in rows['base']['sites'].items()})


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
