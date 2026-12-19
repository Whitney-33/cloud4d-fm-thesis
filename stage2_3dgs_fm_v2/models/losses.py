"""Arm objectives. Physical terms reuse the revision3 objective unchanged (FP32).

G-phys : physics(render(zhat)) + w_gate * focal(gate, cloudy-slot label)
G-vox  : as G-phys; render = per-slot 2x2x2 voxel values instead of Gaussians (PROTOCOL 6.z.3 A1)
FM-R-vox: FM-R in the 9-channel voxel slot state (PROTOCOL 6.z.5 A2); z1* = the slot's LES voxels (see field.py)
G-param: w_state * masked MSE(zhat, z1*) + w_phys * physics(render(zhat))
         [+ w_gate * focal(gate, cloudy-slot label) when w_gate > 0: G-param-R, the matched no-flow FM-R ablation]
FM     : w_state * masked MSE(v, z1 - z0) + w_phys * 1[t > t_phys] * physics(render(z_t + (1-t) v))
FM-R   : (cfg 'rollout') w_state * masked MSE(v, z1 - z0)
         + w_phys * physics(render(zR)) + w_gate * focal(gate(zR), cloudy-slot label),
         zR = S-step Euler ODE from z0 = z_prior + source_std * N(0, 1) (the inference sampler)
FM-R-noroll: (cfg 'endpoint' = 'one_step', PROTOCOL 6.z.5 A4) FM-R with the rollout removed: the same physics and
         gate focal terms with the same weights on every sample, but applied to the one-step endpoint
         estimate z_t + (1-t) v of the flow-loss forward instead of the 4-step state zR
The masked MSE is identical for G-param and FM: non-gate channels on target-active
slots, the gate channel (+-1 normalized) on every reachable slot.
"""
import numpy as np
import torch
from torch.nn import functional as F

from stage2_3dgs.revision3.losses import objective as physics
from stage2_3dgs_fm_v2.targets import param
from stage2_3dgs_fm_v2.models.field import LAT, OCTANTS, SUB

PHYS_NAMES = ('L_w_lwc', 'L_lwp_gt', 'L_sparse', 'L_col_max')
NAMES = PHYS_NAMES + ('L_state_geo', 'L_state_gate', 'L_gate_focal')


def load_target(path):
    d = np.load(path)
    if tuple(d['lattice'].tolist()) != (LAT.cs, LAT.smin, LAT.span):
        raise ValueError(f'{path}: lattice mismatch')
    return dict(cells=torch.from_numpy(d['cells'].astype(np.int64)), state=torch.from_numpy(d['state']),
                active=torch.from_numpy(d['active']))


def voxel_target(field, cells, truth):
    """FM-R-vox z1*: the slot's 8 LES voxels (normalized, floored) + gate +-1; active = any voxel > 0."""
    vox = 2 * param.cell_coords(cells, LAT)[:, None, :] + OCTANTS.to(cells.device)[None]
    lwc = truth[vox[..., 0], vox[..., 1], vox[..., 2]].float() * 1000.          # (M, 8) g/m3
    active = (lwc > 0).any(1)
    zn1 = torch.cat((field.value_norm(lwc), torch.where(active, 1., -1.)[:, None]), 1)
    return zn1, active, 1.


def gather_target(field, cells, target):
    """Normalized z1* for the reachable slots `cells`; (zn1, active, has)."""
    dev = cells.device
    n = LAT.cells[0] * LAT.cells[1] * LAT.cells[2]
    lookup = torch.full((n,), -1, dtype=torch.long, device=dev)
    tc = target['cells'].to(dev)
    lookup[tc] = torch.arange(len(tc), device=dev)
    idx = lookup[cells]
    has = idx >= 0
    raw = torch.zeros((len(cells), param.STATE), device=dev)
    active = torch.zeros(len(cells), dtype=torch.bool, device=dev)
    if has.any():
        raw[has] = target['state'].to(dev)[idx[has]]
        active[has] = target['active'].to(dev)[idx[has]]
    zn1 = field.normalize(raw)
    zn1[:, 7] = torch.where(active, 1., -1.)
    coverage = float(target['active'].sum()) and float(active.sum()) / float(target['active'].sum())
    return zn1, active, coverage


def state_mse(pred, goal, active, gate=7):
    geo = [i for i in range(pred.shape[1]) if i != gate % pred.shape[1]]
    d = (pred - goal).square()
    geo_loss = d[active][:, geo].mean() if active.any() else d.new_zeros(())
    return geo_loss, d[:, gate].mean()


def focal(logit, label, gamma=2.):
    p = logit.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logit, label.float(), reduction='none')
    pt = torch.where(label, p, 1 - p)
    return ((1 - pt) ** gamma * ce).mean()


def rollout(f, ctx, cond, steps, grad_last, generator):
    """Euler ODE from z0 = z_prior + source_std * N(0, 1), as V2Field.sample, with gradients
    through the last `grad_last` steps (earlier steps run without a graph)."""
    z = f.source(ctx['z_prior'], generator).reshape(-1, f.width)
    h = 1. / steps
    for k in range(steps):
        t = torch.tensor(k * h, device=z.device)
        if k < steps - grad_last:
            with torch.no_grad():
                z = z + h * f.velocity(z, t, cond.detach(), ctx['template'])
        else:
            z = z + h * f.velocity(z, t, cond, ctx['template'])
    return z.reshape(-1, f.channels)


def cloudy_slot_label(truth, cells):
    return param.cloudy_cells(truth, LAT).flatten()[cells]


def arm_loss(model, ctx, truth, target, cfg, scales, generator=None):
    """Returns (raw terms (len NAMES), weighted terms, total, diagnostics)."""
    f = model.field
    zero = truth.new_zeros(())
    phys_raw = phys_w = None
    state_geo = state_gate = gate_focal = zero
    diag = {}
    if f.flow:
        if f.voxel:
            zn1, active, cov = voxel_target(f, ctx['cells'], truth)
        else:
            zn1, active, cov = gather_target(f, ctx['cells'], target)
        gi = -1 if f.voxel else 7
        z0 = f.source(ctx['z_prior'], generator)
        keep = active[:, None].expand_as(zn1).clone()
        keep[:, gi] = True
        z1 = torch.where(keep, zn1, z0)
        t = torch.rand((), device=truth.device, generator=generator)
        zt = (1 - t) * z0 + t * z1
        cond = f.flow_condition(ctx['condition'], ctx['z_prior'])
        v = f.velocity(zt.reshape(-1, f.width), t, cond, ctx['template']).reshape(-1, f.channels)
        state_geo, state_gate = state_mse(v, z1 - z0, active, gi)
        diag.update(t=float(t), target_coverage=cov)
        roll = cfg.get('rollout')
        if roll:
            # FM-R: integrate the ODE exactly as at inference (fresh source draw, uniform Euler grid)
            # and apply the G-phys objective (physics + gate focal) to the final state.
            zr = rollout(f, ctx, cond, roll['steps'], roll.get('grad_last', roll['steps']), generator)
            vol, amp, _ = f.render(zr, ctx['cells'])
            phys_raw, phys_w, _ = physics(vol, truth, ctx['coarse'], amp, cfg['physics'], scales)
            phys_w = phys_w * cfg['w_phys']
            label = cloudy_slot_label(truth, ctx['cells'])
            gate_focal = focal(f.gate_logit(zr), label)
            diag.update(rollout_on_k=int((f.gate_logit(zr) > 0).sum()) / 1000)
        elif cfg.get('endpoint') == 'one_step':
            # A4 (FM-R-noroll): FM-R's terminal objective, unchanged, on the one-step endpoint estimate.
            ze = zt + (1 - t) * v
            vol, amp, _ = f.render(ze, ctx['cells'])
            phys_raw, phys_w, _ = physics(vol, truth, ctx['coarse'], amp, cfg['physics'], scales)
            phys_w = phys_w * cfg['w_phys']
            gate_focal = focal(f.gate_logit(ze), cloudy_slot_label(truth, ctx['cells']))
            diag.update(endpoint_on_k=int((f.gate_logit(ze) > 0).sum()) / 1000)
        elif float(t) > cfg['t_phys']:
            vol, amp, _ = f.render(zt + (1 - t) * v, ctx['cells'])
            phys_raw, phys_w, _ = physics(vol, truth, ctx['coarse'], amp, cfg['physics'], scales)
            phys_w = phys_w * cfg['w_phys']
    else:
        zhat = f.single_step(ctx['template'], ctx['condition'], ctx['z_prior'])
        vol, amp, _ = f.render(zhat, ctx['cells'])
        phys_raw, phys_w, _ = physics(vol, truth, ctx['coarse'], amp, cfg['physics'], scales)
        if f.arm == 'gparam':
            zn1, active, cov = gather_target(f, ctx['cells'], target)
            state_geo, state_gate = state_mse(zhat, zn1, active)
            phys_w = phys_w * cfg['w_phys']
            diag.update(target_coverage=cov)
            if cfg.get('w_gate', 0.) > 0:
                # G-param-R (PROTOCOL 6.z.2): FM-R's objective with the flow removed -> same gate focal term
                gate_focal = focal(zhat[:, 7] * param.GATE_ON, cloudy_slot_label(truth, ctx['cells']))
        else:
            # G-phys and G-vox (PROTOCOL 6.z.3 A1): identical objective; gate_logit = zhat[:, 7] * GATE_ON for G-phys
            label = cloudy_slot_label(truth, ctx['cells'])
            gate_focal = focal(f.gate_logit(zhat), label)
    if phys_raw is None:
        phys_raw = phys_w = truth.new_zeros(len(PHYS_NAMES))
    raw = torch.cat((phys_raw, torch.stack((state_geo, state_gate, gate_focal))))
    weighted = torch.cat((phys_w, torch.stack((cfg['w_state'] * state_geo, cfg['w_state'] * state_gate,
                                               cfg['w_gate'] * gate_focal))))
    return raw, weighted, weighted.sum(), diag
