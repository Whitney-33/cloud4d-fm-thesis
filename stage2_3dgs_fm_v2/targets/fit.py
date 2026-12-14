"""Per-scene offline fit of the target Gaussian state z1* on a fixed slot set."""
import time

import torch
from torch.nn import functional as F

from stage2_3dgs_fm_v2.targets import param

DEFAULT = dict(iters=800, lr=.05, lr_end=.002, w_peak=.2, w_lwp=.1, w_box=1., w_prior=1e-3,
               box=3., amp_raw_max=6., prune_g_m3=1e-4, rotate=True, lat=param.V1)
GEOMETRY = [0, 1, 2, 3, 4, 5, 8, 9, 10]


def loss_terms(pred, truth, state, s0, cfg):
    wet = truth > 0
    n = wet.sum().clamp_min(1)
    l1 = (pred - truth).abs().sum() / n
    tpk = truth.amax(-1)
    col = tpk > 0
    peak = ((pred.amax(-1) - tpk).abs() * col).sum() / col.sum().clamp_min(1)
    lwp_err = 25. * (pred.sum(-1) - truth.sum(-1)).abs()
    lwp_cols = col | (pred.amax(-1) > 0)
    # 250 m nominal depth converts column error (kg/m2) to a density scale.
    lwp = (lwp_err * lwp_cols).sum() / lwp_cols.sum().clamp_min(1) / 250.
    geo = state[:, GEOMETRY]
    box = F.relu(geo.abs() - cfg['box']).square().mean() + F.relu(state[:, 6] - cfg['amp_raw_max']).square().mean()
    prior = (state[:, :3].square().sum(-1) + (state[:, 3:6] - s0).square().sum(-1)
             + state[:, 8:].square().sum(-1)).mean()
    # Density terms in g/m3 for well-scaled gradients.
    terms = dict(l1=1000. * l1, peak=1000. * peak, lwp=1000. * lwp, box=box, prior=prior)
    total = (terms['l1'] + cfg['w_peak'] * terms['peak'] + cfg['w_lwp'] * terms['lwp']
             + cfg['w_box'] * box + cfg['w_prior'] * prior)
    return total, terms


def fit_scene(truth, cells, cfg=None, init=None):
    """truth: (200,200,160) kg/m3 FP32 CUDA; cells: flat cell indices to optimise.

    Returns (state with hard gate channel, active mask, info).
    """
    cfg = dict(DEFAULT, **(cfg or {}))
    torch.cuda.synchronize()
    tick = time.monotonic()
    state = (param.init_state(cells, truth, cfg['lat']) if init is None else init.clone()).requires_grad_()
    s0 = param.sigma_raw(cfg['lat'].sigma_init, cfg['lat'])
    opt = torch.optim.Adam([state], lr=cfg['lr'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['iters'], eta_min=cfg['lr_end'])
    frozen = torch.zeros(param.STATE, dtype=torch.bool, device=truth.device)
    frozen[7] = True
    if not cfg['rotate']:
        frozen[8:] = True
    history = []
    for it in range(cfg['iters']):
        opt.zero_grad(set_to_none=True)
        pred = param.render(state, cells, cfg['lat'], rotate=cfg['rotate'], use_gate=False)
        total, terms = loss_terms(pred, truth, state, s0, cfg)
        if not torch.isfinite(total):
            raise FloatingPointError(f'non-finite fit loss at iteration {it}')
        total.backward()
        state.grad[:, frozen] = 0.
        opt.step()
        sched.step()
        if it % 100 == 0 or it == cfg['iters'] - 1:
            history.append(dict(it=it, total=float(total.detach()), **{k: float(v.detach()) for k, v in terms.items()}))
    state = state.detach()
    amp = F.softplus(state[:, 6])
    active = amp >= cfg['prune_g_m3']
    state[:, 7] = torch.where(active, param.GATE_ON, -param.GATE_ON)
    torch.cuda.synchronize()
    info = dict(seconds=time.monotonic() - tick, slots=len(cells), active=int(active.sum()), history=history,
                peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30)
    return state, active, info


def render_target(state, cells, active, cfg=None):
    """Decode with a hard binary gate (the stored FM target semantics)."""
    cfg = dict(DEFAULT, **(cfg or {}))
    keep = active.nonzero()[:, 0]
    return param.render(state[keep], cells[keep], cfg['lat'], rotate=cfg['rotate'], use_gate=False)
