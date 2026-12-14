"""FM v2 shared backbone and the three trained arms (G-phys, G-param, FM).

Shared by every arm (only the head/objective differs):
  * frozen BF16 Stage 1 evidence, original dilated + background anchors;
  * P1 multi-view consistency features (15 pairwise cosines of the six LoftUp maps,
    pair validity, cross-view variance, valid-view fraction) next to the view mean;
  * fresh revision3 sparse encoder (two //2 pools -> 100 m cells, 12 attention blocks)
    plus relative-height features;
  * cs2 decoder: 8 fixed octant sub-Gaussians per 100 m cell (50 m slots), FV1 11-dim
    state each, existence gate multiplies the amplitude;
  * the Stage 1 prior expressed as a normalized slot state z_prior (FM source mean;
    an extra input of the single-step heads, so all arms see the same information);
  * two shifted-window attention blocks after the encoder (G arms) or inside the
    velocity network (FM), so the arms have matching depth.
States are normalized per channel: z = zn * std + mean (gate: zn * GATE_ON).

G-vox (PROTOCOL 6.z.3, ablation A1) is G-phys with only the output representation changed:
each 50 m slot predicts 8 piecewise-constant 25 m voxel values + 1 gate logit (VOX = 9 channels,
gate last) instead of an 11-dim Gaussian state; same head shape, same gate semantics.

FM-R-vox (PROTOCOL 6.z.5, ablation A2) is FM-R (arm 'fmpc' + rollout) with the same voxel slot state
(cfg decoder 'voxel'): the flow runs in the 9-channel voxel state (72 per cell). Source mean z_prior =
the Stage 1 prior in voxel form, with the same information as the Gaussian prior (every sub-voxel = the
slot's mean prior LWC, floor 1e-3 g/m3; gate +-1 from mean > 0); target z1* = the LES voxels of the slot
(floor 1e-3 g/m3) + gate +-1 from any LES voxel > 0 (no fitting needed). Values use the Gaussian amplitude
channel's normalization (channel 6), so both representations share the same state scale.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs.models.field import OnlineGaussian as BaseModel
from stage2_3dgs.revision3.field import relative_features
from stage2_3dgs_fm_v2.targets import param
from stage2_3dgs_fm_v2.targets.param import GATE_ON, STATE
from stage2_3dgs.paths import S1
from models import Stage2_3DRefine
from evaluate_real import GRID
import sparse as sp
from sparse import SparseTensor
from sparse.transformer.blocks import SparseTransformerBlock

FORMAT = 'cloud4d-fm-v2'
LAT = param.Lattice(2, .5, 2.1)
SUB = 8
WIDTH = SUB * STATE  # 88 per 100 m cell
PAIRS = [(i, j) for i in range(6) for j in range(i + 1, 6)]
MV = 2 * len(PAIRS) + 2  # 32
OCTANTS = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
VOX = 9  # G-vox per-slot channels: 8 sub-voxel log-LWC (same order as OCTANTS) + gate logit
FLOOR_G_M3 = 1e-3  # empty-value floor of the prior and of the voxel target (as prior_state)


def window_blocks():
    return nn.ModuleList([SparseTransformerBlock(384, 6, attn_mode='windowed', window_size=8,
                                                 shift_window=(s,) * 3, mlp_ratio=2.) for s in (0, 4)])


def mlp_head(out):
    head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 256), nn.SiLU(), nn.Linear(256, out))
    nn.init.normal_(head[-1].weight, std=1e-3)
    nn.init.zeros_(head[-1].bias)
    return head


def prior_field(prior):
    """Stage 1 columns -> voxel LWC (kg/m3): LWP spread uniformly over [CBH, CBH+thickness]."""
    cbh, thick, lwp = prior  # km, km, kg/m2
    z = (torch.arange(160, device=prior.device) + .5) * 25.
    lo = cbh.clamp_min(0) * 1000.
    hi = lo + thick.clamp_min(0) * 1000.
    inside = (z >= lo[..., None]) & (z < hi[..., None]) & (lwp[..., None] > 1e-4)
    depth = (inside.sum(-1, keepdim=True) * 25.).clamp_min(25.)
    return torch.where(inside, lwp[..., None] / depth, 0.)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        base = Stage2_3DRefine(2, GRID, (25,) * 3, 384)
        self.visual_projection = base.downsample_dino
        self.mv_projection = nn.Sequential(nn.Linear(MV, 32), nn.SiLU(), nn.Linear(32, 16))
        self.embed = sp.SparseLinear(1 + 16 + 16, base.sparse_3d_cnn.input_layer.out_features)
        self.encoder = base.sparse_3d_cnn.input_blocks
        self.position = base.sparse_3d_cnn.pos_embedder
        self.blocks = base.sparse_3d_cnn.blocks
        self.height = nn.Linear(2, 384)
        nn.init.normal_(self.height.weight, std=.01)
        nn.init.zeros_(self.height.bias)

    def forward(self, xyz, appearance, mv, visible, coarse, dtype):
        app = self.visual_projection(appearance) * visible[:, None]
        multi = self.mv_projection(mv) * visible[:, None]
        coords = torch.cat((torch.zeros_like(xyz[:, :1]), xyz), 1).int()
        h = SparseTensor(torch.cat((coarse[tuple(xyz.T)][:, None], app / 16, multi), 1), coords)
        h._scale = (4, 4, 4)
        h = self.embed(h)
        for block in self.encoder:
            h = block(h)
        h = h + self.position(h.coords[:, 1:]).to(h.dtype)
        with torch.autocast('cuda', dtype=dtype):
            for block in self.blocks:
                h = block(h)
        condition = h.feats.float() + self.height(relative_features(coarse, h.coords[:, 1:]))
        return h, condition


class Velocity(nn.Module):
    """v(z_t, t; c) on the 100 m cell graph; 88 channels per cell."""

    def __init__(self, width=WIDTH):
        super().__init__()
        self.state = nn.Linear(width, 384)
        self.time = nn.Sequential(nn.Linear(32, 384), nn.SiLU(), nn.Linear(384, 384))
        self.blocks = window_blocks()
        self.head = mlp_head(width)
        self.register_buffer('frequencies', torch.exp(-math.log(1000.) * torch.arange(16) / 15), persistent=False)

    def forward(self, x, t, condition, template):
        t = torch.as_tensor(t, device=x.device, dtype=torch.float32).reshape(-1)[:1]
        angle = t[:, None] * self.frequencies[None] * 100.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = template.replace(condition + self.state(x.float()) + self.time(torch.cat((angle.sin(), angle.cos()), -1)))
            for block in self.blocks:
                h = block(h)
        with torch.autocast('cuda', enabled=False):
            return self.head(h.feats.float())


class V2Field(nn.Module):
    def __init__(self, arm, norm_mean, norm_std, source_std=1., voxel=False):
        super().__init__()
        if arm not in ('gphys', 'gparam', 'fm', 'fmpc', 'gvox'):
            raise ValueError(arm)
        if voxel and arm != 'fmpc':
            raise ValueError('decoder voxel is only defined for fmpc (FM-R-vox); use arm gvox for G-vox')
        self.arm = arm
        self.flow = arm in ('fm', 'fmpc')
        self.voxel = arm == 'gvox' or voxel
        self.channels = VOX if self.voxel else STATE
        self.width = SUB * self.channels
        # z_prior lives in the flow's own state space; G-vox keeps the Gaussian prior as a plain input
        self.vox_prior = self.voxel and self.flow
        self.prior_width = self.width if self.vox_prior else WIDTH
        self.backbone = Backbone()
        mean = torch.as_tensor(norm_mean, dtype=torch.float32).clone()
        std = torch.as_tensor(norm_std, dtype=torch.float32).clone()
        mean[7], std[7] = 0., GATE_ON
        self.register_buffer('norm_mean', mean)
        self.register_buffer('norm_std', std)
        self.source_std = source_std
        self.condition_dropout = .1
        self.condition_noise = .05
        if self.flow:
            self.velocity = Velocity(self.width)
            if arm == 'fmpc':
                # fmpc: the velocity sees the Stage 1 prior state explicitly, exactly as the
                # single-step arms do through prior_input (fm v1 only saw it inside noisy z_t).
                self.prior_input = nn.Linear(self.prior_width, 384)
        else:
            self.prior_input = nn.Linear(WIDTH, 384)
            self.refine = window_blocks()
            self.head = mlp_head(SUB * self.channels)

    # --- state utilities -------------------------------------------------
    def normalize(self, z):
        return (z - self.norm_mean) / self.norm_std

    def denormalize(self, zn):
        return zn * self.norm_std + self.norm_mean

    @staticmethod
    def sub_cells(template):
        c = template.coords[:, 1:].long()
        sub = 2 * c[:, None, :] + OCTANTS.to(c.device)[None]
        return param.cell_index(sub.reshape(-1, 3), LAT)

    def value_norm(self, g_m3):
        """Voxel LWC (g/m3, floored) -> normalized value channel (Gaussian amplitude normalization)."""
        return (param.softplus_inv(g_m3.clamp_min(FLOOR_G_M3)) - self.norm_mean[6]) / self.norm_std[6]

    def prior_state(self, prior_vol, cells):
        """Stage 1 prior (kg/m3 voxel field) -> normalized (M, 11) slot state (FM-R-vox: (M, 9))."""
        mean = param.cell_mean(prior_vol, LAT).flatten()[cells] * 1000.
        if self.vox_prior:
            z = self.value_norm(mean)[:, None].expand(-1, SUB)
            return torch.cat((z, torch.where(mean > 0, 1., -1.)[:, None]), 1)
        z = torch.zeros((len(cells), STATE), device=prior_vol.device)
        z[:, 3:6] = param.sigma_raw(LAT.sigma_init, LAT)
        z[:, 6] = param.softplus_inv(mean.clamp_min(1e-3))
        z[:, 7] = torch.where(mean > 0, GATE_ON, -GATE_ON)
        return self.normalize(z)

    def gate_logit(self, zn):
        """Raw existence-gate logit per slot (both representations)."""
        return zn[:, -1] * GATE_ON if self.voxel else zn[:, 7] * GATE_ON

    def active_slots(self, zn):
        return int((self.gate_logit(zn) > 0).sum())

    def render_voxel(self, zn, cells, hard_gate=None):
        """G-vox: slot (8 values + gate) -> its 2x2x2 native 25 m voxels; no overlap, no spill."""
        zn = zn.float()
        gate = self.gate_logit(zn).sigmoid()
        value = F.softplus(zn[:, :SUB] * self.norm_std[6] + self.norm_mean[6]) / 1000. * gate[:, None]
        if hard_gate is not None:
            keep = gate >= hard_gate
            value, cells = value[keep], cells[keep]
        if len(cells) == 0:
            return zn.new_zeros(param.SHAPE), value.reshape(-1), gate
        vox = (2 * param.cell_coords(cells, LAT)[:, None, :] + OCTANTS.to(cells.device)[None]).reshape(-1, 3)
        vol = zn.new_zeros(param.SHAPE).index_put(tuple(vox.T), value.reshape(-1))
        return vol, value.reshape(-1), gate

    def render(self, zn, cells, hard_gate=None):
        if self.voxel:
            return self.render_voxel(zn, cells, hard_gate)
        z = self.denormalize(zn)
        center, sigma, rotation, amplitude = param.decode(z, cells, LAT, rotate=True, use_gate=True)
        gate = z[:, 7].sigmoid()
        if hard_gate is not None:
            keep = gate >= hard_gate
            center, sigma, rotation, amplitude = (x[keep] for x in (center, sigma, rotation, amplitude))
        if len(amplitude) == 0:
            return zn.new_zeros(param.SHAPE), amplitude, gate
        return param.RotatedSplat.apply(center, sigma, rotation, amplitude), amplitude, gate

    def regularize(self, condition):
        if self.training:
            condition = F.dropout(condition, self.condition_dropout)
            condition = condition + self.condition_noise * condition.detach().std() * torch.randn_like(condition)
        return condition

    # --- arms --------------------------------------------------------------
    def single_step(self, template, condition, z_prior):
        x = condition + self.prior_input(z_prior.reshape(-1, self.prior_width))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = template.replace(x)
            for block in self.refine:
                h = block(h)
        with torch.autocast('cuda', enabled=False):
            return self.head(h.feats.float()).reshape(-1, self.channels)

    def flow_condition(self, condition, z_prior):
        if self.arm == 'fmpc':
            return condition + self.prior_input(z_prior.reshape(-1, self.prior_width))
        return condition

    def source(self, z_prior, generator=None, std=None):
        std = self.source_std if std is None else std
        if std == 0:
            return z_prior.clone()
        noise = torch.randn(z_prior.shape, device=z_prior.device, generator=generator)
        return z_prior + std * noise

    @torch.no_grad()
    def sample(self, template, condition, z_prior, steps=4, method='euler', generator=None, std=None):
        from flow_matching.solver import ODESolver
        condition = self.flow_condition(condition, z_prior)
        z0 = self.source(z_prior, generator, std).reshape(-1, self.width)
        solver = ODESolver(velocity_model=self.velocity)
        grid = torch.linspace(0, 1, steps + 1, device=z0.device)
        z1 = solver.sample(x_init=z0, step_size=1. / steps, method=method, time_grid=grid,
                           condition=condition, template=template)
        return z1.reshape(-1, self.channels)


class OnlineV2(BaseModel):
    def __init__(self, arm, norm_mean, norm_std, stage1_path=S1, source_std=1., infer_source_std=None,
                 proposal=None, voxel=False):
        super().__init__(stage1_path)
        self.field = V2Field(arm, norm_mean, norm_std, source_std, voxel)
        # optional learned anchor proposals (dict(path, tau)); None = rule anchors only (unchanged behaviour)
        self.proposer = None
        if proposal:
            from stage2_3dgs_fm_v2.models.proposal import Proposer
            self.proposer = Proposer(proposal['path'], proposal['tau'])
        self.last_proposed = 0
        # inference source noise (None = training source_std); fmpc selects with 0 (deterministic)
        self.infer_source_std = infer_source_std
        self.hard_gate = .5
        self.steps = 4

    @torch.no_grad()
    def evidence(self, images, uv, valid, mixed=True):
        """As the original evidence, plus P1 multi-view consistency features."""
        maps = []
        hook = self.frozen.downsample_dino.register_forward_pre_hook(lambda m, a: maps.append(a[0].permute(0, 3, 1, 2)))
        try:
            with torch.autocast('cuda', dtype=self.dtype, enabled=mixed):
                occ, cbh, thick, lwp, _ = self.frozen(uv, images, valid, fp32_sampling=True)
        finally:
            hook.remove()
        from models import make_binary_cloud
        from stage2_3dgs.ops.anchors import anchor_ids, coordinates
        cbh, thick, lwp = cbh.float(), thick.float(), lwp.float()
        coarse = make_binary_cloud(lwp, occ.float(), cbh, thick, *GRID, voxel_size=25)[0, 0]
        prior = torch.cat((cbh, thick, lwp), 1)[0]
        xyz = coordinates(anchor_ids(prior))
        if self.proposer is not None:
            extra, self.last_proposed = self.proposer.seeds(maps, uv, valid, occ, cbh, thick, lwp)
            xyz = torch.cat((xyz, extra.to(xyz.dtype)))
        x, y, z = xyz.T
        good = valid[0, :, x, y, z]
        grids = torch.where(good[:, :, None, None], uv[0, :, x, y, z, :].reshape(6, -1, 1, 2), 0.)
        feats = torch.stack([F.grid_sample(f.float(), grids[i:i + 1], align_corners=False)[0, :, :, 0].T
                             for i, f in enumerate(maps)]) * good[:, :, None]          # (6, N, 384)
        count = good.sum(0).clamp_min(1)
        mean = feats.sum(0) / count[:, None]
        unit = F.normalize(feats, dim=-1)
        cos = torch.stack([(unit[i] * unit[j]).sum(-1) for i, j in PAIRS], -1)
        pair = torch.stack([good[i] & good[j] for i, j in PAIRS], -1).float()
        var = (((feats - mean) * good[:, :, None]).square().sum(0) / count[:, None]).mean(-1, keepdim=True)
        var = var / (mean.square().mean(-1, keepdim=True) + 1e-6)
        mv = torch.cat((cos * pair, pair, var.clamp(max=10.), (good.sum(0, keepdim=True).T / 6.)), -1)
        return xyz, mean, mv, good.any(0), coarse, prior

    def encode(self, images, uv, valid):
        xyz, mean, mv, visible, coarse, prior = self.evidence(images, uv, valid)
        template, condition = self.field.backbone(xyz, mean, mv, visible, coarse, self.dtype)
        condition = self.field.regularize(condition)
        cells = self.field.sub_cells(template)
        z_prior = self.field.prior_state(prior_field(prior), cells)
        return dict(template=template, condition=condition, cells=cells, z_prior=z_prior, coarse=coarse,
                    xyz=xyz, prior=prior)

    @torch.no_grad()
    def predict(self, images, uv, valid, steps=None, generator=None, samples=1, std=None):
        """Inference volume (kg/m3), hard gate pruning. FM: median over `samples` ODE samples."""
        ctx = self.encode(images, uv, valid)
        f = self.field
        if f.flow:
            std = self.infer_source_std if std is None else std
            vols = []
            for _ in range(samples):
                zn = f.sample(ctx['template'], ctx['condition'], ctx['z_prior'], steps or self.steps,
                              generator=generator, std=std)
                vols.append(f.render(zn, ctx['cells'], self.hard_gate)[0])
            vol = vols[0] if samples == 1 else torch.stack(vols).median(0).values
            return vol, ctx, zn
        zn = f.single_step(ctx['template'], ctx['condition'], ctx['z_prior'])
        return f.render(zn, ctx['cells'], self.hard_gate)[0], ctx, zn

    def scene(self, images, uv, valid):
        vol, ctx, zn = self.predict(images, uv, valid)
        return vol, zn, ctx['coarse']
