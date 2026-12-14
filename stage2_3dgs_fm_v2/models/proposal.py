"""Learned anchor proposal head (Stage 2 side; Stage 1 stays frozen).

Every 100 m encoder cell of the full 5 x 5 x 4 km grid (50 x 50 x 40 = 100,000 cells) gets a
cloud probability from multi-view image evidence plus the frozen Stage 1 maps, through a
small dense 3D CNN (no transformer). Cells above a threshold are added to the rule-based
Stage 1 anchors, so Stage 2 can place Gaussians where Stage 1 predicted LWP = 0.

Evidence per cell centre (voxel 4c+2): the same quantities OnlineV2.evidence uses —
6-view mean of the captured LoftUp/DINO maps (384) and the 32 P1 multi-view features —
plus 8 Stage 1 features (LWP, occupancy probability, base/top, inside-range flag,
relative height, cell height, rule-anchor flag).
"""
import torch
from torch import nn
from torch.nn import functional as F

from stage2_3dgs_fm_v2.models.field import PAIRS

CELLS = (50, 50, 40)
VOX = 4                      # 25 m voxels per 100 m cell
S1_FEATS = 8


def cell_centres(device):
    i = torch.arange(50, device=device) * VOX + 2
    k = torch.arange(40, device=device) * VOX + 2
    return torch.stack(torch.meshgrid(i, i, k, indexing='ij'), -1).reshape(-1, 3)     # (100000, 3) voxel ids


def rule_cells(prior):
    """Rule-based anchors (stage2_3dgs.ops.anchors.anchor_ids) as a (50, 50, 40) encoder-cell mask."""
    from stage2_3dgs.ops.anchors import anchor_ids, coordinates
    xyz = coordinates(anchor_ids(prior)).long() // VOX
    m = torch.zeros(CELLS, dtype=torch.bool, device=prior.device)
    m[xyz[:, 0], xyz[:, 1], xyz[:, 2]] = True
    return m


@torch.no_grad()
def dense_evidence(frozen, images, uv, valid, dtype=torch.bfloat16):
    """Frozen Stage 1 forward + per-cell evidence. Returns (features (C, 50, 50, 40), prior (3, 200, 200))."""
    maps = []
    hook = frozen.downsample_dino.register_forward_pre_hook(lambda m, a: maps.append(a[0].permute(0, 3, 1, 2)))
    try:
        with torch.autocast('cuda', dtype=dtype):
            occ, cbh, thick, lwp, _ = frozen(uv, images, valid, fp32_sampling=True)
    finally:
        hook.remove()
    return cell_features(maps, uv, valid, occ, cbh, thick, lwp)


@torch.no_grad()
def cell_features(maps, uv, valid, occ, cbh, thick, lwp):
    """Per-cell evidence from an already-run Stage 1 forward (captured maps + its 2D outputs)."""
    cbh, thick, lwp, p = cbh.float()[0, 0], thick.float()[0, 0], lwp.float()[0, 0], occ.float()[0, 0].sigmoid()
    prior = torch.stack((cbh, thick, lwp))
    xyz = cell_centres(lwp.device)
    x, y, z = xyz.T
    good = valid[0, :, x, y, z]                                                        # (6, N)
    grids = torch.where(good[:, :, None, None], uv[0, :, x, y, z, :].reshape(6, -1, 1, 2), 0.)
    feats = torch.stack([F.grid_sample(f.float(), grids[i:i + 1], align_corners=False)[0, :, :, 0].T
                         for i, f in enumerate(maps)]) * good[:, :, None]              # (6, N, 384)
    count = good.sum(0).clamp_min(1)
    mean = feats.sum(0) / count[:, None]
    unit = F.normalize(feats, dim=-1)
    cos = torch.stack([(unit[i] * unit[j]).sum(-1) for i, j in PAIRS], -1)
    del unit
    pair = torch.stack([good[i] & good[j] for i, j in PAIRS], -1).float()
    var = (((feats - mean) * good[:, :, None]).square().sum(0) / count[:, None]).mean(-1, keepdim=True)
    var = var / (mean.square().mean(-1, keepdim=True) + 1e-6)
    del feats
    mv = torch.cat((cos * pair, pair, var.clamp(max=10.), (good.sum(0, keepdim=True).T / 6.)), -1)   # (N, 32)
    # Stage 1 features on 100 m columns
    pool = lambda v: F.avg_pool2d(v[None, None], VOX)[0, 0]                           # noqa: E731
    wet = lwp > 1e-4
    base_m = torch.where(wet, cbh * 1000, 4000.)
    top_m = torch.where(wet, (cbh + thick) * 1000, 0.)
    lo = -F.max_pool2d(-base_m[None, None], VOX)[0, 0]
    hi = F.max_pool2d(top_m[None, None], VOX)[0, 0]
    zc = (torch.arange(40, device=lwp.device) * VOX + 2.5) * 25.
    col_lwp = torch.log1p(pool(lwp) * 1000.)[..., None].expand(*CELLS)
    col_p = pool(p)[..., None].expand(*CELLS)
    inside = ((zc >= lo[..., None] - 150) & (zc <= hi[..., None] + 150)).float()
    has = (hi > lo)[..., None]
    rel = torch.where(has, (zc - lo[..., None]) / (hi - lo).clamp_min(50.)[..., None], torch.full_like(inside, -2.))
    s1 = torch.stack((col_lwp, col_p, (lo / 4000.)[..., None].expand(*CELLS), (hi / 4000.)[..., None].expand(*CELLS),
                      inside, rel.clamp(-2, 3), (zc / 4000.).expand(*CELLS), rule_cells(prior).float()))
    dense = lambda t: t.T.reshape(-1, *CELLS)                                          # noqa: E731
    return torch.cat((dense(mean), dense(mv), s1)), prior


class ProposalHead(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.visual = nn.Conv3d(384, width, 1)
        c = width + 32 + S1_FEATS

        def block(i, o, d):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.SiLU())
        self.body = nn.Sequential(block(c, width, 1), block(width, width, 2), block(width, width, 4),
                                  block(width, width, 1))
        self.out = nn.Conv3d(width, 1, 1)
        nn.init.constant_(self.out.bias, -3.)

    def forward(self, feats):
        """feats (C, 50, 50, 40) -> logits (50, 50, 40)."""
        x = feats[None]
        x = torch.cat((self.visual(x[:, :384]), x[:, 384:]), 1)
        return self.out(self.body(x))[0, 0]


def cell_labels(gt):
    """Truth: any LWC > 0 inside the 100 m cell."""
    return F.max_pool3d((gt > 0).float()[None, None], VOX)[0, 0] > 0


class Proposer(nn.Module):
    """Frozen trained head + threshold: extra 50 m seed voxels for cells with p > tau outside the rule anchors."""

    def __init__(self, path, tau):
        super().__init__()
        self.head = ProposalHead()
        self.head.load_state_dict(torch.load(path, map_location='cpu')['head'])
        self.head.requires_grad_(False).eval()
        self.tau = float(tau)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def seeds(self, maps, uv, valid, occ, cbh, thick, lwp):
        feats, prior = cell_features(maps, uv, valid, occ, cbh, thick, lwp)
        new = (self.head(feats).sigmoid() > self.tau) & ~rule_cells(prior)
        c = new.nonzero()                                                              # (K, 3) cells
        off = torch.tensor([[i, j, k] for i in (1, 3) for j in (1, 3) for k in (1, 3)], device=c.device)
        return (c[:, None, :] * VOX + off[None]).reshape(-1, 3), int(len(c))
