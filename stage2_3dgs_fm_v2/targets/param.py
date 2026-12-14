"""Canonical slot lattice and the FM v1-compatible 11-dim Gaussian state.

State channels (raw, unconstrained):
  0:3  centre offset  -> cs*(c+.5+.4*tanh)       (+-0.4 cell)
  3:6  scale          -> smin+span*sigmoid        (native voxels)
  6    log amplitude  -> softplus(.)/1000 kg/m3   (head scale g/m3)
  7    gate logit     -> sigmoid
  8:11 rotation vec   -> identity-centred quaternion
Coordinates are native 25 m voxel units; the volume is (200, 200, 160).

`Lattice(cs=4, smin=1, span=1.6)` is exactly the revision3 / FM v1 decoder: one
Gaussian per 100 m encoder cell. `cs=2` places one Gaussian per 50 m octant of each
encoder cell (8 fixed sub-slots, still free of permutation ambiguity).
"""
from dataclasses import dataclass, asdict
import math

import torch
from torch.nn import functional as F

import stage2_3dgs_fm_v2  # noqa: F401  (path setup)
from stage2_3dgs_fm.ops.splat import RotatedSplat, rotation_matrix

SHAPE = (200, 200, 160)
STATE = 11
GATE_ON = 4.59511985  # sigmoid = 0.99


@dataclass(frozen=True)
class Lattice:
    cs: int = 4          # native voxels per slot cell
    smin: float = 1.     # voxels
    span: float = 1.6    # voxels

    @property
    def cells(self):
        return tuple(n // self.cs for n in SHAPE)

    @property
    def sigma_init(self):
        # Neighbouring Gaussians at spacing cs sum to ~1 when sigma ~ 0.4*cs.
        return min(max(.4 * self.cs, self.smin + .05 * self.span), self.smin + .95 * self.span)

    def dict(self):
        return asdict(self)


V1 = Lattice()


def cell_index(c, lat=V1):
    c = c.long()
    n = lat.cells
    return (c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2]


def cell_coords(idx, lat=V1):
    idx = idx.long()
    n = lat.cells
    return torch.stack((idx // (n[1] * n[2]), idx // n[2] % n[1], idx % n[2]), -1)


def cloudy_cells(truth, lat=V1):
    return F.max_pool3d((truth > 0).float()[None, None], lat.cs)[0, 0] > 0


def cell_mean(truth, lat=V1):
    return F.avg_pool3d(truth[None, None], lat.cs)[0, 0]


def dilate(mask, r=1):
    return F.max_pool3d(mask.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0


def anchor_mask(xyz, lat=V1):
    """Native anchor voxels -> boolean slot mask. The encoder emits 100 m cells (two //2
    pools); every sub-slot of an emitted encoder cell is reachable."""
    enc = torch.zeros(tuple(n // 4 for n in SHAPE), dtype=torch.bool, device=xyz.device)
    c = xyz.long() // 4
    enc[c[:, 0], c[:, 1], c[:, 2]] = True
    r = 4 // lat.cs
    return enc.repeat_interleave(r, 0).repeat_interleave(r, 1).repeat_interleave(r, 2)


def sigma_raw(sigma, lat=V1):
    p = (sigma - lat.smin) / lat.span
    return math.log(p / (1. - p))


def softplus_inv(y):
    return torch.where(y > 20., y, torch.log(torch.expm1(y.clamp_min(1e-6))))


def init_state(cells, truth, lat=V1):
    """Neutral geometry, amplitude from the cell's mean LWC (g/m3)."""
    z = torch.zeros((len(cells), STATE), device=truth.device)
    z[:, 3:6] = sigma_raw(lat.sigma_init, lat)
    mean = cell_mean(truth, lat).flatten()[cells] * 1000.
    z[:, 6] = softplus_inv(mean.clamp_min(.02))
    z[:, 7] = GATE_ON
    return z


def decode(state, cells, lat=V1, rotate=True, use_gate=True):
    """Return (centre, sigma, rotation, amplitude kg/m3) in FP32."""
    state = state.float()
    c = cell_coords(cells, lat).float()
    center = lat.cs * (c + .5 + .4 * state[:, :3].tanh())
    sigma = lat.smin + lat.span * state[:, 3:6].sigmoid()
    amplitude = F.softplus(state[:, 6]) / 1000.
    if use_gate:
        amplitude = amplitude * state[:, 7].sigmoid()
    if rotate:
        rotation = rotation_matrix(state[:, 8:11])
    else:
        rotation = torch.eye(3, device=state.device).expand(len(state), 3, 3)
    return center.contiguous(), sigma.contiguous(), rotation.contiguous(), amplitude.contiguous()


def render(state, cells, lat=V1, **kw):
    if len(cells) == 0:
        return torch.zeros(SHAPE, device=state.device)
    return RotatedSplat.apply(*decode(state, cells, lat, **kw))
