"""Original dilated and background anchors with optional relative-height head inputs."""
import torch
from torch import nn
from torch.nn import functional as F

from stage2_3dgs.models import field as original
from stage2_3dgs.paths import S1

FORMAT = "cloud4d-gaussian-peak-v3"


@torch.no_grad()
def relative_features(coarse, cell_ids):
    """Height within occupied coarse voxel faces; average the four central XY columns."""
    wet = coarse > 0
    altitude = torch.arange(coarse.shape[-1], device=coarse.device)
    bottom = torch.where(wet, altitude, coarse.shape[-1]).amin(-1)
    top = torch.where(wet, altitude + 1, 0).amax(-1)
    # Original encoder outputs one cell per 4 native voxels. Its physical centre
    # falls at the intersection of the four equidistant central native columns.
    centers = 4 * cell_ids.long() + 2
    dx = centers.new_tensor([-1, -1, 0, 0])
    dy = centers.new_tensor([-1, 0, -1, 0])
    x, y = centers[:, 0:1] + dx, centers[:, 1:2] + dy
    lo, hi = bottom[x, y], top[x, y]
    valid = hi > lo
    count = valid.sum(-1).clamp_min(1)
    base = (lo * valid).sum(-1) / count
    depth = ((hi - lo) * valid).sum(-1) / count
    have_prior = valid.any(-1)
    position = ((centers[:, 2] - base) / depth.clamp_min(1.)).clamp(-1., 2.)
    return torch.stack((have_prior.float(), torch.where(have_prior, position, 0.)), -1)


class RelativeHeightField(nn.Module):
    def __init__(self, field):
        super().__init__()
        for name, module in field.named_children():
            setattr(self, name, module)
        linear = self.head[1]
        # Equal initial predictions and RNG streams for the original and expanded heads.
        with torch.random.fork_rng(devices=[]):
            expanded = nn.Linear(linear.in_features + 2, linear.out_features)
        with torch.no_grad():
            expanded.weight[:, :-2].copy_(linear.weight)
            expanded.weight[:, -2:].zero_()
            expanded.bias.copy_(linear.bias)
        self.head[1] = expanded

    def forward(self, xyz, appearance, visible, coarse, dtype):
        app = self.visual_projection(appearance) * visible[:, None]
        coords = torch.cat((torch.zeros_like(xyz[:, :1]), xyz), dim=1).int()
        h = original.SparseTensor(torch.cat((coarse[tuple(xyz.T)][:, None], app / 16), dim=1), coords)
        h._scale = (4, 4, 4)
        h = self.embed(h)
        for block in self.encoder:
            h = block(h)
        h = h + self.position(h.coords[:, 1:]).to(h.dtype)
        with torch.autocast("cuda", dtype=dtype):
            for block in self.blocks:
                h = block(h)
        with torch.autocast("cuda", enabled=False):
            features = self.head[0](h.feats.float())
            inputs = torch.cat((features, relative_features(coarse, h.coords[:, 1:])), dim=1)
            raw = self.head[3](self.head[2](self.head[1](inputs)))
            center = 4 * (h.coords[:, 1:].float() + .5 + .4 * raw[:, :3].tanh())
            sigma = 1. + 1.6 * raw[:, 3:6].sigmoid()
            amplitude = F.softplus(raw[:, 6]) / 1000.
            return original.Splat.apply(center, sigma, amplitude), amplitude


class OnlineGaussian(original.OnlineGaussian):
    def __init__(self, stage1_path=S1, *, relative_height=False):
        super().__init__(stage1_path)
        self.relative_height = relative_height
        if relative_height:
            self.field = RelativeHeightField(self.field)


def export(model, step, cutoff):
    return dict(format=FORMAT, field=model.field.state_dict(), relative_height=model.relative_height,
                step=step, cutoff_kg_m3=cutoff / 1000.)


def load_best(stage1_path, stage2_path):
    state = torch.load(stage2_path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT or type(state["relative_height"]) is not bool:
        raise ValueError("Invalid revision 3 checkpoint")
    model = OnlineGaussian(stage1_path, relative_height=state["relative_height"])
    model.field.load_state_dict(state["field"], strict=True)
    model.cutoff_kg_m3 = state["cutoff_kg_m3"]
    return model
