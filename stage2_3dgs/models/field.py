"""Full-scene Cloud4D Gaussian Stage 2. Densities use kg/m³, columns kg/m²."""
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from stage2_3dgs.paths import ROOT, S1
from stage2_3dgs.ops.anchors import anchor_ids, coordinates
from stage2_3dgs.ops.splat import Splat
from models import Stage1_2D, Stage2_3DRefine, make_binary_cloud
from sparse import SparseTensor
from evaluate_real import GRID, RANGES

FORMAT = 'cloud4d-gaussian-fullscene-v1'


class FullField(nn.Module):
    def __init__(self):
        super().__init__()
        base = Stage2_3DRefine(2, GRID, (25,)*3, 384)
        self.visual_projection = base.downsample_dino
        self.embed = base.sparse_3d_cnn.input_layer
        self.encoder = base.sparse_3d_cnn.input_blocks
        self.position = base.sparse_3d_cnn.pos_embedder
        self.blocks = base.sparse_3d_cnn.blocks
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384,128), nn.SiLU(), nn.Linear(128,7))
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[6] = -2.6

    def forward(self, xyz, appearance, visible, coarse, dtype):
        app = self.visual_projection(appearance) * visible[:,None]
        coords = torch.cat((torch.zeros_like(xyz[:,:1]),xyz),dim=1).int()
        h = SparseTensor(torch.cat((coarse[tuple(xyz.T)][:,None],app/16),dim=1), coords)
        h._scale = (4,4,4)
        h = self.embed(h)
        for block in self.encoder:
            h = block(h)
        h = h+self.position(h.coords[:,1:]).to(h.dtype)
        with torch.autocast('cuda',dtype=dtype):
            for block in self.blocks:
                h = block(h)
        with torch.autocast('cuda', enabled=False):
            raw = self.head(h.feats.float())
            center = 4*(h.coords[:,1:].float()+.5+.4*raw[:,:3].tanh())
            sigma = 1.+1.6*raw[:,3:6].sigmoid()  # 25–65 m, 3 sigma <= 7.8 voxels
            amp = F.softplus(raw[:,6])/1000.  # head scale in g/m³, exported amplitudes in kg/m³
            return Splat.apply(center,sigma,amp), amp


class OnlineGaussian(nn.Module):
    def __init__(self, stage1_path=S1):
        super().__init__()
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA BF16 is required for this experiment')
        self.dtype = torch.bfloat16
        hub_load = torch.hub.load
        repos = {'facebookresearch/dinov2':'facebookresearch_dinov2_main',
                 'andrehuang/loftup':'andrehuang_loftup_main'}
        def local(repo, name, **kwargs):
            return hub_load(str(ROOT/'.cache/torch/hub'/repos[repo]),name,source='local',pretrained=False)
        with patch.object(torch.hub,'load',local):
            self.frozen = Stage1_2D(GRID,(25,)*3,RANGES,2)
        self.frozen.load_state_dict(torch.load(stage1_path,map_location='cpu',weights_only=True)['model_state_dict'])
        self.frozen.requires_grad_(False).eval()
        self.field = FullField()
        self.cutoff_kg_m3 = 0.

    def train(self, mode=True):
        super().train(mode)
        self.frozen.eval()
        return self

    @torch.no_grad()
    def evidence(self, images, uv, valid, mixed=True):
        # Capture the six LoftUp maps for this single forward. Reuse both the images
        # and the sensor geometry that produced the coarse field; never write features.
        maps = []
        def retain(module, args):
            maps.append(args[0].permute(0,3,1,2))
        hook = self.frozen.downsample_dino.register_forward_pre_hook(retain)
        try:
            with torch.autocast('cuda',dtype=self.dtype,enabled=mixed):
                occ, cbh, thick, lwp, _ = self.frozen(uv,images,valid,fp32_sampling=True)
        finally:
            hook.remove()
        cbh,thick,lwp = cbh.float(),thick.float(),lwp.float()
        # The official occupancy logits are a constant positive placeholder.
        coarse = make_binary_cloud(lwp,occ.float(),cbh,thick,*GRID,voxel_size=25)[0,0]
        prior = torch.cat((cbh,thick,lwp),dim=1)[0]
        xyz = coordinates(anchor_ids(prior))
        x,y,z = xyz.T
        good = valid[0,:,x,y,z]
        grids = uv[0,:,x,y,z,:].reshape(6,-1,1,2)
        grids = torch.where(good[:,:,None,None],grids,0.)
        raw = torch.zeros((len(x),384),device=xyz.device)
        for i, feature in enumerate(maps):
            sampled = F.grid_sample(feature.float(),grids[i:i+1],align_corners=False)[0,:,:,0].T
            raw.add_(sampled*good[i,:,None])
        return xyz, raw/good.sum(0).clamp_min(1)[:,None],good.any(0),coarse,prior

    def scene(self, images, uv, valid):
        xyz,raw,visible,coarse,_ = self.evidence(images,uv,valid)
        vol,amps = self.field(xyz,raw,visible,coarse,self.dtype)
        return vol,amps,coarse

    def forward(self, images, left_plucker_rays, right_plucker_rays, depths,
                projection_indices, valid_projection_indices, grid_depths, *,
                right_images, right_projection_indices, right_valid_projection_indices, **kwargs):
        if images.shape[:2] != (1,3) or right_images.shape[:2] != (1,3):
            raise ValueError('Expected a single six-camera scene')
        vol,_,_ = self.scene(torch.cat((images,right_images),1),
                             torch.cat((projection_indices,right_projection_indices),1),
                             torch.cat((valid_projection_indices,right_valid_projection_indices),1))
        # The LES-selected cutoff applies only to the strict-evaluation export.
        return {'pred_vol':vol[None], 'output_vol': torch.where(vol>self.cutoff_kg_m3,vol,0.)[None]}


def load_best(stage1_path, stage2_path):
    ck = torch.load(stage2_path,map_location='cpu',weights_only=True)
    if ck['format'] != FORMAT:
        raise ValueError('Incompatible Gaussian checkpoint')
    model = OnlineGaussian(stage1_path)
    model.field.load_state_dict(ck['field'])
    model.cutoff_kg_m3 = ck['cutoff_kg_m3']
    return model


