"""Native voxel indices on a 50 m seed lattice; physical extents are radar-centred."""
import torch
from torch.nn import functional as F


def anchor_ids(prior):
    cbh, thick, lwp = prior
    wet = lwp > .0001
    bottom = cbh.clamp_min(0)*1000
    top = bottom+thick.clamp_min(0)*1000
    def dilate(v):
        return F.max_pool2d(v[None,None],9,1,4)[0,0,1::2,1::2]
    lo = -dilate(torch.where(wet,-bottom,-1e6))
    hi = dilate(torch.where(wet,top,-1e6))
    xx = torch.arange(1,200,2,device=prior.device)
    zz = torch.arange(1,160,2,device=prior.device)
    z = (zz+.5)*25
    cloud = (lo[...,None]-150<=z)&(z<=hi[...,None]+150)
    bg = (xx[:,None,None]%8==3)&(xx[None,:,None]%8==3)&(zz%8==3)&(z>=600)&(z<=2500)
    x,y,k = ((cloud|bg).nonzero()*2+1).T
    return ((x*200+y)*160+k).int()


def coordinates(ids):
    n=ids.long()
    return torch.stack((n//32000,n//160%200,n%160),-1)
