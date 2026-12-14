from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from stage2_3dgs.paths import LES, SEED
from data import CloudDataset
from evaluate_real import GRID,RANGES


def dataset(split, geometry=False):
    ds = CloudDataset(GRID,(25,)*3,LES/'volumes',LES,split=split,
                      get_projection_indices=geometry,augmentations=split=='train',
                      exr_images=True,grid_ranges=RANGES)
    if not all([Path(x).stem for x in view]==[Path(x).stem for x in ds.files]
               for view in ds.left_camera_images+ds.right_camera_images):
        raise RuntimeError('Camera/volume scene IDs differ')
    return ds


class TrainScenes(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        ordinal,index = key
        # Per-visit augmentation RNG, reproducible across prefetch and checkpoint resume.
        seed = SEED+ordinal
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        row = self.data[index]
        return row


class Visits(Sampler):
    def __init__(self, n, start, stop):
        self.n,self.start,self.stop = n,start,stop

    def __iter__(self):
        for epoch in range(self.start//self.n,(self.stop-1)//self.n+1):
            order = np.random.default_rng(SEED+epoch).permutation(self.n)
            for ordinal in range(max(self.start,epoch*self.n),min(self.stop,(epoch+1)*self.n)):
                yield ordinal,int(order[ordinal%self.n])


def inputs(row):
    imgs = torch.cat((row['left_images'],row['right_images']),1).cuda(non_blocking=True)
    return imgs,row['volumes'][0].cuda(non_blocking=True)


def single(ds, index):
    return inputs({k:t[None] for k,t in ds[index].items()})


