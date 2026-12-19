"""GPU-only part of the VIP-CT sweep. Use vipct_real_sweep --infer."""
import time

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from scripts import vipct_baseline as vip
from stage2_3dgs_fm_v2 import ROOT

WEIGHTS = ROOT / 'runs/vipct_ground_v2_20261122T123839Z/large_eddy_simulations_best.pt'


class Frames(torch.utils.data.Dataset):
    def __init__(self, samples, stats):
        self.paths = []
        order = [vip.CAMERAS.index(cam) for cam in vip.ORDER]
        for sample in samples:
            paths = vip.image_paths(sample, ROOT / 'data/real_world')
            self.paths.append([paths[i] for i in order])
        self.mean = torch.tensor(stats['image_mean']).reshape(1, 3, 1, 1)
        self.std = torch.tensor(stats['image_std']).reshape(1, 3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        images = []
        for path in self.paths[i]:
            with Image.open(path) as f:
                images.append(torch.from_numpy(np.array(f.convert('RGB'))).permute(2, 0, 1))
        return i, ((torch.stack(images).float()/255 - self.mean)/self.std).contiguous()


@torch.no_grad()
def infer(p, samples, checkpoint_sha, output):
    if p['camera_order'] != vip.ORDER:
        raise ValueError('Camera order differs from the released protocol')
    if output.exists():
        raise FileExistsError(f'{output} already exists. Omit --infer to reuse the original pass.')
    if vip.sha256(WEIGHTS) != checkpoint_sha or vip.sha256(vip.__file__) != p['adapter_sha256']:
        raise ValueError('Checkpoint or VIP-CT adapter differs from protocol')
    torch.manual_seed(p['args']['seed'])
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    model = vip.CTnet(OmegaConf.create(p['configuration']), n_cam=6).cuda().eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=False)['model'])
    flat = np.array([np.ravel_multi_index((i, j, k), vip.GRID)
                     for i, j in p['radar_indices'] for k in range(vip.GRID[2])])
    xyz = vip.coordinates(flat)
    targets = torch.zeros(len(xyz))
    cameras = {}
    frames = Frames(samples, p['image_statistics'])
    loader = torch.utils.data.DataLoader(frames, batch_size=None, num_workers=4, pin_memory=True, shuffle=False)
    raw = np.empty((len(samples), 4, 160), dtype=np.float32)
    start = time.monotonic()
    for index, (i, images) in enumerate(loader):
        if i != index:
            raise ValueError('Frame order changed')
        hour = p['sample_ids'][i][:11]
        if hour not in cameras:
            cameras[hour] = vip.Cloud4DCameras(ROOT / 'data/real_world' / hour, 'cuda')
        pred, _ = vip.forward(model, cameras[hour], dict(images=images, xyz=xyz, target=targets), 'cuda')
        raw[i] = pred.reshape(4, 160).cpu().numpy()
        if (i+1) % 100 == 0 or i+1 == len(samples):
            print('FORWARD', i+1, '/', len(samples), round(time.monotonic()-start, 1), 's', flush=True)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite raw outputs')
    tmp = output.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, sample_ids=p['sample_ids'], radar_indices=p['radar_indices'],
                        height_m_agl=(np.arange(160)+.5)*25., prediction_g_m3=raw,
                        lwc_kg_m3=np.maximum(raw, 0)/1000., checkpoint_sha256=checkpoint_sha,
                        testset_sha256=p['testset_sha256'], adapter_sha256=p['adapter_sha256'],
                        forward_count=len(samples))
    tmp.replace(output)
    print('Saved signed predictions and nonnegative LWC', output, flush=True)
