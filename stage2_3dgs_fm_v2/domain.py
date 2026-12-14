"""Photometric domain randomization (training) and the fixed LES_val_shifted degradation.

Images are (1, 6, 3, H, W) tone-mapped values in [0, 1] on the GPU. Each view draws its
own atmosphere-like haze/contrast loss, colour temperature, exposure, gamma and sensor
noise. LES_val_shifted uses a fixed per-scene draw from a stronger family that adds a
blur (not used in training), so it is not a copy of the training augmentation.
"""
import zlib

import torch
from torch.nn import functional as F


def _u(lo, hi, n, g, dev):
    return lo + (hi - lo) * torch.rand(n, device=dev, generator=g)


def degrade(images, g, haze=(0., .25), temp=.08, ev=.5, gamma=(.8, 1.25), noise=(0., .02),
            blur=0., p=.8):
    b, v, c, h, w = images.shape
    dev = images.device
    x = images.reshape(v, c, h, w)
    on = (torch.rand(v, device=dev, generator=g) < p).float()[:, None, None, None]
    k = _u(*haze, v, g, dev)[:, None, None, None]
    air = torch.stack((_u(.70, .95, v, g, dev), _u(.75, .97, v, g, dev), _u(.80, 1., v, g, dev)), 1)[..., None, None]
    y = x * (1 - k) + k * air
    shift = _u(-temp, temp, v, g, dev)
    gains = torch.stack((1 + shift, torch.ones_like(shift), 1 - shift), 1)[..., None, None]
    y = y * gains * torch.exp2(_u(-ev, ev, v, g, dev))[:, None, None, None]
    y = y.clamp(0, 1) ** _u(*gamma, v, g, dev)[:, None, None, None]
    if blur > 0:
        r = 2
        t = torch.arange(-r, r + 1, device=dev, dtype=y.dtype)
        ker = torch.exp(-.5 * (t / blur) ** 2)
        ker = ker / ker.sum()
        y = F.conv2d(F.pad(y.reshape(-1, 1, h, w), (r, r, 0, 0), mode='replicate'), ker.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode='replicate'), ker.view(1, 1, -1, 1)).reshape(v, c, h, w)
    sd = _u(*noise, v, g, dev)[:, None, None, None]
    y = y + sd * torch.randn(y.shape, device=dev, generator=g)
    y = on * y.clamp(0, 1) + (1 - on) * x
    return y.reshape(b, v, c, h, w)


def train_augment(images, ordinal, seed):
    g = torch.Generator(device=images.device).manual_seed(int(seed) * 1_000_003 + int(ordinal))
    return degrade(images, g)


def shifted(images, sid):
    g = torch.Generator(device=images.device).manual_seed(zlib.crc32(f'LES_val_shifted/{sid}'.encode()))
    return degrade(images, g, haze=(.10, .30), temp=.10, ev=.6, gamma=(.75, 1.3), noise=(.005, .02),
                   blur=1.0, p=1.)
