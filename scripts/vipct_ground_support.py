"""Image-only, conservative space carving for the Cloud4D VIP-CT adaptation.

Only synthetic TRAINING scenes fit the color rule. Validation reports coverage;
real radar labels are never inputs to this module. See VIPCT_GROUND_V2.md.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Subset

import vipct_baseline as base


def raw_images(normalized):
    return ((normalized * base.STD + base.MEAN) * 255).round().clamp(0, 255).byte()


def color_maps(images):
    """Liberal cloud cue: red/blue ratio, expanded by two pixels per side.

    All thresholds are frozen in a training-only calibration JSON. Black pixels
    are excluded. This is a ground-camera adaptation, not an original VIP-CT mask.
    """
    rgb = images.numpy().astype(np.float32)
    ratio = rgb[:, 0] / np.maximum(rgb[:, 2], 1)
    ratio[rgb.max(1) < 5] = 0
    return np.stack([cv2.dilate(r, np.ones((5, 5), np.uint8)) for r in ratio])


def project_features(maps, cameras, xyz):
    uv = cameras.project_points([xyz], screen=True)[0].numpy()
    height, width = maps.shape[-2:]
    visible = ((uv[..., 0] >= 0) & (uv[..., 0] <= width - 1) &
               (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1))
    ratios = np.stack([cv2.remap(maps[c], uv[c, :, 0, None], uv[c, :, 1, None],
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[:, 0]
                       for c in range(len(maps))])
    return ratios, visible


def support_from_features(ratios, visible, cfg):
    seen = visible.sum(0)
    cloudy = ((ratios >= cfg['red_blue_ratio']) & visible).sum(0)
    return (seen >= cfg['min_views']) & (cloudy >= np.ceil(seen * cfg['view_fraction']))


def support(images, cameras, xyz, cfg):
    return support_from_features(*project_features(color_maps(images), cameras, xyz), cfg)


def counters():
    return dict(cloud_points=0, cloud_kept=0, clear_points=0, clear_kept=0)


def add_counts(total, selected, truth, n_uniform):
    cloud = truth > 0
    clear = (truth[:n_uniform] == 0)
    total['cloud_points'] += int(cloud.sum())
    total['cloud_kept'] += int((selected & cloud).sum())
    total['clear_points'] += int(clear.sum())
    total['clear_kept'] += int((selected[:n_uniform] & clear).sum())


def rates(count):
    return dict(**count, cloud_recall=count['cloud_kept'] / max(count['cloud_points'], 1),
                clear_false_positive_rate=count['clear_kept'] / max(count['clear_points'], 1))


def calibrate(output):
    np.random.seed(3103)
    torch.manual_seed(3103)
    candidates = [dict(red_blue_ratio=ratio, view_fraction=fraction, min_views=2)
                  for ratio in [.45, .55, .65, .75, .85, .95]
                  for fraction in [.5, 2/3, 1.]]
    totals = [counters() for _ in candidates]
    image_sum = np.zeros(3, dtype=np.float64)
    image_sq = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    train_ids = {}
    for phase, count in [('terragen', 100), ('large_eddy_simulations', 200)]:
        dataset = base.Synthetic(phase, 'train', 2000, augment=False)
        indices = np.unique(np.linspace(0, len(dataset)-1, count).astype(int))
        train_ids[phase] = [dataset.ids[i] for i in indices]
        cameras = base.Cloud4DCameras(dataset.folder, 'cpu')
        data = base.loader(Subset(dataset, indices), workers=2, shuffle=False)
        for index, row in enumerate(data):
            images = raw_images(row['images'])
            rgb = images[:, :, ::8, ::8].numpy().astype(np.float64) / 255
            image_sum += rgb.sum((0, 2, 3))
            image_sq += (rgb**2).sum((0, 2, 3))
            pixel_count += rgb.shape[0] * rgb.shape[2] * rgb.shape[3]
            features = project_features(color_maps(images), cameras, row['xyz'])
            for total, candidate in zip(totals, candidates):
                add_counts(total, support_from_features(*features, candidate), row['target'].numpy(), row['n_uniform'])
            if (index+1) % 50 == 0:
                print(f'CALIBRATION {phase} {index+1}/{len(indices)}', flush=True)
    evaluated = [dict(parameters=c, **rates(t)) for c, t in zip(candidates, totals)]
    feasible = [c for c in evaluated if c['cloud_recall'] >= .98]
    if not feasible:
        raise RuntimeError('No candidate retains 98% of training cloud points; do not invent a test-tuned mask')
    chosen = min(feasible, key=lambda c: (c['clear_false_positive_rate'], -c['cloud_recall']))
    mean = image_sum / pixel_count
    std = np.sqrt(image_sq / pixel_count - mean**2)
    result = dict(version=2, selection='Minimum clear-point false-positive rate subject to training cloud recall >= .98',
                  support=chosen['parameters'], training_support_metrics=chosen,
                  train_calibration_ids=train_ids, candidates=evaluated,
                  image_mean=mean.tolist(), image_std=std.tolist(),
                  normalization_source='Training-only RGB statistics, every eighth pixel of 300 training scenes',
                  dilation_size=5, calibration_source_sha256=base.sha256(__file__))
    validation = {}
    for phase in ['terragen', 'large_eddy_simulations']:
        dataset = base.Synthetic(phase, 'val', 1000, augment=False)
        cameras = base.Cloud4DCameras(dataset.folder, 'cpu')
        total = counters()
        for row in base.loader(dataset, workers=2, shuffle=False):
            chosen_mask = support(raw_images(row['images']), cameras, row['xyz'], result['support'])
            add_counts(total, chosen_mask, row['target'].numpy(), row['n_uniform'])
        validation[phase] = rates(total)
        print('VALIDATION_SUPPORT ' + json.dumps(dict(phase=phase, **validation[phase])), flush=True)
    result['validation_support_metrics'] = validation
    base.write_json(output, result)
    print('CHOSEN ' + json.dumps(chosen), flush=True)
    print('NORMALIZATION ' + json.dumps(dict(mean=mean.tolist(), std=std.tolist())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    calibrate(Path(args.output))
