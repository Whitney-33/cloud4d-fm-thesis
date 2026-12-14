"""Evaluate every sample in the author's synthetic validation split.

These are synthetic-volume metrics, not the real-world radar results in Table 1.
Omit --max-samples for a complete validation pass. Heights use voxel centers;
CBH/CTH errors are conditional on both GT and prediction containing a cloud.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt

from data import CloudDataset
from models import Cloud4D
from train import step, extract_physical_properties
from utils import get_orthographic_sum_figure, get_projection_figure, _move_tensors_to_device



def paired_lwc_sums(ground_truth, coarse, refined, visible):
    """Score both stages on the same volume and positive-reference mask."""
    if not ground_truth.shape == coarse.shape == refined.shape == visible.shape:
        raise ValueError('Stage predictions, ground truth and visibility mask have different shapes')
    ground_truth = ground_truth.masked_fill(~visible, 0)
    cloudy = ground_truth > 0
    errors = []
    for volume in (coarse, refined):
        error = (volume.clamp_min(0) - ground_truth).abs().masked_fill(~visible, 0)
        errors.append([error.sum(dtype=torch.float64), (error * cloudy).sum(dtype=torch.float64)])
    return (torch.stack([torch.stack(stage) for stage in errors]).cpu().numpy(),
            ground_truth.numel(), int(cloudy.sum().item()))


def evaluate_lwc_stages(dataset, model, calibration, args, device, output):
    error_sums = np.zeros((2, 2), dtype=np.float64)
    counts = np.zeros(2, dtype=np.int64)
    total = min(args.max_samples or len(dataset), len(dataset))
    if total == 0:
        raise RuntimeError('Empty LES validation set')
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if index == total:
                break
            batch = _move_tensors_to_device(batch, device)
            prediction = step(batch, 2, model=model, **calibration)
            sums, voxels, cloudy_voxels = paired_lwc_sums(
                batch['volumes'], prediction['coarse_clouds'].squeeze(1),
                prediction['output_vol'], prediction['mask_from_dropped_cameras'],
            )
            if not np.isfinite(sums).all():
                raise RuntimeError(f'Non-finite LWC errors at LES validation sample {index}')
            error_sums += sums
            counts += (voxels, cloudy_voxels)
            print(f'LES_LWC_VALIDATION {index + 1}/{total}', flush=True)
    if not counts[1]:
        raise RuntimeError('No positive-reference LWC voxels in the selected validation samples')

    fields = ('all_voxel_mae_g_m3', 'cloud_only_mae_g_m3')
    mae = 1000 * error_sums / counts
    result = {
        'dataset': 'LES',
        'split': 'author_validation',
        'samples': total,
        'available_samples': len(dataset),
        'complete': total == len(dataset),
        'all_voxels': int(counts[0]),
        'cloudy_voxels': int(counts[1]),
        'cloud_only_definition': 'Reference LWC > 0 after applying the official validation visibility mask',
        'stage1': dict(zip(fields, mae[0].tolist())),
        'stage2': dict(zip(fields, mae[1].tolist())),
        'stage2_minus_stage1': dict(zip(fields, (mae[1] - mae[0]).tolist())),
        'stage1_checkpoint': str(Path(args.stage1_checkpoint).resolve()),
        'stage2_checkpoint': str(Path(args.stage2_checkpoint).resolve()),
        'stage2_lwp_conservation': args.stage2_lwp_conservation,
    }
    encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
    temporary = output / 'metrics.tmp'
    temporary.write_text(encoded, encoding='utf-8')
    temporary.replace(output / 'metrics.json')
    header = '| 指标 | Stage 1 | Stage 2 | Stage 2 − Stage 1 | 体素数 |'
    separator = '| --- | ---: | ---: | ---: | ---: |'
    rows = [f'# LES 验证集 LWC 对照（{total}/{len(dataset)} 组）', '', header, separator]
    for index, metric in enumerate(('全体素 MAE (g/m³)', '云内 MAE (g/m³)')):
        rows.append(f'| {metric} | {mae[0, index]:.6f} | {mae[1, index]:.6f} | '
                    f'{mae[1, index] - mae[0, index]:+.6f} | {counts[index]:,} |')
    (output / 'comparison.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    print(encoded, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--volume_dir', required=True)
    parser.add_argument('--stage1_checkpoint', required=True)
    parser.add_argument('--stage2_checkpoint')
    parser.add_argument('--pretrain', action='store_true')
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-samples', type=int, default=0)
    parser.add_argument('--compare-lwc-stages', action='store_true',
                        help='Score LES LWC before and after 3D refinement on identical masks')
    parser.add_argument('--stage2-lwp-conservation', action='store_true',
                        help='Evaluate a checkpoint trained with vertical LWP conservation')
    args = parser.parse_args()
    if args.stage2_lwp_conservation and not args.stage2_checkpoint:
        parser.error('--stage2-lwp-conservation requires a Stage 2 checkpoint')
    if args.compare_lwc_stages and (args.pretrain or not args.stage2_checkpoint):
        parser.error('--compare-lwc-stages requires LES data and both stage checkpoints')
    torch.set_num_threads(8)
    torch.manual_seed(1)
    np.random.seed(1)
    device = torch.device('cuda:0')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = CloudDataset(
        (200, 200, 160), (25, 25, 25), volume_path=args.volume_dir,
        camera_folder_path=args.data_dir, split='val', get_projection_indices=True,
        augmentations=False, exr_images=not args.pretrain,
        scale_volumes=1 / 1235.6852 if args.pretrain else None,
        grid_ranges=[(-2500, 2500), (-2500, 2500), (0, 4000)],
    )
    stage = 2 if args.stage2_checkpoint else 1
    model = Cloud4D(stage, (200, 200, 160), (25, 25, 25),
                    [(-2500, 2500), (-2500, 2500), (0, 4000)],
                    args.stage1_checkpoint, args.stage2_checkpoint,
                    stage2_lwp_conservation=args.stage2_lwp_conservation).to(device).eval()
    calibration = {key: value.to(device) for key, value in {
        'left_plucker_rays': dataset.left_plucker_rays,
        'right_plucker_rays': dataset.right_plucker_rays,
        'projection_indices': dataset.left_pixel_coords,
        'valid_projection_indices': dataset.left_valid_coords,
        'grid_depths': dataset.left_grid_depths,
        'right_projection_indices': dataset.right_pixel_coords,
        'right_valid_projection_indices': dataset.right_valid_coords,
        'left_camera_poses': dataset.left_camera_poses,
        'left_camera_intrinsics': dataset.left_camera_intrinsics,
        'right_camera_poses': dataset.right_camera_poses,
        'right_camera_intrinsics': dataset.right_camera_intrinsics,
    }.items()}
    if args.compare_lwc_stages:
        evaluate_lwc_stages(dataset, model, calibration, args, device, output)
        return
    sums = dict(lwc=0., voxels=0, lwp=0., columns=0, cbh=0., cth=0., matched_columns=0,
                tp=0, fp=0, fn=0)
    count = 0
    with torch.inference_mode():
        for index, batch in enumerate(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)):
            if args.max_samples and index >= args.max_samples:
                break
            batch = _move_tensors_to_device(batch, device)
            prediction = step(batch, stage, model=model, **calibration)
            pred = prediction['output_vol'].clamp_min(0)
            gt = batch['volumes']
            assert pred.shape == gt.shape, (pred.shape, gt.shape)
            if not torch.isfinite(pred).all():
                raise RuntimeError(f'Non-finite output at validation sample {index}')
            pred_lwp, pred_cbh, pred_dh = extract_physical_properties(pred, 25, 0)
            gt_lwp, gt_cbh, gt_dh = extract_physical_properties(gt, 25, 0)
            pred_occ = (pred > 1e-6).any(-1)
            gt_occ = (gt > 1e-6).any(-1)
            matched = pred_occ & gt_occ
            sums['lwc'] += (pred - gt).abs().double().sum().item()
            sums['voxels'] += gt.numel()
            sums['lwp'] += (pred_lwp - gt_lwp).abs().double().sum().item()
            sums['columns'] += gt_lwp.numel()
            sums['cbh'] += (pred_cbh - gt_cbh).abs()[matched].double().sum().item()
            sums['cth'] += (pred_cbh + pred_dh - gt_cbh - gt_dh).abs()[matched].double().sum().item()
            sums['matched_columns'] += matched.sum().item()
            sums['tp'] += matched.sum().item()
            sums['fp'] += (pred_occ & ~gt_occ).sum().item()
            sums['fn'] += (~pred_occ & gt_occ).sum().item()
            if index < 3:
                fig = get_orthographic_sum_figure(pred, gt, coarse_cloud=prediction['coarse_clouds'])
                fig.savefig(output / f'{index:03d}_orthographic.png', dpi=120)
                plt.close(fig)
                fig = get_projection_figure(batch, pred, calibration['projection_indices'],
                                            calibration['right_projection_indices'], batch['camera_indices'].squeeze(0))
                fig.savefig(output / f'{index:03d}_projection.png', dpi=120)
                plt.close(fig)
            count += 1
            print(f'VALIDATION {count}/{min(args.max_samples or len(dataset), len(dataset))}', flush=True)
    if not count:
        raise RuntimeError('Empty validation set')
    denominator = 2 * sums['tp'] + sums['fp'] + sums['fn']
    result = dict(dataset='terragen' if args.pretrain else 'LES', split='author_validation',
                  samples=count, available_samples=len(dataset), complete=count == len(dataset),
                  lwc_mae_g_m3=1000 * sums['lwc'] / sums['voxels'],
                  lwp_mae_kg_m2=sums['lwp'] / sums['columns'],
                  occupancy_f1=2 * sums['tp'] / denominator if denominator else None,
                  cbh_mae_m_matched=sums['cbh'] / sums['matched_columns'] if sums['matched_columns'] else None,
                  cth_mae_m_matched=sums['cth'] / sums['matched_columns'] if sums['matched_columns'] else None,
                  occupancy_threshold_kg_m3=1e-6, counts=sums, arguments=vars(args),
                  note='Synthetic validation; not real-world radar Table 1. Heights conditional on matched occupied columns.')
    (output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
