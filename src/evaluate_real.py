"""Evaluate the final Cloud4D model on the matched Chilbolton test set."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

GRID = (200, 200, 160)
VOXEL = 25
RANGES = [(-2500, 2500), (-2500, 2500), (0, 4000)]
HEIGHTS = (np.arange(GRID[2]) + .5) * VOXEL
CAMERAS = [f'p{pair}_{side}' for pair in (1, 2, 3) for side in ('left', 'right')]
COLAB = Path('/content/drive/MyDrive/Cloud4D_match_results')


def utc(sample_id):
    return datetime.strptime(sample_id, '%Y%m%d_%H%M%S').isoformat() + 'Z'


def finite(value):
    return value is not None and np.isfinite(value)


def image_paths(sample, real_world):
    paths = []
    for camera in CAMERAS:
        path = Path(sample['images'][camera])
        if path.is_absolute():
            path = path.relative_to(COLAB)
        if '..' in path.parts or path.parts[0] != 'real_world' or len(path.parts) != 5:
            raise ValueError(f'Unexpected image path {path}')
        pair, side = camera.split('_')
        if path.parts[2:4] != (f'perspective_{pair[1:]}', f'{side}_images'):
            raise ValueError(f'Image path does not match {camera}: {path}')
        if path.stem != sample['sample_id'] or path.parts[1] != sample['sample_id'][:11]:
            raise ValueError(f'Image path does not match sample timestamp: {path}')
        resolved = real_world.joinpath(*path.parts[1:])
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        paths.append(resolved)
    return paths


def camera_sample(sample_id):
    return dict(sample_id=sample_id, labels={}, vertical_profile=[], images={
        camera: f'real_world/{sample_id[:11]}/perspective_{camera[1]}/{camera[3:]}_images/{sample_id}.png'
        for camera in CAMERAS
    })


def radar_prediction(column, threshold):
    occupied = np.flatnonzero(column > threshold)
    return dict(occ=int(bool(occupied.size)), lwp_kg_m2=float(column.sum(dtype=np.float64) * VOXEL),
                cbh_m_agl=float(HEIGHTS[occupied[0]] - VOXEL / 2) if occupied.size else None,
                cth_m_agl=float(HEIGHTS[occupied[-1]] + VOXEL / 2) if occupied.size else None)


def score(sample, column, threshold):
    labels = sample['labels']
    pred = radar_prediction(column, threshold)
    gt = dict(occ=labels.get('occ_liquid_column'),
              **{key: labels.get(key) for key in ('lwp_kg_m2', 'cbh_m_agl', 'cth_m_agl')})
    points = [point for point in sample['vertical_profile']
              if point['in_eval_height_0_4000m'] and 0 <= point['height_m_agl'] <= 4000]
    heights = [point['height_m_agl'] for point in points]
    pred_lwc = np.interp(heights, HEIGHTS, column) * 1000
    ref_lwc = [float(point['lwc_g_m3']) if finite(point['lwc_g_m3']) and
               point['lwc_g_m3'] >= 0 and point['occ_liquid_bin'] in (0, 1) and
               point['retrieval_status'] in (0, 1, 2, 3) else None for point in points]
    return dict(sample_id=sample['sample_id'], image_time_utc=utc(sample['sample_id']),
                cloudnet_time_utc=labels.get('cloudnet_time_utc'),
                image_cloudnet_delta_s=labels.get('image_cloudnet_delta_s'),
                qc_ok=labels.get('qc_ok'), qc_reason=labels.get('qc_reason'), prediction=pred, cloudnet=gt,
                model_lwc_g_m3=(column * 1000).tolist(), height_m_agl=heights,
                lwc_prediction_g_m3=pred_lwc.tolist(), lwc_cloudnet_g_m3=ref_lwc)


def summarize(records):
    tp = fp = fn = tn = 0
    errors = {key: [] for key in ('lwp_kg_m2', 'cbh_m_agl', 'cth_m_agl')}
    lwc, lwc_cloud, cloud_gt = [], [], []
    n_lwc = n_cloud = 0
    n_reference_height = dict(cbh_m_agl=0, cth_m_agl=0)
    for row in records:
        pred, gt = row['prediction'], row['cloudnet']
        if gt['occ'] in (0, 1):
            tp += gt['occ'] == 1 and pred['occ'] == 1
            fp += gt['occ'] == 0 and pred['occ'] == 1
            fn += gt['occ'] == 1 and pred['occ'] == 0
            tn += gt['occ'] == 0 and pred['occ'] == 0
        for key in errors:
            if finite(gt[key]):
                if key in n_reference_height:
                    n_reference_height[key] += 1
                if finite(pred[key]):
                    errors[key].append(abs(pred[key] - gt[key]))
        has_lwc = has_cloud = False
        for reference, estimate in zip(row['lwc_cloudnet_g_m3'], row['lwc_prediction_g_m3']):
            if finite(reference):
                lwc.append(abs(estimate - reference))
                has_lwc = True
                if reference > 0:
                    lwc_cloud.append(abs(estimate - reference))
                    cloud_gt.append(reference)
                    has_cloud = True
        n_lwc += has_lwc
        n_cloud += has_cloud

    def mae(values):
        return float(np.mean(values)) if values else None

    return {
        'samples': len(records),
        'occ_f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        'occ_counts': dict(n=tp + fp + fn + tn, tp=tp, fp=fp, fn=fn, tn=tn),
        'lwc_mae_g_m3': mae(lwc), 'lwc_n_bins': len(lwc), 'lwc_n_samples': n_lwc,
        'lwc_cloud_only_mae_g_m3': mae(lwc_cloud), 'lwc_cloud_only_n_bins': len(lwc_cloud),
        'lwc_cloud_only_n_samples': n_cloud, 'lwc_cloud_only_mean_cloudnet_g_m3': mae(cloud_gt),
        'lwc_cloud_only_relative_error_pct': 100 * mae(lwc_cloud) / mae(cloud_gt) if cloud_gt else None,
        **{f'{field[:3]}_mae_{unit}': mae(errors[field]) for field, unit in
           [('lwp_kg_m2', 'kg_m2'), ('cbh_m_agl', 'm'), ('cth_m_agl', 'm')]},
        **{f'{field[:3]}_n_samples': len(values) for field, values in errors.items()},
        'cbh_n_cloudnet_available': n_reference_height['cbh_m_agl'],
        'cth_n_cloudnet_available': n_reference_height['cth_m_agl'],
    }


def load_calibration(hour, device):
    from data import CloudDataset

    dataset = CloudDataset(GRID, (VOXEL,) * 3, None, hour, grid_ranges=RANGES,
                           get_projection_indices=True, skip_gt_volume=True,
                           robust_chilbolton_loading=True)
    return {argument: getattr(dataset, attribute).to(device) for argument, attribute in {
        'left_plucker_rays': 'left_plucker_rays', 'right_plucker_rays': 'right_plucker_rays',
        'projection_indices': 'left_pixel_coords', 'right_projection_indices': 'right_pixel_coords',
        'valid_projection_indices': 'left_valid_coords', 'right_valid_projection_indices': 'right_valid_coords',
        'grid_depths': 'left_grid_depths', 'left_camera_poses': 'left_camera_poses',
        'right_camera_poses': 'right_camera_poses', 'left_camera_intrinsics': 'left_camera_intrinsics',
        'right_camera_intrinsics': 'right_camera_intrinsics',
    }.items()}


def image_batch(paths, device):
    import torch
    from data import DEFAULT_DEPTH, IMAGE_HEIGHT, IMAGE_WIDTH, load_standard_image

    images = []
    for path in paths:
        image = load_standard_image(path)
        if (image.ndim != 3 or image.shape[:2] != (IMAGE_HEIGHT, IMAGE_WIDTH)
                or image.shape[2] not in (3, 4) or image.dtype != np.uint8):
            raise ValueError(f'Unexpected camera image format: {path} ({image.shape}, {image.dtype})')
        images.append(image[:, :, :3])
    images = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float() / 255
    return dict(left_images=images[::2].unsqueeze(0), right_images=images[1::2].unsqueeze(0),
                depths=torch.full((1, 3, IMAGE_HEIGHT, IMAGE_WIDTH), float(DEFAULT_DEPTH), device=device),
                camera_indices=torch.arange(3, device=device).unsqueeze(0))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def file_identity(path):
    return dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--testset', type=Path, help='cloud4d_paired_testset.jsonl')
    parser.add_argument('--real-world', type=Path, required=True, help='Author real_world directory')
    parser.add_argument('--stage1-checkpoint', type=Path, required=True)
    model_mode = parser.add_mutually_exclusive_group(required=True)
    model_mode.add_argument('--stage2-checkpoint', type=Path)
    model_mode.add_argument('--stage1-only', action='store_true',
                            help='Evaluate the coarse volume before 3D refinement')
    parser.add_argument('--gaussian-fullfield', action='store_true', help='Evaluate the online full-scene Gaussian Stage 2')
    parser.add_argument('--stage2-lwp-conservation', action='store_true',
                        help='Evaluate a checkpoint trained with vertical LWP conservation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qc', choices=['strict', 'all'], default='strict')
    parser.add_argument('--occ-threshold-kg-m3', type=float, default=0.)
    parser.add_argument('--max-samples', type=int, default=0)
    parser.add_argument('--camera-only', nargs='+', default=[], metavar='YYYYMMDD_HHMMSS')
    parser.add_argument('--render-sample', action='append', default=[])
    parser.add_argument('--render-first', type=int, default=0,
                        help='Render this many leading samples in addition to explicitly selected scenes (default: 0)')
    parser.add_argument('--satellite-csv', type=Path)
    parser.add_argument('--era5-single-csv', type=Path)
    parser.add_argument('--era5-pressure-csv', type=Path)
    parser.add_argument('--check-data', action='store_true', help='Check selected image and calibration paths without GPU inference')
    args = parser.parse_args()
    if args.gaussian_fullfield and (args.stage1_only or args.stage2_lwp_conservation):
        parser.error('Gaussian evaluation requires independent Stage 2 weights')
    if args.stage1_only and args.stage2_lwp_conservation:
        parser.error('LWP conservation requires a Stage 2 checkpoint')
    model_stage = 1 if args.stage1_only else 2
    if bool(args.testset) == bool(args.camera_only):
        parser.error('provide either --testset or --camera-only')
    if args.max_samples < 0 or args.render_first < 0 or not finite(args.occ_threshold_kg_m3) or args.occ_threshold_kg_m3 < 0:
        parser.error('limits and occupancy threshold must be nonnegative finite values')
    args.real_world = args.real_world.resolve()
    if args.testset:
        with args.testset.open(encoding='utf-8') as stream:
            samples = [json.loads(line) for line in stream if line.strip()]
    else:
        samples = [camera_sample(sample_id) for sample_id in args.camera_only]
    available = len(samples)
    if len({sample['sample_id'] for sample in samples}) != available:
        raise ValueError('Duplicate sample IDs')
    samples = sorted((sample for sample in samples if not args.testset or args.qc == 'all'
                      or sample['labels']['qc_ok'] is True), key=lambda sample: sample['sample_id'])
    selected_count = len(samples)
    if args.max_samples:
        samples = samples[:args.max_samples]
    if not samples:
        raise ValueError('No evaluation samples after selection')
    paths = {}
    hours = set()
    for sample in samples:
        sample_id = sample['sample_id']
        utc(sample_id)
        paths[sample_id] = image_paths(sample, args.real_world)
        hours.add(paths[sample_id][0].parents[2])
    for hour in hours:
        for camera in CAMERAS:
            for suffix in ('cam2world.npy', 'intrinsic.npy'):
                calibration = hour / f'perspective_{camera[1]}' / f'{camera[3:]}_{suffix}'
                if not calibration.is_file():
                    raise FileNotFoundError(calibration)
    print(f'Data checked: {len(samples)} selected / {available} available, {len(hours)} hour directories', flush=True)
    if args.check_data:
        return

    from real_visualization import read_satellite_cases, make_radar_figures, save_views
    satellite = read_satellite_cases(args.satellite_csv)
    render = set(args.render_sample) | satellite.keys() | {s['sample_id'] for s in samples[:args.render_first]}
    unknown = render - paths.keys()
    if unknown:
        raise ValueError(f'Render timestamps outside selected samples: {sorted(unknown)}. Use --camera-only for a satellite-only scene.')
    render_dir = args.output / 'scenes'
    cache = args.output / 'samples'
    cache.mkdir(parents=True, exist_ok=True)
    config = dict(real_world=str(args.real_world), testset=file_identity(args.testset.resolve()) if args.testset else None,
                  stage1=file_identity(args.stage1_checkpoint.resolve()),
                  stage2=file_identity(args.stage2_checkpoint.resolve()) if args.stage2_checkpoint else None,
                  qc=args.qc, threshold=args.occ_threshold_kg_m3, sample_ids=list(paths))
    if args.gaussian_fullfield:
        config['gaussian_fullfield'] = True
    if args.stage2_lwp_conservation:
        config['stage2_lwp_conservation'] = True
    config_path = args.output / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Output directory belongs to a different evaluation configuration')
    else:
        write_json(config_path, config)

    pending = [s for s in samples if not (cache / f"{s['sample_id']}.json").is_file()
               or (s['sample_id'] in render and not (render_dir / s['sample_id'] / 'volume.npz').is_file())]
    if pending:
        import torch
        from models import Cloud4D
        from train import step
        torch.set_num_threads(8)
        device = torch.device('cuda:0')
        if args.gaussian_fullfield:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'3D高斯改进模型'/'整场在线训练'))
            from gaussian_fullfield import load_best
            model = load_best(args.stage1_checkpoint, args.stage2_checkpoint).to(device).eval()
        else:
            model = Cloud4D(model_stage, GRID, (VOXEL,) * 3, RANGES,
                            args.stage1_checkpoint, args.stage2_checkpoint,
                            stage2_lwp_conservation=args.stage2_lwp_conservation).to(device).eval()
        hour = None
        with torch.inference_mode():
            for i, sample in enumerate(pending, start=len(samples) - len(pending) + 1):
                sample_id = sample['sample_id']
                image_files = paths[sample_id]
                if hour != image_files[0].parents[2]:
                    hour = image_files[0].parents[2]
                    calibration = load_calibration(hour, device)
                batch = image_batch(image_files, device)
                output = step(batch, model_stage, model=model, **calibration)
                volume = output['output_vol'][0].clamp_min(0).cpu().numpy()
                if volume.shape != GRID or not np.isfinite(volume).all():
                    raise RuntimeError(f'Invalid volume for {sample_id}: {volume.shape}')
                # The radar is at the intersection of the four central 25 m cells.
                x, y = GRID[0] // 2, GRID[1] // 2
                column = volume[x - 1:x + 1, y - 1:y + 1].mean(axis=(0, 1))
                if sample_id in render:
                    scene = render_dir / sample_id
                    scene.mkdir(parents=True, exist_ok=True)
                    tmp = scene / 'volume.tmp.npz'
                    np.savez_compressed(tmp, lwc_kg_m3=volume)
                    tmp.replace(scene / 'volume.npz')
                write_json(cache / f'{sample_id}.json', score(sample, column, args.occ_threshold_kg_m3))
                print(f'EVAL {i}/{len(samples)} {sample_id}', flush=True)
    records = [json.loads((cache / f"{s['sample_id']}.json").read_text()) for s in samples]
    scalar_rows = []
    for row in records:
        scalar_rows.append({key: row[key] for key in
                            ('sample_id', 'image_time_utc', 'cloudnet_time_utc', 'image_cloudnet_delta_s', 'qc_ok', 'qc_reason')}
                           | {f'{source}_{key}': val for source in ('prediction', 'cloudnet')
                              for key, val in row[source].items()})
    with (args.output / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)
    if args.testset:
        metrics = summarize(records)
        metrics.update(available_samples=available, after_qc=selected_count, complete=len(samples) == selected_count,
                       qc=args.qc, occ_threshold_kg_m3=args.occ_threshold_kg_m3)
        write_json(args.output / 'metrics.json', metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        make_radar_figures(records, args.output, args.era5_single_csv, args.era5_pressure_csv)
    for sample_id in sorted(render):
        scene = render_dir / sample_id
        with np.load(scene / 'volume.npz') as saved:
            save_views(saved['lwc_kg_m3'], paths[sample_id], sample_id, scene, satellite.get(sample_id))


if __name__ == '__main__':
    main()
