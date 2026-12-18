"""Official VIP-CT network, adapted to the local Cloud4D six-camera dataset.

This is a documented local adaptation, not Cloud4D's unreleased VIP-CT recipe.
Run through scripts/env.sh. See VIPCT_REPRODUCTION.md for the frozen protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / '.cache/VIPCT'
sys.path[:0] = [str(ROOT / 'src'), str(UPSTREAM / 'VIPCT')]

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data import CloudDataset
from evaluate_real import CAMERAS, GRID, RANGES, image_paths, score, summarize
from VIPCT.CTnet import CTnet

COMMIT = '0436315629d15f1a1e9c0955a4c1ac21cb9dd432'
REFERENCE_CONFIG = ROOT / 'runs/stage2_lwp_20261117T023147Z/real_eval_strict/config.json'
MEAN = torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
ORDER = [f'p{p}_{s}' for s in ('left', 'right') for p in (1, 2, 3)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def config():
    actual = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT:
        raise RuntimeError(f'Unexpected VIPCT commit: {actual}')
    cfg = OmegaConf.load(UPSTREAM / 'VIPCT/configs/vip-ct_train.yaml')
    # Hydra's CLI logging/date resolvers are unrelated to the model and are not
    # registered when importing CTnet as a library.
    if 'hydra' in cfg:
        del cfg['hydra']
    cfg.data.dataset_name = 'Cloud4D_six_ground_cameras'
    cfg.data.n_cam = 6
    cfg.data.mean = [.485, .456, .406]
    cfg.data.std = [.229, .224, .225]
    cfg.backbone.n_sampling_nets = 6
    cfg.backbone.in_channels = 3
    cfg.ct_net.mask_type = 'None'
    cfg.ct_net.val_mask_type = 'None'
    cfg.ct_net.val_n_query = 200
    return cfg


def coordinates(flat):
    """Cloud4D voxel centers, converted m -> km for VIP-CT's coordinate MLPs."""
    indices = np.stack(np.unravel_index(flat, GRID), -1)
    return torch.tensor((indices * 25 + np.array([-2487.5, -2487.5, 12.5])) / 1000,
                        dtype=torch.float32)


class Cloud4DCameras:
    """Pixel-space adapter; no SHDOM axis swap or normalized-camera transform."""
    def __init__(self, folder, device):
        poses, intrinsics = [], []
        for camera in ORDER:
            p, side = camera.split('_')
            base = Path(folder) / f'perspective_{p[1:]}'
            pose = torch.tensor(np.load(base / f'{side}_cam2world.npy'), dtype=torch.float32)
            pose[:3, 3] /= 1000
            poses.append(pose)
            intrinsics.append(torch.tensor(np.load(base / f'{side}_intrinsic.npy'), dtype=torch.float32))
        self.poses = torch.stack(poses).to(device)
        self.intrinsics = torch.stack(intrinsics).to(device)
        self.world_to_cam = torch.linalg.inv(self.poses)

    def get_camera_center(self):
        return self.poses[None, :, :3, 3]

    def project_points(self, points, screen=True):
        if not screen:
            raise ValueError('The adapter supports screen pixels only')
        result = []
        for xyz in points:
            homogeneous = torch.cat([xyz.float(), torch.ones_like(xyz[:, :1])], -1)
            cam = torch.einsum('cij,nj->cni', self.world_to_cam[:, :3], homogeneous)
            uvw = torch.einsum('cij,cnj->cni', self.intrinsics, cam)
            valid_depth = cam[..., 2] > 1e-6
            safe_depth = torch.where(valid_depth, uvw[..., 2], torch.ones_like(uvw[..., 2]))
            uv = uvw[..., :2] / safe_depth[..., None]
            # roi_align returns zero for these entirely off-image boxes. Behind-camera
            # points must not acquire features from the front-facing image.
            uv = torch.where(valid_depth[..., None], uv, torch.full_like(uv, -10000))
            result.append(uv)
        return result


class Queries:
    """Minimal official Volumes query interface; avoids materializing 6.4M coordinates.

    Every query is already selected before the forward pass. No target value is
    passed to the neural network; CTnet only returns targets for loss computation.
    """
    def __init__(self, xyz, target):
        self.xyz, self.target = xyz, target

    def __len__(self):
        return 1

    def get_query_points(self, *args, **kwargs):
        return [self.target], [self.xyz], [torch.arange(len(self.xyz), device=self.xyz.device)]


def normalized(images):
    return ((images.float() / 255 - MEAN) / STD).contiguous()


class Synthetic(Dataset):
    def __init__(self, phase, split, n_query=1000, augment=True, image_statistics=None):
        self.phase, self.split, self.n_query = phase, split, n_query
        self.image_statistics = image_statistics
        self.folder = ROOT / 'data/synthetic' / phase
        self.base = CloudDataset(GRID, (25,) * 3, self.folder / 'volumes', self.folder,
                                 split=split, exr_images=phase != 'terragen',
                                 scale_volumes=1 / 1235.6852 if phase == 'terragen' else None,
                                 grid_ranges=RANGES, augmentations=augment and split == 'train')
        assert len(self.base) == len(self.base.files)
        self.ids = []
        for i in range(len(self.base)):
            image_stems = [Path(v[i]).stem for v in self.base.left_camera_images + self.base.right_camera_images]
            volume_stem = Path(self.base.files[i]).stem
            if phase == 'terragen':
                assert all(s.split('_')[0] == volume_stem for s in image_stems)
            else:
                assert all(s == volume_stem for s in image_stems)
            self.ids.append(volume_stem)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        target = self.base._load_volume(index).numpy().reshape(-1) * 1000  # g/m3
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError(f'Invalid LWC: {self.base.files[index]}')
        rng = np.random if self.split == 'train' else np.random.RandomState(301000 + index)
        positives = np.flatnonzero(target > 0)
        if self.split == 'train':
            # Half uniform-domain, half positive-cloud queries when positives exist.
            # Training labels select queries only; no oracle support mask at inference.
            n_pos = self.n_query // 2 if positives.size else 0
            uniform = rng.randint(target.size, size=self.n_query - n_pos)
        else:
            n_pos = self.n_query // 2 if positives.size else 0
            uniform = rng.randint(target.size, size=self.n_query)
        positive = rng.choice(positives, n_pos, replace=True) if n_pos else np.empty(0, dtype=int)
        flat = np.concatenate([uniform, positive])
        left, right, *_ = self.base._load_images_standard(index)
        images = torch.cat([left, right])
        if self.image_statistics is None:
            images = normalized(images)
        else:
            mean = torch.tensor(self.image_statistics['image_mean']).reshape(1, 3, 1, 1)
            std = torch.tensor(self.image_statistics['image_std']).reshape(1, 3, 1, 1)
            images = ((images.float() / 255 - mean) / std).contiguous()
        return {'images': images, 'xyz': coordinates(flat),
                'target': torch.from_numpy(target[flat].copy()), 'n_uniform': len(uniform),
                'sample_id': self.ids[index]}


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def loader(dataset, workers, shuffle):
    return DataLoader(dataset, batch_size=None, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0, worker_init_fn=worker_seed)


def forward(model, cameras, row, device):
    images = row['images'].unsqueeze(0).to(device, non_blocking=True)
    xyz = row['xyz'].to(device, non_blocking=True)
    target = row['target'].to(device, non_blocking=True)
    # Keep camera projection in float32: meters-to-km scaling does not justify
    # rounding image coordinates to bfloat16.
    with torch.autocast('cuda', enabled=False):
        uv = cameras.project_points([xyz], screen=True)
    class FixedProjection:
        def project_points(self, *args, **kwargs):
            return uv
        def get_camera_center(self):
            return cameras.get_camera_center()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(FixedProjection(), images, Queries(xyz, target), masks=None)
    return out['output'][0].reshape(-1).float(), target


@torch.no_grad()
def validate(model, cameras, data, device):
    model.eval()
    uniform_abs = uniform_sq = cloud_abs = cloud_sq = 0.
    n_uniform = n_cloud = 0
    true_cloud_sum = 0.
    cloud_prediction_sum = 0.
    zero_baseline_sq = 0.
    for row in data:
        pred, truth = forward(model, cameras, row, device)
        pred = pred.clamp_min(0)
        n = row['n_uniform']
        error = pred - truth
        uniform_abs += error[:n].abs().sum().item()
        uniform_sq += error[:n].square().sum().item()
        n_uniform += n
        cloud_abs += error[n:].abs().sum().item()
        cloud_sq += error[n:].square().sum().item()
        n_cloud += len(error) - n
        true_cloud_sum += truth[n:].sum().item()
        cloud_prediction_sum += pred[n:].sum().item()
        zero_baseline_sq += truth[n:].square().sum().item()
    result = dict(uniform_mae_g_m3=uniform_abs / n_uniform,
                  cloud_mae_g_m3=cloud_abs / n_cloud if n_cloud else None,
                  selection_mse_g2_m6=.5 * (uniform_sq / n_uniform + cloud_sq / max(n_cloud, 1)),
                  n_uniform=n_uniform, n_cloud=n_cloud, samples=len(data.dataset))
    result.update(cloud_mean_target_g_m3=true_cloud_sum / max(n_cloud, 1),
                  cloud_mean_prediction_g_m3=cloud_prediction_sum / max(n_cloud, 1),
                  zero_prediction_cloud_mse_g2_m6=zero_baseline_sq / max(n_cloud, 1))
    model.train()
    return result


def checkpoint(path, model, optimizer, **metadata):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), **metadata), temporary)
    temporary.replace(path)


def train(args):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise RuntimeError('Use a fresh run directory; existing runs will not be overwritten')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    cfg = config()
    cfg.ct_net.n_query = args.queries
    cfg.optimizer.lr = args.lr
    cfg.optimizer.loss = 'L2' if args.loss == 'mse' else 'L2_relative_error'
    image_statistics = None
    if args.image_statistics:
        image_statistics = json.loads(Path(args.image_statistics).read_text())
        cfg.data.mean = image_statistics['image_mean']
        cfg.data.std = image_statistics['image_std']
    reference = json.loads(REFERENCE_CONFIG.read_text())
    manifest = Path(reference['testset']['path'])
    protocol = dict(args=vars(args), upstream_commit=COMMIT, upstream_url='https://github.com/ronenroi/VIPCT',
                    configuration=OmegaConf.to_container(cfg, resolve=True),
                    adapter_sha256=sha256(__file__), reference_config_sha256=sha256(REFERENCE_CONFIG),
                    data_loader_sha256=sha256(ROOT / 'src/data.py'),
                    scorer_sha256=sha256(ROOT / 'src/evaluate_real.py'),
                    testset_sha256=sha256(manifest), sample_ids=reference['sample_ids'],
                    testset=str(manifest), threshold=reference['threshold'], camera_order=ORDER,
                    target_unit='g m-3', coordinate_unit='km', image_shape=[480, 640],
                    radar_indices=[[99, 99], [99, 100], [100, 99], [100, 100]],
                    torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0))
    protocol['recipe'] = args.recipe
    if image_statistics is not None:
        protocol['image_statistics'] = image_statistics
        protocol['image_statistics_sha256'] = sha256(args.image_statistics)
        # The RGB carving experiment is a rejected diagnostic, NOT enabled here.
        protocol['image_support_mask_enabled'] = False
    protocol['noise_floor_policy'] = ('Select a density cutoff using only uniform-domain synthetic LES validation '
                                      'voxel F1; report both unfiltered and filtered real predictions'
                                      if args.calibrate_noise_floor else 'none')
    assert len(protocol['sample_ids']) == 1598 and protocol['threshold'] == 0
    write_json(out / 'protocol.json', protocol)
    (out / 'adapter_snapshot.py').write_bytes(Path(__file__).read_bytes())
    model = CTnet(cfg, n_cam=6).cuda()
    print(f'PARAMETERS={sum(p.numel() for p in model.parameters()):,}', flush=True)
    start = time.time()
    for phase, steps in [('terragen', args.terragen_steps), ('large_eddy_simulations', args.les_steps)]:
        if not steps:
            continue
        training = Synthetic(phase, 'train', args.queries, augment=not args.no_augment,
                             image_statistics=image_statistics)
        validation = Synthetic(phase, 'val', args.queries, augment=False, image_statistics=image_statistics)
        assert not set(training.ids) & set(validation.ids)
        write_json(out / f'{phase}_split.json', dict(train=training.ids, validation=validation.ids))
        training_loader = loader(training, args.workers, True)
        validation_loader = loader(validation, args.workers, False)
        cameras = Cloud4DCameras(training.folder, 'cuda')
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        iterator = iter(training_loader)
        best, stale = float('inf'), 0
        model.train()
        for step in range(1, steps + 1):
            try:
                row = next(iterator)
            except StopIteration:
                iterator = iter(training_loader)
                row = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            pred, target = forward(model, cameras, row, 'cuda')
            loss = (pred - target).square().mean()
            if args.loss == 'relative':
                loss = loss / (target.norm() + 1e-2)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{phase} step {step}: nonfinite loss')
            loss.backward()
            # Fail rather than silently continuing after nonfinite gradients.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % args.log_every == 0:
                status = dict(phase=phase, step=step, max_steps=steps, loss=loss.item(),
                              gradient_norm=norm.item(), elapsed_s=time.time() - start,
                              peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
                print(json.dumps(status), flush=True)
                write_json(out / 'status.json', status)
            if step % args.validate_every == 0 or step == steps:
                metrics = validate(model, cameras, validation_loader, 'cuda')
                metrics.update(phase=phase, step=step, elapsed_s=time.time() - start)
                with (out / 'validation.jsonl').open('a') as stream:
                    stream.write(json.dumps(metrics) + '\n')
                print('VALIDATION ' + json.dumps(metrics), flush=True)
                value = metrics['selection_mse_g2_m6']
                if value < best:
                    best, stale = value, 0
                    checkpoint(out / f'{phase}_best.pt', model, optimizer,
                               phase=phase, step=step, validation=metrics)
                else:
                    stale += 1
                checkpoint(out / 'latest.pt', model, optimizer, phase=phase, step=step, validation=metrics)
                if step >= args.min_steps and stale >= args.patience:
                    print(f'EARLY_STOP phase={phase} step={step}', flush=True)
                    break
        best_checkpoint = torch.load(out / f'{phase}_best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(best_checkpoint['model'])
        del best_checkpoint, optimizer, training_loader, validation_loader, iterator
    final = out / 'large_eddy_simulations_best.pt'
    write_json(out / 'training_complete.json', dict(elapsed_s=time.time() - start, checkpoint=str(final)))
    if args.calibrate_noise_floor:
        if not final.is_file():
            raise RuntimeError('Noise-floor calibration requires an LES-trained checkpoint')
        calibrate_noise_floor(out, final)
    if args.evaluate:
        if not final.is_file():
            raise RuntimeError('Real evaluation requires an LES-trained checkpoint')
        evaluate(out, final)


NOISE_FLOORS_G_M3 = [0., .0001, .0005, .001, .002, .005, .01, .02, .05, .1, .2]


def choose_noise_floor(pred, truth):
    """Compare a predefined grid; use unweighted uniform-domain validation points."""
    pred, truth = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    if pred.shape != truth.shape or pred.ndim != 1:
        raise ValueError('Expected aligned one-dimensional validation predictions and targets')
    if not np.isfinite(pred).all() or not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError('Invalid validation values')
    actual_cloud = truth > 0
    if not actual_cloud.any() or actual_cloud.all():
        raise ValueError('Noise-floor selection needs both cloudy and clear validation points')
    candidates = []
    for cutoff in NOISE_FLOORS_G_M3:
        detected = pred > cutoff
        tp = int((detected & actual_cloud).sum())
        fp = int((detected & ~actual_cloud).sum())
        fn = int((~detected & actual_cloud).sum())
        estimate = np.where(detected, pred, 0)
        candidates.append(dict(cutoff_g_m3=cutoff, voxel_f1=2*tp/max(2*tp+fp+fn, 1), tp=tp, fp=fp, fn=fn,
                               uniform_mae_g_m3=float(np.abs(estimate-truth).mean()),
                               cloud_mae_g_m3=float(np.abs(estimate[actual_cloud]-truth[actual_cloud]).mean())))
    return max(candidates, key=lambda c: (c['voxel_f1'], -c['cutoff_g_m3'])), candidates


@torch.no_grad()
def calibrate_noise_floor(out, checkpoint_path):
    """Freeze a postprocessing choice before opening any real test observations."""
    out = Path(out)
    protocol = json.loads((out / 'protocol.json').read_text())
    model = CTnet(OmegaConf.create(protocol['configuration']), n_cam=6).cuda().eval()
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    del saved
    dataset = Synthetic('large_eddy_simulations', 'val', protocol['args']['queries'], augment=False,
                        image_statistics=protocol.get('image_statistics'))
    cameras = Cloud4DCameras(dataset.folder, 'cuda')
    predictions, targets = [], []
    for row in loader(dataset, workers=2, shuffle=False):
        pred, truth = forward(model, cameras, row, 'cuda')
        n = row['n_uniform']
        predictions.append(pred[:n].clamp_min(0).cpu().numpy())
        targets.append(truth[:n].cpu().numpy())
    pred, truth = np.concatenate(predictions), np.concatenate(targets)
    chosen, candidates = choose_noise_floor(pred, truth)
    write_json(out / 'noise_floor.json', dict(selection_dataset='LES synthetic validation only',
               selection='Maximize pooled voxel F1 on fixed uniform-domain queries; lower cutoff wins ties',
               checkpoint_sha256=sha256(checkpoint_path), samples=len(dataset), queries=len(truth),
               chosen=chosen, candidates=candidates, validation_ids=dataset.ids,
               limitation='Density thresholding is not VIP-CT space carving; image-based support remains unavailable.'))
    print('VALIDATION_NOISE_FLOOR ' + json.dumps(chosen), flush=True)


@torch.no_grad()
def evaluate(out, checkpoint_path, limit=None):
    out = Path(out).resolve()
    protocol = json.loads((out / 'protocol.json').read_text())
    torch.set_float32_matmul_precision('high')
    if sha256(ROOT / 'src/evaluate_real.py') != protocol['scorer_sha256']:
        raise RuntimeError('The frozen evaluation implementation has changed')
    manifest = Path(protocol['testset'])
    if sha256(manifest) != protocol['testset_sha256']:
        raise RuntimeError('Frozen test manifest has changed')
    model = CTnet(OmegaConf.create(protocol['configuration']), n_cam=6).cuda().eval()
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    del saved
    cutoff = None
    if protocol['args'].get('calibrate_noise_floor', False):
        floor = json.loads((out / 'noise_floor.json').read_text())
        assert floor['checkpoint_sha256'] == sha256(checkpoint_path)
        cutoff = floor['chosen']['cutoff_g_m3']
    sample_ids = protocol['sample_ids'][:limit] if limit else protocol['sample_ids']
    wanted = set(sample_ids)
    samples = {}
    with manifest.open() as f:
        for line in f:
            sample = json.loads(line)
            if sample['sample_id'] in wanted:
                if sample['sample_id'] in samples:
                    raise ValueError('Duplicate test sample ID')
                samples[sample['sample_id']] = sample
    assert set(samples) == wanted
    flat = np.array([np.ravel_multi_index((i, j, k), GRID)
                     for i, j in protocol['radar_indices'] for k in range(GRID[2])])
    xyz = coordinates(flat)
    camera_cache, records, columns = {}, [], []
    raw_records, raw_columns = [], []
    eval_dir = out / ('real_eval_smoke' if limit else 'real_eval_strict')
    eval_dir.mkdir(exist_ok=True)
    with (eval_dir / 'predictions.jsonl').open('w') as f:
        for index, sample_id in enumerate(sample_ids):
            sample = samples[sample_id]
            assert sample['labels']['qc_ok'] is True
            paths = image_paths(sample, ROOT / 'data/real_world')
            ordered = [paths[CAMERAS.index(camera)] for camera in ORDER]
            images = torch.stack([torch.from_numpy(np.array(Image.open(p).convert('RGB'))).permute(2, 0, 1)
                                  for p in ordered])
            hour = sample_id[:11]
            if hour not in camera_cache:
                camera_cache[hour] = Cloud4DCameras(ROOT / 'data/real_world' / hour, 'cuda')
            stats = protocol.get('image_statistics')
            if stats:
                mean = torch.tensor(stats['image_mean']).reshape(1, 3, 1, 1)
                std = torch.tensor(stats['image_std']).reshape(1, 3, 1, 1)
                inputs = ((images.float()/255 - mean)/std).contiguous()
            else:
                inputs = normalized(images)
            row = dict(images=inputs, xyz=xyz, target=torch.zeros(len(xyz)))
            pred, _ = forward(model, camera_cache[hour], row, 'cuda')
            # Clamp each voxel before taking the four-column spatial average.
            if cutoff is not None:
                raw = pred.clamp_min(0).reshape(4, 160).mean(0).cpu().numpy() / 1000
                raw_records.append(score(sample, raw, protocol['threshold']))
                raw_columns.append(raw)
                pred = torch.where(pred > cutoff, pred, torch.zeros_like(pred))
            column = pred.clamp_min(0).reshape(4, 160).mean(0).cpu().numpy() / 1000
            if not np.isfinite(column).all():
                raise FloatingPointError(f'Invalid prediction for {sample_id}')
            record = score(sample, column, protocol['threshold'])
            f.write(json.dumps(record, allow_nan=False) + '\n')
            records.append(record)
            columns.append(column)
            if (index + 1) % 50 == 0:
                f.flush()
                print(f'REAL_EVAL {index + 1}/{len(sample_ids)}', flush=True)
    np.savez_compressed(eval_dir / 'radar_columns.npz', sample_ids=sample_ids, lwc_kg_m3=np.stack(columns))
    metrics = summarize(records)
    if cutoff is not None:
        raw_dir = out / ('real_eval_smoke_raw' if limit else 'real_eval_strict_raw')
        raw_dir.mkdir(exist_ok=True)
        write_json(raw_dir / 'metrics.json', summarize(raw_records))
        write_json(raw_dir / 'config.json', dict(checkpoint=str(checkpoint_path), sample_ids=sample_ids,
                                                threshold=protocol['threshold'], density_cutoff_g_m3=None))
        np.savez_compressed(raw_dir / 'radar_columns.npz', sample_ids=sample_ids, lwc_kg_m3=np.stack(raw_columns))
        with (raw_dir / 'predictions.jsonl').open('w') as raw_file:
            for record in raw_records:
                raw_file.write(json.dumps(record, allow_nan=False) + '\n')
    write_json(eval_dir / 'metrics.json', metrics)
    write_json(eval_dir / 'config.json', dict(checkpoint=str(checkpoint_path),
               checkpoint_sha256=sha256(checkpoint_path), sample_ids=sample_ids,
               threshold=protocol['threshold'], density_cutoff_g_m3=cutoff,
               protocol='Official VIP-CT local Cloud4D adaptation'))
    if not limit:
        comparisons = {'VIP-CT (local adaptation)': metrics}
        if cutoff is not None:
            comparisons = {'VIP-CT v2 (validation density cutoff)': metrics,
                           'VIP-CT v2 (raw)': summarize(raw_records)}
            first = ROOT / 'runs/vipct_20261121T224138Z/real_eval_strict'
            first_cfg = json.loads((first / 'config.json').read_text())
            assert first_cfg['sample_ids'] == sample_ids and first_cfg['threshold'] == protocol['threshold']
            comparisons['VIP-CT v1'] = json.loads((first / 'metrics.json').read_text())
        for name, relative in [
            ('Cloud4D (original local reproduction)', 'runs/full_20261106T182824Z/real_eval_strict'),
            ('Cloud4D (LWP conservation)', 'runs/stage2_lwp_20261117T023147Z/real_eval_strict'),
        ]:
            folder = ROOT / relative
            baseline_config = json.loads((folder / 'config.json').read_text())
            assert baseline_config['sample_ids'] == sample_ids
            assert baseline_config['threshold'] == protocol['threshold']
            baseline = json.loads((folder / 'metrics.json').read_text())
            assert baseline['lwc_n_bins'] == metrics['lwc_n_bins']
            assert baseline['lwc_cloud_only_n_bins'] == metrics['lwc_cloud_only_n_bins']
            comparisons[name] = baseline
        write_json(eval_dir / 'comparison.json', comparisons)
        fields = ['occ_f1', 'lwc_cloud_only_mae_g_m3', 'lwc_mae_g_m3', 'lwp_mae_kg_m2',
                  'cbh_mae_m', 'cth_mae_m', 'cbh_n_samples', 'cth_n_samples']
        lines = ['| Model | ' + ' | '.join(fields) + ' |', '|---|' + '---:|' * len(fields)]
        for name, values in comparisons.items():
            cells = [('NA' if values[k] is None else f'{values[k]:.6g}') for k in fields]
            lines.append('| ' + name + ' | ' + ' | '.join(cells) + ' |')
        lines += ['', 'Same frozen 1,598 samples, threshold 0 kg/m³ and four center columns.',
                  'Height errors are conditional on both heights being available; compare their sample counts.',
                  'VIP-CT uses the official network with documented local RGB/LWC/training adaptations.',
                  'These results are not an exact reproduction of Cloud4D paper Table 1.']
        if cutoff is not None:
            lines += [f'Filtered v2 additionally applies a {cutoff:g} g/m³ per-voxel density floor before spatial averaging.',
                      'That floor was selected on synthetic validation only. It is not image-based space carving.',
                      'The raw v2 row provides the comparison without this additional postprocessing.']
        (eval_dir / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('REAL_METRICS ' + json.dumps(metrics), flush=True)
    return metrics


def check():
    """Projection and voxel-coordinate invariants independent of observed LWC."""
    cameras = Cloud4DCameras(ROOT / 'data/synthetic/large_eddy_simulations', 'cpu')
    centers = cameras.get_camera_center()[0]
    errors = []
    for c in range(6):
        point = centers[c] + cameras.poses[c, :3, 2]
        uv = cameras.project_points([point[None]])[0][c, 0]
        errors.append(float((uv - cameras.intrinsics[c, :2, 2]).abs().max()))
        assert errors[-1] < .002
    xyz = coordinates(np.array([np.ravel_multi_index((99, 99, 0), GRID),
                                np.ravel_multi_index((100, 100, 159), GRID)]))
    torch.testing.assert_close(xyz, torch.tensor([[-.0125, -.0125, .0125], [.0125, .0125, 3.9875]]))
    rng = np.random.RandomState(3)
    points = torch.tensor(rng.uniform([-2.5, -2.5, 0], [2.5, 2.5, 4], (100, 3)), dtype=torch.float32)
    uv = cameras.project_points([points])[0].numpy()
    reference_errors = []
    for c, camera in enumerate(ORDER):
        p, side = camera.split('_')
        base = ROOT / 'data/synthetic/large_eddy_simulations' / f'perspective_{p[1:]}'
        pose = np.load(base / f'{side}_cam2world.npy').astype(np.float64)
        K = np.load(base / f'{side}_intrinsic.npy').astype(np.float64)
        camera_points = np.c_[points.numpy().astype(np.float64) * 1000, np.ones(100)] @ np.linalg.inv(pose).T
        projected = camera_points[:, :3] @ K.T
        expected = projected[:, :2] / projected[:, 2:]
        valid = (camera_points[:, 2] > 1) & (np.abs(expected).max(-1) < 2000)
        reference_errors.append(float(np.max(np.abs(expected[valid] - uv[c, valid]))))
        assert reference_errors[-1] < .01
    result = dict(optical_axis_max_pixel_error=max(errors), numpy_reference_max_pixel_error=max(reference_errors),
                  radar_first_last_centers_km=xyz.tolist(), official_commit=COMMIT)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check')
    train_parser = sub.add_parser('train')
    train_parser.add_argument('--output', required=True)
    train_parser.add_argument('--terragen-steps', type=int, default=20000)
    train_parser.add_argument('--les-steps', type=int, default=40000)
    train_parser.add_argument('--queries', type=int, default=1000)
    train_parser.add_argument('--workers', type=int, default=2)
    train_parser.add_argument('--lr', type=float, default=5e-5)
    train_parser.add_argument('--seed', type=int, default=3)
    train_parser.add_argument('--validate-every', type=int, default=1000)
    train_parser.add_argument('--min-steps', type=int, default=5000)
    train_parser.add_argument('--patience', type=int, default=8)
    train_parser.add_argument('--log-every', type=int, default=25)
    train_parser.add_argument('--no-augment', action='store_true')
    train_parser.add_argument('--evaluate', action='store_true')
    train_parser.add_argument('--loss', choices=['relative', 'mse'], default='relative')
    train_parser.add_argument('--max-grad-norm', type=float, default=1e30)
    train_parser.add_argument('--image-statistics')
    train_parser.add_argument('--recipe', default='v1')
    train_parser.add_argument('--calibrate-noise-floor', action='store_true')
    eval_parser = sub.add_parser('evaluate')
    eval_parser.add_argument('--output', required=True)
    eval_parser.add_argument('--checkpoint', required=True)
    eval_parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.command == 'check':
        check()
    elif args.command == 'train':
        train(args)
    else:
        evaluate(args.output, args.checkpoint, args.limit)


if __name__ == '__main__':
    main()
