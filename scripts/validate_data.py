"""Verify author data pairing, calibration, sample volume shape, and EXR IO."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('dataset', choices=['terragen', 'les'])
parser.add_argument('--archive', type=Path, required=True)
args = parser.parse_args()
expected_sha = {
    'terragen': 'c5343143787fd60933cc5b6add614d6d6a73af5d74fd764974f9b62c6043965b',
    'les': 'e205dc463d49f32a2b2b9d9ea98e4f8c5499e4b1c7269cd370aaed0afc820a51',
}[args.dataset]
digest = hashlib.sha256()
with args.archive.open('rb') as f:
    for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
        digest.update(block)
assert digest.hexdigest() == expected_sha, 'Archive SHA256 mismatch'
folder = root / 'data/synthetic' / ('terragen' if args.dataset == 'terragen' else 'large_eddy_simulations')
volumes = sorted((folder / 'volumes').glob('*.npz'))
expected_count = 1000 if args.dataset == 'terragen' else 1523
assert len(volumes) == (1000 if args.dataset == 'terragen' else 1873), len(volumes)
volume_ids = {p.stem for p in volumes}
reference_ids = None
for camera in range(1, 4):
    for side in ['left', 'right']:
        camera_folder = folder / f'perspective_{camera}'
        files = sorted((camera_folder / f'{side}_images').iterdir())
        ids = [p.stem[:4] if args.dataset == 'terragen' else p.stem for p in files]
        assert len(ids) == expected_count, (camera_folder, side, len(ids))
        assert set(ids) <= volume_ids, f'Missing GT volumes: {camera_folder} {side}'
        if reference_ids is None:
            reference_ids = ids
        assert ids == reference_ids, f'Mismatched camera sample ordering: {camera_folder} {side}'
        for name, shape in [('cam2world', (4, 4)), ('intrinsic', (3, 3))]:
            array = np.load(camera_folder / f'{side}_{name}.npy')
            assert array.shape == shape and np.isfinite(array).all()
        if args.dataset == 'les':
            image = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
            assert image is not None and image.shape == (480, 640, 3)
paired_volumes = [folder / 'volumes' / f'{name}.npz' for name in reference_ids]
for index in [0, len(paired_volumes) // 2, len(paired_volumes) - 1]:
    array = np.load(paired_volumes[index])['a']
    assert array.shape == (200, 200, 160), (paired_volumes[index], array.shape)
    assert np.isfinite(array).all() and array.min() >= 0
manifest = dict(dataset=args.dataset, revision='ce1860cb3b989dd515d24f7a9ec4c9863c931de4',
                sha256=expected_sha, archive=str(args.archive.resolve()), samples=len(paired_volumes),
                available_volume_files=len(volumes), unpaired_volume_files=len(volumes)-len(paired_volumes),
                cameras=6, grid_shape=[200, 200, 160], voxel_size_m=25,
                paired_ids_verified=True, checked_volume_indices=[0, len(paired_volumes) // 2, len(paired_volumes) - 1])
(root / f'data/{args.dataset}_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
(root / f'data/{args.dataset}.ready').touch()
print(json.dumps(manifest, indent=2), flush=True)
