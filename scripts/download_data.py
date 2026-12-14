"""Download the pinned public release, check SHA256, extract, and validate.

Training needs the two synthetic archives. --real-world also prepares camera
sequences for later inference. The public release does not supply radar labels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(root / '.cache/huggingface'))
os.environ.setdefault('HF_XET_HIGH_PERFORMANCE', '1')
from huggingface_hub import HfApi, hf_hub_download

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--real-world', action='store_true')
args = parser.parse_args()
revision = 'ce1860cb3b989dd515d24f7a9ec4c9863c931de4'
entries = list(HfApi().list_repo_tree('jacoblin/cloud4d', repo_type='dataset',
                                     revision=revision, recursive=True))
metadata = {entry.path: entry for entry in entries if hasattr(entry, 'lfs') and entry.lfs}


def prepare(path):
    entry = metadata[path]
    archive = root / 'data/downloads' / Path(path).name
    if not archive.exists() or archive.stat().st_size != entry.size:
        print(f'DOWNLOAD {path} ({entry.size / 1e9:.2f} GB)', flush=True)
        archive = Path(hf_hub_download('jacoblin/cloud4d', path, repo_type='dataset',
                                      revision=revision, local_dir=root / 'data/hf_downloads'))
    digest = hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    expected = entry.lfs.sha256
    if digest.hexdigest() != expected:
        raise RuntimeError(f'SHA256 mismatch: {archive}')
    subset = Path(path).parts[0]
    target = root / 'data' / subset
    target.mkdir(parents=True, exist_ok=True)
    print(f'EXTRACT {archive}', flush=True)
    subprocess.run(['tar', '-xzf', str(archive), '-C', str(target)], check=True)
    print(f'EXTRACTED {path}', flush=True)
    return dict(path=path, archive=str(archive), sha256=expected, size=entry.size)


for name, path in [('terragen', 'synthetic/terragen.tar.gz'),
                   ('les', 'synthetic/large_eddy_simulations.tar.gz')]:
    if (root / f'data/{name}.ready').exists():
        print(f'ALREADY_VERIFIED {name}', flush=True)
        continue
    record = prepare(path)
    subprocess.run([sys.executable, str(root / 'scripts/validate_data.py'), name,
                    '--archive', record['archive']], check=True)
print('SYNTHETIC_DATA_READY', flush=True)
if args.real_world:
    paths = sorted(path for path in metadata if path.startswith('real_world/'))
    with ThreadPoolExecutor(max_workers=2) as executor:
        records = list(executor.map(prepare, paths))
    (root / 'data/real_world_manifest.json').write_text(
        json.dumps(dict(revision=revision, archives=records), indent=2) + '\n')
    print('REAL_WORLD_CAMERAS_READY', flush=True)
