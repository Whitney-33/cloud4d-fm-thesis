"""Archive the exact local code, dependencies and audited configuration per run."""
import argparse
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import subprocess
import tarfile
from datetime import datetime, timezone

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--profile', choices=['smoke', 'debug', 'full', 'stage2_lwp'], required=True)
parser.add_argument('--gpus', type=int, required=True)
parser.add_argument('--devices', required=True)
parser.add_argument('--gradient-accumulation-steps', type=int, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
selected = [root / 'README.md', root / 'REPRODUCTION.txt', root / 'CONFIGURATION_AUDIT.txt',
            root / 'requirements.txt', root / 'requirements.lock.txt', root / 'deepspeed_config.yaml']
selected += list((root / 'src').rglob('*.py')) + list((root / 'scripts').glob('*.py')) + list((root / 'scripts').glob('*.sh')) + list((root / 'tests').glob('*.py'))
selected = sorted(set(p for p in selected if p.is_file()))
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
with tarfile.open(output / 'source_snapshot.tar.gz', 'w:gz') as archive:
    for path in selected:
        archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
diff = subprocess.check_output(['git', 'diff', '--no-ext-diff', 'HEAD'], cwd=root, text=True)
(output / 'source.diff').write_text(diff)
packages = sorted(f'{d.metadata["Name"]}=={d.version}' for d in distributions())
(output / 'installed_packages.txt').write_text('\n'.join(packages) + '\n')
upstream_paths = ['src/models.py', 'src/data.py', 'src/augmentor.py', 'src/sparse_cnn.py']
modified = [name for name in upstream_paths
            if subprocess.check_output(['git', 'show', f'HEAD:{name}'], cwd=root) != (root / name).read_bytes()]
spec = dict(
    started_utc=datetime.now(timezone.utc).isoformat(), profile=args.profile,
    upstream_commit=commit, gpu_count=args.gpus, cuda_visible_devices=args.devices,
    batch_per_gpu=1, gradient_accumulation_steps=args.gradient_accumulation_steps,
    effective_global_batch=args.gpus * args.gradient_accumulation_steps,
    step_unit='optimizer_update', sync_with_dataloader=False,
    phases=[dict(name='stage1_pretrain', steps=20000, lr=1e-4, schedule='cosine'),
            dict(name='stage1_les', steps=40000, lr=1e-5, schedule='constant'),
            dict(name='stage2_les', steps=30000, lr=1e-5, schedule='constant')]
        if args.profile == 'full' else (
            [dict(name='stage2_les', steps=30000, lr=1e-5, schedule='constant',
                  stage2_lwp_conservation=True)] if args.profile == 'stage2_lwp' else None
        ),
    initialization='Frozen Stage 1 checkpoint; fresh Stage 2 and optimizer'
        if args.profile == 'stage2_lwp' else 'Fresh Cloud4D weights for phase 1; no debug checkpoint loaded',
    model_and_data_match_upstream=not modified, modified_model_data_files=modified, source_sha256=hashes,
    notes=['Effective batch = GPU count * microbatch per GPU * gradient accumulation count.',
           'Every phase step, scheduler step, validation and save interval counts optimizer updates.',
           'Accumulation windows carry across epoch boundaries; gradients are averaged and clipped once per update.',
           'The checkpoint format matches the public release.',
           'Training harness retains documented gradient clipping, scheduler and validation-mode fixes.'],
)
(output / 'run_manifest.json').write_text(json.dumps(spec, indent=2) + '\n')
print(f'Archived source and configuration: {output}', flush=True)
