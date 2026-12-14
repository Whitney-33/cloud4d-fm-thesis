"""Launch the pipeline in a session that survives terminal/tool disconnection."""
import argparse
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('profile', choices=['smoke', 'debug', 'full'])
parser.add_argument('--gpus', type=int, default=1)
parser.add_argument('--devices', default='0')
parser.add_argument('--gradient-accumulation-steps', type=int, default=None,
                    help='default: full uses 4/GPU_COUNT to keep effective batch 4; other profiles use 1')
args = parser.parse_args()
if args.gpus < 1 or (args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps < 1):
    parser.error('GPU count and accumulation count must be positive')
logs = root / 'logs'
logs.mkdir(exist_ok=True)
pid_file = logs / f'{args.profile}.pid'
if pid_file.exists():
    try:
        pid = int(pid_file.read_text())
        cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
        if b'train_pipeline.sh' in cmdline:
            raise SystemExit(f'Pipeline already running: PID {pid}')
    except (FileNotFoundError, ProcessLookupError):
        pass
with (logs / f'{args.profile}.log').open('a') as log:
    command = ['bash', str(root / 'scripts/train_pipeline.sh'), args.profile, str(args.gpus), args.devices]
    if args.gradient_accumulation_steps is not None:
        command.append(str(args.gradient_accumulation_steps))
    process = subprocess.Popen(
        command,
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
pid_file.write_text(f'{process.pid}\n')
print(f'Started PID {process.pid}; log: {logs / (args.profile + ".log")}')
