"""Stop only the selected task's detached training process group."""
import argparse
import os
from pathlib import Path
import signal

parser = argparse.ArgumentParser()
parser.add_argument('profile', choices=['smoke', 'debug', 'full'])
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
pid_path = root / 'logs' / f'{args.profile}.pid'
if not pid_path.exists():
    raise SystemExit('No recorded pipeline PID')
pid = int(pid_path.read_text())
process = Path(f'/proc/{pid}/cmdline')
if not process.exists() or b'train_pipeline.sh' not in process.read_bytes():
    raise SystemExit('Recorded pipeline is no longer running')
if os.getpgid(pid) != pid:
    raise SystemExit('Refusing: recorded PID is not the expected independent process group')
os.killpg(pid, signal.SIGTERM)
print(f'Sent SIGTERM to pipeline process group {pid}; checkpoints already written remain available.')
