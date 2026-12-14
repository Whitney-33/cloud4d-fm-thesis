"""Print background PID, current stage, and most recent local metrics."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('profile', nargs='?', choices=['smoke', 'debug', 'full'], default='debug')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
logs = root / 'logs'
pid_file = logs / f'{args.profile}.pid'
if pid_file.exists():
    pid = pid_file.read_text().strip()
    process = Path(f'/proc/{pid}/cmdline')
    alive = process.exists() and b'train_pipeline.sh' in process.read_bytes()
    print(f'Pipeline PID={pid} active={alive}')
pointer = logs / f'latest_{args.profile}_run.txt'
if pointer.exists():
    run = Path(pointer.read_text().strip())
    print(f'Output: {run}')
    for name in ['stage1_pretrain', 'stage1_les', 'stage2_les']:
        metrics = run / name / 'metrics.jsonl'
        if metrics.exists():
            entries = [json.loads(line) for line in metrics.read_text().splitlines()]
            for split in ['train', 'validation_sample']:
                last = next((row for row in reversed(entries) if row['split'] == split), None)
                if last:
                    print(name, json.dumps(last, ensure_ascii=False))
        else:
            print(f'{name}: no metrics yet')
log = logs / f'{args.profile}.log'
if log.exists():
    print('\nRecent log:')
    print('\n'.join(log.read_text(errors='replace').splitlines()[-8:]))
