"""Start TensorBoard locally in a detached session."""
from pathlib import Path
import socket
import subprocess

root = Path(__file__).resolve().parents[1]
with socket.socket() as s:
    running = s.connect_ex(('127.0.0.1', 6006)) == 0
if running:
    print('Port 6006 is already in use; existing service left running.')
else:
    with (root / 'logs/tensorboard.log').open('a') as log:
        p = subprocess.Popen([str(root / '.venv/bin/tensorboard'), '--logdir', str(root / 'runs'),
                              '--host', '127.0.0.1', '--port', '6006'], cwd=root,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    (root / 'logs/tensorboard.pid').write_text(f'{p.pid}\n')
    print(f'TensorBoard PID={p.pid}: http://127.0.0.1:6006')
