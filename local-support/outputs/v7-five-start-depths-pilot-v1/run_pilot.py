"""Run the two pre-registered local arms serially, measuring training separately from export."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
measure = root / 'measurements' / 'measure_process.py'
exe = root / 'bin' / 'zoom8_mccfr.exe'
protocol = root / 'protocol.json'
assert hashlib.sha256(protocol.read_bytes()).hexdigest() == '02bfe9db0f69ecdfbe72ad5bd2f684b570c15cdda0fb9e6bad848b89f6c1c30e'
p = json.loads(protocol.read_bytes())
old = root.parent / 'v7-capacity-seed11-local-v1/profiles/v7-11.json'
buckets = json.loads(old.read_bytes())['buckets']

def checked(*args):
    subprocess.run(args, check=True, cwd=root)

def read(path):
    return json.loads(path.read_bytes())

def run(label):
    seed = int(label[1:])
    arm = label[0]
    target = p['training']['iterations']
    base = root / label
    base.mkdir(exist_ok=True)
    cfg = base / 'profile.json'
    run_dir = base / 'train'
    checkpoint = run_dir / ('checkpoint-' + str(target))
    marker = checkpoint / 'complete.json'
    policy = base / 'average.bin'
    if not cfg.exists():
        checked(exe, 'init-v7-depth-' + {'A':'control','B':'five'}[arm], cfg, buckets,
                str(seed), str(target), '20', '9.5')
    config = read(cfg)
    assert config['seed'] == seed and config['planned_iterations'] == target and config['threads'] == 20
    assert config['format'] == 'zoom8-mixed-depth-v7' and config['schedule']['avg_after'] == 8000
    assert config['snapshot_every'] == 2000 and config['memory_gb'] == 9.5
    if not marker.exists():
        print('Training', label, flush=True)
        checked(sys.executable, measure, label, exe, 'train', cfg, run_dir, str(target), '7200')
    data = read(marker)
    assert data['iteration'] == target and data['player_traversals'] == 8 * target
    assert not data['full'] and data['collisions'] == 0 and data['snapshot_count'] > 0 and data['runtime_threads'] == 20
    if not policy.exists():
        print('Exporting', label, flush=True)
        checked(sys.executable, measure, label + '-export', exe, 'export-average', run_dir, policy)
    provenance = read(base / 'average.bin.export.json')
    assert provenance['mode'] == 'average_or_uniform' and provenance['iteration'] == target
    print('Complete', label, 'rows', data['infosets'], 'snapshots', data['snapshot_count'], flush=True)

if __name__ == '__main__':
    if any(name.startswith('ZOOM8_') for name in os.environ):
        raise RuntimeError('Launch the experiment from a clean environment without runtime overrides')
    for label in p['runs']:
        if shutil.disk_usage(root).free < 55 * 1024**3:
            raise RuntimeError('Insufficient disk reserve')
        run(label)
