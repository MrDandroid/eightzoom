"""Wait for the six predeclared training/export jobs to finish before reading the holdout."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
exe = root / 'bin/v7_offgrid_match.exe'
runner = Path('E:/eightzoom/worktrees/v7-full-betting-history/learning/zoom8_mccfr/fixed_iterations/five_stack_eval.py')
digest = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
assert digest(exe) == '09fa14162a323b2c46fad3bb3cb62403def45caa4f242ab183d0967d06c22ffa'
assert digest(root/'protocol.json') == '02bfe9db0f69ecdfbe72ad5bd2f684b570c15cdda0fb9e6bad848b89f6c1c30e'
read = lambda p: json.loads(p.read_bytes())
p=read(root/'protocol.json')
while not (root/'measurements/B33-export.json').is_file():
    for status in (root/'measurements').glob('*.json'):
        r=read(status)
        if r.get('returncode') not in (None,0):
            raise RuntimeError(f'training failed: {status}')
    time.sleep(10)
preflight = {}
for run in p['runs']:
    d = root/run
    marker = read(d/'train/checkpoint-115200/complete.json')
    meta = read(d/'average.bin.export.json')
    assert read(root/'measurements'/(run+'-export.json'))['returncode']==0
    assert meta['mode']=='average_or_uniform' and meta['iteration']==115200 and meta['seed']==int(run[1:])
    assert meta['snapshot_sha256']==marker['snapshot_sha256'] and marker['snapshot_count']>0
    assert digest(d/'average.bin')==meta['policy_sha256']
    assert digest(d/'profile.json')==meta['config_sha256']
    preflight[run]=dict(export_sha256=meta['policy_sha256'],snapshots=marker['snapshot_count'])
preflight['evaluator_sha256']=digest(exe)
with (root/'offgrid-inputs.json').open('x',encoding='utf-8') as f:
    json.dump(preflight,f,indent=2)
subprocess.run([sys.executable,runner,root,'--exe',exe],check=True)
