"""Resume a real published checkpoint using only the two extracted release archives."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(program, reference, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for archive, directory in ((program, 'server'), (reference, 'sample')):
        with zipfile.ZipFile(archive) as z:
            z.extractall(destination / directory)
    job = destination / 'sample' / 'seed-11'
    meta = json.loads((job.parent / 'reference.json').read_bytes())
    if any(digest(job / name) != h for name, h in meta['sha256'].items()):
        raise ValueError('reference file integrity mismatch')
    cmd = [sys.executable, '-B', str(destination / 'server' / 'tool' / 'mixed_run.py')]
    subprocess.run(cmd + ['train', '--profile', 'v2', '--run', str(job), '--seed', '11',
                          '--planned', '262144', '--target', '69632', '--threads', '5',
                          '--store-gb', '0.8'], check=True)
    state, = job.glob('session-*.json')
    session = json.loads(state.read_bytes())
    if (session['initial'], session['iteration'], session['stop_reason']) != (65536, 69632, 'target'):
        raise ValueError('resume did not advance from the packaged checkpoint')
    output = destination / 'after-resume.bin'
    subprocess.run(cmd + ['export', '--run', str(job), '--output', str(output)], check=True)
    export = json.loads(Path(str(output) + '.export.json').read_bytes())
    marker = json.loads((job / 'checkpoints' / 'checkpoint-69632' / 'complete.json').read_bytes())
    if (marker['last_snapshot_iteration'] != 69632 or export['iteration'] != 69632 or
            export['checkpoint_sha256'] != marker['checkpoint_sha256'] or export['policy_sha256'] != digest(output)):
        raise ValueError('new checkpoint and export do not agree')
    return dict(program_sha256=digest(program), reference_sha256=digest(reference),
                reference_bytes=reference.stat().st_size, seed=11, initial=65536, resumed=69632,
                export_sha256=digest(output), infosets=marker['infosets'], threads=session['threads'],
                seconds=session['wall_seconds'], peak_rss_bytes=session['peak_rss_bytes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('program', 'reference', 'destination', 'receipt'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    receipt = verify(args.program.resolve(), args.reference.resolve(), args.destination.resolve())
    with args.receipt.open('x', encoding='utf8') as out:
        json.dump(receipt, out, indent=2)
        out.write('\n')
    print(json.dumps(receipt))
