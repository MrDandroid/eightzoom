"""Cross-read both diagnostic checkpoints, sharing the large immutable data via hard links."""
import os
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    original = Path(sys.argv[1])
    for reader, writer in [('baseline', 'candidate'), ('candidate', 'baseline')]:
        target = root / (reader + '-reads-' + writer)
        target.mkdir()
        for name in ['blueprint.bin', 'preflop-fill.bin', 'v7-street-stats.bin', 'mutate.json']:
            os.link(root / writer / name, target / name)
        exe = Path('E:/eightzoom/build/v7-zero-' + reader + '/release/examples/v7_zero_replay.exe')
        subprocess.run([sys.executable, str(root / 'measurements/measure_process.py'),
                        target.name, str(exe), 'restore', original, target], check=True)
