"""Repeat the old/new real-checkpoint verification, without starting a trainer."""
from datetime import datetime
from pathlib import Path
import os
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
source = root.parent / 'v7-capacity-seed11-local-v1/jobs/v7-11/run-100000000/checkpoint-760237'
run = root / ('replay-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
if shutil.disk_usage(root).free < 62 * 1024 ** 3:
    raise SystemExit('Allow 12 GiB of temporary test output and 50 GiB of remaining space.')
run.mkdir()
for reader in ['old', 'new']:
    for mode in ['mutate', 'restore']:
        subprocess.run([root/'bin'/(reader+'_verify.exe'), mode, source, run/reader], check=True)
for reader, writer in [('old', 'new'), ('new', 'old')]:
    combined = run / (reader+'-reads-'+writer)
    combined.mkdir()
    for name in ['blueprint.bin', 'preflop-fill.bin', 'v7-street-stats.bin', 'mutate.json']:
        os.link(run/writer/name, combined/name)
    subprocess.run([root/'bin'/(reader+'_verify.exe'), 'restore', source, combined], check=True)
subprocess.run([sys.executable, root/'measurements/compare_saved.py', run/'old',
                run/'new', run/'equivalence.json'], check=True)
for dirname in ['old', 'new', 'old-reads-new', 'new-reads-old']:
    for name in ['blueprint.bin', 'v7-street-stats.bin', 'preflop-fill.bin']:
        (run/dirname/name).unlink()
print(run/'equivalence.json')
