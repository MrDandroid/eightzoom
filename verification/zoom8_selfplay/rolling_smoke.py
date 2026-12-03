"""Run the Windows rolling-storage compatibility check against a frozen small checkpoint."""
import json
import numpy as np
from .score import read_state
import shutil
import subprocess
import time
from pathlib import Path

from . import live_training as live


def run():
    outputs = live.OUTPUTS
    base = outputs/'zoom8-history-validation-1796221423564348500/deterministic-wide-base'
    job = outputs/f'zoom8-live-training-test-rolling-{time.time_ns()}'
    rolling = job/'model'
    legacy = job/'reference'
    release = live.ROLLING_EXE.parent
    for directory in (rolling, legacy):
        directory.mkdir(parents=True)
        shutil.copyfile(base/'config.json', directory/'config.json')
        shutil.copyfile(base/'manifest-10000.json', directory/'manifest.json')

    def invoke(args):
        with (job/'native.log').open('ab') as log:
            subprocess.run([str(a) for a in args], stdout=log, stderr=log, check=True)

    for boundary in (11000, 12000, 20000, 21000, 22000):
        for directory in (rolling, legacy):
            args = [release/'train_growth.exe', '--resume', '--disk-history', '--temporal',
                    '--live-stop', job/'STOP', '--buckets', live.BUCKETS, '--target', boundary,
                    '--seed', 11, '--out-dir', directory, '--threads', 1, '--seconds', 600]
            invoke(args + (['--rolling'] if directory == rolling else []))
        manifest = live.read(rolling/'manifest.json')
        reference = live.read(legacy/'manifest.json')
        for name in ('raw.bin','snapshots.sum'):
            key = f'checkpoint-{boundary}/{name}'
            assert live.sha(rolling/key) == live.sha(legacy/key)
        assert manifest['snapshots'] == reference['snapshots']
        assert not (rolling/f'checkpoint-{boundary}/average.bin').exists()
        assert live.can_reuse_rolling_store(rolling/f'manifest-{boundary}.json',manifest)
        if boundary == 11000:
            assert live.pin_saved_checkpoint(rolling/'manifest-11000.json')==11000
        live.retire_rolling(rolling,boundary)
    assert not (rolling/'checkpoint-12000/raw.bin').exists()
    assert not (rolling/'checkpoint-12000/snapshots.sum').exists()
    assert not live.can_reuse_rolling_store(rolling/'manifest-11000.json',live.read(rolling/'manifest-11000.json'))
    verify_evaluations(job,release,rolling,legacy)


def verify_evaluations(job,release,rolling,legacy):
    def invoke(args):
        subprocess.run([str(arg) for arg in args],check=True)

    for boundary in (11000,21000,22000):
        export = job/f'export-{boundary}'
        if not export.exists():
            invoke([release/'evaluate_growth.exe',rolling/f'manifest-{boundary}.json',live.BUCKETS,
                1,1,export,'--live-checkpoint','--export-post-average'])
        left, weights = read_state(export/'average.bin')
        right, expected = read_state(legacy/f'checkpoint-{boundary}/average.bin')
        # Parallel hash-table insertion may permute index rows; lookup is by key.
        assert np.array_equal(weights, expected)
        assert np.array_equal(left[np.argsort(left['key'])],right[np.argsort(right['key'])])
        del left, right, weights, expected
        outcomes = []
        for directory in (rolling, legacy):
            log = job/f'eval-{directory.name}-{boundary}.jsonl'
            invoke([release/'evaluate_growth.exe',directory/f'manifest-{boundary}.json',
                    live.BUCKETS,16,87654321,log,'--live-checkpoint'])
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            assert rows[-1]['unchanged_after_evaluation']
            values = [(r['returns_ticks'],r['rake_ticks']) for r in rows if r['type']=='cluster']
            assert len(values)==48
            outcomes.append((values, next(r['counts'] for r in rows if r['type']=='summary')))
        assert outcomes[0]==outcomes[1]
    live.atomic(job/'result.json',dict(verified_boundaries=[11000,12000,20000,21000,22000],
                retained=[11000,21000,22000],retired=[12000,20000],paired_hands=3*48*8,
                identical_exported_keys_offsets_and_all_weights=True,identical_raw_and_sums=True,identical_history_snapshots=True,
                identical_returns_rake_and_coverage=True))
    print(job/'result.json')


if __name__ == '__main__':
    run()

