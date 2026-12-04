"""Produce three nested checkpoints on one fixed mixed-depth training schedule, without inspecting payoffs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / 'experiments/generated' / HERE.name
OLD = ROOT / 'experiments/zoom8-mixed-pilot-v2/trial.json'
TRAINER = ROOT / 'experiments/generated/zoom8-mixed-v2-build/release/zoom8_mccfr.exe'
OPERATOR = ROOT / 'verification/zoom8_selfplay/mixed_run.py'
STAGES = (262144, 1048576, 4194304)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def publish(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise ValueError(f'Conflicting previous run: {path}')
        return
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def train(out):
    trial = json.loads(OLD.read_bytes())
    previous = json.loads((OLD.parent / 'bind.json').read_bytes())
    buckets = Path(json.loads(Path(previous['seeds']['11']['config']).read_bytes())['buckets'])
    if sha(TRAINER) != trial['trainer_sha256'] or trial['range_bb_inclusive'] != [50, 300]:
        raise ValueError('Unexpected trainer or previous profile')
    out.mkdir(parents=True, exist_ok=True)
    contract = dict(version=HERE.name, trainer_sha256=sha(TRAINER), profile=trial['profile'],
                    seeds=trial['seeds'], threads=trial['threads'], store_gb=trial['store_gb_decimal'],
                    stages=list(STAGES), original_trial_sha256=sha(OLD), schedule='one fixed native 4194304 horizon',
                    training_inputs='self-play only; no access to independent evaluator or opponent rewards')
    publish(out / 'protocol.json', contract)
    binding = dict(planned_iterations=STAGES[-1], seeds={})
    resources = {}
    for seed in contract['seeds']:
        job = out / f'seed-{seed}'
        cfg = job / 'checkpoints/config.json'
        row = dict(config=str(cfg))
        resources[str(seed)] = {}
        for n in STAGES:
            start = time.monotonic()
            folder = job / 'checkpoints' / f'checkpoint-{n}'
            policy = job / f'policy-{n}.bin'
            if not (folder / 'complete.json').exists():
                subprocess.run([sys.executable, '-B', OPERATOR, 'train', '--profile', 'v2',
                                '--trainer', TRAINER, '--run', job, '--buckets', buckets,
                                '--seed', str(seed), '--planned', str(STAGES[-1]), '--target', str(n),
                                '--threads', str(contract['threads']), '--store-gb', str(contract['store_gb'])], check=True)
            if not policy.is_file():
                subprocess.run([sys.executable, '-B', OPERATOR, 'export', '--trainer', TRAINER,
                                '--run', job, '--iteration', str(n), '--output', policy], check=True)
            m = json.loads((folder/'complete.json').read_bytes())
            side = json.loads(Path(str(policy)+'.export.json').read_bytes())
            c = json.loads(cfg.read_bytes())
            if (c['planned_iterations'] != STAGES[-1] or m['seed'] != seed or m['iteration'] != n or
                    m['full'] or m['collisions'] or m['config_sha256'] != sha(cfg) or
                    m['snapshot_count'] != n // c['snapshot_every'] or
                    m['checkpoint_sha256'] != sha(folder/'blueprint.bin') or
                    m['snapshot_sha256'] != sha(folder/'snapshots.sum') or
                    side['checkpoint_sha256'] != m['checkpoint_sha256'] or side['policy_sha256'] != sha(policy)):
                raise ValueError(f'Failed provenance or coverage at {seed} {n}')
            row[str(n)] = str(policy)
            sessions = [json.loads(s.read_bytes()) for s in job.glob('session-*.json')]
            session, = [s for s in sessions if s['iteration']==n and s['requested']==n and s['stop_reason']=='target']
            resources[str(seed)][str(n)] = dict(session=session, rows=m['infosets'], slots=m['slots'],
                snapshot_count=m['snapshot_count'], policy_bytes=policy.stat().st_size,
                checkpoint_bytes=sum((folder/x).stat().st_size for x in ('blueprint.bin','snapshots.sum')),
                policy_sha256=side['policy_sha256'], config_sha256=m['config_sha256'],
                marker_sha256=sha(folder/'complete.json'), average_calls=m['average_trigger_calls'])
            print(f'Verified seed {seed}, iteration {n}, {time.monotonic()-start:.1f} seconds this invocation',flush=True)
        binding['seeds'][str(seed)] = row
    publish(out/'bind.json', binding)
    publish(out/'resources.json', dict(bind_sha256=sha(out/'bind.json'), protocol=contract, seeds=resources))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUTPUT)
    train(p.parse_args().out.resolve())
