"""Run the existing fixed-200BB judge on the sealed long-campaign comparison."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENTS = ROOT / 'experiments'
GENERATED = EXPERIMENTS / 'generated'
OUT = GENERATED / HERE.name
CAMPAIGN = GENERATED / 'zoom8-fixed200-compact-desktop-100m-v1'
PRIOR = GENERATED / 'zoom8-fixed200-compact-training-v1'
ORIGINAL = EXPERIMENTS / 'zoom8-fixed200-compact-validation-v1'
EXE = GENERATED / 'zoom8-fixed200-compact-validation-judge-build/target/release/fixed_compact_judge.exe'
PROTOCOL = HERE / 'protocol.json'
SEEDS = (11, 22, 33)
STAGES = (1_000_000, 25_000_000, 50_000_000, 100_000_000)

# Reuse the original judge's guarded serial subprocess runner, output receipts and publication.
sys.path.insert(0, str(EXPERIMENTS / 'zoom8-mixed-holdout-v1'))
from protocol import FIELDS, check, publish, read, sha
from run import execute


def bindings():
    prior_judge = read(ORIGINAL / 'judge/receipts/judge-binding.json')
    check(sha(EXE) == prior_judge['judge_sha256'], 'audited native judge has changed')
    state = read(CAMPAIGN / 'controller.json')
    check(state['state'] == 'complete' and state['completed_seeds'] == len(SEEDS)
          and state['seeds'] == list(SEEDS) and state['planned'] == STAGES[-1], 'campaign unfinished')
    old_fold = GENERATED / ORIGINAL.name / 'specs/fold.json'
    check(sha(old_fold) == prior_judge['arm_specs']['fold'], 'original game specification changed')
    common = read(old_fold)
    for name in ('arm', 'family', 'training_seed', 'stage', 'model', 'model_sha256'):
        del common[name]
    common.update(protocol=str(PROTOCOL), protocol_sha256=sha(PROTOCOL))
    check(all(sha(Path(common['buckets']) / key) == digest for key, digest in common['bucket_hashes'].items()),
          'audited bucket tables have changed')
    arms = {'fold': dict(**common, arm='fold', family='fold', training_seed=0, stage=0,
                         model=None, model_sha256=None)}
    for stage in STAGES:
        for seed in SEEDS:
            prior = stage == STAGES[0]
            job = (PRIOR if prior else CAMPAIGN) / f'seed-{seed}'
            policy = job / (f'policy-{stage}.bin' if prior else f'exports/{stage}/policy.bin')
            side_file = Path(str(policy) + '.export.json')
            side = read(side_file)
            config_file = job / 'checkpoints/config.json'
            config = read(config_file)
            ck = job / 'checkpoints' / f'checkpoint-{stage}'
            marker = read(ck / 'complete.json')
            horizon = STAGES[0] if prior else STAGES[-1]
            check(side['seed'] == marker['seed'] == config['seed'] == seed and
                  side['iteration'] == marker['iteration'] == stage and
                  config['planned_iterations'] == horizon and
                  side['rules'] == marker['rules'] == config['format'] == 'zoom8-fixed-200bb-compact-v2' and
                  config['mixed_depth']['live_utg_straddle_ticks'] == 400 and
                  config['game'] == common['game'] and config['sizing'] == common['sizing'] and
                  config['mixed_depth']['sampler'] == 'fixed-200bb-eight-seats-v1' and
                  config['bucket_hashes'] == side['bucket_hashes'] == marker['bucket_hashes'] == common['bucket_hashes'] and
                  side['mode'] == 'average_or_uniform' and not marker['full'] and
                  marker['snapshot_count'] == stage * 64 // horizon, f'bad identity or averaging schedule: {policy}')
            for key, path in [('config_sha256', config_file), ('checkpoint_sha256', ck / 'blueprint.bin'),
                              ('snapshot_sha256', ck / 'snapshots.sum')]:
                check(side[key] == marker[key] == sha(path), f'corrupt input: {path}')
            check(side['policy_sha256'] == sha(policy), f'corrupt export: {policy}')
            if prior:
                old_arm = f'new-{stage}-{seed}'
                old_spec = GENERATED / ORIGINAL.name / 'specs' / f'{old_arm}.json'
                check(sha(old_spec) == prior_judge['arm_specs'][old_arm] and
                      read(old_spec)['model_sha256'] == side['policy_sha256'], 'prior policy changed')
            name = f'compact-{stage}-{seed}'
            arms[name] = dict(**common, arm=name, family='new', training_seed=seed, stage=stage,
                              model=str(policy), model_sha256=side['policy_sha256'], export_sha256=sha(side_file),
                              config_sha256=side['config_sha256'], marker_sha256=sha(ck / 'complete.json'))
    return arms


def run(out, bind_only):
    check(sha(PROTOCOL) == 'f0356c88fd4efd4828416be04f32b90a70f2ec01ce82f5a0ba79fae2d7c3f32b',
          'preregistered holdout protocol changed')
    arms = bindings()
    frozen = read(PROTOCOL)
    check(frozen['models'] == {name: spec['model_sha256'] for name, spec in arms.items() if name != 'fold'}
          and frozen['judge_sha256'] == sha(EXE), 'preregistered model or judge digest mismatch')
    design = frozen['evaluation']
    check(tuple(design['fields']) == FIELDS and design['rotations'] == 8 and design['clusters'] > 0,
          'frozen conditions mismatch the audited judge')
    check(design['deck_seed'] != read(ORIGINAL / 'protocol.json')['evaluation']['deck_seed'], 'reused prior holdout')
    specs = out / 'specs'
    specs.mkdir(parents=True, exist_ok=True)
    for name, spec in arms.items():
        publish(specs / f'{name}.json', spec)
    binding = dict(protocol_sha256=sha(PROTOCOL), judge_sha256=sha(EXE), runner_sha256=sha(__file__),
                   arm_specs={name: sha(specs / f'{name}.json') for name in arms})
    publish(out / 'judge-binding.json', binding)
    if bind_only:
        return
    raw = out / 'raw'
    raw.mkdir(exist_ok=True)
    records = {}
    for name in arms:
        print(f'Judging {name}', flush=True)
        records[name] = execute(EXE, [specs / f'{name}.json', out / 'unused-old-parity.jsonl'], raw / f'{name}.jsonl')
    publish(out / 'judge-complete.json', dict(accepted=True, **binding,
            raw_sha256={name: rec['raw_sha256'] for name, rec in records.items()},
            baseline_hands=len(arms) * design['clusters'] * 24,
            diagnostic_hands_1m_only=len(SEEDS) * design['clusters'] * 16))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--bind-only', action='store_true')
    args = parser.parse_args()
    run(args.out.resolve(), args.bind_only)
