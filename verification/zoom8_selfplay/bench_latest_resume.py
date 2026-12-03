"""Resume the published 2,009,000 model in a fresh directory with production RAM and disk guards."""
import argparse
import json
from pathlib import Path
import shutil

from . import live_training as live
from .bench_incremental_history import recorded_frames
from .checkpoint_cycle_bench import digest, measure
from .profile_mature_batches import measure_continuation
from .resource_estimator import host_info


SOURCE = live.OUTPUTS / 'zoom8-live-training-1796240467098705200/model/manifest-2009000.json'
SOURCE_SHA = 'd5eaebdb84f7b00c2d5c3bb1a57ecd77ed3eea1e3066c149f4757aa216b89436'


def run(job, iterations):
    if not job.resolve().is_relative_to((live.REPO / 'experiments/generated').resolve()):
        raise ValueError('choose a fresh directory under experiments/generated')
    if iterations <= 0 or iterations % 1000:
        raise ValueError('iterations must be a positive multiple of 1,000')
    source = live.read(SOURCE)
    executable = live.RESIDENT_EXE
    if digest(executable) != live.read(live.INCREMENTAL_RELEASE)['train_growth.exe']:
        raise ValueError('unexpected production executable')
    # Leave a small margin for changes in available memory between the two
    # preflights. The normal physical RAM and disk guards run throughout.
    budget = live.continuous_budget() - 64 * live.MIB
    capacity = live.plan_from_manifest(source, 20, budget, host_info().bucket_bytes, protection_only=True)
    protocol = dict(capacity=capacity, workers=20)
    result = measure_continuation(executable, job, protocol, SOURCE, SOURCE_SHA, iterations)
    live.atomic(job / 'native-timing.json', result)
    final = job / f"manifest-{result['end']}.json"
    saved = live.read(final)
    if (saved != live.read(job / 'manifest.json') or saved['last_session']['resume_from'] != result['start']
            or saved['parent_raw_sha256'] != source['raw_proofs'][str(result['start'])]['sha256']
            or saved['runtime_workers'] != 20 or saved['game'] != source['game']):
        raise ValueError('published generation does not match the source and requested workers')
    for record in (saved['raw_proofs'][str(result['end'])], saved['post_sums'], saved['storage_archive']):
        if digest(Path(record['path'])) != record['sha256']:
            raise ValueError('saved artifact checksum mismatch')
    events = [json.loads(line) for line in (job / 'batches.jsonl').read_bytes().splitlines()]
    frames = recorded_frames(events, list(range(result['start'] + 1000, result['end'] + 1, 1000)))
    result.update(capacity=capacity, final_manifest_sha256=digest(final), saved_payload_hashes_verified=True,
                  incremental_frames=len(frames), full_anchor_frames=sum(f['full'] for f in frames))
    live.atomic(job / 'profile.json', result)
    print(json.dumps(result))


def reopen(job):
    if not job.resolve().is_relative_to((live.REPO / 'experiments/generated').resolve()):
        raise ValueError('use the private continuation directory')
    result = live.read(job / 'profile.json')
    boundary = result['end']
    manifest = job / f'manifest-{boundary}.json'
    saved = live.read(manifest)
    if digest(manifest) != result['final_manifest_sha256'] or digest(live.RESIDENT_EXE) != result['exe_sha256']:
        raise ValueError('model or trainer changed after the continuation')
    budget = live.continuous_budget()
    geometry = live.plan_from_manifest(saved, 20, budget, host_info().bucket_bytes, protection_only=True)
    dest = (job / 'reopen').resolve()
    dest.mkdir(exist_ok=False)
    shutil.copyfile(manifest, dest / 'manifest.json')
    shutil.copyfile(job / 'config.json', dest / 'config.json')
    command = [str(live.RESIDENT_EXE), '--resume', '--rolling', '--disk-history', '--temporal',
               '--buckets', str(live.BUCKETS), '--out-dir', str(dest), '--live-stop', str(dest / 'STOP'),
               '--seed', str(saved['seed']), '--threads', '20', '--target', str(boundary),
               '--seconds', '900', '--live-memory-bytes', str(budget),
               '--allocation-slots', str(geometry['allocation_slots']),
               '--index-infosets', str(geometry['index_max_infosets'])]
    receipt = measure(command, dest / 'read', boundary, boundary)
    stages = receipt['phases_seconds']
    if (any(stages.get(stage, 0) <= 0 for stage in ('loading_checkpoint', 'restoring_average', 'restoring_history'))
            or digest(dest / 'manifest.json') != result['final_manifest_sha256']):
        raise ValueError('incomplete or mutating checkpoint reopen')
    live.atomic(dest / 'result.json', dict(boundary=boundary, geometry=geometry, measured=receipt,
                                           manifest_sha256=result['final_manifest_sha256']))
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--iterations', type=int, default=32000)
    parser.add_argument('--reopen', action='store_true', help='load the new checkpoint in a fresh process')
    args = parser.parse_args()
    if args.reopen:
        reopen(args.job)
    else:
        run(args.job, args.iterations)
