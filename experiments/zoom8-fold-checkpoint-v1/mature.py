"""Compare checkpoint policies on the frozen 2,009,000-iteration seed 11 model."""
import argparse
from functools import partial
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from verification.zoom8_selfplay import live_training as live
from verification.zoom8_selfplay.bench_latest_resume import SOURCE, SOURCE_SHA
from verification.zoom8_selfplay.checkpoint_cycle_bench import admit_next_cycle, digest, measure
from verification.zoom8_selfplay.resource_estimator import host_info


def run_arm(exe, parent, geometry, root, on_fold):
    name = 'fold' if on_fold else 'timed'
    start, end = parent['completed_boundary'], 2_020_000
    expected = [2_010_000, end] if on_fold else [end]
    budget = live.continuous_budget()
    if budget < geometry['planned_bytes'] or shutil.disk_usage(root).free < 50*live.GIB + len(expected)*live.checkpoint_disk_reserve(parent):
        raise RuntimeError('insufficient RAM or disk headroom for this arm')
    with tempfile.TemporaryDirectory(dir=root, prefix=name+'-') as private:
        job = Path(private)
        shutil.copyfile(SOURCE, job/'manifest.json')
        shutil.copyfile(SOURCE.parent/'config.json', job/'config.json')
        ack = job/'ack.json'
        cmd = [str(exe), '--resume', '--rolling', '--disk-history', '--temporal',
               '--out-dir', str(job), '--buckets', str(live.BUCKETS), '--live-stop', str(job/'STOP'),
               '--seed', str(parent['seed']), '--threads', '20', '--target', str(end), '--seconds', '3600',
               '--resident-checkpoint-seconds', '1800', '--resident-ack', str(ack),
               '--allocation-slots', str(geometry['allocation_slots']), '--index-infosets', str(geometry['index_max_infosets']),
               '--live-memory-bytes', str(budget)]
        if on_fold:
            cmd.append('--checkpoint-on-postflop-average')
        # This short interval has at most one nonfinal checkpoint.
        before_next = partial(admit_next_cycle, arm=job, ack_path=ack, parent=parent)
        timing = measure(cmd, root/name, start, end, ack=before_next)
        events = [json.loads(line) for line in (root/f'{name}.jsonl').read_bytes().splitlines()]
        saves = [e['boundary'] for e in events if e.get('event') == 'live-checkpoint']
        folds = [e['boundary'] for e in events if e.get('event') == 'batch-profile' and e['average_fold_s'] > 0]
        if saves != expected or folds != [2_010_000, 2_020_000]:
            raise ValueError(f'unexpected checkpoint or average boundaries: {saves}, {folds}')
        previous = parent
        payload_bytes = 0
        for boundary in saves:
            gen = live.read(job/f'manifest-{boundary}.json')
            prior = previous['completed_boundary']
            if (gen['completed_boundary'] != boundary or gen['last_session']['resume_from'] != prior
                    or gen['parent_raw_sha256'] != previous['raw_proofs'][str(prior)]['sha256']
                    or gen['last_session']['workers'] != 20 or gen['profile'] != parent['profile']):
                raise ValueError('incorrect model lineage or training configuration')
            raw, sums = gen['raw_proofs'][str(boundary)], gen['post_sums']
            for record in (raw, sums, gen['storage_archive']):
                if digest(Path(record['path'])) != record['sha256']:
                    raise ValueError('checkpoint payload checksum mismatch')
            payload_bytes += sum(Path(record['path']).stat().st_size for record in (raw, sums))
            previous = gen
        if previous != live.read(job/'manifest.json') or digest(SOURCE) != SOURCE_SHA:
            raise ValueError('published model or frozen source differs')
        return dict(timing=timing, saves=saves, folds=folds, checkpoint_raw_and_sum_bytes=payload_bytes,
                    new_history_segment_bytes=sum(p.stat().st_size for p in (job/'history-parts').glob('*.pack')),
                    verified_all_published_payloads=True)


def main(exe, out):
    out, exe = out.resolve(), exe.resolve(strict=True)
    if not out.is_relative_to(ROOT/'experiments/generated') or digest(SOURCE) != SOURCE_SHA:
        raise ValueError('use a fresh scratch directory and the frozen source')
    out.mkdir(parents=True, exist_ok=False)
    parent = live.read(SOURCE)
    # Both arms use the exact same allocated tables. The production guard checks
    # current physical RAM independently before and throughout each process.
    geometry = live.plan_from_manifest(parent, 20, 21*live.GIB, host_info().bucket_bytes, protection_only=True)
    result = dict(source_sha256=SOURCE_SHA, exe_sha256=digest(exe), geometry=geometry,
                  start=parent['completed_boundary'], end=2_020_000, seed=parent['seed'], workers=20)
    for on_fold, name in [(True, 'fold'), (False, 'timed')]:
        result[name] = run_arm(exe, parent, geometry, out, on_fold)
        live.atomic(out/'result.json', result)
        print(name, result[name], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe', type=Path)
    p.add_argument('out', type=Path)
    main(**vars(p.parse_args()))
