"""Combine the three completed disk replays and the interrupted trainer's known row counts."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def summarize(small_dir, legal_dir, large_dir, historical_file, fresh_copy_dir=None):
    small=read(small_dir/'summary.json')
    legal=read(legal_dir/'summary.json')
    build=read(large_dir/'build.json')
    replay=read(large_dir/'replay.json')
    verification=read(large_dir/'verification.json')
    history=read(historical_file)
    milestone=build['milestones'][-1]
    rows=milestone['post_checkpoint']['live_rows']
    if rows!=100_000_000 or verification['rows']!=rows or verification['updates']!=replay['cache']['updates']:
        raise ValueError('missing exact 100M store or counter verification')
    if legal['verify']['verified_rows'] != small['rows'] or small['verifications'][-1]['verification']['updates_verified'] != sum(p['ops'] for p in small['phases']):
        raise ValueError('incomplete small fixture validation')
    measured=replay['closed']['allocated_bytes']
    b=measured/rows
    # Take actual free space with the pilot files left on disk; allow space for the user's reserve.
    free=replay['closed']['disk_free_bytes']
    usable=free-50*(2**30)
    current_rows=history['last_reported_rows']
    remaining=history['target']-history['last_reported_iteration']
    scenarios={}
    for seeds in (1,3):
        limit=usable/(seeds*b)
        scenarios[str(seeds)]=dict(max_rows_per_seed=limit,
            max_mean_new_rows_per_remaining_iteration=(limit-current_rows)/remaining)
    result=dict(training_iterations=0, source_hash=small['source_sha256'], operating_system='Windows',
        small_fixture=dict(rows=small['rows'], rates=small['rates'],
            verification=small['verifications'][-1]['verification'],
            update_peak_working_set_bytes=small['update_peak_working_set_bytes'],
            verifier_peak_working_set_bytes=small['verifier_peak_working_set_bytes']),
        legal_paths=dict(updates=legal['update']['updates'], rows=legal['verify']['verified_rows'],
            cells=legal['verify']['verified_cells'], update_rate=legal['update']['updates_per_second'],
            durable_rate=legal['update']['durable_updates_per_second'],
            hit_fraction=legal['update']['cache']['hits']/legal['update']['updates'],
            peak_working_set_bytes=legal['update']['process_end']['peak_working_set_bytes']),
        generated_scale=dict(rows=rows, real_v7_keys=False,
            storage_description='100M distinct storage-test keys; historical V7 row shapes and borrowed V6 counter payloads',
            db_allocated_bytes=measured, bytes_per_row=b,
            initial_closed_bytes=build['closed']['allocated_bytes'],
            sampled_builder_peak_disk_bytes=build['monitor']['peak_sampled_allocated_bytes'],
            load_process_peak_working_set_bytes=build['process_after']['peak_working_set_bytes'],
            update_process_peak_working_set_bytes=replay['after_close']['peak_working_set_bytes'],
            update_rate=replay['updates_per_second'], durable_rate=replay['updates_per_second_with_checkpoint'],
            save_seconds=replay['checkpoint_seconds'], verification=verification),
        capacity=dict(target_iterations_per_seed=history['target'], iterations_observed=history['last_reported_iteration'],
            known_distinct_rows=current_rows, last_measured_growth=history['recent_observed_rate'],
            E_free_bytes_after_pilot=free, E_reserve_bytes=50*2**30, space_for_runs_bytes=usable,
            mean_rows_limit=scenarios, last_observed_rate_scenario_single_seed_bytes=
            (current_rows+remaining*history['recent_observed_rate'])*b,
            excludes=['exports','additional checkpoint copies','other training state','future changes to row size and growth']),
        conclusion='Do not start a 300M local training run on current evidence; no training or server rental occurred.',
        files=[str(x) for x in (small_dir/'summary.json',legal_dir/'summary.json',large_dir/'build.json',
                                large_dir/'replay.json',large_dir/'verification.json',historical_file)])
    if fresh_copy_dir:
        cold=read(fresh_copy_dir/'replay.json')
        verified=read(fresh_copy_dir/'verification.json')
        if (cold['rows'],cold['per_worker_updates'],cold['workers'],cold['rng']) != (
                rows,replay['per_worker_updates'],replay['workers'],replay['rng']):
            raise ValueError('cold re-run did not use the same workload')
        if verified['updates'] != replay['cache']['updates']+cold['cache']['updates']:
            raise ValueError('cold copy did not pass independent re-open and value checks')
        def volume_delta(data, end, field):
            return data[end][field] - data['volume_before'][field]
        for key,data in [('cached',replay),('fresh_copy',cold)]:
            result['generated_scale'][key]=dict(update_rate=data['updates_per_second'],
                durable_rate=data['updates_per_second_with_checkpoint'],checkpoint_seconds=data['checkpoint_seconds'],
                volume_read_bytes_during_updates=volume_delta(data,'volume_updated','read_bytes'),
                volume_read_bytes_including_save=volume_delta(data,'volume_closed','read_bytes'),
                volume_write_bytes_including_save=volume_delta(data,'volume_closed','write_bytes'),
                update_peak_working_set_bytes=data['after_close']['peak_working_set_bytes'],
                disk_peak_sampled_bytes=data['monitor']['peak_sampled_allocated_bytes'])
        result['generated_scale']['fresh_copy_verification']=verified
        result['files'] += [str(fresh_copy_dir / n) for n in ('replay.json','verification.json')]
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('small','legal','large','historical','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--fresh-copy',type=Path)
    args=parser.parse_args()
    data=summarize(args.small,args.legal,args.large,args.historical,args.fresh_copy)
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(data,out,indent=2)
