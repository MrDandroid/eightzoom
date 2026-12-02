"""Real lossless reindex and two guarded save/resume batches; never a policy promotion.

Run: python -X utf8 -m verification.zoom8_selfplay.capacity_smoke
Uses the current saved model and existing automatic-memory/20-worker settings.
"""
import json
from pathlib import Path
import subprocess
import time

import psutil

from . import live_training as live
from .capacity import plan_from_manifest
from .jobs import ProcessTree
from .resource_estimator import GIB, host_info
from .readiness_calibration import sha


def guarded_reindex(root, source, plan, budget):
    raw = source['raw_proofs'][str(source['completed_boundary'])]['path']
    command = [str(live.EXE.with_name('capacity_verify.exe')), 'reindex', raw,
               str(plan['allocation_slots']), str(plan['index_max_infosets']), str(budget), '-',
               str(root/'reindex.json')]
    started = time.time()
    with (root/'reindex.stdout').open('xb') as out, (root/'reindex.stderr').open('xb') as err, \
            (root/'reindex.resources.jsonl').open('x',encoding='utf-8') as log:
        proc = subprocess.Popen(command,cwd=live.REPO,stdout=out,stderr=err,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        tree = ProcessTree(proc)
        peak = 0
        try:
            while True:
                sample = tree.sample()
                available = psutil.virtual_memory().available
                free = psutil.disk_usage(str(root)).free
                charge = sample['rss']+psutil.Process().memory_info().rss+128*1024**2
                peak = max(peak,charge)
                log.write(json.dumps(dict(epoch=time.time(),available=available,free=free,**sample))+'\n')
                log.flush()
                reason = live.resource_stop(charge,available,free,rss_limit=budget)
                if reason:
                    raise RuntimeError(reason)
                if proc.poll() is not None:
                    break
                time.sleep(2)
            if proc.returncode:
                raise RuntimeError(f'Reindex verifier exited {proc.returncode}: {root / "reindex.stderr"}')
        finally:
            if proc.poll() is None:
                tree.stop()
                proc.wait(timeout=10)
    live.atomic(root/'reindex-run.json',dict(command=command,seconds=time.time()-started,
                                            peak_guard_charge=peak,exit_code=proc.returncode))


def isolated_reindex(root,source,plan,budget):
    # A GUI start must not allocate a second Store while the verifier owns one.
    with live.controller_lock():
        guarded_reindex(root,source,plan,budget)


def one_batch(root, number):
    job = live.start_background(0,memory_gib=0,require_new=True)
    live.atomic(root/f'live-{number}.json',dict(root=str(job)))
    asked = False
    try:
        while True:
            state = live.read(job/'status.json')
            if state.get('iteration',0) >= state['initial_iteration']+1000 and not asked:
                live.request_stop(job)
                asked = True
            if state['state'] not in live.ACTIVE:
                break
            time.sleep(2)
    except BaseException:
        live.request_stop(job)  # Only the exclusively created job, never CURRENT.
        raise
    if (state['stage']!='saved' or not state.get('checkpoint_saved')
            or state['last_saved_iteration']<=state['initial_iteration']
            or state.get('workers')!=20 or not state.get('geometry_verified')):
        raise RuntimeError(f'Live capacity smoke did not save a verified 20-worker batch: {state}')
    live.atomic(root/f'live-{number}-result.json',state)
    return state


def main():
    if live.active_run():
        raise RuntimeError('An existing live job must finish before isolated capacity validation')
    root = live.OUTPUTS/f'zoom8-capacity-validation-{time.time_ns()}'
    root.mkdir()
    started = time.time()
    source_path = live.source_manifest()
    source = live.read(source_path)
    budget = live.resolve_memory_limit(0)
    plan = plan_from_manifest(source,20,budget,host_info().bucket_bytes)
    records = [source['raw_proofs'][str(source['completed_boundary'])],source['post_model'],
               source['post_sums'],source['storage_archive']]
    source_hash = sha(source_path)
    live.atomic(root/'config.json',dict(source=str(source_path),source_manifest_sha256=source_hash,
                                       budget=budget,plan=plan,source_records=records))
    print(json.dumps(dict(root=str(root),stage='reindex',plan=plan)),flush=True)
    try:
        isolated_reindex(root,source,plan,budget)
        first = one_batch(root,1)
        while live.active_run():
            time.sleep(.25)  # Let the completed controller release its lock.
        second = one_batch(root,2)
        if second['initial_iteration']!=first['last_saved_iteration']:
            raise RuntimeError('Resume skipped the newly saved boundary')
        if sha(source_path)!=source_hash or any(sha(Path(r['path']))!=r['sha256'] for r in records):
            raise RuntimeError('Original frozen source changed')
        latest = live.read(second['last_saved_manifest'])
        saved = [latest['raw_proofs'][str(latest['completed_boundary'])],latest['post_model'],
                 latest['post_sums'],latest['storage_archive']]
        if any(sha(Path(r['path']))!=r['sha256'] for r in saved):
            raise RuntimeError('Saved artifact checksum differs')
        result = dict(status='passed',source_boundary=source['completed_boundary'],
                      first_saved=first['last_saved_iteration'],last_saved=second['last_saved_iteration'],
                      source_unchanged=True,saved_checksums_verified=True,
                      workers=second['workers'],allocation_slots=second['capacity_plan']['allocation_slots'],
                      peak_rss=max(first['rss_peak_bytes'],second['rss_peak_bytes']),
                      live_roots=[first['root'],second['root']],seconds=time.time()-started,
                      strategy_strength_tested=False)
    except BaseException as exc:
        live.atomic(root/'result.json',dict(status='failed',error=str(exc),seconds=time.time()-started))
        raise
    live.atomic(root/'result.json',result)
    print(json.dumps(dict(root=str(root),**result)),flush=True)


if __name__=='__main__':
    main()
