"""Real frozen-source disk-history audit and two short guarded live batches.

python -X utf8 -m verification.zoom8_selfplay.history_validation bench
python -X utf8 -m verification.zoom8_selfplay.history_validation live OUTPUT_ROOT
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import psutil

from . import live_training as live
from .jobs import ProcessTree
from .readiness_calibration import sha


def job(root,name,command,budget):
    started=time.time()
    peak=cpu=0
    with (root/f'{name}.stdout').open('xb') as out,(root/f'{name}.stderr').open('xb') as err, \
            (root/f'{name}.resources.jsonl').open('x',encoding='utf-8') as log:
        proc=subprocess.Popen(list(map(str,command)),cwd=live.REPO,stdout=out,stderr=err,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        tree=ProcessTree(proc)
        try:
            while True:
                sample=tree.sample();available=psutil.virtual_memory().available
                free=shutil.disk_usage(root).free
                charge=sample['rss']+psutil.Process().memory_info().rss+128*1024**2
                peak=max(peak,sample['rss']);cpu=sample['cpu_seconds']
                log.write(json.dumps(dict(epoch=time.time(),available=available,free=free,**sample))+'\n');log.flush()
                reason=live.resource_stop(charge,available,free,rss_limit=budget)
                if reason:raise RuntimeError(reason)
                if proc.poll() is not None:break
                time.sleep(.5)
            if proc.returncode:raise RuntimeError(f'{name} exit{proc.returncode}; see {root/f"{name}.stderr"}')
        finally:
            if proc.poll() is None:tree.stop();proc.wait(timeout=10)
    result=dict(command=list(map(str,command)),budget_bytes=budget,seconds=time.time()-started,
                peak_native_rss=peak,sampled_cpu_seconds=cpu,exit_code=proc.returncode)
    live.atomic(root/f'{name}.run.json',result)
    return result


def bench():
    if live.active_run():raise RuntimeError('An active training job must finish before history audit')
    root=live.OUTPUTS/f'zoom8-history-validation-{time.time_ns()}';root.mkdir()
    source=live.source_manifest();m=live.read(source);budget=live.resolve_memory_limit(0)
    exe=root/'history_audit.exe';shutil.copy2(live.EXE.with_name('history_audit.exe'),exe)
    records=[m['raw_proofs'][str(m['completed_boundary'])],m['post_model'],m['post_sums'],m['storage_archive']]
    live.atomic(root/'audit-config.json',dict(source=str(source),source_manifest_sha256=sha(source),records=records,
                                      executable_sha256=sha(exe),budget=budget))
    print(json.dumps(dict(root=str(root),stage='legacy_reference')),flush=True)
    with live.controller_lock():
        for mode in ('legacy','import','disk'):
            job(root,mode,[exe,mode,source,root],budget)
            print(json.dumps(dict(root=str(root),completed=mode)),flush=True)
    summarize_bench(root)


def summarize_bench(root):
    root=Path(root)
    config=live.read(root/'audit-config.json');source=Path(config['source']);m=live.read(source)
    if (root/'legacy-queries.jsonl').read_bytes()!=(root/'disk-queries.jsonl').read_bytes():
        raise RuntimeError('Old/new query outputs differ')
    if sha(source)!=config['source_manifest_sha256']:
        raise RuntimeError('Source manifest changed')
    result=dict(status='passed',query_outputs_byte_identical=True,
                source_boundary=m['completed_boundary'],
                modes={mode:live.read(root/f'{mode}.json') for mode in ('legacy','import','disk')},
                measured={mode:live.read(root/f'{mode}.run.json') for mode in ('legacy','import','disk')})
    live.atomic(root/'bench-result.json',result);print(json.dumps(dict(root=str(root),**result)),flush=True)


def batch(root,number,source=None):
    # Test-input selection only: the real launcher passes this verified converted
    # checkpoint in source.json to the unmodified native/controller path.
    if source is not None:
        with patch.object(live,'source_manifest',return_value=Path(source)):
            run=live.start_background(0,memory_gib=0,require_new=True)
    else:run=live.start_background(0,memory_gib=0,require_new=True)
    live.atomic(root/f'live-{number}.json',dict(root=str(run)))
    requested=False
    try:
        while True:
            state=live.read(run/'status.json')
            if state['iteration']>=state['initial_iteration']+1000 and not requested:
                live.request_stop(run);requested=True
            if state['state'] not in live.ACTIVE:break
            time.sleep(2)
    except BaseException:
        live.request_stop(run);raise
    if (state['stage']!='saved' or state['last_saved_iteration']<=state['initial_iteration']
            or state.get('history_storage')!='zoom8-segmented-temporal-f32-v1'
            or state.get('workers')!=20 or not state.get('geometry_verified')):
        raise RuntimeError(f'History continuation failed: {state}')
    live.atomic(root/f'live-{number}-result.json',state)
    return state


def train_check(root):
    root=Path(root).resolve()
    if root.parent!=live.OUTPUTS.resolve() or not root.name.startswith('zoom8-history-validation-'):
        raise ValueError('Owned history validation output required')
    if live.active_run():raise RuntimeError('Another training job is active')
    if live.read(root/'bench-result.json')['status']!='passed':raise RuntimeError('Read-only comparison must pass first')
    first=batch(root,1,root/'manifest.json')
    while live.active_run():time.sleep(.25)
    second=batch(root,2)
    if second['initial_iteration']!=first['last_saved_iteration']:raise RuntimeError('Resume lineage mismatch')
    config=live.read(root/'audit-config.json')
    if sha(Path(config['source']))!=config['source_manifest_sha256']:raise RuntimeError('Original source manifest changed')
    for record in config['records']:
        if sha(Path(record['path']))!=record['sha256']:raise RuntimeError('Original frozen artifact changed')
    latest=live.read(second['last_saved_manifest']);index=live.read(latest['storage_archive']['path'])
    records=[latest['raw_proofs'][str(latest['completed_boundary'])],latest['post_model'],latest['post_sums'],latest['storage_archive']]+index['chunks']
    for record in records:
        if sha(Path(record['path']))!=record['sha256']:raise RuntimeError('Saved artifact/segment checksum mismatch')
    live.atomic(root/'live-result.json',dict(status='passed',source_boundary=live.read(root/'manifest.json')['completed_boundary'],
        first_saved=first['last_saved_iteration'],last_saved=second['last_saved_iteration'],source_unchanged=True,
        all_latest_checksums_verified=True,peak_rss=max(first['rss_peak_bytes'],second['rss_peak_bytes']),
        sessions=[{key:s[key] for key in ('root','workers','initial_iteration','last_saved_iteration','rss_peak_bytes','rss_limit_bytes','history_storage','history_cache_limit_bytes','history_window_frames')} for s in (first,second)],
        policy_promotion=False))
    print(json.dumps(live.read(root/'live-result.json')),flush=True)


def deterministic_check(root,wide=False):
    """Same single-worker trainer/chance stream, only historical storage differs."""
    root=Path(root).resolve()
    if root.parent!=live.OUTPUTS.resolve() or not root.name.startswith('zoom8-history-validation-'):
        raise ValueError('Owned history validation output required')
    initial,target=(10000,20000) if wide else (1000,2000)
    tag='deterministic-wide' if wide else 'deterministic'
    base=root/f'{tag}-base'
    exe=root/f'train-{tag}.exe';shutil.copy2(live.EXE,exe)
    common=[exe,'--buckets',live.BUCKETS,'--seed','11','--seconds','600','--temporal']
    budget=live.resolve_memory_limit(0)
    with live.controller_lock():
        job(root,f'{tag}-base',common+['--out-dir',base,'--target',str(initial)],budget)
        for arm in ('legacy','disk'):
            dest=root/f'{tag}-{arm}';dest.mkdir()
            for name in ('config.json','manifest.json'):shutil.copy2(base/name,dest/name)
            command=common+['--out-dir',dest,'--target',str(target),'--resume','--live-stop',dest/'STOP','--threads','1']
            if arm=='disk':command+=['--disk-history']
            job(root,f'{tag}-{arm}',command,budget)
    a=live.read(root/f'{tag}-legacy/manifest.json');b=live.read(root/f'{tag}-disk/manifest.json')
    for name in ('raw_proofs','post_model','post_sums'):
        ar=a[name][str(target)] if name=='raw_proofs' else a[name]
        br=b[name][str(target)] if name=='raw_proofs' else b[name]
        if ar['sha256']!=br['sha256']:raise RuntimeError(f'Deterministic backend change altered {name}')
    if a['snapshots']!=b['snapshots']:raise RuntimeError('Frozen f32 policies changed under storage-only continuation')
    import struct
    with Path(a['post_sums']['path']).open('rb') as f:
        assert f.read(8)==b'PLSA2\0\0\0'
        snapshots=struct.unpack('<Q',f.read(8))[0]
    if snapshots!=target//10000:raise RuntimeError('Unexpected wide averaging count')
    live.atomic(root/f'{tag}-result.json',dict(status='passed',initial=initial,completed=target,workers=1,
        postflop_snapshots=snapshots,raw_sha256=a['raw_proofs'][str(target)]['sha256'],average_sha256=a['post_model']['sha256'],
        sums_sha256=a['post_sums']['sha256'],all_snapshot_metadata_identical=True,
        scope='storage-only deterministic trainer equivalence, no playing-strength claim'))


if __name__=='__main__':
    if sys.argv[1:] == ['bench']:bench()
    elif len(sys.argv)==3 and sys.argv[1]=='live':train_check(sys.argv[2])
    elif len(sys.argv)==3 and sys.argv[1]=='deterministic':deterministic_check(sys.argv[2])
    elif len(sys.argv)==3 and sys.argv[1]=='deterministic-wide':deterministic_check(sys.argv[2],wide=True)
    elif len(sys.argv)==3 and sys.argv[1]=='summarize':summarize_bench(sys.argv[2])
    else:raise SystemExit(__doc__)
