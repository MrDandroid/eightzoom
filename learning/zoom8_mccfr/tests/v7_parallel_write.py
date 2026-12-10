"""Linux native V7 writer A/B, full restore/export and injected failure tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('exe', 'buckets', 'out'):
        ap.add_argument('--'+key, required=True, type=Path)
    ap.add_argument('--origin', type=int, default=4200)
    ap.add_argument('--avoid-existing', action='append', type=Path, default=[])
    args = ap.parse_args()
    exe, buckets, out = args.exe.resolve(), args.buckets.resolve(), args.out.resolve()
    out.mkdir()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    env = {k:v for k,v in os.environ.items() if not k.startswith(('ZOOM8_', 'RAYON_'))}
    env.update(ZOOM8_BUCKETS=str(buckets), ZOOM8_THREADS='1', RAYON_NUM_THREADS='1',
               ZOOM8_STORE_GB='.25', ZOOM8_INDEX_GB='.18', ZOOM8_ARENA_GB='.07')
    report = {'writer_exe_sha256':sha(exe),'origin':args.origin,'arms':[],'faults':{}}
    def record():
        (out/'report.json').write_text(json.dumps(report,indent=2))
    def check():
        if any(p.exists() for p in args.avoid_existing):
            raise RuntimeError('other experiment is active')
        if shutil.disk_usage(str(out)).free <= 50 << 30:
            raise RuntimeError('disk floor')
    def run(tag, cmd, additions=None, success=True):
        check()
        log = out/(tag+'.log')
        start=time.monotonic()
        with log.open('xb') as f:
            p=subprocess.Popen([str(x) for x in cmd],env=dict(env,**(additions or {})),
                               stdout=f,stderr=f,start_new_session=True)
            try:
                status=p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                raise
        if (status==0)!=success:raise RuntimeError('{} returned {}: {}'.format(tag,status,log.read_bytes()[-1200:]))
        try: os.killpg(p.pid,0)
        except ProcessLookupError:pass
        else: raise RuntimeError('orphan codec/helper after '+tag)
        lines=[json.loads(x) for x in log.read_bytes().splitlines() if x.startswith(b'{')]
        return time.monotonic()-start,lines
    shim=out/'fault.so'
    run('build-shim',['cc','-shared','-fPIC','-std=gnu11','-O2',
        Path(__file__).parent/'support/checkpoint_write_faults.c','-ldl','-o',shim])
    origin=out/'origin'
    origin.mkdir()
    run('init',[exe,'init-mixed-v7',origin/'config.json',buckets,11,11520,1,.25])
    run('freeze',[exe,'train-v7-timed',origin,args.origin])
    def cp(d,n):
        return d/('checkpoint-'+str(n))
    device=out.stat().st_dev
    disk=Path('/sys/dev/block')/('{}:{}'.format(os.major(device),os.minor(device)))/'stat'
    def telemetry():
        dirty=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
                   if s.startswith('Dirty:'))
        return {'device_stats':list(map(int,disk.read_text().split())) if disk.is_file() else None,
                'system_dirty_kib':dirty}
    def clone(label):
        d=out/label;d.mkdir()
        shutil.copyfile(str(origin/'config.json'),str(d/'config.json'))
        source=cp(origin,args.origin);target=cp(d,args.origin);target.mkdir()
        for item in source.iterdir():
            if item.is_file(): os.link(str(item),str(target/item.name))
        return d
    def measure(tag,d,n,parallel,fault=None,success=True):
        additions=dict(ZOOM8_CHECKPOINT_ZSTD='1',ZOOM8_PARALLEL_CHECKPOINT_WRITE=str(int(parallel)))
        if fault:
            additions.update(LD_PRELOAD=str(shim),V7_TEST_IO_FAULT=fault,V7_TEST_IO_WITNESS=str(out/(fault+'.hit')))
        before=telemetry()
        wall,rows=run(tag,[exe,'train-v7-timed',d,n],additions,success)
        after=telemetry()
        if fault and not (out/(fault+'.hit')).is_file():raise AssertionError('fault injection missed: '+fault)
        ck=cp(d,n)
        if not success:
            if (ck/'complete.json').exists() or (ck/'blueprint.bin.zst').exists():
                raise AssertionError('failed save was published')
            return None
        m=json.loads((ck/'complete.json').read_bytes())
        assert m['iteration']==n and m['checkpoint_reason']=='target'
        times={x['step']:x['elapsed_seconds'] for x in rows if x.get('phase')=='checkpoint_stage'}
        return {'parallel':parallel,'wall_seconds':wall,'whole_process_host_before_after':[before,after],
                'encode_sync_readback_seconds':times['sync_payloads']-times['compress_sync_verify_main_table'],
                'complete_checkpoint_seconds':times['finished']-times['prepare'],
                'raw_bytes':m['checkpoint_uncompressed_bytes'],'stored_bytes':m['checkpoint_storage_bytes'],
                'hashes':{key:m[key] for key in ('checkpoint_sha256','checkpoint_storage_sha256',
                          'snapshot_sha256','street_stats_sha256','preflop_fill_sha256')}}
    source_sha=sha(cp(origin,args.origin)/'blueprint.bin')
    report['frozen_raw_sha256']=source_sha
    first=args.origin+1; second=first+1
    for i,parallel in enumerate((False,True,True,False)):
        label='arm-'+str(i);d=clone(label)
        sample=measure(label,d,first,parallel)
        assert sha(cp(d,first)/'blueprint.bin.zst')==sample['hashes']['checkpoint_storage_sha256']
        if i in (0,1):
            _,v=run(label+'-verify',[exe,'verify-checkpoint',cp(d,first)])
            assert v[-1]['verified']
            resumed=measure(label+'-resume',d,second,parallel)
            policy=d/'policy.bin'
            run(label+'-export',[exe,'export-average',cp(d,second),policy])
            sample.update(resumed_hashes=resumed['hashes'],policy_sha256=sha(policy))
        report['arms'].append(sample);record()
        shutil.rmtree(str(d))
    baseline=report['arms'][0]
    assert all(s['hashes']==baseline['hashes'] for s in report['arms'])
    for k in ('resumed_hashes','policy_sha256'):assert report['arms'][1][k]==baseline[k]
    d=clone('invalid-option')
    run('invalid-option',[exe,'train-v7-timed',d,first],
        {'ZOOM8_CHECKPOINT_ZSTD':'1','ZOOM8_PARALLEL_CHECKPOINT_WRITE':'invalid'},success=False)
    assert not cp(d,first).exists() and (cp(d,args.origin)/'complete.json').is_file()
    report['faults']['invalid_option']='rejected before rotating the existing checkpoint'
    shutil.rmtree(str(d))
    recoverable = ('short','no_preallocate','unsupported')
    for fault in recoverable + ('enospc','write_zero','range_eio','fsync_eio','close_eio','encoder_exit','bad_readback'):
        d=clone('fault-'+fault)
        sample=measure('io-'+fault,d,first,True,fault,success=(fault in recoverable))
        if sample:assert sample['hashes']==baseline['hashes']
        report['faults'][fault]='recovered exactly' if sample else 'failed without publication or live child'
        record();shutil.rmtree(str(d))
    assert source_sha==sha(cp(origin,args.origin)/'blueprint.bin')
    report['child_write_bytes']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_oublock*512
    report['passed']=True;record()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
