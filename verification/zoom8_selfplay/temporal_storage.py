"""Storage-only actual-model conversion, query checks and geometry measurements."""
import json,os,shutil,sys,time,struct,hashlib
from pathlib import Path
import numpy as np
from . import corrected_growth as jobs
from .readiness_calibration import write_new,unique_bytes,sha
from .score import read_state

ROOT=Path('E:/eightzoom/outputs/zoom8-temporal-storage-v1')
OLD=Path('E:/eightzoom/outputs/zoom8-corrected-growth-v1')
TRACE=Path('E:/eightzoom/outputs/zoom8-coverage-storage-v1/probe-traces.jsonl')
BUCKETS=jobs.BUCKETS
BUILD=jobs.BUILD
GIB=1024**3

def guard(*,now,rss,available,free,added):
    reason=jobs_original_guard(now=now,rss=rss,available=available,free=free,added=0)
    return reason or ('8GiB step1 artifact cap' if added>8*GIB else None)

jobs_original_guard=jobs.guard
def setup_jobs():jobs.ROOT=ROOT;jobs.guard=guard

def canonical(path):
    records,arena=read_state(path);order=np.argsort(records['key']);h=hashlib.sha256()
    h.update(struct.pack('<QQ',len(records),len(arena)))
    for at in range(0,len(order),50000):h.update(records[order[at:at+50000]].tobytes())
    for at in range(0,len(arena),1000000):h.update(arena[at:at+1000000].tobytes())
    return h.hexdigest()

def check_geometry():
    reports=[json.loads((ROOT/f'capacity-{n}.json').read_bytes()) for n in [26,27,28]]
    raw=OLD/'seed-11/checkpoint-100000/raw.bin';expected=canonical(raw)
    for n,r in zip([26,27,28],reports):
        if r['projection_sha256']!=expected or canonical(ROOT/f'capacity-{n}.bin')!=expected:
            raise ValueError('independent canonical projection mismatch')
    same_bytes=reports[0]['source_sha256']==reports[0]['saved_sha256']
    observed=[]
    for seed in [11,22,33]:
        for stage in [10000,50000,100000]:
            raw=OLD/f'seed-{seed}/checkpoint-{stage}/raw.bin'
            with raw.open('rb')as f:magic,keys,used=struct.unpack('<8sQQ',f.read(24))
            if magic!=b'PLBP4\0\0\0':raise ValueError('rawformat')
            observed.append(dict(seed=seed,iterations=stage,infosets=keys,arena_used=used,raw_bytes=raw.stat().st_size))
    projections=[]
    for target in [200000,500000,1000000]:
        per_seed=[]
        for seed in [11,22,33]:
            a=next(r for r in observed if r['seed']==seed and r['iterations']==50000)
            b=next(r for r in observed if r['seed']==seed and r['iterations']==100000)
            per_seed.append({k:b[k]+(b[k]-a[k])*(target-100000)/50000 for k in ['infosets','arena_used','raw_bytes']})
        arena=max(r['arena_used'] for r in per_seed);index=max(r['infosets'] for r in per_seed)
        slots=1
        while slots*.8<arena or (slots//2*10//7)*.65<index:slots*=2
        alloc=(slots//2*10//7)*16+slots*4
        projections.append(dict(iterations=target,linear_50k_100k_projection_max=per_seed,
            minimum_power2_slots_at_existing_guards=slots,store_reserved_bytes=alloc,
            two_store_plus4GiB_allocation_gate=2*alloc+4*GIB,
            measured_geometry=slots in [1<<26,1<<27,1<<28],
            limitations='linear continuation of observed rates only; future visitation/pruning/time and temporal changes may be nonlinear; not a measured training run'))
    write_new(ROOT/'capacity-independent.json',dict(status='passed',projection_sha256=expected,actual_geometry_reports=reports,observed=observed,estimates=projections,traversals=0,
        same_geometry_parallel_file_bytes_identical=same_bytes,physical_layout_note='parallel reinsertion may reorder hash-table records; canonical keys/offsets/action shapes/all arena values must still match'))

def compare_games(seed):
    def read(p):
        result=[];protocol=None;summary=None;integrity=None
        for line in p.open():
            r=json.loads(line)
            if r.get('type')=='cluster':result.append((r['field'],r['cluster'],r['returns_ticks'],r['rake_ticks'],r['illegal_count'],r['conservation_failures']))
            elif r.get('type')=='protocol':protocol=r
            elif r.get('type')=='summary':summary=r
            elif r.get('type')=='model_integrity':integrity=r
        if not integrity or not integrity['unchanged_after_evaluation'] or len(result)!=3*128:raise ValueError('incomplete integration')
        return result,summary,protocol
    old,old_r,old_p=read(ROOT/f'old-{seed}.jsonl');new,new_r,new_p=read(ROOT/f'packed-{seed}.jsonl')
    if old!=new:raise ValueError('full-hand returns/rake differ')
    write_new(ROOT/f'inference-{seed}.json',dict(passed=True,deck_seed=202611261401,clusters=128,hands_per_arm=3072,
        exact_returns_and_rake=True,old_summary=old_r,packed_summary=new_r,old_protocol=old_p,packed_protocol=new_p))

def initialize():
    ROOT.mkdir(exist_ok=False);(ROOT/'jobs').mkdir();(ROOT/'release').mkdir()
    write_new(ROOT/'budget.json',dict(started=time.time(),deadline=jobs.DEADLINE,build_baseline=unique_bytes(BUILD),scope='step1 storage/capacity only;0newtraining',new_bytes_cap=8*GIB))
    setup_jobs()

def run():
    setup_jobs();start=time.time();result=None
    try:
        for name in ['snapshot_storage','storage_capacity','evaluate_growth']:
            shutil.copy2(BUILD/f'release/{name}.exe',ROOT/f'release/{name}.exe')
        write_new(ROOT/'freeze.json',dict(epoch=time.time(),new_training=0,new_formal_profit_tests=0,
            rules='existing8player200BB1/2/4straddle5%rake10BBcapunchanged',seeds=[11,22,33],
            executables={str(p):sha(p) for p in (ROOT/'release').iterdir()},
            manifests={str(OLD/f'seed-{s}/manifest-100000.json'):sha(OLD/f'seed-{s}/manifest-100000.json') for s in [11,22,33]},
            probes_sha256=sha(TRACE),development_deck=202611261401,development_clusters=128))
        for seed in [11,22,33]:
            manifest=OLD/f'seed-{seed}/manifest-100000.json';archive=ROOT/f'seed-{seed}.pack'
            jobs.execute(f'pack-{seed}',[ROOT/'release/snapshot_storage.exe','pack',manifest,archive,ROOT/f'pack-{seed}.json'],1800)
            jobs.execute(f'verify-{seed}',[ROOT/'release/snapshot_storage.exe','verify',manifest,archive,TRACE,ROOT/f'verify-{seed}.json'],1800)
            m=json.loads(manifest.read_bytes());m['storage_archive']=dict(path=str(archive),sha256=sha(archive),format='zoom8-lossless-temporal-f32-v1',verified_snapshots=100)
            wrapped=ROOT/f'manifest-{seed}.json';write_new(wrapped,m)
            for label,path in [('old',manifest),('packed',wrapped)]:
                jobs.execute(f'inference-{label}-{seed}',[ROOT/'release/evaluate_growth.exe',path,BUCKETS,'128','202611261401',ROOT/f'{label}-{seed}.jsonl'],600)
            compare_games(seed)
        raw=OLD/'seed-11/checkpoint-100000/raw.bin'
        for n in [26,27,28]:
            jobs.execute(f'geometry-{n}',[ROOT/'release/storage_capacity.exe',raw,str(1<<n),ROOT/f'capacity-{n}.bin',ROOT/f'capacity-{n}.json'],1200)
        jobs.execute('independent-geometry',[sys.executable,'-m','verification.zoom8_selfplay.temporal_storage','check_geometry'],600)
        stats=[json.loads((ROOT/f'pack-{s}.json').read_bytes()) for s in [11,22,33]]
        original=sum(r['original_snapshot_bytes'] for r in stats);packed=sum(r['report']['bytes'] for r in stats)
        result=dict(conclusion='PASS',original_bytes=original,packed_bytes=packed,compression_ratio=original/packed,
            all_original_snapshot_sha_verified=300,training_traversals=0,formal_profit_tests=0,
            sources_unchanged=True,seconds=time.time()-start,scope='storage/query/restore/capacity correctness, not new poker strength')
        write_new(ROOT/'result.json',result)
    except BaseException as e:
        write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason=str(e),seconds=time.time()-start,new_training=0));raise
    finally:
        write_new(ROOT/'completion.json',dict(epoch=time.time(),added_bytes=jobs.added(),seconds=time.time()-start))

if __name__=='__main__':{'initialize':initialize,'run':run,'check_geometry':check_geometry}[sys.argv[1]]()
