"""Reproduce a bounded V7 seed-11 storage comparison in an isolated E: directory."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib

OUT=Path(r'E:\eightzoom\outputs')
FORMAL=OUT/'v7-disk-live-seed11'
SOURCE=FORMAL/'run'/'checkpoint-2571670'
STATE=OUT/'v7-bounded-storage-seed11-2571670-v1'/'state'
LAB=Path(os.environ.get('ZOOM8_STORAGE_PILOT_LAB',str(OUT/'v7-short-real-storage-seed11-v1')))
if LAB.parent!=OUT or not LAB.name.startswith('v7-short-real-storage-') or LAB.resolve()!=LAB:
    raise ValueError('use a fresh canonical v7-short-real-storage-* directory directly under outputs')
NATIVE=LAB/'native'
PACK=LAB/'arena.blk'
START=2571670
STEPS=8192
TARGET=START+STEPS
GIB=1<<30
BLOCK=65536

def load(p):
    return json.loads(p.read_bytes())

def save(p,obj):
    partial=p.with_suffix(p.suffix+'.pending')
    with partial.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    partial.replace(p)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def ram():
    buffer=(ctypes.c_uint64*8)()
    ctypes.cast(buffer,ctypes.POINTER(ctypes.c_uint32))[0]=ctypes.sizeof(buffer)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buffer)): raise ctypes.WinError()
    return buffer[2]

def guard():
    if ram()<=4*GIB or shutil.disk_usage(OUT).free<=50*GIB:raise RuntimeError('resource floor reached')

def prepare():
    guard()
    LAB.mkdir(exist_ok=False)
    marker=load(SOURCE/'complete.json')
    if (marker['seed'],marker['iteration'],marker['snapshot_count'])!=(11,START,0):raise ValueError('checkpoint identity')
    if load(STATE/'state.json')['source_marker']['checkpoint_sha256']!=marker['checkpoint_sha256']:raise ValueError('different base')
    save(LAB/'protocol.json',dict(start=START,end=TARGET,steps=STEPS,seed=11,threads=20,batch=256,
         primary='released native vs new compressed base + shared writable overlay',isolation='same overlay raw vs compressed',
         rate='real complete MCCFR iterations / timed training seconds, start/restore and sealing reported separately',
         disk='NTFS allocated bytes; native latest checkpoint size difference; base-dependent delta separately; one-time base and transient working space distinct',
         cache='128 MiB shared decompressed base values; report proportions per value query and all applicable lookups; zero events in stored sample are counted explicitly',
         restore='fresh process, compare complete changed and new row state plus auxiliary state to pre-save; native parallel paths may differ across executions',
         scope='short diagnostic run only; no discount, averaging trigger or snapshot is crossed',ram_floor_gib=4,disk_floor_gib=50,
         candidate_base=marker['checkpoint_sha256'],disk_projection='observed 8192 step slope, no long-run extrapolation'))
    NATIVE.mkdir()
    dst=NATIVE/SOURCE.name; dst.mkdir()
    for name in ('blueprint.bin','preflop-fill.bin','v7-street-stats.bin','complete.json'):
        (dst/name).hardlink_to(SOURCE/name)
    for name in ('config.json','disk-origin.json'):
        shutil.copyfile(FORMAL/'run'/name,NATIVE/name)
    source_stats={p.name:[p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino] for p in SOURCE.iterdir() if p.is_file()}
    save(LAB/'original-file-identities.json',source_stats)
    offsets=[0];h=hashlib.sha256();start=time.perf_counter()
    source=STATE/'arena.i32';pages=math.ceil(source.stat().st_size/BLOCK);tmp=PACK.with_suffix('.partial')
    with source.open('rb') as f,tmp.open('xb') as w:
        w.write(bytes(8*(pages+1)))
        while b:=f.read(BLOCK):
            c=zlib.compress(b,1)
            v=c if len(c)<len(b) else b
            if len(v)<len(b) and zlib.decompress(v)!=b:raise ValueError('encode mismatch')
            w.write(v);offsets.append(offsets[-1]+len(v));h.update(b)
            if len(offsets)%4096==0:guard()
        w.seek(0);w.write(struct.pack('<'+str(len(offsets))+'Q',*offsets));w.flush();os.fsync(w.fileno())
    if len(offsets)!=pages+1 or h.hexdigest()!=load(STATE/'state.json')['arena_sha256']:raise ValueError('invalid full source')
    tmp.rename(PACK)
    save(LAB/'packed-source.json',dict(bytes=PACK.stat().st_size,blocks=pages,raw_sha256=h.hexdigest(),packed_sha256=sha(PACK),seconds=time.perf_counter()-start))

def supervise(name,command):
    guard()
    log=LAB/(name+'.log'); report=LAB/(name+'-process.json')
    if log.exists() or report.exists():raise FileExistsError(name)
    cfg=load(NATIVE/'config.json')
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('ZOOM8_')}
    env.update(ZOOM8_THREADS='20',ZOOM8_BUCKETS=cfg['buckets'],RAYON_NUM_THREADS='20',RUST_BACKTRACE='1')
    stop=LAB/(name+'-stop.request')
    env['ZOOM8_STOP_FILE']=str(stop)
    t=time.perf_counter(); events=[];resources=[];breach=None
    with log.open('x',encoding='utf8') as f:
        proc=subprocess.Popen([str(v) for v in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,stdin=subprocess.DEVNULL,cwd=str(LAB))
        def capture():
            for line in proc.stdout:
                v=line.decode('utf8',errors='replace').rstrip()
                f.write(v+'\n');f.flush()
                try: data=json.loads(v)
                except ValueError:continue
                if isinstance(data,dict):events.append([time.perf_counter()-t,data.get('phase'),data.get('progress')])
        th=threading.Thread(target=capture);th.start()
        while proc.poll() is None:
            avail=ram(); disk=shutil.disk_usage(OUT).free;resources.append((avail,disk))
            if avail<=4*GIB or disk<=50*GIB:
                breach={'ram':avail,'disk':disk};stop.touch();proc.kill();break
            time.sleep(.1)
        code=proc.wait();th.join()
    result=dict(name=name,exit_code=code,elapsed_s=time.perf_counter()-t,events=events,min_available_ram=min(x[0] for x in resources) if resources else None,min_free_disk=min(x[1] for x in resources) if resources else None,breach=breach)
    save(report,result);print(json.dumps(result));return code

def paired():
    exe=Path(r'E:\eightzoom\build\v7-compressed-training-ab\release\v7_storage_short.exe')
    plan=[('raw-1','raw'),('compressed-1','compressed'),('compressed-2','compressed'),('raw-2','raw')]
    protocol=LAB/'paired-protocol.json'
    frozen=dict(exe_sha256=sha(exe),order=plan,iterations_per_arm=STEPS,source=START,
                fresh_instances=True,windows_cache='unchanged',measure='ratio across equal-length runs; no overlap with other test processes')
    if protocol.exists():
        if load(protocol)!=json.loads(json.dumps(frozen)):raise ValueError('paired protocol differs')
    else:save(protocol,frozen)
    for phase in ['run','verify']:
        for label,mode in plan:
            report=LAB/(phase+'-'+label+'-process.json')
            if report.exists():
                if load(report)['exit_code']!=0:raise ValueError('previous run failed: '+label)
                continue
            if supervise(phase+'-'+label,[exe,phase,mode,FORMAL/'run',STATE,PACK if mode=='compressed' else '-',LAB/label])!=0:
                raise RuntimeError(f'{phase} {label} failed')


def file_allocation(path):
    from ctypes import wintypes as w
    import msvcrt
    class Info(ctypes.Structure):
        _fields_=[('allocated',ctypes.c_longlong),('size',ctypes.c_longlong),('links',w.DWORD),('pending',ctypes.c_byte),('directory',ctypes.c_byte)]
    get=ctypes.windll.kernel32.GetFileInformationByHandleEx
    get.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]
    with path.open('rb') as f:
        info=Info()
        if not get(msvcrt.get_osfhandle(f.fileno()),1,ctypes.byref(info),ctypes.sizeof(info)):raise ctypes.WinError()
        return info.allocated

def compute_results():
    observations=[]
    for label in ('raw-1','compressed-1','compressed-2','raw-2'):
        d=LAB/label
        r=load(d/'result.json');v=load(d/'verify.json')
        if r['iterations']!=STEPS or r['threads']!=20 or r['end']!=TARGET or v['reexport_delta_sha_match']!=True or not v['reexport_street_stats_sha_match'] or not v['reexport_fill_sha_match']:raise ValueError(label)
        before,after=r['frozen_values_before'],r['frozen_values_after']
        qs=r['store_after']['row_queries']-r['store_before']['row_queries']
        base_q=after['frozen_value_queries']-before['frozen_value_queries']
        miss=after['queries_with_decompression']-before['queries_with_decompression']
        finalfiles=('delta.pack' if r['arm']=='compressed' else 'delta.bin','stats.patch','preflop-fill.bin','result.json')
        bytes_by_file={n:file_allocation(d/n) for n in finalfiles}
        allocated=sum(bytes_by_file.values())
        observations.append(dict(label=label,training_s=r['seconds_traversal'],rate=r['iterations_per_s'],n=STEPS,all_queries=qs,
           base_queries=base_q,decompress_queries=miss,decompress_blocks=after['blocks_decompressed']-before['blocks_decompressed'],
           cold_pct_all=100*miss/qs,cold_pct_base=100*miss/base_q,archive_growth_allocation=allocated,allocation_by_file=bytes_by_file,
           gib_per_million=(allocated/GIB)*1_000_000/STEPS,save_and_verify_s=r['seconds_save_and_verify'],setup_s=r['seconds_setup'],
           rows_added=r['new_rows'],slots_added=r['new_slots'],live_verified=r['verified_live_rows'],restore_verified=v,
           min_available_ram=load(LAB/('run-'+label+'-process.json'))['min_available_ram']))
    def stats(mode):
        a=[i for i in observations if i['label'].startswith(mode)]
        return dict(rate=sum(i['n'] for i in a)/sum(i['training_s'] for i in a),
           queries=sum(i['all_queries'] for i in a),base_queries=sum(i['base_queries'] for i in a),
           decompress=sum(i['decompress_queries'] for i in a),
           pct_all=100*sum(i['decompress_queries'] for i in a)/sum(i['all_queries'] for i in a),
           pct_base=100*sum(i['decompress_queries'] for i in a)/sum(i['base_queries'] for i in a),
           mean_gib_per_million=sum(i['gib_per_million'] for i in a)/len(a),
           mean_saving_s=sum(i['save_and_verify_s'] for i in a)/len(a))
    cp=NATIVE/f'checkpoint-{TARGET}'; direct=load(cp/'complete.json')
    proc=load(LAB/'native-process.json')
    ts={phase:t for t,phase,_ in proc['events'] if phase}
    oldsize=sum(file_allocation(p) for p in SOURCE.iterdir() if p.is_file())
    newsize=sum(file_allocation(p) for p in cp.iterdir() if p.is_file())
    if proc['exit_code'] or direct['iteration']!=TARGET or direct['stage_iterations']!=STEPS or direct['runtime_threads']!=20:raise ValueError('incomplete released control')
    frozen={}
    st=load(LAB/'original-file-identities.json')
    for f,field in (('blueprint.bin','checkpoint_sha256'),('v7-street-stats.bin','street_stats_sha256'),('preflop-fill.bin','preflop_fill_sha256')):
        p=SOURCE/f
        if [p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino]!=st[f]:raise ValueError('source changed')
        frozen[f]=sha(p)
        if frozen[f]!=load(SOURCE/'complete.json')[field]:raise ValueError('source digest differs')
    state_meta=load(STATE/'state.json')
    for f,want in state_meta['index_sha256'].items():
        frozen['index/'+f]=sha(STATE/'index'/f)
        if frozen['index/'+f]!=want:raise ValueError('source index hash differs')
    result=dict(paired_runs=observations,raw=stats('raw'),compressed=stats('compressed'),
        native=dict(rate=STEPS/(ts['saving']-ts['restored']),training_s=ts['saving']-ts['restored'],
        delta_bytes=newsize-oldsize,gib_per_million=(newsize-oldsize)/GIB*1_000_000/STEPS,
        snapshot_allocation_bytes=newsize,start_snapshot_allocation_bytes=oldsize,
        wall_process_s=proc['elapsed_s'],save_and_native_finalize_s=proc['events'][-1][0]-ts['saving'],
        save_to_process_exit_s=proc['elapsed_s']-ts['saving'],
        min_available_ram=proc['min_available_ram'],sha=direct['checkpoint_sha256'],
        restore_report=load(LAB/'native-restore.json') if (LAB/'native-restore.json').is_file() else None),
        source_hash_verified=frozen,baseline_index_sha256=state_meta['index_sha256'],
        input_raw_hash=load(LAB/'packed-source.json')['raw_sha256'],input_packed_bytes=PACK.stat().st_size)
    save(LAB/'results.json',result)
    print(json.dumps({k:result[k] for k in ['raw','compressed','native']}))


def cleanup_verified_scratch():
    from stat import FILE_ATTRIBUTE_REPARSE_POINT
    import re
    results=load(LAB/'results.json')
    if not results['native']['restore_report']['passed'] or len(results['paired_runs'])!=4:
        raise RuntimeError('verification incomplete')
    def plain(p):
        return p.is_relative_to(LAB) and p.resolve(strict=True)==p and not p.lstat().st_file_attributes&FILE_ATTRIBUTE_REPARSE_POINT
    cp=NATIVE/f'checkpoint-{TARGET}';scratch=LAB/'native-audit-scratch'
    keep_marker=LAB/'native-final-complete.json'
    if not keep_marker.exists():shutil.copyfile(cp/'complete.json',keep_marker)
    if sha(keep_marker)!=sha(cp/'complete.json') or load(keep_marker)['checkpoint_sha256']!=results['native']['sha']:
        raise ValueError('native checkpoint identity mismatch')
    known={'blueprint.bin','complete.json','preflop-fill.bin','v7-street-stats.bin'}
    store=scratch/'store'
    files=list(store.iterdir())
    if any(not re.fullmatch(r'(disk-index-\d+-\d+|cells-\d+|street-(presence|words)-\d+)\.bin',p.name) for p in files):
        raise ValueError('unrecognized scratch file')
    if {p.name for p in scratch.iterdir()}!={'store','v7-street-stats.bin','preflop-fill.bin'}:
        raise ValueError('unrecognized audit output')
    if {p.name for p in cp.iterdir()}!=known:raise ValueError('unrecognized final checkpoint')
    files+=list(cp.iterdir())+[scratch/'v7-street-stats.bin',scratch/'preflop-fill.bin']
    if any(not plain(p) or not p.is_file() or p.stat().st_nlink!=1 for p in files):
        raise ValueError('unsafe cleanup target')
    if any(not plain(p) for p in (LAB,NATIVE,cp,scratch,store)):raise ValueError('noncanonical output')
    bytes_released=sum(file_allocation(p) for p in files)
    for p in files:p.unlink()
    for d in (cp,store,scratch):d.rmdir()
    borrowed=NATIVE/SOURCE.name
    for p in list(borrowed.iterdir()):
        if p.name not in known or not plain(p) or not p.samefile(SOURCE/p.name):raise ValueError('source link identity mismatch')
        p.unlink()
    borrowed.rmdir()
    save(LAB/'cleanup.json',dict(owned_files_removed=len(files),allocated_bytes_released=bytes_released,
       protected_checkpoint_present=True,protected_sha=results['source_hash_verified'],retained='frozen compressed input, four small test deltas, results and reproduction inputs'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('rest',nargs='*');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='native':sys.exit(supervise('native', [FORMAL/'bin'/'zoom8_mccfr.exe','train-v7-disk',NATIVE,TARGET]))
    elif a.action=='native-audit':
        audit_exe=Path(r'E:\eightzoom\build\v7-zero-candidate\release\examples\v7_disk_restore_audit.exe')
        sys.exit(supervise('native-restore',[audit_exe,NATIVE/f'checkpoint-{TARGET}',LAB/'native-audit-scratch',LAB/'native-restore.json']))
    elif a.action=='paired':paired()
    elif a.action=='results':compute_results()
    elif a.action=='cleanup':cleanup_verified_scratch()
    elif a.action=='supervise':sys.exit(supervise(a.rest[0],a.rest[1:]))
    else:raise ValueError(a.action)
