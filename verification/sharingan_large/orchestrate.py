"""One bounded Windows large-file milestone; always clean only owned temporary files."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import ctypes
from . import layout
from .guard import run_job, tree_sizes

WORK=Path(__file__).resolve().parents[2]
BASE=WORK/'experiments/generated/sharingan-large-v2'
ROOT=BASE
DATA=Path('E:/eightzoom-large-v2-20261124')
EXE=BASE/'target/release/sharingan-runtime-pilot.exe'
def read(p):return json.loads(Path(p).read_bytes())
def save(p,v):Path(p).write_bytes((json.dumps(v,indent=2,ensure_ascii=False)+'\n').encode())
def say(v):print(json.dumps(v,ensure_ascii=False),flush=True)
def deadline():return dt.datetime.fromisoformat(read(ROOT/'session.json')['deadline_utc']).timestamp()
def job(name,command,seconds):
    result=run_job(name,[str(x) for x in command],root=ROOT,data_dir=DATA,max_seconds=min(seconds,max(1,deadline()-time.time()-120)))
    say({'job':name,'stop_reason':result['stop_reason'],'seconds':round(result['elapsed_seconds'],3)})
    if result['stop_reason']:raise RuntimeError(name+':'+result['stop_reason'])
    return result
def helper(name):return [sys.executable,'-m','verification.sharingan_large.orchestrate','--root',ROOT,'--helper',name]
def attributes(path):
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetFileAttributesW.argtypes=[ctypes.c_wchar_p];k.GetFileAttributesW.restype=ctypes.c_uint32
    value=k.GetFileAttributesW(str(path))
    if value==0xffffffff:raise ctypes.WinError(ctypes.get_last_error())
    return {'bits':value,'sparse':bool(value&0x200),'compressed':bool(value&0x800)}

def perform_helper(which):
    p=read(ROOT/('sparse-plan.json' if 'sparse' in which else 'dense-plan.json'))
    if which=='create-sparse':save(ROOT/'sparse-generation.json',layout.create_sparse(p))
    elif which in ['verify-sparse','verify-dense']:
        result=layout.verify_file(p, p['rows']);result['attributes']=attributes(Path(p['path']))
        result['physical_bytes']=layout.physical_bytes(p['path'])
        if which=='verify-sparse':
            native=read(ROOT/'sparse-native.stdout.log')
            with open(p['path'],'rb') as f:
                for marker in native['markers']:
                    f.seek(marker['offset']);actual=list(f.read(marker['length']))
                    if actual!=marker['mmap_bytes'] or actual!=marker['positioned_bytes']:raise ValueError('independent marker mismatch')
            result['native_markers_verified']=len(native['markers'])
            if not result['attributes']['sparse']:raise ValueError('sparse flag missing')
        elif result['physical_bytes']!=p['file_bytes'] or result['attributes']['sparse'] or result['attributes']['compressed']:
            raise ValueError('40GiB allocation/attributes differ from dense plan')
        save(ROOT/('sparse-independent.json' if 'sparse' in which else 'dense-independent.json'),result)
    else:raise ValueError(which)

def cleanup_one(name):
    if name not in ['address.plcp','dense.plcp']:raise ValueError('not an owned file')
    expected=Path('E:/eightzoom-large-v2-20261124').absolute()
    if DATA.resolve()!=expected or not (DATA/'.eightzoom-owner.json').is_file():raise RuntimeError('cleanup ownership/path validation failed')
    path=DATA/name
    if path.exists():
        if path.is_symlink() or path.resolve().parent!=expected:raise RuntimeError('cleanup target escaped owned directory')
        before={'path':str(path),'logical_bytes':path.stat().st_size,'allocated_bytes':layout.physical_bytes(path)}
        path.unlink();before['removed']=not path.exists();return before
    return {'path':str(path),'removed':True,'already_absent':True}

def recompute_histogram(h):
    bins=h['bins_counts'];assert len(bins)==39902 and sum(bins)==h['operations']
    for pct in [50,95,99]:
        rank=(h['operations']*pct+99)//100;total=0;bound=None
        if not rank:assert h[f'p{pct}_ns_upper_bound'] is None;continue
        for i,count in enumerate(bins):
            total+=count
            if total>=rank:
                bound=h['max_ns_exact'] if i==39901 else i*1000 if i<=10000 else 10_000_000+(i-10000)*100000
                break
        assert bound==h[f'p{pct}_ns_upper_bound']

def validate_pressure():
    p=read(ROOT/'dense-plan.json');result=read(ROOT/'dense-pressure.stdout.log');proof=[]
    for stage in result['stages']:
        for name in ['compact','positioned','query_end_to_end']:recompute_histogram(stage[name])
        if stage['stage'].startswith('pressure_traversal'):
            coverage=layout.verify_trace_bitmap(stage['bitmap_path'],p['groups'])
            assert coverage['distinct_groups']==p['groups'] and coverage['exceeds_host_ram'] and coverage['exceeds_32_gib']
            assert stage['full_traversal'] and stage['compact_operations']==p['groups']
            proof.append(coverage)
    assert len(proof)==2
    second=result['stages'][1]['query_end_to_end'];hot=result['stages'][-1]['query_end_to_end']
    passed=all(x['p95_ns_upper_bound']<=1_000_000_000 and x['p99_ns_upper_bound']<=3_000_000_000 for x in [second,hot])
    save(ROOT/'pressure-verification.json',{'distinct_page_proof':proof,'histogram_recomputed':True,
        'full_repeat_and_bounded_hot_latency_gates_pass':passed,'full_repeat_is_not_claimed_fully_hot':True})
    return passed

def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--helper');parser.add_argument('--root',type=Path,default=BASE)
    parser.add_argument('--reuse-native-build',action='store_true');args=parser.parse_args()
    ROOT=args.root.resolve()
    if not ROOT.is_relative_to(BASE):raise ValueError('pilot output root escaped original session')
    if args.helper:perform_helper(args.helper);return
    if (ROOT/'frozen.json').exists():raise RuntimeError('Do not repeat or overwrite a frozen experiment')
    cleanup=[];status='INCONCLUSIVE';reason=None
    try:
        dense=layout.dense_plan(DATA/'dense.plcp');sparse=layout.sparse_plan(DATA/'address.plcp')
        dense['output_bitmap_prefix']=str(ROOT/'full-trace')
        pilot={**dense,'max_queries':65536,'output_bitmap_prefix':str(ROOT/'pilot-trace')}
        for filename,value in [('dense-plan.json',dense),('sparse-plan.json',sparse),('pilot-plan.json',pilot)]:save(ROOT/filename,value)
        policy={'minimum_distinct_payload_page_bytes':max(32*layout.GIB,layout.HOST_PHYSICAL_RAM),
            'pressure_primary':'full repeated traversal end-to-end; tiny hot subset is only additional control',
            'p95_max_ns':1_000_000_000,'p99_max_ns':3_000_000_000,'no_physical_cold_claim':True,
            'forecast_rule':'1.25 *2*full_groups/min(pilot first/repeat wall rate)+300s must fit remaining',
            'resource_limits':read(ROOT/'session.json')}
        save(ROOT/'frozen.json',policy)
        say({'event':'frozen','groups':dense['groups'],'payload_address_bytes':dense['blob_len'],'deadline_utc':policy['resource_limits']['deadline_utc']})
        cargo=['cargo','--offline']
        common=['--release','--offline','--locked','--manifest-path',WORK/'verification/sharingan_runtime/runner/Cargo.toml','--target-dir',ROOT/'target','-j','2']
        if not args.reuse_native_build:
            job('native-build',['cargo','build',*common],180)
            job('native-unit-tests',['cargo','test',*common,'large::tests'],120)
        job('create-sparse',helper('create-sparse'),60)
        job('sparse-native',[EXE,'large-probe',ROOT/'sparse-plan.json'],120)
        job('verify-sparse',helper('verify-sparse'),60)
        cleanup.append(cleanup_one('address.plcp'))
        job('dense-generate',[EXE,'large-generate',ROOT/'dense-plan.json'],1200)
        job('verify-dense',helper('verify-dense'),180)
        job('dense-pilot',[EXE,'large-probe',ROOT/'pilot-plan.json'],240)
        pilot_result=read(ROOT/'dense-pilot.stdout.log')
        rate=min(s['compact_operations']/(s['elapsed_ns']/1e9) for s in pilot_result['stages'][:2])
        estimated=1.25*2*dense['groups']/rate+300
        forecast={'measured_pilot_min_queries_per_second':rate,'forecast_full_pair_seconds_including_margin':estimated,'remaining_seconds':deadline()-time.time(),'prediction_not_measurement':True}
        save(ROOT/'forecast.json',forecast);say({'event':'forecast',**forecast})
        if estimated>forecast['remaining_seconds']:
            reason='insufficient_remaining_budget_for_full_pair'
        else:
            job('dense-pressure',[EXE,'large-probe',ROOT/'dense-plan.json'],deadline()-time.time()-120)
            status='PASS' if validate_pressure() else 'FAIL';reason=None if status=='PASS' else 'repeat_or_hot_latency_gate_failed'
    except BaseException as exc:
        reason=repr(exc)
        status='INCONCLUSIVE' if any(x in reason for x in ['deadline','timeout','insufficient','critical_counter']) else 'FAIL'
        say({'event':'stopped','reason':reason})
    finally:
        for name in ['address.plcp','dense.plcp']:
            try:cleanup.append(cleanup_one(name))
            except Exception as exc:cleanup.append({'path':str(DATA/name),'removed':False,'error':repr(exc)});status='FAIL'
        if DATA.exists() and all(x.get('removed') for x in cleanup):
            owner=DATA/'.eightzoom-owner.json'
            if owner.is_file():owner.unlink()
            try:DATA.rmdir()
            except OSError:pass
        save(ROOT/'cleanup.json',{'entries':cleanup,'directory_remaining':DATA.exists(),'complete':all(x.get('removed') for x in cleanup)})
        save(ROOT/'outcome.json',{'verdict':status,'reason':reason,'weights_downloaded':False,'wsl_installed':False,'training_or_search':False,'next_action_authorized':False})
        say({'event':'finished','verdict':status,'reason':reason,'cleanup_complete':all(x.get('removed') for x in cleanup)})
if __name__=='__main__':main()
