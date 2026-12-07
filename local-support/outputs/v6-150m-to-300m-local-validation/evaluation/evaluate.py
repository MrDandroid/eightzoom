"""Holdout verdict for the frozen 150M→300M campaign. Evaluation uses no training entrypoint."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import msvcrt
from contextlib import contextmanager

import numpy as np
import psutil

from scoring import SEEDS, score, gates, report, count_tail

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT.parent/"v6-100m-to-150m-local-validation"
PROTOCOL="de95415bb94f7e22cd89643a33e4a7d1d7c2c874b85cc3a06c92af26def7b0e4"
NATIVE=HERE/"v6_extension_evaluate.exe"
EXPECTED_NATIVE="7040ae80c99a07c0aace65bac4b87f0864c364f7473d14a0fea5addf7f76345f"
EXPECTED_SCORE="be87c3a45ead2fdd84e9f9d2330a78b2f2b9708a675a79a4d83b972220162d7e"
QA_DECK=907056134325901
HIST_DECK=4007904493079165266
STAGES=(150000000,300000000)
FIRST=151032000

def read(path):
    return json.loads(Path(path).read_bytes())

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def atomic(path, text):
    file=path.with_name(path.name+"."+uuid.uuid4().hex+".new")
    with file.open("x",encoding="utf-8",newline="\n") as out:
        out.write(text);out.flush();os.fsync(out.fileno())
    os.replace(file,path)

def write(path,obj):
    atomic(path,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n")

def require(condition,message):
    if not condition:raise ValueError(message)

def resources():
    require(psutil.virtual_memory().available>=4*2**30,"可用系统内存不足 4 GiB")
    require(shutil.disk_usage(HERE).free>=50*2**30,"磁盘余量不足 50 GiB")

@contextmanager
def exclusive(path):
    with path.open("a+b") as f:
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def historical_run():
    final = PRIOR/'evaluation/final'
    verdict = read(final/'verdict.json')
    run = Path(verdict['native_receipt'])
    require(run.resolve().parent.parent == final.resolve() and verdict['deck'] == HIST_DECK,
            "historical replay identity mismatch")
    return run.parent

def official_models():
    rows=read(historical_run()/'input.json')['models']
    result={(r['seed'],r['stage']):r for r in rows}
    require(len(result)==6,"unexpected historical export inventory")
    return result

def check_export(seed,stage,path,ck=None,expected=None):
    path=Path(path)
    h=sha(path)
    meta=read(str(path)+'.export.json')
    require(expected is None or expected==h,"unexpected published export")
    require(meta['mode']=='average_or_uniform' and meta['rules']=='zoom8-mixed-depth-v6'
            and meta['seed']==seed and meta['iteration']==stage and meta['policy_sha256']==h,
            "export identity disagrees with snapshot")
    if ck is not None:
        m=read(ck/'complete.json')
        require(m['seed']==seed and m['iteration']==stage and m['config_sha256']==meta['config_sha256'] and
                m['runtime_threads']==20 and not m['full'] and not m['teacher_used'] and m['collisions']==0,
                "invalid checkpoint/state")
        for k,name in (('checkpoint_sha256','blueprint.bin'),('snapshot_sha256','snapshots.sum'),('preflop_fill_sha256','preflop-fill.bin')):
            require(sha(ck/name)==m[k]==meta[k],"raw checkpoint or export mismatch: "+name)
    return {'seed':seed,'stage':stage,'path':str(path),'sha256':h},meta

def prepare(mode,plan):
    pri=official_models()
    prior_input=read(historical_run()/'input.json')
    ids=[];eng={}
    if mode=='final':
        pre=read(ROOT/'preflight.json')
        require(pre['ready'] and pre['protocol_sha256']==PROTOCOL,"zero-step gate has not passed")
    for seed in SEEDS:
        old=pri[(seed,STAGES[0])]
        raw_parent=PRIOR/'jobs'/f'seed-{seed}'/f'checkpoint-{STAGES[0]}'
        require(sha(raw_parent/'complete.json') == plan['parent_checkpoint_marker_sha256'][str(seed)],
                "150M parent marker changed")
        base,meta=check_export(seed,STAGES[0],old['path'],raw_parent,plan['parent_model_sha256'][str(seed)])
        if mode!='final':
            if mode=='qa_historical':
                early=pri[(seed,100000000)]
                seed0=check_export(seed,100000000,early['path'],expected=early['sha256'])[0]
                ids.extend([seed0,base])
            else:ids.extend([base,base])
            continue
        seed_dir=ROOT/'exports'/str(seed)
        preseed=pre['seeds'][str(seed)]
        require(preseed['matched_frozen_export'] and preseed['model_sha256']==base['sha256'] and
                sha(seed_dir/str(STAGES[0])/'policy.bin')==base['sha256'],"zero-step bytes did not match")
        checkpoints=ROOT/'jobs'/f'seed-{seed}'
        extension=read(checkpoints/'extension.json')
        require(extension['seed']==seed and extension['from_iteration']==STAGES[0] and
                extension['target_iteration']==STAGES[1] and extension['config_sha256']==meta['config_sha256'] and
                extension['parent_marker_sha256']==sha(raw_parent/'complete.json'),
                "child is not a continuation of the frozen parent")
        ext_hash=sha(checkpoints/'extension.json')
        last=STAGES[1]
        actual,md=check_export(seed,last,seed_dir/str(last)/'policy.bin',checkpoints/f'checkpoint-{last}')
        require(md['config_sha256']==meta['config_sha256']==sha(checkpoints/'config.json'),"original configuration changed")
        receipts={}
        for i,n,last_fold in ((FIRST,84,FIRST),(last,169,298592000)):
            path=seed_dir/str(i)/'policy.bin'
            side=read(str(path)+'.export.json')
            rec=read(seed_dir/str(i)/'validated.json')
            require(rec['seed']==seed and rec['iteration']==i and rec['snapshot_count']==n
                    and rec['last_snapshot_iteration']==last_fold and rec['protocol_sha256']==PROTOCOL
                    and rec['extension_sha256']==ext_hash,
                    f"bad post-resume receipt for seed {seed} iteration {i}")
            require(rec['policy_sha256']==sha(path)==side['policy_sha256'] and
                    rec['config_sha256']==meta['config_sha256'] and side['iteration']==i and side['seed']==seed and
                    all(rec[k]==side[k] for k in ('checkpoint_sha256','snapshot_sha256','preflop_fill_sha256')),
                    "snapshot/export receipt mismatch")
            receipts[str(i)]=rec
        last_marker=read(checkpoints/f'checkpoint-{last}'/'complete.json')
        require(last_marker['snapshot_count']==169 and last_marker['last_snapshot_iteration']==298592000 and
                receipts[str(last)]['extension_sha256']==receipts[str(FIRST)]['extension_sha256'],
                "extension provenance or final averaging schedule changed")
        eng[str(seed)]={'parent_hash':base['sha256'],'candidate_hash':actual['sha256'],
                        'parent_checkpoint_hash':preseed['checkpoint_sha256'],'milestones':receipts}
        ids.extend([base,actual])
    return {'mode':mode,'models':ids,'config':prior_input['config'],'buckets':prior_input['buckets'],
            'protocol_sha256':PROTOCOL,'exe_sha256':EXPECTED_NATIVE},eng

def run_native(folder,inp,n,deck):
    resources()
    # A scored ledger is reused for interrupted scoring. Partial attempts are never pooled.
    for stage in sorted(folder.glob("attempt-*")):
        path=stage/'run.json'
        if not path.exists():continue
        r=read(path)
        require(r['input']==inp and r['clusters']==n and r['deck_seed']==deck and
                sha(stage/'data.bin')==r['data_sha256'],"previous native output mismatch")
        return stage,r
    for proc in psutil.process_iter(['exe','cmdline']):
        try:
            cs=proc.info['cmdline'] or []
            if len(cs)>=5 and proc.info['exe'] and Path(proc.info['exe']).resolve()==NATIVE.resolve() and Path(cs[4]).parent.resolve()==folder:
                raise RuntimeError('同一验收程序仍在运行；请从其原进程读取结果。')
        except (IndexError,OSError,psutil.Error):continue
    stage=folder/('attempt-'+uuid.uuid4().hex[:12]);stage.mkdir()
    write(stage/'input.json',inp)
    with (stage/'stderr.log').open('wb') as log,subprocess.Popen(
        [str(NATIVE),str(stage/'input.json'),str(n),str(deck),str(stage),'16'],
        stderr=log,creationflags=subprocess.CREATE_NO_WINDOW,cwd=HERE) as proc:
        try:
            while proc.poll() is None:
                resources();time.sleep(.5)
            require(proc.returncode==0,"native evaluator failed; see "+str(stage/'stderr.log'))
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
    out=read(stage/'run.json')
    require(out['input']==inp and sha(stage/'data.bin')==out['data_sha256'],"new scoring ledger mismatch")
    return stage,out

def statistical_qa():
    h=np.bincount(np.array([0,0,0,0,1,2,7,8,9,11,15,33,54])+5)
    assert count_tail(h,-5)[1]==0
    h=np.bincount(np.array([-10,-5,-5,-5,0,1,2,3,4,5,6,7,8])+10)
    assert np.isclose(count_tail(h,-10)[1],(-10-.3*5)/1.3)
    def metric(x,lo,hi):return {"point":x,"ci95":[lo,hi]}
    one={'net_bb100':{'B-A':metric(3.,.1,5.9),'B-H':metric(3.,.1,5.9)},
         'tail_bb_hand':{'B-A':metric(.1,-.1,.3)}}
    def fresh():return {k:copy.deepcopy(one) for k in ['pooled',*map(str,SEEDS)]}
    assert gates(fresh())[0]=='PASS'
    g=fresh();g['pooled']['net_bb100']['B-H']=metric(2.9,2.6,3.2);assert gates(g)[0]=='INCONCLUSIVE'
    g=fresh();g['pooled']['net_bb100']['B-H']=metric(2.7,2.5,2.9);assert gates(g)[0]=='FAIL'
    g=fresh();g['22']['net_bb100']['B-H']=metric(0.,-.1,.1);assert gates(g)[0]=='INCONCLUSIVE'
    g=fresh();g['pooled']['tail_bb_hand']['B-A']=metric(-.3,-.5,-.1);assert gates(g)[0]=='FAIL'
    g=fresh();g['pooled']['tail_bb_hand']['B-A']=metric(.1,-2.,2.2);assert gates(g)[0]=='INCONCLUSIVE'
    g=fresh();g['22']['tail_bb_hand']['B-A']=metric(-3.,-3.5,-2.5);assert gates(g)[0]=='FAIL'

def evaluate(mode):
    require(sha(ROOT/'protocol.json')==PROTOCOL and sha(NATIVE)==EXPECTED_NATIVE and
            sha(HERE/'scoring.py')==EXPECTED_SCORE,"protocol, evaluator or scorer changed")
    plan=read(ROOT/'protocol.json');ev=plan['primary_evaluation']
    require(ev['deck_seed'] not in (QA_DECK,HIST_DECK), "blind and QA seeds overlap")
    if mode=='final':
        for name in ('qa_equal','qa_historical'):
            passed=read(HERE/name/'qa.json')
            require(passed['validated'] and passed['native_sha256']==EXPECTED_NATIVE
                    and passed['protocol_sha256']==PROTOCOL,"QA missing")
    inp,eng=prepare(mode,plan)
    n=ev['deck_clusters'] if mode=='final' else 32 if mode=='qa_historical' else 256
    deck=ev['deck_seed'] if mode=='final' else HIST_DECK if mode=='qa_historical' else QA_DECK
    folder=HERE/mode;folder.mkdir(exist_ok=True)
    with exclusive(folder/'.lock'):
        stage,r=run_native(folder,inp,n,deck)
        require(r['clusters']==n and r['deck_seed']==deck and r['hands']==144*n and
                r['illegal_moves']==0 and r['settlement_errors']==0 and r['after_rake'] and
                [v['sha256'] for v in inp['models']]==r['model_hashes'] and r['bb_ticks']==200,
                "incorrect hand count, seed or native checks")
        require((stage/'data.bin').stat().st_size==n*1152,"wrong ledger length")
        support=np.asarray(r['hero_support_arm_street_neither_gained_lost_both'],dtype=np.int64)
        query=np.asarray(r['queries_hero_opp_model_street_positive_empty_missing'],dtype=np.int64)
        require(support.sum()==query[0].sum() and query.sum()==r['decisions'],"missing decision counters")
        for s,layouts in enumerate(r['lineups_hero_seat_0_parent']):
            for layout,lineup in enumerate(layouts):
                foreign=[2*i for i in range(3) if i!=s]
                require(lineup==[2*s]+[foreign[(j+layout)%2] for j in range(7)],"foreign seats identity changed")
        groups=score(stage/'data.bin',n)
        if mode!='final':
            arr=np.memmap(stage/'data.bin',mode='r',dtype='<i4',shape=(n,3,2,8,3,2))
            if mode=='qa_equal':
                assert np.array_equal(arr[...,0,:],arr[...,1,:]) and np.array_equal(arr[...,1,:],arr[...,2,:])
                assert np.all(support[:,:,1:3]==0)
                assert all(all(v[m][k]['point']==0 and v[m][k]['ci95']==[0,0] for k in ('B-A','B-H','H-A')
                               for m in ('net_bb100','tail_bb_hand')) for v in groups.values())
            else:
                # Reproduce the first 32 clusters of the previous completed blinded A/B/H league.
                # All three arms and raw per-hand rake/cash must match, including the hybrid.
                old=np.memmap(historical_run()/'data.bin',mode='r',dtype='<i4',shape=(32,3,2,8,3,2))
                assert np.array_equal(arr,old), "previous blinded run did not reproduce"
                assert np.any(arr[...,0,0]!=arr[...,1,0]) and np.any(arr[...,1,0]!=arr[...,2,0])
            statistical_qa()
            data={'validated':True,'case':mode,'hands':r['hands'],'deck':deck,'clusters':n,'ledger_sha256':r['data_sha256'],
                  'native_sha256':EXPECTED_NATIVE,'protocol_sha256':PROTOCOL,'scorer_sha256':EXPECTED_SCORE,
                  'endpoint_exact':True,'statistical_edge_cases':True}
            write(folder/'qa.json',data);print(mode,r['hands'],'PASS',flush=True)
            return
        status,conditions=gates(groups)
        verdict={'status':status,'joint_gain':groups['pooled']['net_bb100']['B-H'],'whole_gain':groups['pooled']['net_bb100']['B-A'],
                 'tail_change':groups['pooled']['tail_bb_hand']['B-A'],'recommend_paid_bounded_only':status=='PASS',
                 'protocol_sha256':PROTOCOL,'scorer_sha256':EXPECTED_SCORE,'native_sha256':EXPECTED_NATIVE,
                 'ledger_sha256':r['data_sha256'],'native_receipt':str(stage/'run.json'),'clusters':n,'hands':r['hands'],
                 'deck':deck,'requirements':conditions,'groups':groups,'engineering':eng,'legal_and_conserved':True,
                 'support_labels':['neither','gained','lost','both'],'arm_labels':['A','B','H'],'street_labels':['preflop','flop','turn','river'],
                 'hero_visits_by_arm_street_support':support.tolist()}
        atomic(folder/'验收结果.txt',report(verdict))
        write(folder/'verdict.json',verdict)
        print(report(verdict),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('qa','final'));args=ap.parse_args()
    if args.mode=='qa':
        evaluate('qa_equal');evaluate('qa_historical')
    else:evaluate('final')

