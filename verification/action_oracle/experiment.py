"""Frozen development-only Action Value Oracle experiment; no training or APIs."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
if __name__=='__main__':sys.modules['verification.action_oracle.experiment']=sys.modules[__name__]
from verification.action_oracle.state_ref import State
from verification.action_oracle.math_ref import joint_worlds,rank_cards,settle
from verification.action_oracle.oracle_core import river_values,paired_rollout_values,exact_equity,terminal_net

OUT=ROOT/'experiments/generated/action-value-oracle-v1'
PUB=ROOT/'experiments/action-value-oracle-v1'
PY=Path(sys.executable)
BRIDGE=OUT/'build/release/pluribus.exe'
OLD=ROOT/'candidate/target/release/pluribus.exe'
BUDGET=json.loads((PUB/'resource-budget.json').read_text(encoding='utf-8-sig'))
END=datetime.fromisoformat(BUDGET['deadline_utc'].replace('Z','+00:00')).timestamp()


def guard(reserve=90):
    if time.time()>=END-reserve:raise TimeoutError('Action Oracle budget exhausted; no automatic extension')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def lines(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x]
def write_lines(path,rows):
    with Path(path).open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def run(command,stem,cap=180):
    guard();seconds=min(cap,END-time.time()-60);start=time.perf_counter()
    with (OUT/(stem+'.stdout.txt')).open('w',encoding='utf-8') as out,(OUT/(stem+'.stderr.txt')).open('w',encoding='utf-8') as err:
        subprocess.run([str(x) for x in command],cwd=ROOT,stdout=out,stderr=err,check=True,timeout=seconds,
                       env=dict(os.environ,RAYON_NUM_THREADS='4',OMP_NUM_THREADS='2'),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return time.perf_counter()-start


def clean_action(a):return {k:v for k,v in a.items() if k in ('kind','to')}


def start_live(deck,button,stacks,n,pattern,pressure,target):
    options={2:[[1,4],[2,5],[0,6]],3:[[1,4,6],[0,2,5],[2,3,7]],4:[[1,3,4,6],[0,2,5,7],[0,3,5,6]]}
    chosen={(button+p)%8 for p in options[n][pattern%3]}
    s=State(deck,button,stacks);opened=False
    while s.street==0 and not s.terminal:
        if s.actor not in chosen:s.apply({'kind':'fold'})
        elif not opened:
            action=next((a for a in s.menu() if a['id']==4),{'kind':'call'});s.apply(action);opened=True
        else:s.apply({'kind':'call'})
    while s.street<target and not s.terminal:
        street=s.street;bet_made=False
        while s.street==street and not s.terminal:
            if pressure and not bet_made and (street==1 or pressure>1):
                candidate=next((a for a in s.menu() if a['id']==10),None)
                if candidate:s.apply(candidate);bet_made=True;continue
            s.apply({'kind':'call'})
    return s


def make_request(index,kind,n,target,pattern=0,pressure=0,facing=False,depth=100):
    seed=0x4ad73c19+index*104729;rng=random.Random(seed);deck=rng.sample(range(52),52);button=index%8
    stacks=[depth*200]*8
    if kind=='fold_only':
        s=State(deck,button,stacks)
        for _ in range(index%8):s.apply({'kind':'call'})
    else:
        s=start_live(deck,button,stacks,n,pattern,pressure,target)
        if s.terminal or s.street!=target or len(s.live)!=n:raise AssertionError('case constructor missed declared public state')
        if kind=='terminal_choice':
            order=sorted(s.live,key=lambda seat:(seat-button-1)%8);last=order[-1]
            while s.actor!=last:
                action=next((a for a in s.menu() if a['id']==3),{'kind':'call'})
                s.apply(action)
            if len(s.menu())!=2:raise AssertionError('terminal root must have fold/call only')
        elif facing:
            a=next((a for a in s.menu() if a['id']==10),None)
            if a:s.apply(a)
    return {'id':f'{index:03d}-{kind}','seed':seed,'deck':deck,'button':button,'stacks':stacks,'actions':s.actions,
            'case_metadata':{'kind':kind,'street':s.street,'players':len(s.live),'depth_bb':depth,'pressure':pressure,'facing_bet':s.to_call()>0,'deck_cluster':seed,'actor_position':(s.actor-button)%8}}


def prepare():
    guard();cases=[]
    for n in [2,3,4]:
        for j in range(12):cases.append(make_request(len(cases),'river',n,3,j%3,j//4,j%2==1))
    for n in [2,3,4]:
        for j in range(2):cases.append(make_request(len(cases),'terminal_choice',n,3,j,0))
    for street in [1,2]:
        for n in [3,4]:
            for j in range(3):cases.append(make_request(len(cases),'postflop',n,street,j,j%2,j%2==1))
    for j in range(8):cases.append(make_request(len(cases),'fold_only',8,0))
    for n in [2,3,4]:
        for depth in [50,200]:cases.append(make_request(len(cases),'off_depth',n,3,n%3,1,True,depth))
    write_lines(OUT/'cases.jsonl',cases)
    requests=[{k:v for k,v in row.items() if k!='case_metadata'} for row in cases]
    write_lines(OUT/'bridge-requests.jsonl',requests)
    manifest=read(ROOT/'experiments/neural-multiway-v1/model-checkpoint-manifest.json')
    protocol={'format':'poker-action-value-oracle-v1','frozen_utc':datetime.now(timezone.utc).isoformat(),'case_count':len(cases),
        'case_families':dict(Counter(row['case_metadata']['kind'] for row in cases)),
        'independent_deck_seed_clusters':len({row['seed'] for row in cases}),'cases_sha256':sha(OUT/'cases.jsonl'),
        'models':[m for m in manifest['models'] if m['stage']>0],'range_profiles':['broad','strong','polar'],
        'response_profiles':['station','price_rank','polar'],'river_method':'exact joint worlds and public-belief finite-menu Hero best response',
        'flop_turn_method':'paired full multiway rollout; fixed Hero check/call continuation, NOT BR truth',
        'paired_rollouts_per_postflop_condition':128,'pairwise_ev_gap_bb':.25,'top1_tie_tolerance_bb':.05,
        'rule_profile':'8 seats; SB100/BB200/UTG400ticks; rake500bps/cap1000ticks; noflopnodrop',
        'suit_equivalent_maps':[[1,2,3,0],[3,2,1,0]],'default_depth_bb':100,'off_depth_scope':'50/200BB out-of-training-profile diagnostics only',
        'formal_acceptance':False,'training':False,'stopping':'global absolute2h; retain partial results, no automatic sample increase',
        'semantic_limits':'Exact Fold/terminal values share training full-hand net reward semantics. Conditional BR to synthetic ranges/opponents is not the historical nonstationary training environment. Average logits are not values; Teacher/Student expose actions, so their value MAE is NA.'}
    write(PUB/'protocol.json',protocol)
    print(json.dumps({'prepared':len(cases),'families':protocol['case_families'],'clusters':protocol['independent_deck_seed_clusters']}),flush=True)


def verify_bridge():
    guard();wall=run([BRIDGE,'zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','action-oracle','--input',OUT/'bridge-requests.jsonl','--output',OUT/'snapshots.jsonl'],'snapshots',120)
    cases=lines(OUT/'cases.jsonl');snapshots=lines(OUT/'snapshots.jsonl');assert len(cases)==len(snapshots)
    import numpy as np
    for case,snap in zip(cases,snapshots):
        s=State.replay(case);assert case['id']==snap['id']
        assert s.actor==snap['actor'] and s.street==snap['street'] and s.board==snap['board']
        assert s.total==snap['contributions'] and s.stacks==snap['stacks'] and s.paid==snap['street_contributions'] and s.folded==snap['folded']
        ours=[{k:v for k,v in a.items() if k!='on_menu'} for a in snap['legal_actions']]
        assert ours==s.menu(),(case['id'],ours,s.menu())
        obs=s.observation()
        for key in ['cards','seats','global','history']:assert np.allclose(np.array(obs[key]),np.array(snap['observation'][key]),atol=2e-6), (case['id'],key)
    # Independent terminal comparisons from the agent's legal smoke trajectories.
    if not (OUT/'bridge-legal-results.jsonl').exists():
        published=ROOT/'experiments/action-value-oracle-v1/bridge-legal-requests.jsonl.gz'
        (OUT/'bridge-legal-requests.jsonl').write_bytes(gzip.decompress(published.read_bytes()))
        run([BRIDGE,'zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','action-oracle','--input',OUT/'bridge-legal-requests.jsonl','--output',OUT/'bridge-legal-results.jsonl'],'reference-terminal-replay',90)
    term=lines(OUT/'bridge-legal-results.jsonl');checked=0
    for row in term:
        if not row['terminal']:continue
        expected=settle(row['contributions'],row['folded'],row['evaluation_only']['holes'],row['board'],row['button'],flop_seen=row['street']>0)
        assert expected['utilities']==row['engine_utilities'] and expected['rake']==row['engine_rake'],row['id'];checked+=1
    # Exact mathematical equities for2..8 known live pairs, all legal turn runouts.
    equity=[]
    for n in range(2,9):
        deck=random.Random(8100+n).sample(range(52),52);result=exact_equity([deck[2*i:2*i+2] for i in range(n)],deck[2*n:2*n+4]);assert abs(sum(result['equity'])-1)<1e-12
        equity.append({'players':n,**result})
    write(OUT/'mathematics-and-bridge.json',{'snapshot_states_checked':len(cases),'engine_terminal_cases_checked':checked,'equity_exact_turn':equity,'bridge_wall_seconds':wall,
        'limits':'Root folded holes are unobserved/marginalized in action references. Exact known-card equity fixtures disclose all participating pairs and remove them jointly.'})
    write_lines(OUT/'observations.jsonl',[row['observation'] for row in snapshots])
    print(json.dumps({'snapshots_validated':len(cases),'independent_terminal_matches':checked,'exact_equity_players':[2,3,4,5,6,7,8]}),flush=True)


def ranges_for(state,profile,seed):
    hero=state.actor;known=set(state.holes[hero]+state.board);remaining=[c for c in range(52) if c not in known]
    opponents=[i for i in state.live if i!=hero];ranges=[]
    for seat in opponents:
        rng=random.Random(seed+seat*991);pairs=[rng.sample(remaining,2) for _ in range(3)]
        entries=[]
        for pair in pairs:
            strength=rank_cards(pair+state.board)[0] if state.street>0 else 0
            weight=1 if profile=='broad' else (1+3*strength if profile=='strong' else (6 if strength==0 or strength>=2 else 1))
            entries.append({'cards':pair,'weight':weight})
        ranges.append(entries)
    joint=joint_worlds(ranges,sorted(known));worlds=[]
    for item in joint:
        s=state.clone()
        for seat,pair in zip(opponents,item['holes']):s.holes[seat]=pair
        worlds.append({'state':s,'weight':item['weight']})
    return ranges,worlds


def infer_models():
    protocol=read(PUB/'protocol.json');rows=[]
    for m in protocol['models']:
        guard();assert sha(ROOT/m['path'])==m['sha256']
        stem=f"native-{m['seed']}-{m['stage']}"
        run([OLD,'zoom8-neural','infer','--checkpoint',m['path'],'--observation',OUT/'observations.jsonl'],stem,40)
        values=lines(OUT/(stem+'.stdout.txt'));assert len(values)==protocol['case_count']
        rows.append({'seed':m['seed'],'stage':m['stage'],'sha256':m['sha256'],'outputs':values})
    write(OUT/'model-inference.json',rows)


def references():
    guard();cases=lines(OUT/'cases.jsonl');snapshots=lines(OUT/'snapshots.jsonl');protocol=read(PUB/'protocol.json')
    with (OUT/'action-references.jsonl').open('x',encoding='utf-8') as stream:
        for case,snap in zip(cases,snapshots):
            guard();state=State.replay(case);hero=state.actor
            if case['case_metadata']['kind']=='fold_only':continue
            for rp in protocol['range_profiles']:
                ranges,worlds=ranges_for(state,rp,case['seed']);extra={key:clean_action(snap[key+'_action']) for key in ['teacher','student']}
                for response in protocol['response_profiles']:
                    guard();start=time.perf_counter()
                    if state.street==3:
                        means=river_values(worlds,hero,response,extra,guard=guard)
                        result={'means':means,'paired_terminal_bb':None,'exact_conditional':True,
                                'reference_semantics':'finite-menu BR vs declared joint ranges and response; not historical training-pool truth'}
                    else:
                        result=paired_rollout_values(worlds,hero,response,128,case['seed']^0x628139,extra,guard=guard);result['exact_conditional']=False
                    row={'case_id':case['id'],'metadata':case['case_metadata'],'range_profile':rp,'response_profile':response,'opponent_ranges':ranges,
                         'joint_worlds':len(worlds),'joint_mass':sum(w['weight'] for w in worlds),'root_actions':state.menu(),**result,'wall_seconds':time.perf_counter()-start}
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            print(json.dumps({'reference_case':case['id'],'remaining_seconds':round(END-time.time())}),flush=True)


def locked():
    """Separate exact-target calibration; no future Hero/opponent decisions.

    These algebraic boundary fixtures do not change the frozen68-state design.
    Every possible opposing pair ties a royal board or loses to Hero's quads.
    """
    guard();cases=[];proofs={}
    for kind in ['tie','nuts']:
        for n in [2,3,4]:
            for variant in range(2):
                req=make_request(1000+len(cases),'terminal_choice',n,3,variant,0)
                hero=State.replay(req).actor
                board=[32,36,40,44,48] if kind=='tie' else [50,51,44,21,2]
                own=[0,5] if kind=='tie' else [48,49]
                rng=random.Random(req['seed']);rest=[c for c in range(52) if c not in board+own];rng.shuffle(rest)
                holes=[]
                for seat in range(8):holes.extend(own if seat==hero else [rest.pop(),rest.pop()])
                req['deck']=holes+board+rest;req['id']=f'locked-{kind}-{n}-{variant}'
                req['case_metadata'].update(kind='locked_'+kind,reference_semantics='exact terminal full-hand net; no opponent-policy mismatch')
                candidates=[c for c in range(52) if c not in own+board];hero_rank=rank_cards(own+board)
                ranks=[rank_cards(list(pair)+board) for pair in itertools.combinations(candidates,2)]
                assert all(r==hero_rank if kind=='tie' else r<hero_rank for r in ranks)
                proofs[req['id']]={'opponent_pairs_exhaustively_checked':len(ranks),'hero_rank':hero_rank,'relation':'all_tie' if kind=='tie' else 'all_lose_to_hero'}
                cases.append(req)
    write_lines(OUT/'locked-cases.jsonl',cases)
    write(PUB/'locked-calibration-design.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'count':len(cases),'cases_sha256':sha(OUT/'locked-cases.jsonl'),
        'motivation':'Separate target-aligned terminal calibration avoids synthetic-response/BR target mismatch; not chosen by any model outputs and not a modification of original68 cases','proofs':proofs})
    requests=[{k:v for k,v in r.items() if k!='case_metadata'} for r in cases]
    write_lines(OUT/'locked-requests.jsonl',requests)
    run([BRIDGE,'zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','action-oracle','--input',OUT/'locked-requests.jsonl','--output',OUT/'locked-snapshots.jsonl'],'locked-snapshot',60)
    snapshots=lines(OUT/'locked-snapshots.jsonl');write_lines(OUT/'locked-observations.jsonl',[r['observation'] for r in snapshots])
    terminal_requests=[];answers=[]
    for case in cases:
        s=State.replay(case);hero=s.actor;ev={}
        for a in s.menu():
            t=s.clone();t.apply(a);assert t.terminal
            ev[str(a['id'])]=terminal_net(t)[hero]/200
            terminal_requests.append({k:v for k,v in case.items() if k!='case_metadata'}|{'id':case['id']+f"-{a['id']}",'actions':case['actions']+[clean_action(a)]})
        answers.append(ev)
    write_lines(OUT/'locked-terminal-requests.jsonl',terminal_requests)
    run([BRIDGE,'zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','action-oracle','--input',OUT/'locked-terminal-requests.jsonl','--output',OUT/'locked-terminal-results.jsonl'],'locked-terminal',60)
    for req,snapshot in zip(terminal_requests,lines(OUT/'locked-terminal-results.jsonl')):
        s=State.replay(req);assert terminal_net(s)==snapshot['engine_utilities']
    outputs=[]
    for m in read(PUB/'protocol.json')['models']:
        stem=f"locked-native-{m['seed']}-{m['stage']}"
        run([OLD,'zoom8-neural','infer','--checkpoint',m['path'],'--observation',OUT/'locked-observations.jsonl'],stem,30)
        outputs.append({'seed':m['seed'],'stage':m['stage'],'sha256':m['sha256'],'outputs':lines(OUT/(stem+'.stdout.txt'))})
    write(OUT/'locked-calibration.json',{'cases':cases,'snapshots':snapshots,'exact_action_values_bb':answers,'proofs':proofs,'engine_terminal_matches':len(terminal_requests),'model_outputs':outputs})
    print(json.dumps({'locked_terminal_calibration_states':len(cases),'engine_matches':len(terminal_requests),'exact_opponent_pairs_per_state':990}),flush=True)


def main():
    global OUT,PUB,BUDGET,END
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','bridge','infer','references','locked','analyze','features','math-audit','training-audit'])
    parser.add_argument('--budget',type=Path,default=PUB/'resource-budget.json');parser.add_argument('--output-root',type=Path)
    args=parser.parse_args();BUDGET=read(args.budget)
    start=datetime.fromisoformat(BUDGET['started_utc'].replace('Z','+00:00')).timestamp()
    END=datetime.fromisoformat(BUDGET['deadline_utc'].replace('Z','+00:00')).timestamp()
    if not 0<END-start<=7200 or time.time()<start:raise ValueError('Explicit active budget of at most2h required')
    if args.output_root:OUT=args.output_root.resolve();PUB=OUT
    OUT.mkdir(parents=True,exist_ok=True);guard()
    if args.phase=='analyze':
        from verification.action_oracle.analysis import analyze
        analyze()
    elif args.phase=='features':
        from verification.action_oracle.analysis import feature_checks
        feature_checks()
    elif args.phase=='math-audit':
        from verification.action_oracle.audit_math import main as audit
        audit()
    elif args.phase=='training-audit':
        if (OUT/'training-semantics-audit.json').exists():raise FileExistsError('Preserve the prior training audit')
        from verification.action_oracle.audit_training import main as audit
        sys.argv=[sys.argv[0],'--output',str(OUT/'training-semantics-audit.json')]
        audit()
    else:{'prepare':prepare,'bridge':verify_bridge,'infer':infer_models,'references':references,'locked':locked}[args.phase]()


if __name__=='__main__':main()
