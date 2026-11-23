"""Bounded, read-only NFSP measurements. Never calls Learner.update or an API.

Saved-state scores are diagnostics of the retained behavior stream, not an
independent action-value oracle. Synthetic development games are not a blind test.
"""
from __future__ import annotations
import argparse
import collections
from datetime import datetime, timezone
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def remaining_seconds(budget, now=None):
    now=now or datetime.now(timezone.utc)
    end=datetime.fromisoformat(budget['deadline_utc'].replace('Z','+00:00'))
    return max(0.,(end-now).total_seconds())


def permute_suits(cards, permutation):
    if sorted(permutation)!=list(range(4)):raise ValueError('suit map must be bijective')
    a=np.asarray(cards).reshape(-1,4,13,4)
    result=np.empty_like(a)
    result[:,:,:,list(permutation)]=a
    return result.reshape(-1,208)


def frequency_baseline(streets,masks,labels,training):
    """Laplace-smoothed action frequencies, fitted only on the supplied half."""
    masks=np.asarray(masks,dtype=bool);labels=np.asarray(labels);training=np.asarray(training)
    keys=[(int(s),tuple(m)) for s,m in zip(streets,masks)]
    counts={}
    for key,a,fit in zip(keys,labels,training):
        if fit:
            if key not in counts:counts[key]=np.asarray(key[1],dtype=float)
            counts[key][a]+=1
    out=[]
    for key in keys:
        row=counts.get(key,np.asarray(key[1],dtype=float))
        out.append(row/row.sum())
    return np.asarray(out)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()
def write(path,data):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def checked_run(command,budget,log,cap):
    seconds=min(cap,remaining_seconds(budget)-60)
    if seconds<=0:raise TimeoutError('Global diagnostic budget exhausted; no child started')
    log=Path(log);started=time.perf_counter()
    with log.with_suffix('.stdout.txt').open('w',encoding='utf-8') as out, log.with_suffix('.stderr.txt').open('w',encoding='utf-8') as err:
        env=dict(os.environ,RAYON_NUM_THREADS='8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=err,check=True,timeout=seconds,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return {'command':command,'wall_seconds':time.perf_counter()-started,'timeout_seconds':seconds,'exit_code':0}


def outputs(net,states,budget):
    import torch
    from neural_multiway.model import batch_observations
    values=[]
    for offset in range(0,len(states),64):
        if remaining_seconds(budget)<=60:raise TimeoutError('Global budget guard')
        with torch.inference_mode():values.append(net(*batch_observations(states[offset:offset+64],'cpu')).numpy())
    return np.concatenate(values)


def policy(logits,mask):
    x=np.where(mask,logits,-np.inf);x=x-x.max(1,keepdims=True)
    p=np.exp(x);return p/p.sum(1,keepdims=True)


def coverage(states,actions):
    g=np.asarray([s.global_features for s in states],dtype=float)
    street=g[:,:4].argmax(1);masks=g[:,20:33]>.5
    cards=np.asarray([s.cards for s in states]).reshape(-1,4,52)
    expected=np.array([[2,0,0,0],[2,3,0,0],[2,3,1,0],[2,3,1,1]])[street]
    return {'count':len(states),'by_street':np.bincount(street,minlength=4).tolist(),
            'by_position':np.bincount(np.rint(g[:,18]*7).astype(int),minlength=8).tolist(),
            'actions':np.bincount(actions,minlength=13).tolist(),
            'illegal_labels':int((~masks[np.arange(len(states)),actions]).sum()),
            'visible_card_count_violations':int((cards.sum(2)!=expected).any(1).sum()),
            'visible_card_collision_violations':int((cards.sum(1)>1).any(1).sum()),
            'history_length':{'median':float(np.median([len(s.history) for s in states])),
                              'max':max(len(s.history) for s in states)},
            'by_street_actions':[np.bincount(np.asarray(actions)[street==k],minlength=13).tolist() for k in range(4)]}


def score_reservoir(state,budget,rng):
    items=state['reservoir']['items'];full=coverage([s for s,a in items],[a for s,a in items])
    chosen=rng.choice(len(items),min(4096,len(items)),replace=False)
    states=[items[i][0] for i in chosen];actions=np.array([items[i][1] for i in chosen])
    from neural_multiway.model import Network
    avg=Network().eval();avg.load_state_dict(state['average'])
    q=Network().eval();q.load_state_dict(state['q'])
    logits=outputs(avg,states,budget);qv=outputs(q,states,budget)
    g=np.asarray([s.global_features for s in states]);mask=g[:,20:33]>.5;street=g[:,:4].argmax(1)
    p=policy(logits,mask);greedy=np.where(mask,qv,-np.inf).argmax(1)
    train=np.arange(len(states))%2==0;test=~train
    base=frequency_baseline(street,mask,actions,train)
    rows=[]
    for k in range(4):
        selected=(street==k)&test
        if not selected.any():continue
        ids=np.where(selected)[0];labels=actions[ids]
        rows.append({'street':k,'test_labels':len(ids),
            'average_label_logloss':float(-np.log(p[ids,labels].clip(1e-30)).mean()),
            'mask_street_frequency_logloss':float(-np.log(base[ids,labels].clip(1e-30)).mean()),
            'uniform_logloss':float(np.log(mask[ids].sum(1)).mean()),
            'average_top1_label_accuracy':float((p[ids].argmax(1)==labels).mean()),
            'current_q_matches_historical_behavior':float((greedy[ids]==labels).mean()),
            'average_mass_on_current_q_action':float(p[ids,greedy[ids]].mean()),
            'average_fold_probability':float(p[ids,0].mean()),
            'q_fold_fraction':float((greedy[ids]==0).mean())})
    return {'coverage':full,'retained':len(items),'stream_seen':state['reservoir']['seen'],
            'sampled_without_replacement':len(states),'split':'alternating random sample indices; frequency baseline fit half only; neural model may have trained on every retained item',
            'by_street':rows}


def score_replay(state,budget,rng):
    import torch
    from neural_multiway.model import Network
    from neural_multiway.training import masked_double_q_target
    items=list(state['replay']);full=coverage([t.state for t in items],[t.action for t in items])
    chosen=rng.choice(len(items),min(4096,len(items)),replace=False);ts=[items[i] for i in chosen]
    states=[t.state for t in ts];following=[t.next_state or t.state for t in ts]
    q=Network().eval();q.load_state_dict(state['q']);target=Network().eval();target.load_state_dict(state['target'])
    now=outputs(q,states,budget);nq=outputs(q,following,budget);nt=outputs(target,following,budget)
    g=np.asarray([s.global_features for s in states]);ng=np.asarray([s.global_features for s in following])
    mask=g[:,20:33]>.5;nmask=ng[:,20:33]>.5;actions=np.array([t.action for t in ts]);street=g[:,:4].argmax(1)
    rewards=np.array([t.reward for t in ts],dtype=np.float32);terminal=np.array([t.next_state is None for t in ts])
    scale=state['config']['reward_scale_bb'];safe=nmask.copy();safe[terminal,0]=True
    next_action=np.where(safe,nq,-np.inf).argmax(1)
    independent=np.where(terminal,rewards/scale,rewards/scale+nt[np.arange(len(ts)),next_action])
    direct=masked_double_q_target(torch.tensor(rewards/scale),torch.tensor(terminal),torch.tensor(nq),torch.tensor(nt),torch.tensor(nmask)).numpy()
    if not np.array_equal(independent,direct):raise AssertionError('Independent Double DQN target disagrees')
    pred=now[np.arange(len(ts)),actions]*scale;targets=independent*scale
    fold=terminal&(actions==0)
    commit=np.array([float(t.state.seats[2])*100 for t in ts])
    fold_error=np.abs(rewards[fold]+commit[fold])
    rows=[]
    for k in range(4):
        ix=street==k;term=ix&terminal
        if not ix.any():continue
        greedy=np.where(mask[ix],now[ix],-np.inf).argmax(1)
        rows.append({'street':k,'sampled':int(ix.sum()),'terminal':int(term.sum()),
            'q_fold_fraction':float((greedy==0).mean()),'q_check_call_fraction':float((greedy==1).mean()),
            'td_mae_bb':float(np.abs(pred[ix]-targets[ix]).mean()),
            'td_bias_pred_minus_target_bb':float((pred[ix]-targets[ix]).mean()),
            'terminal_mae_bb':float(np.abs(pred[term]-rewards[term]).mean()) if term.any() else None,
            'terminal_zero_predictor_mae_bb':float(np.abs(rewards[term]).mean()) if term.any() else None,
            'terminal_bias_bb':float((pred[term]-rewards[term]).mean()) if term.any() else None,
            'mean_max_q_bb':float(np.where(mask[ix],now[ix],-np.inf).max(1).mean()*scale)})
    ages=state['samples']-np.array([t.behavior_stage for t in items])
    return {'coverage':full,'sampled_without_replacement':len(ts),'nonterminal_nonzero_rewards':sum(t.next_state is not None and t.reward!=0 for t in items),
            'reward_scale_bb':scale,'reward_min_bb':min(t.reward for t in items),'reward_max_bb':max(t.reward for t in items),
            'age_transitions_p50_p95_max':np.quantile(ages,[.5,.95,1]).tolist(),
            'terminal_fold_count':int(fold.sum()),'terminal_fold_reward_plus_prior_commit_max_abs_bb':float(fold_error.max()) if fold.any() else None,
            'fold_tolerance_note':'Saved seat commits use FP16; compare with up to 0.05BB quantization tolerance',
            'independent_double_q_target_exact_match':True,'by_street':rows,
            'limits':'TD/terminal residuals are on retained behavior, with stochastic terminal rewards and changing opponents. They do not measure true Q error or causal contribution to losses.'}


def inspect(args,budget,out):
    import torch
    import psutil
    torch.set_num_threads(2)
    manifest=read(ROOT/'experiments/neural-multiway-v1/model-checkpoint-manifest.json')
    report={'diagnostic_only':True,'training_steps':0,'device':'cpu','states':[],'started_utc':datetime.now(timezone.utc).isoformat()}
    started=time.perf_counter();cpu=time.process_time()
    for row in manifest['training_states_local']:
        if remaining_seconds(budget)<=90:raise TimeoutError('Insufficient time to inspect another checkpoint')
        path=ROOT/row['path'];assert sha(path)==row['sha256']
        saved=torch.load(path,map_location='cpu',weights_only=False);state=saved['learner']
        before={k:v.clone() for k,v in state['q'].items()}
        rng=np.random.default_rng(20261123+row['seed']+row['stage'])
        entry={'seed':row['seed'],'stage':row['stage'],'sha256_before':row['sha256'],
            'cumulative_street_samples':state['street_samples'],'cumulative_position_samples':state['position_samples'],
            'reservoir':score_reservoir(state,budget,rng),'replay':score_replay(state,budget,rng)}
        assert all(torch.equal(v,state['q'][k]) for k,v in before.items())
        assert sha(path)==row['sha256']
        entry['on_disk_and_loaded_q_unchanged']=True;report['states'].append(entry)
        write(out/f"state-{row['seed']}-{row['stage']}.json",entry)
        print(json.dumps({'completed_state':row['seed'],'stage':row['stage'],'seconds':time.perf_counter()-started}),flush=True)
        del before,state,saved;gc.collect()
    info=psutil.Process().memory_info()
    report.update(wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,peak_working_set_bytes=getattr(info,'peak_wset',info.rss),finished_utc=datetime.now(timezone.utc).isoformat())
    write(out/'saved-state-inspection.json',report)


def evaluate(args,budget,out):
    protocol=read(ROOT/'experiments/nfsp-no-training-v1/protocol.json')
    records=[]
    for row in protocol['runs']:
        name=row['name'];path=out/f'{name}.json'
        if path.exists():raise FileExistsError(f'No automatic rerun: {path}')
        command=[str(ROOT/'candidate/target/release/pluribus.exe'),'zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','neural-eval','--models',','.join(protocol['models']),
                 '--phase','dev','--deals',str(protocol['deals_per_source_style']),'--max-seconds',str(protocol['per_run_seconds']),'--ablation',row['ablation'],'--output',str(path)]
        if row['head']=='q':command.append('--best-response')
        if row['ablation']=='none':command+=['--probes-output',str(out/f'{name}-probes.jsonl'),'--probe-limit','4096']
        entry=checked_run(command,budget,out/name,protocol['per_run_seconds']+5)
        result=read(path)
        entry.update(name=name,completed=result['completed'],completed_clusters=result['completed_clusters'],hero_hands_per_arm=result['hero_hands'],throughput=result['throughput'])
        records.append(entry);write(out/f'{name}-execution.json',entry)
        print(json.dumps(entry),flush=True)
        if not result['completed']:break
    write(out/'simulation-execution.json',records)


def forward(args,budget,out):
    import torch
    from neural_multiway.diagnostics import load_export
    torch.set_num_threads(2)
    source=out/'average-none-probes.jsonl'
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    # Deterministic subset balanced by available street; selected without consulting outputs.
    selected=[]
    for street in ['preflop','flop','turn','river']:
        selected.extend([r for r in rows if r['street']==street][:256])
    states=[r['observation'] for r in selected]
    from neural_multiway.model import PackedObservation
    packed=[PackedObservation.pack(s) for s in states]
    g=np.array([s['global'] for s in states]);mask=g[:,20:33]>.5
    report={'source_sha256':sha(source),'count':len(states),'by_street_count':dict(collections.Counter(r['street'] for r in selected)),
            'selection':'first at most256 observations per street in frozen saved probes; arrival order is recorded in file hash; no labels','models':[]}
    manifest=read(ROOT/'experiments/neural-multiway-v1/model-checkpoint-manifest.json')
    for model in manifest['models']:
        if model['stage']==0:continue
        document=read(ROOT/model['path']);entry={'seed':model['seed'],'stage':model['stage'],'heads':{}}
        for head in ['avg','q']:
            net=load_export(document,head)
            raw=outputs(net,packed,budget);p=policy(raw,mask);greedy=np.where(mask,raw,-np.inf).argmax(1)
            comparisons={}
            for kind in ['no_cards','no_history','suit_cycle','suit_reverse']:
                changed=[]
                renamed=permute_suits([s['cards'] for s in states],(1,2,3,0) if kind=='suit_cycle' else (3,2,1,0)) if kind.startswith('suit_') else None
                for i,s in enumerate(states):
                    value=dict(s)
                    if kind=='no_cards':value['cards']=[0.]*208
                    elif kind=='no_history':value.update(history=[],**{'global':list(s['global'])});value['global'][19]=0.
                    else:value['cards']=renamed[i].tolist()
                    changed.append(value)
                altered=outputs(net,[PackedObservation.pack(s) for s in changed],budget);ap=policy(altered,mask)
                altered_greedy=np.where(mask,altered,-np.inf).argmax(1)
                comparisons[kind]={'mean_policy_tv':float((np.abs(p-ap).sum(1)/2).mean()),'greedy_action_change_fraction':float((greedy!=altered_greedy).mean()),
                    'by_street':{street:{'count':sum(r['street']==street for r in selected),
                        'mean_policy_tv':float((np.abs(p-ap).sum(1)/2)[np.array([r['street']==street for r in selected])].mean()),
                        'greedy_action_change_fraction':float((greedy!=altered_greedy)[np.array([r['street']==street for r in selected])].mean())} for street in report['by_street_count']}}
            entry['heads'][head]={'comparisons':comparisons,'raw_fold_probability':float(p[:,0].mean()),'greedy_fold_fraction':float((greedy==0).mean())}
        report['models'].append(entry)
    report['limits']='TV of softmax(Q) is an uncalibrated numeric sensitivity only; Q policy is argmax. Zeroing inputs is out-of-support. Consistent suit renaming preserves poker rules but is not a profit measurement.'
    write(out/'forward-input-diagnostics.json',report)


def summarize(args,budget,out):
    from neural_multiway.policy_mode_report import summarize as modes
    import importlib.util
    spec=importlib.util.spec_from_file_location('paired',ROOT/'experiments/neural-multiway-v1/compare_ablations.py')
    paired=importlib.util.module_from_spec(spec);spec.loader.exec_module(paired)
    average=read(out/'average-none.json');q=read(out/'q-none.json')
    comparison=modes(average,q)
    report={'format':'nfsp-readonly-diagnostic-v1','diagnostic_only':True,'mode_comparison':comparison,'feature_attribution':{},'provenance':[]}
    for head in ['average','q']:
        normal=read(out/f'{head}-none.json')
        report['feature_attribution'][head]=[paired.compare(normal,read(out/f'{head}-{kind}.json')) for kind in ['cards-postflop','history-postflop']]
    for name in ['saved-state-inspection.json','forward-input-diagnostics.json','simulation-execution.json']+[f'{head}-{kind}.json' for head in ['average','q'] for kind in ['none','cards-postflop','history-postflop']]:
        report['provenance'].append({'path':str((out/name).relative_to(ROOT)),'sha256':sha(out/name)})
    report['script_sha256']=sha(Path(__file__))
    report['all_runs_completed']=all(read(out/f'{h}-{k}.json')['completed'] for h in ['average','q'] for k in ['none','cards-postflop','history-postflop'])
    report['no_illegal_settlement_or_neural_fallback']=all(all(read(out/f'{h}-{k}.json')[key]==0 for key in ['illegal_actions','settlement_conservation_failures','neural_teacher_fallbacks','neural_random_fallbacks']) for h in ['average','q'] for k in ['none','cards-postflop','history-postflop'])
    report['finished_computation_utc']=datetime.now(timezone.utc).isoformat()
    report['budget_wall_used_seconds']=7200-remaining_seconds(budget)
    write(out/'summary.json',report)
    print(json.dumps({k:report[k] for k in ['all_runs_completed','no_illegal_settlement_or_neural_fallback','budget_wall_used_seconds']}))


def known_fold(args,budget,out):
    """Fold has known terminal net utility: no pot claim, loss of prior commit.

    This is a value calibration reference, not an estimate of every other action.
    Only legal Fold states are scored. Commits were stored at FP16 precision.
    """
    import torch
    from neural_multiway.model import Network
    torch.set_num_threads(2)
    started=time.perf_counter();cpu=time.process_time();rows=[]
    manifest=read(ROOT/'experiments/neural-multiway-v1/model-checkpoint-manifest.json')
    for row in manifest['training_states_local']:
        if row['stage']<1000000:continue
        path=ROOT/row['path'];assert sha(path)==row['sha256']
        state=torch.load(path,map_location='cpu',weights_only=False)['learner']
        replay=list(state['replay']);rng=np.random.default_rng(92837+row['seed'])
        ts=[replay[i] for i in rng.choice(len(replay),4096,replace=False)];states=[t.state for t in ts]
        net=Network().eval();net.load_state_dict(state['q'])
        values=outputs(net,states,budget)*state['config']['reward_scale_bb']
        g=np.array([s.global_features for s in states]);mask=g[:,20:33]>.5;valid=mask[:,0]
        truth=-np.array([float(s.seats[2])*100 for s in states]);pred=values[:,0]
        current=np.where(mask,values,-np.inf).argmax(1)
        substituted=values.copy();substituted[:,0]=truth
        corrected=np.where(mask,substituted,-np.inf).argmax(1)
        def score(ix):
            return {'count':int(ix.sum()),'mae_bb':float(np.abs(pred[ix]-truth[ix]).mean()),
                    'mean_prediction_minus_truth_bb':float((pred[ix]-truth[ix]).mean()),
                    'max_abs_error_bb':float(np.abs(pred[ix]-truth[ix]).max()),
                    'predicted_fold_above_positive_one_bb':int((pred[ix]>1).sum()),
                    'argmax_changes_when_only_fold_value_substituted':int((current[ix]!=corrected[ix]).sum())}
        rows.append({'seed':row['seed'],'stage':row['stage'],'checkpoint_sha256':row['sha256'],'all_legal_fold':score(valid),
                     'by_street':{str(k):score(valid&(g[:,:4].argmax(1)==k)) for k in range(4)}})
        assert sha(path)==row['sha256'];del state,replay,ts,states,net;gc.collect()
    write(out/'known-fold-value.json',{'diagnostic_only':True,'sample_seed':'92837+training_seed','samples_per_model':4096,'reference':'net Fold value in original BB = -100 * saved relative-Hero hand_commit scalar',
         'quantization_tolerance_bb':.05,'models':rows,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu,
         'limits':'Known Fold reference only. Substitution changes are offline argmax sensitivities, not actual policy changes, true full-action rankings or proven profit gains. No simulation or training performed.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inspect','evaluate','forward','summarize','known_fold']);p.add_argument('--budget',default='experiments/nfsp-no-training-v1/resource-budget.json');p.add_argument('--output-root',default='experiments/generated/nfsp-no-training-v1')
    args=p.parse_args();budget=read(ROOT/args.budget);out=ROOT/args.output_root;out.mkdir(parents=True,exist_ok=True)
    if remaining_seconds(budget)<=60:raise TimeoutError('Diagnostic window expired')
    globals()[args.action](args,budget,out)


if __name__=='__main__':main()
