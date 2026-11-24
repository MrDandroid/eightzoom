"""Full read-only checkpoint/export scan, independent of native regret extraction."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from verification.sharingan_training.export_audit import state,snapshots
from .run import OUT,DEADLINE,save

BASE=Path('experiments/generated/sharingan-training-v1')
STAGES=(16,400,4496,8592,12688,16784,20000)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def scan(d):
    r,a=state(d/'blueprint.bin');f,fa=state(d/'final.bin');coverage,sums=snapshots(d/'snapshots.sum')
    assert np.array_equal(np.sort(r,order='key'),np.sort(f,order='key'))
    total=dict(infosets=len(r),slots=len(a),preflop_infosets=0,postflop_infosets=0,phi_positive_infosets=0,phi_mass=0,
        post_snapshot_positive_infosets=0,current_regret_substitute_infosets=0,regret_positive_slots=0,regret_negative_slots=0,
        regret_zero_slots=0,regret_update_calls=None,average_export_error_infosets=0,exported_without_record=0,entropy_sum=0.,
        positive_regret_mass=0,negative_regret_mass=0,zero_probability_actions=0)
    weights=[];allmins=[];allmax=[]
    for lo in range(0,len(r),20000):
        assert time.time()<DEADLINE
        rows=r[lo:lo+20000];n=rows['n'].astype('i8');off=rows['offset'].astype('i8');avg=rows['avg'].astype(bool)
        width=int(n.max());j=np.arange(width);mask=j[None,:]<n[:,None];ix=off[:,None]+j
        reg=np.where(mask,a[np.minimum(ix,len(a)-1)],0)
        total['preflop_infosets']+=int(avg.sum());total['postflop_infosets']+=int((~avg).sum())
        for name,cond in [('positive',reg>0),('negative',reg<0),('zero',reg==0)]:total[f'regret_{name}_slots']+=int(np.count_nonzero(cond&mask))
        total['positive_regret_mass']+=int(np.maximum(reg,0).sum(dtype='i8'));total['negative_regret_mass']+=int(np.minimum(reg,0).sum(dtype='i8'))
        allmins.append(int(reg.min()));allmax.append(int(reg.max()))
        pi=off[:,None]+n[:,None]+j
        phi=np.where(mask&avg[:,None],a[np.minimum(pi,len(a)-1)],0)
        mass=phi.sum(axis=1,dtype='i8');has_phi=avg&(mass>0)
        total['phi_positive_infosets']+=int(has_phi.sum());total['phi_mass']+=int(mass[avg].sum())
        snap=np.zeros_like(reg,dtype='f4')
        if sums is not None:
            valid=mask&(ix<len(sums))&(~avg[:,None]);snap=np.where(valid,sums[np.minimum(ix,len(sums)-1)],0).astype('f4')
        snapmass=snap.sum(axis=1,dtype='f4');has_snap=(~avg)&(snapmass>0)
        effective=np.zeros(len(rows),dtype='i8')
        for end in coverage:effective+=(off<int(end))&(~avg)
        weights.append(np.bincount(effective[~avg],minlength=len(coverage)+1))
        total['post_snapshot_positive_infosets']+=int(has_snap.sum());has_avg=has_phi|has_snap
        total['current_regret_substitute_infosets']+=int((~has_avg).sum())
        p=np.maximum(reg.astype('f4'),np.float32(0));p[has_phi]=phi[has_phi].astype('f4');p[has_snap]=snap[has_snap]
        mass=p.sum(axis=1,dtype='f4');nonzero=mass>0
        p[nonzero]/=mass[nonzero,None];p[~nonzero]=mask[~nonzero]/n[~nonzero,None]
        actual=np.where(mask,fa[np.minimum(ix,len(fa)-1)],0)
        err=np.max(np.abs(actual-p*np.float32(1000000)),axis=1)
        total['average_export_error_infosets']+=int((err>1.01).sum())
        assert total['average_export_error_infosets']==0,(d,lo,float(err.max()))
        total['zero_probability_actions']+=int(np.count_nonzero(mask&(actual==0)))
        pp=actual.astype('f8');pp/=pp.sum(axis=1)[:,None]
        total['entropy_sum']+=float(-np.sum(np.where(pp>0,pp*np.log(np.maximum(pp,1e-300)),0)))
    total['mean_export_entropy_nats']=total.pop('entropy_sum')/len(r)
    total['regret_min']=min(allmins);total['regret_max']=max(allmax)
    total['snapshot_count']=len(coverage);total['snapshot_used_slots']=list(map(int,coverage))
    total['snapshot_quantized_probability_mass']=int(sums.sum(dtype='u8'))if sums is not None else 0
    total['snapshot_mass_units']='sum of round(255*p) per stored action across snapshots; not visits or independent ESS'
    total['post_snapshot_count_population']=np.sum(weights,axis=0).astype('i8').tolist()
    total['full_identity_equal']=True;total['full_export_formula_checked_infosets']=len(r)
    total['postflop_street_population']=None
    return total

def main():
    OUT.mkdir(parents=True,exist_ok=True);results=[];inputs=[]
    for seed in (11,22,33):
        nodes=0
        for t in STAGES:
            d=BASE/f'seed-{seed}'/f'it-{t}';manifest=json.loads((d/'manifest.json').read_text())
            for p in sorted(d.iterdir()):
                if p.is_file():inputs.append(dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)))
            for item in manifest['files']:assert sha(d/item['path'])==item['sha256']
            assert sha(d/'final.bin')==manifest['export_sha256']
            stat=scan(d);nodes+=manifest['stage_nodes']
            stat.update(seed=seed,iterations=t,traversals_per_seat=t,total_traversals=t*6,cumulative_traversal_nonterminal_nodes=nodes,
                repeated_infoset_query_fraction=(nodes-stat['infosets'])/nodes,
                repeat_scope='aggregate all traverse slot calls, no full store/collision; not per-seat/street visit logs',
                preflop_update_times=list(range(10000,t,10000)),preflop_update_invocations=len(range(10000,t,10000))*6,
                average_empty_fraction=stat['current_regret_substitute_infosets']/stat['infosets'])
            results.append(stat);print(json.dumps(dict(seed=seed,t=t,n=stat['infosets'],avg_empty=stat['average_empty_fraction'])),flush=True)
    save(OUT/'input-freeze.json',dict(upstream='6a11d9b4e44e4819ed5eacb53552118ed1374f1b',baseline='b3f07c5e905ddfc9e7c7277d849e8aee622509c8',files=inputs,new_training=0,deadline_utc='2026-11-24T17:16:52Z'))
    save(OUT/'checkpoint-inventory.json',dict(checkpoints=results,all_export_formulas_pass=True,raw_training_states_logged=False,
        unavailable=['per-visit raw state','exact per-infoset/per-seat regret update counts','full population flop/turn/river identity'],
        reason='PLBP4 stores combined hash, shape and slots, no reversible action/state log or street field beyond with_avg'))

if __name__=='__main__':main()
