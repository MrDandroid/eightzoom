"""Independent raw-outcome/permutation audit; no model loading or simulation."""
import itertools,json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'E:/eightzoom/worktrees/universal-zoom8')
from verification.zoom8_selfplay.readiness_calibration import write_new,sha
import os
root=Path(os.environ.get("ZOOM8_AUDIT_ROOT",str(Path(__file__).resolve().parent)))
old=root.parent/'zoom8-growth1m-v1-r3';n=8192
fields=['rank_price_tree','categorical_spend_budget','synthetic_stochastic_lag'];seeds=[11,22,33]
a=json.loads((root/'factorial-analysis.json').read_bytes())
values=np.zeros((8,3,3,n,8),np.int64);rakes={};data_hashes={};actions={}
for s,seed in enumerate(seeds):
    seen=set();summaries={}
    with (root/f'seed-{seed}.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['type']=='cluster':
                arm,field,c=r['arm_mask'],fields.index(r['field']),r['cluster'];key=(arm,field,c)
                assert key not in seen and 0<=c<n;seen.add(key);values[arm,s,field,c]=r['returns_ticks']
                if arm in (0,7):rakes[(seed,arm,field,c)]=r['rake_ticks']
            elif r['type']=='summary':summaries[r['arm_mask']]=r
    assert len(seen)==24*n and len(summaries)==8
    for arm,stage in ((0,500000),(7,1000000)):
        with (old/f'final-{seed}-{stage}.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if r['type']=='cluster':
                    field,c=fields.index(r['field']),r['cluster']
                    assert np.array_equal(values[arm,s,field,c],r['returns_ticks'])
                    assert rakes[(seed,arm,field,c)]==r['rake_ticks']
    actions[seed]=summaries;data_hashes[str(root/f'seed-{seed}.jsonl')]=sha(root/f'seed-{seed}.jsonl')
effects=np.zeros((3,3,3,n,8))
for order in itertools.permutations(range(3)):
    mask=0
    for bit in order:
        nxt=mask|(1<<bit);effects[bit]+=(values[nxt]-values[mask])/6;mask=nxt

def ci(x):
    clusters=x.astype(float).mean(axis=(0,1,3))/200*100
    mean=float(clusters.mean())
    se=float(np.sqrt(np.sum((clusters-mean)**2)/(len(clusters)-1)/len(clusters)))
    return dict(net_bb100=mean,ci95=[mean-1.96*se,mean+1.96*se])

checked={}
for i,name in enumerate(a['shapley']):
    record=dict(overall=ci(effects[i]),by_source={field:ci(effects[i,:,j:j+1]) for j,field in enumerate(fields)})
    for key,v in [('overall',record['overall']),*record['by_source'].items()]:
        expected=a['shapley'][name]['overall'] if key=='overall' else a['shapley'][name]['by_source'][key]
        assert abs(v['net_bb100']-expected['net_bb100'])<1e-9
        assert max(abs(x-y) for x,y in zip(v['ci95'],expected['ci95']))<1e-9
    checked[name]=record
assert np.allclose(effects.sum(axis=0),values[7]-values[0],rtol=0,atol=1e-8)
profiles={}
for arm in (0,1,6,7):
    counts=np.array([actions[s][arm]['action_counts'][1][0] for s in seeds]).sum(axis=0)
    profiles[str(arm)]=dict(category_preflop_action_counts=counts.tolist(),actions_per100hands=(counts/(3*n*8)*100).tolist())
result=dict(passed=True,method='independent raw JSON reader plus all6factor permutations and explicit paired cluster normalCI with frozen rounded critical1.96',
    every_pure_endpoint_payoff_and_rake_identical=True,shapley=checked,complete_diagnostic_hands=3*8*24*n,input_sha256=data_hashes,
    action_profile=profiles,action_order=['fold','check_call','raise'],scope='historical diagnostic data only; not fresh acceptance or a strategy repair')
out=root/'independent-attribution-audit.json'
if out.exists():assert json.loads(out.read_bytes())==result
else:write_new(out,result)
print(json.dumps(dict(passed=True,category_contributions={k:v['by_source'][fields[1]] for k,v in checked.items()},category_actions=profiles),indent=2))
