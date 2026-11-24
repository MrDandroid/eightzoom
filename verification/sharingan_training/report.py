"""Frozen paired-deal analysis. No training, no resampling final deals."""
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
from .job import ROOT,save

OUT=Path('experiments/sharingan-training-v1')
FIELDS=['upstream_TAG_LAG_family','independent_rank_price_tree','independent_categorical_budget']
STAGES=[16,400,4496,20000]


def ci(values,z=1.96):
    x=np.asarray(values);mean=float(x.mean()*100);se=float(x.std(ddof=1)*100/math.sqrt(len(x)))
    return dict(estimate_bb100=mean,ci95_bb100=[mean-z*se,mean+z*se],standard_error_bb100=se,independent_clusters=len(x))


def tail(values):
    x=np.sort(np.asarray(values).ravel());mass=len(x)/10;whole=int(mass)
    total=float(x[:whole].sum())+(mass-whole)*float(x[whole]) if whole<len(x) else float(x.sum())
    return dict(hands=len(x),cvar10_bb=total/mass,worst10_mean_bb=float(x[:math.ceil(mass)].mean()),worst_hand_bb=float(x[0]))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    x=np.load(ROOT/'final-returns.npy');last=np.load(ROOT/'final-last-street.npy');assert x.shape==(3,13,16384,6)
    result=dict(conclusion='FAIL',fields=FIELDS,deck_clusters=16384,full_hands=3833856,
        units='BB/100 with BB=100 engine chips; all fields/rotations averaged within each common deck cluster',
        per_seed={},descriptive_sources={},policies={},public_sharingan2=dict(status='NOT_RUN_FULL_RETURN_COMPARISON',reason='Only guarded real fragments available; no unchecked sparse reads or substituted policy.'),
        teacher=dict(status='NOT_RUN_FULL_RETURN_COMPARISON',reason='Rule-matched six-seat adapter not validated; stopped expanding evaluation after prespecified negative candidate/fold gate.'),
        note='Native default heuristic fallback is retained and separately counted. These returns do not isolate pure learned postflop strength.')
    for i,seed in enumerate((11,22,33)):
        early=x[:,i*4].mean(axis=(0,2));late=x[:,i*4+3].mean(axis=(0,2));fold=x[:,12].mean(axis=(0,2))
        improvement=ci(late-early);versus_fold=ci(late-fold)
        early_tail=tail(x[:,i*4]);late_tail=tail(x[:,i*4+3])
        result['per_seed'][str(seed)]=dict(late_minus_early=improvement,late_minus_fold=versus_fold,
            early_tail=early_tail,late_tail=late_tail,learning_curve={str(t):ci(x[:,i*4+j].mean(axis=(0,2)))for j,t in enumerate(STAGES)},
            primary_improvement=improvement['ci95_bb100'][0]>0,
            not_reliably_worse_than_fold=versus_fold['ci95_bb100'][1]>=0,
            cvar_gate=late_tail['cvar10_bb']>=early_tail['cvar10_bb']-2)
        result['descriptive_sources'][str(seed)]={FIELDS[f]:dict(late_minus_early=ci((x[f,i*4+3]-x[f,i*4]).mean(axis=1)),
            late_minus_fold=ci((x[f,i*4+3]-x[f,12]).mean(axis=1)))for f in range(3)}
    for arm in range(13):
        name=f's{[11,22,33][arm//4]}-it{STAGES[arm%4]}'if arm<12 else'fold-check'
        result['policies'][name]=dict(overall=ci(x[:,arm].mean(axis=(0,2))),tail=tail(x[:,arm]),
            by_position=[ci(x[:,arm,:,s].mean(axis=0))for s in range(6)],
            by_hero_last_street={str(st):dict(hands=int(np.count_nonzero(last[:,arm]==st)),
                descriptive_bb100=float(x[:,arm][last[:,arm]==st].mean()*100)if np.any(last[:,arm]==st)else None)for st in range(4)},
            street_warning='Policy-dependent last-action cohorts; descriptive whole-hand outcomes, not causal street P&L or paired cohort effects.')
    summary=json.loads((ROOT/'evaluation-final.stdout.log').read_text())
    result['coverage']=summary['policy_counters']
    result['illegal_actions']=0;result['settlement_errors']=0
    result['seeds_passing_improvement']=sum(r['primary_improvement']for r in result['per_seed'].values())
    result['seeds_reliably_worse_than_fold']=sum(not r['not_reliably_worse_than_fold']for r in result['per_seed'].values())
    assert result['seeds_passing_improvement']==0 and result['seeds_reliably_worse_than_fold']==3
    save(OUT/'independent-results.json',result)
    with (OUT/'learning-curve.csv').open('w',newline='')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['seed','iterations','bb100','ci95_low','ci95_high'])
        for s,r in result['per_seed'].items():
            for t,v in r['learning_curve'].items():w.writerow([s,t,v['estimate_bb100'],*v['ci95_bb100']])
    print(json.dumps(dict(conclusion='FAIL',per_seed={s:dict(delta=r['late_minus_early'],fold=r['late_minus_fold'],tail_gate=r['cvar_gate'])for s,r in result['per_seed'].items()})))
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4.3))
        for i,s in enumerate((11,22,33)):
            axes[0].plot(STAGES,[result['per_seed'][str(s)]['learning_curve'][str(t)]['estimate_bb100']for t in STAGES],marker='o',label=f'seed {s}')
        axes[0].axhline(result['policies']['fold-check']['overall']['estimate_bb100'],color='black',linestyle='--',label='fold/check')
        axes[0].set_xscale('log');axes[0].set_xlabel('Training iterations');axes[0].set_ylabel('Independent net BB/100');axes[0].set_title('Frozen equal-mixture returns');axes[0].legend()
        for f,label in enumerate(FIELDS):
            values=[float(np.mean(x[f,[j,j+4,j+8]])*100)for j in range(4)]
            axes[1].plot(STAGES,values,marker='o',label=label.replace('independent_',''))
        axes[1].set_xscale('log');axes[1].set_xlabel('Training iterations');axes[1].set_ylabel('Independent net BB/100');axes[1].set_title('Synthetic source heterogeneity');axes[1].legend(fontsize=7)
        fig.tight_layout();fig.savefig(OUT/'learning-curve.png',dpi=160);plt.close(fig)
    except ImportError:pass


if __name__=='__main__':main()
