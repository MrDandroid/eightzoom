"""Derive the terminal pilot decision from immutable data and frozen gates."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path

from verification.compact_pilot.experiment import read,write_frozen,identity,judge,evaluation_records
from verification.compact_pilot.paired_stats import plan_power,summarize_records


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='experiments/generated/compact-blueprint-v1')
    args=parser.parse_args();root=Path(args.root);plan=read(root/'training-plan.json');t=plan['traversals']
    protocol=read('experiments/compact-blueprint-v1/protocol.json')
    primary=read(root/f'dev-mixture-{t}.json');coverage=read(root/'coverage-summary.json');alias=read(root/'alias-audit.json')
    budget=read(root/'budget.json');correctness=read(root/'probe-state-reconciliation.json')['mismatches']==0
    raw={seed:read(root/'dev'/f'seed-{seed}.json') for seed in plan['seeds']}
    for d in raw.values():
        if d['illegal_actions'] or d['settlement_conservation_failures']:correctness=False
    verdict=judge(coverage=coverage,alias_status=alias['serious_aliasing_gate']['B']['status'],
        statistics=primary,formal_complete=False,correctness=correctness)
    # All pre-specified metrics are reported even though coverage already stops promotion.
    training=[];curves=[]
    for seed in plan['seeds']:
        for arm in ('a','b'):
            cumulative_wall=0.
            for stage in (t//10,t//2,t):
                report=read(root/'main'/str(seed)/arm/f'report-{stage}.json');inspection=report['inspection']
                job=next(j for j in budget['jobs'] if j['name']==f'train-{seed}-{arm}-{stage}')
                cumulative_wall+=job['wall_seconds']
                training.append({'seed':seed,'arm':arm,'stage':stage,'report':report,'job':job})
                mixed=read(root/f'dev-mixture-{stage}.json');single=read(root/f'dev-snapshot-{stage}.json')
                cov=next(r for r in coverage['mixtures'] if (r['arm'],r['seed'],r['endpoint'])==(arm,seed,stage))
                row={'seed':seed,'arm':arm,'traversals':stage,'cumulative_process_wall_seconds':cumulative_wall,
                    'information_sets':inspection['rows'],
                    'single_snapshot_net_bb100':single['per_seed_tail_metrics'][str(seed)][arm.upper()]['mean_bb']*100,
                    'historical_mixture_net_bb100':mixed['per_seed_tail_metrics'][str(seed)][arm.upper()]['mean_bb']*100}
                for street,name in [(1,'flop'),(2,'turn'),(3,'river')]:
                    visits=inspection['visits_by_street'][street];nodes=inspection['rows_by_street'][street]
                    row[name+'_effective_coverage']=cov['fractions_by_street'][street]
                    row[name+'_repeat_row_fraction']=inspection['repeated_rows_by_street'][street]/max(1,nodes)
                    row[name+'_repeat_visit_fraction']=(visits-nodes)/max(1,visits)
                    row[name+'_mean_row_entropy_nats']=inspection['entropy_sum_by_street'][street]/max(1,nodes)
                curves.append(row)
    with (root/'training-curves.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    records=[]
    for seed,d in raw.items():records.extend(evaluation_records(d,seed,t))
    terminal_cohorts={}
    for field,labels in [('teacher_street_mask',[(1,'flop'),(2,'turn'),(3,'river')]),
                         ('teacher_live_mask',[(i,str(i)) for i in range(2,9)])]:
        terminal_cohorts[field]={}
        for bit,name in labels:
            selected=[dict(r,street=name) for r in records if r[field]&(1<<bit)]
            terminal_cohorts[field][name]=summarize_records(selected) if selected else {'status':'not_reached'}
    # Power planning is not a reason to spend resources after a deterministic stop gate.
    worst_seed=max(primary['per_seed'],key=lambda s:primary['per_seed'][s]['B-A']['sample_variance_bb100'])
    cluster_values=primary['per_seed'][worst_seed]['B-A']['cluster_means_bb100']
    ndev=primary['pooled']['B-A']['independent_clusters']
    dev_jobs=[j for j in budget['jobs'] if j['name'].startswith('dev-evaluation-')]
    measured_complete_case_cost=sum(j['wall_seconds'] for j in dev_jobs)/ndev
    conservative_cost=3*max(j['wall_seconds'] for j in dev_jobs)/ndev*2
    remaining=budget['maximum_aggregate_subprocess_wall_seconds']-budget['charged_seconds']
    power=plan_power(cluster_values,available_clusters=3*protocol['evaluation']['maximum_final_deals_per_source_style'],
        seconds_per_cluster=conservative_cost,remaining_budget_seconds=max(0,remaining-1200),calibration_label='development')
    power.update(worst_development_seed=worst_seed,measured_complete_three_seed_seconds_per_cluster=measured_complete_case_cost,
        planning_cost_includes_twofold_margin=True,formal_data_used=False)
    required=power['required_clusters_per_seed']
    deals=max(12,6*math.ceil(required/18)) if required is not None else None
    final_plan={'format':'compact-blueprint-final-plan-v1','status':'NOT_ELIGIBLE',
        'reason':'No final blind run after frozen coverage/safety failure; retain the untouched final namespace',
        'failed_gates':verdict['failed_gates'],'deals_per_cell_if_eligible':deals,'models':read(root/'training-complete.json')['policies'],
        'power':power,'final_domain':protocol['evaluation']['final_domain'],'formal_runs':0}
    write_frozen(root/'final-plan.json',final_plan)
    histogram={}
    for arm,descriptors in alias['keys'].items():
        groups={}
        for street in range(4):
            rows=[d for d in descriptors if d['key']['street']==street]
            groups[str(street)]={'keys':len(rows),'probe_queries':sum(d['probes'] for d in rows),
                'one_real_state_keys':sum(d['distinct_real_states']==1 for d in rows),
                'multiple_real_state_keys':sum(d['distinct_real_states']>1 for d in rows),
                'maximum_real_states_per_key':max((d['distinct_real_states'] for d in rows),default=0),
                'B_merges_distinct_A_keys':sum(d.get('distinct_a_keys',0)>1 for d in rows),
                'concrete_menu_variation_keys':sum(d['concrete_amount_variation'] for d in rows)}
        histogram[arm]=groups
    weights={}
    for seed,d in raw.items():
        weights[str(seed)]=[]
        for model in d['inputs']['checkpoints']:
            if model['mixture_members']:
                weights[str(seed)].append({'name':model['arm'],'members':model['mixture_members'],
                    'actual_counts':d['policies'][model['arm']]['decision']['snapshot_selection_counts']})
    main_jobs=[j for j in budget['jobs'] if j['name'].startswith('train-')]
    counts={}
    for arm in ('a','b'):
        final=[r['report']['inspection'] for r in training if r['arm']==arm and r['stage']==t]
        counts[arm]={'committed_traversals':sum(i['completed'] for i in final),
            'root_deal_draws':sum(i['completed'] for i in final),
            'completed_terminal_trajectories':sum(i['counters']['terminal_visits'] for i in final),
            'decision_nodes':sum(i['counters']['external_decisions'] for i in final),
            'regret_update_visits':sum(i['counters']['regret_visits'] for i in final),
            'cfr_realization_average_updates':0}
    artifacts=[identity(p) for p in (root/'main').rglob('*.bin')]
    manifest={'format':'compact-blueprint-model-manifest-v1','models_and_states':artifacts,
        'all_model_hashes_match_training_freeze':all(identity(m['path'])['sha256']==m['sha256'] for m in read(root/'training-complete.json')['policies']),
        'large_binary_checkpoints_are_local_not_committed_to_git':True}
    write_frozen(root/'model-manifest.json',manifest)
    result={'format':'compact-abstraction-blueprint-pilot-result-v1','created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'decision':verdict,'primary_scope':'Development-only independent deals; formal blind evaluation not started due frozen stops',
        'protocol':identity('experiments/compact-blueprint-v1/protocol.json'),'training_plan':identity(root/'training-plan.json'),
        'traversals_per_arm_seed':t,'paired_seeds':plan['seeds'],'main_training_counts':counts,
        'training_process_wall_seconds':sum(j['wall_seconds'] for j in main_jobs),
        'maximum_training_tree_rss_sampled_bytes':max(j['peak_tree_rss_bytes_sampled'] for j in main_jobs),
        'coverage':coverage,'primary_development_returns':primary,'terminal_cohorts':terminal_cohorts,
        'collision_histogram':histogram,'conditional_aliasing':alias['serious_aliasing_gate'],
        'reference_support':alias['probe_coverage'],'alias_caps_and_omissions':alias['coverage'],
        'snapshot_mixture_verification':weights,'public_state_reconciliation':read(root/'probe-state-reconciliation.json'),
        'formal_plan':final_plan,'training_curves_csv':'training-curves.csv','models_manifest':'model-manifest.json',
        'resource_ledger':'resource-ledger.json','human_strength_evidence':False,'Teacher_replacement':False}
    write_frozen(root/'result.json',result)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure,axes=plt.subplots(1,3,figsize=(15,4.3))
        for seed in plan['seeds']:
            for arm,color in [('a','#31688e'),('b','#db6b32')]:
                selected=[r for r in curves if r['seed']==seed and r['arm']==arm]
                axes[0].plot([r['traversals'] for r in selected],[r['historical_mixture_net_bb100'] for r in selected],
                    marker='o',color=color,alpha=.65,label=f'{arm.upper()} seed{seed}')
        axes[0].axhline(primary['tail_metrics']['fold']['mean_bb']*100,color='#555555',linestyle='--',label='Fold/free-check')
        axes[0].axhline(primary['tail_metrics']['Teacher']['mean_bb']*100,color='#228b55',linestyle=':',label='Teacher')
        axes[0].set(xlabel='Cumulative traversals',ylabel='Net BB/100',title='Historical mixtures: development returns')
        axes[0].legend(fontsize=6,ncol=2)
        for seed,color in zip(plan['seeds'],['#31688e','#db6b32','#6d4593']):
            stages=[t//10,t//2,t];metrics=[read(root/f'dev-mixture-{stage}.json')['per_seed'][str(seed)]['B-A'] for stage in stages]
            y=[m['estimate_bb100'] for m in metrics]
            error=[[v-m['ci95_bb100'][0] for v,m in zip(y,metrics)],[m['ci95_bb100'][1]-v for v,m in zip(y,metrics)]]
            axes[1].errorbar(stages,y,yerr=error,marker='o',color=color,label=str(seed),capsize=3)
        axes[1].axhline(0,color='#777777',linewidth=.8);axes[1].axhline(25,color='#228b55',linestyle='--')
        axes[1].set(xlabel='Cumulative traversals',ylabel='Paired B-A BB/100',title='Seed intervals: Bonferroni family3')
        axes[1].legend(fontsize=7)
        for street,label,color in [(1,'Flop','#31688e'),(2,'Turn','#db6b32'),(3,'River','#6d4593')]:
            values=[r['fractions_by_street'][street]*100 for r in coverage['final'] if r['arm']=='b']
            axes[2].bar(label,sum(values)/len(values),color=color)
            axes[2].text(street-1,max(values)+1,f'{min(values):.3f}-{max(values):.3f}%',ha='center',fontsize=8)
        axes[2].axhline(80,color='#bb3333',linestyle='--',label='Required80%')
        axes[2].set(ylim=(0,100),ylabel='Effective query coverage (%)',title='Common frozen probes: final B mixtures')
        axes[2].legend(fontsize=8)
        for ax in axes:ax.grid(axis='y',alpha=.15)
        figure.suptitle('Compact Blueprint Pilot V1 | synthetic development evidence | final blind test not run',fontsize=10)
        figure.tight_layout();figure.savefig(root/'learning-curves.png',dpi=160);plt.close(figure)
    except ImportError:
        print('Matplotlib unavailable; exact learning curves retained asCSV')
    print(json.dumps({'decision':verdict,'required_clusters_if_eligible':required,'hypothetical_formal_deals_per_cell':deals,
                     'result':str(root/'result.json')},ensure_ascii=False))


if __name__=='__main__':main()
