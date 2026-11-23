"""Bounded, resumable commands for this one pilot; never starts a successor."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys

from verification.compact_pilot.budget import run_job
from verification.compact_pilot.experiment import read, write_frozen, identity

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='experiments/generated/compact-blueprint-v1')
    p.add_argument('--binary')
    p.add_argument('phase',choices=['probes','pilot','train','coverage','dev','final'])
    args=p.parse_args()
    target=Path(args.root).resolve();ledger=target/'budget.json'
    protocol=read(ROOT/'experiments/compact-blueprint-v1/protocol.json')
    binary=Path(args.binary).resolve() if args.binary else target/'build/release/pluribus.exe'
    def run(name,command,cap):
        # Read-only size check, with all experiment files preserved on failure.
        size=sum(f.stat().st_size for f in target.rglob('*') if f.is_file())
        if size>10*1024**3:raise RuntimeError('Frozen10GiB artifact cap reached; no automatic cleanup')
        result=run_job(ledger,name,[str(s) for s in command],max_seconds=cap,cwd=ROOT)
        if result['exit_code'] or result['stop_reason']:
            raise RuntimeError(f"{name} failed; inspect immutable budget/log evidence")
        return result
    def analyze(name,operation,extra,cap=600):
        return run(name,[sys.executable,'-m','verification.compact_pilot.experiment',operation,*extra],cap)
    if args.phase=='probes':
        write_frozen(target/'predata-identity.json',{'protocol':identity(ROOT/'experiments/compact-blueprint-v1/protocol.json'),
            'binary':identity(binary),'old_production_binary':identity(ROOT/'candidate/target/release/pluribus.exe')})
        run('recall-audit',[binary,'zoom8-compact','recall','--output',target/'recall-audit.json'],60)
        from verification.action_oracle.state_ref import State
        witnesses=[]
        for index,row in enumerate(read(target/'recall-audit.json')['witnesses']):
            request=row['evaluation_only'];state=State(request['deck'],request['button'],request['stacks'])
            for action in request['actions']:state.apply(action)
            witnesses.append(dict(row,id=f'constructed-recall-{index}',cluster_id=f'constructed-{index}',
                natural_cluster=False,menu=state.menu(),context={'street':state.street},weight=1.))
        write_frozen(target/'recall-probes.json',{'probes':witnesses,'constructed_only':True,
            'menu_source':'independent integer replay, not a Teacher estimate'})
        run('common-probes',[binary,'zoom8-compact','probes','--hands',protocol['probes']['hands'],
            '--seed',protocol['probes']['seed'],'--output',target/'common-probes.json'],120)
        write_frozen(target/'probe-freeze.json',{'common_probes':identity(target/'common-probes.json'),
            'recall':identity(target/'recall-audit.json'),'input_protocol':identity(ROOT/'experiments/compact-blueprint-v1/protocol.json')})
        analyze('probe-description','describe-probes',['--input',str(target/'common-probes.json'),'--output',str(target/'probe-description.json')],120)
        analyze('independent-alias-audit','alias',['--input',str(target/'common-probes.json'),'--output',str(target/'alias-audit.json'),'--max-seconds','550'],600)
        analyze('independent-constructed-recall','alias',['--input',str(target/'recall-probes.json'),'--output',str(target/'independent-recall.json'),'--structural-only'],120)
        return
    if args.phase=='pilot':
        alias=read(target/'alias-audit.json')
        if alias['serious_aliasing_gate']['B']['status']=='SERIOUS_CONDITIONAL_ALIASING':
            raise RuntimeError('Frozen serious-aliasing stop triggered; do not start training')
        measured=[]
        n=protocol['training']['throughput_traversals_per_arm']
        for arm in ('a','b'):
            directory=target/'pilot'/arm;directory.mkdir(parents=True,exist_ok=True)
            result=run('pilot-'+arm,[binary,'zoom8-compact','train','--arm',arm,'--seed',99117,
                '--traversals',n,'--max-seconds',540,'--max-nodes',2000000,
                '--checkpoint',directory/'state.bin','--policy',directory/'policy.bin','--report',directory/'report.json'],600)
            report=read(directory/'report.json')
            if report['completed']!=n or report['stop'] is not None:raise RuntimeError('Pilot did not complete identical requested traversals')
            measured.append({'arm':arm,'job':result,'report':report,
                'checkpoint_bytes':(directory/'state.bin').stat().st_size,'policy_bytes':(directory/'policy.bin').stat().st_size})
        budget=read(ledger);remaining=budget['maximum_aggregate_subprocess_wall_seconds']-budget['charged_seconds']
        rate=max(m['job']['wall_seconds']/n for m in measured)
        disk_rate=max((m['checkpoint_bytes']+m['policy_bytes'])/n for m in measured)
        row_rate=max(m['report']['inspection']['rows']/n for m in measured)
        candidates=[]
        for t in protocol['training']['traversal_candidates']:
            train_seconds=6*t*rate*3
            disk=6*1.6*t*disk_rate+2*1024**3
            peak=128*1024**2+t*disk_rate*3
            fits=train_seconds<min(6*3600,max(0,remaining-3600)) and disk<10*1024**3 and peak<budget['rss_limit_bytes']*.75
            candidates.append({'traversals':t,'training_seconds_upper_planning_estimate':train_seconds,
                'artifact_bytes_planning_estimate':disk,'peak_rss_planning_estimate':peak,'fits':fits})
        feasible=[c for c in candidates if c['fits']]
        plan={'format':'compact-blueprint-training-freeze-v1','protocol':identity(ROOT/'experiments/compact-blueprint-v1/protocol.json'),
            'binary':identity(binary),'pilot':measured,'candidates':candidates,
            'status':'FROZEN' if feasible else 'INCONCLUSIVE','traversals':feasible[-1]['traversals'] if feasible else None,
            'estimated_seconds_per_traversal':rate,'seeds':protocol['training']['paired_seeds'],
            'estimates_are_not_measurements_of_large_run':True,'max_nodes':None}
        if feasible:plan['max_nodes']=max(100000,min(10000000,math.ceil(row_rate*plan['traversals']*2)))
        write_frozen(target/'training-plan.json',plan)
        return
    plan=read(target/'training-plan.json');t=plan['traversals']
    if not t:raise RuntimeError('No feasible frozen training plan')
    def policies(seed):
        return [target/'main'/str(seed)/arm/f'policy-{stage}.bin' for arm in ('a','b') for stage in (t//10,t//2,t)]
    if args.phase=='train':
        if identity(binary)['sha256']!=plan['binary']['sha256']:raise RuntimeError('Frozen training executable changed')
        for seed_index,seed in enumerate(plan['seeds']):
            for stage_index,stage in enumerate((t//10,t//2,t)):
                previous=(0,t//10,t//2)[stage_index]
                cap=max(90,math.ceil((stage-previous)*plan['estimated_seconds_per_traversal']*4+30))
                for arm in (('a','b') if seed_index%2==0 else ('b','a')):
                    directory=target/'main'/str(seed)/arm;directory.mkdir(parents=True,exist_ok=True)
                    cmd=[binary,'zoom8-compact','train','--arm',arm,'--seed',seed,'--traversals',stage-previous,
                         '--max-seconds',max(1,cap-15),'--max-nodes',plan['max_nodes'],
                         '--checkpoint',directory/f'state-{stage}.bin','--policy',directory/f'policy-{stage}.bin',
                         '--report',directory/f'report-{stage}.json']
                    if previous:cmd+=['--resume',directory/f'state-{previous}.bin']
                    run(f'train-{seed}-{arm}-{stage}',cmd,cap)
                    report=read(directory/f'report-{stage}.json')
                    if report['total_completed']!=stage or report['stop'] is not None:
                        raise RuntimeError('Paired work budget incomplete; preserve outputs and stop, do not enlarge B')
        write_frozen(target/'training-complete.json',{'plan':identity(target/'training-plan.json'),
            'policies':[identity(path) for seed in plan['seeds'] for path in policies(seed)]})
    elif args.phase=='coverage':
        model_paths=[str(path) for seed in plan['seeds'] for path in policies(seed)]
        run('common-coverage-query',[binary,'zoom8-compact','coverage','--models',','.join(model_paths),
            '--probes',target/'common-probes.json','--output',target/'coverage-raw.json'],600)
        analyze('common-coverage-summary','coverage',['--input',str(target/'coverage-raw.json'),'--output',str(target/'coverage-summary.json')],120)
    else:
        if args.phase=='final':
            final=read(target/'final-plan.json')
            if final['status']!='FROZEN':raise RuntimeError('Formal power/eligibility not frozen')
            deals=final['deals_per_cell']
            if not read(target/'coverage-summary.json')['B_all_three_seeds_three_streets_pass']:
                raise RuntimeError('Coverage stop: formal evaluation not authorized by protocol')
        else:deals=protocol['evaluation']['development_deals_per_source_style']
        phase=args.phase;directory=target/phase;directory.mkdir(exist_ok=True)
        for seed in plan['seeds']:
            cap=1200 if phase=='dev' else 3600
            command=[binary,'zoom8-fit','--anchor',ROOT/'zoom8-mix-trained.nrm','fast',
                'compact-eval','--models',','.join(map(str,policies(seed))),'--include-mixtures','--phase',phase,
                '--deals',deals,'--max-seconds',cap-30,'--output',directory/f'seed-{seed}.json']
            if phase=='final':command+=['--final-plan',target/'final-plan.json']
            run(f'{phase}-evaluation-{seed}',command,cap)


if __name__=='__main__':main()
