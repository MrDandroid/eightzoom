"""Finite, frozen three-seed continuation; no changes to learning mathematics.

python -X utf8 -m verification.zoom8_selfplay.learning_campaign start
python -X utf8 -m verification.zoom8_selfplay.learning_campaign run OUTPUT_ROOT
"""
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

from . import live_training as live
from .jobs import ProcessTree
from .readiness_calibration import sha,write_new
from .score import FIELDS,interval,tails
from .finalize_growth import load_arm
from .growth50k import collect
from .growth500k import contrast
from .growth300k import projected_seconds

SEEDS=(11,22,33)
STAGES=(1000000,1200000,1400000)
DEV_N=128


def admission(sd_bb100, projected_seconds_for_minimum, remaining, controls_seconds=180):
    if not all(math.isfinite(v) and v>=0 for v in (sd_bb100,projected_seconds_for_minimum,remaining,controls_seconds)):
        raise ValueError('Invalid power/cost inputs')
    need=math.ceil(((1.95996398454+.84162123357)*sd_bb100/25)**2)
    n=max(8192,math.ceil(need/1024)*1024)
    # Conservative scaling also charges model load/hash time again rather than
    # extrapolating a tiny warm-cache loop as the entire runtime.
    cost=(projected_seconds_for_minimum+controls_seconds)*(n/8192)
    return dict(required_clusters_for80pct_zero_test_true25=need,clusters=n,
                projected_seconds=cost,remaining_seconds=remaining,
                admitted=n<=65536 and cost+180<remaining,
                method='95% paired deal-cluster normal CI, fixed three seeds; not 80% PASS probability at true25')


def validate_evaluation(m,p,digest,seed,stage,n,deck):
    if (m.get('seed')!=seed or m.get('completed_boundary')!=stage
            or p.get('consumed_sha256',{}).get(p.get('arm'))!=digest
            or p.get('deck_seed')!=deck or p.get('clusters_per_field')!=n
            or p.get('game')!=m.get('game') or p.get('sizing')!=m.get('sizing')
            or p.get('live_checkpoint_engineering_mode') is not True):
        raise ValueError('Evaluation did not consume frozen model/rules/deck')


def score(early,late,fold):
    return contrast(early,late,fold,25,'delta_1p4m_minus1m')


def stop_requested(root):
    if (root/'STOP').exists():return True
    state=live.read(root/'status.json')
    return bool(state.get('live_root') and (Path(state['live_root'])/'STOP').exists())


def guarded(root,name,command,budget,deadline):
    folder=root/'jobs';folder.mkdir(exist_ok=True)
    started=time.time();peak=cpu=0;proc=tree=None
    with (folder/f'{name}.stdout').open('xb') as out,(folder/f'{name}.stderr').open('xb') as err, \
            (folder/f'{name}.resources.jsonl').open('x',encoding='utf-8') as log:
        try:
            if stop_requested(root):raise RuntimeError('user_stop')
            proc=subprocess.Popen(list(map(str,command)),cwd=live.REPO,stdout=out,stderr=err,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            tree=ProcessTree(proc)
            while True:
                sample=tree.sample();memory=psutil.virtual_memory();free=shutil.disk_usage(root).free
                charge=sample['rss']+psutil.Process().memory_info().rss+128*live.MIB
                peak=max(peak,charge);cpu=sample['cpu_seconds']
                log.write(json.dumps(dict(epoch=time.time(),charge=charge,available=memory.available,
                                          free=free,**sample))+'\n');log.flush()
                reason=live.resource_stop(charge,memory.available,free,rss_limit=budget)
                if reason or time.time()>=deadline or stop_requested(root):
                    raise RuntimeError(reason or ('campaign_deadline' if time.time()>=deadline else 'user_stop'))
                if proc.poll() is not None:break
                time.sleep(2)
            if proc.returncode:raise RuntimeError(f'{name}: exit {proc.returncode}; see stderr')
        finally:
            if proc is not None and proc.poll() is None:
                tree.stop();proc.wait(timeout=10)
            live.atomic(folder/f'{name}.run.json',dict(command=list(map(str,command)),wall_seconds=time.time()-started,
                    peak_charge_bytes=peak,sampled_cpu_seconds=cpu,exit_code=proc.returncode if proc else None))
    return live.read(folder/f'{name}.run.json')


def recovery_state(old):
    old=Path(old).resolve()
    if (old/'recovery-successor.json').exists():
        raise ValueError('Recovery already has a successor; resume the latest successor instead')
    if (old/'final-freeze.json').exists() or any(old.glob('final-*.jsonl')):
        raise ValueError('Cannot restart or replace an already frozen blind assessment')
    previous=live.read(old/'protocol.json');models=dict(previous.get('reused_models',{}))
    expected=live.read(live.REPO/'configs/zoom8-selfplay-current.json')
    def include(path):
        path=Path(path).resolve()
        if not path.is_relative_to(live.OUTPUTS.resolve()):raise ValueError('Checkpoint outside canonical outputs')
        m=live.read(path);seed=m.get('seed');boundary=m.get('completed_boundary')
        if seed not in SEEDS or type(boundary) is not int or not STAGES[0]<=boundary<=STAGES[-1]:
            raise ValueError('Unexpected recovery checkpoint')
        live.validate_source(m,seed,expected)
        models[f'{seed}-{boundary}']=dict(path=str(path),sha256=sha(path))
    for item in list(models.values()):
        if sha(Path(item['path']))!=item['sha256']:raise ValueError('Previously reused checkpoint changed')
        include(item['path'])
    for seed in SEEDS:
        baseline=old/f'baseline-{seed}/manifest.json'
        if baseline.exists():include(baseline)
    for row in live.read(old/'status.json').get('training',[]):
        include(Path(row['root'])/'model'/f"manifest-{row['saved']}.json")
    return previous,models


def freeze(resume_from=None,build=None,validation=None):
    if live.active_run():raise RuntimeError('Existing training is active')
    previous,reused=recovery_state(resume_from) if resume_from else (None,{})
    if previous:
        if not validation:raise ValueError('Exact acceleration validation is required')
        proof=live.read(Path(validation)/'pipeline-result.json')
        if (proof.get('status')!='passed' or not proof.get('all_raw_average_sums_identical')
                or not proof.get('all_snapshot_metadata_identical')):
            raise ValueError('Full pipeline equivalence not established')
        if live.read(Path(validation)/'snapshots/result.json').get('status')!='passed':
            raise ValueError('Capture benchmark failed')
        binding=live.read(Path(validation)/'binary-binding.json')
        if (sha(Path(validation)/'pipeline-result.json')!=binding.get('pipeline_proof_sha256')
                or sha(Path(validation)/'snapshots/result.json')!=binding.get('benchmark_proof_sha256')):
            raise ValueError('Acceleration proof does not match binary binding')
        candidate=Path(build)/'train_growth.exe' if build else live.EXE
        if sha(candidate)!=binding.get('new_executable_sha256'):
            raise ValueError('Resume binary differs from verified acceleration binary')
        old_digest=previous.get('files_sha256',{}).get(str(Path(resume_from).resolve()/'release/train_growth.exe'))
        reference_ok=bool(old_digest) and binding.get('old_executable_sha256')==old_digest
        # An interrupted successor may reuse its exact same already-proved
        # optimized binary/proof, without rerunning or relaxing the experiment.
        prior=previous.get('binary_binding')
        if not reference_ok and prior and old_digest==binding.get('new_executable_sha256'):
            reference_ok=(sha(Path(prior['path']))==prior['sha256'] and live.read(prior['path'])==binding)
        if not reference_ok:raise ValueError('Acceleration reference is not the frozen previous trainer')
    root=live.OUTPUTS/f'zoom8-live-training-campaign-{time.time_ns()}';root.mkdir()
    release=root/'release';release.mkdir()
    build=Path(build) if build else live.EXE.parent
    for name in ('train_growth','evaluate_growth','history_audit','evaluate'):
        shutil.copy2(build/f'{name}.exe',release/f'{name}.exe')
    sources={}
    for seed in SEEDS:
        source=live.SOURCE/f'seed-{seed}/manifest-1000000.json'
        m=live.read(source);live.validate_source(m,seed,live.read(live.REPO/'configs/zoom8-selfplay-current.json'))
        if m['completed_boundary']!=1000000:raise ValueError('Common frozen 1M baseline required')
        sources[str(seed)]=dict(path=str(source),sha256=sha(source),
                               config_sha256=sha(source.parent/'config.json'))
    for item in reused.values():
        m=live.read(item['path']);original=live.read(sources[str(m['seed'])]['path'])
        if any(m[k]!=original[k] for k in ('profile','game','sizing','bucket_sha256','native_config_sha256')):
            raise ValueError('Recovery changed original learning profile')
        if m['snapshots'][:len(original['snapshots'])]!=original['snapshots']:
            raise ValueError('Recovery changed original snapshot lineage')
        if any(m['raw_proofs'].get(k)!=v for k,v in original['raw_proofs'].items()):
            raise ValueError('Recovery changed original raw lineage')
    files=[*release.iterdir(),live.REPO/'configs/zoom8-selfplay-current.json']
    files+=list((live.REPO/'verification/zoom8_selfplay').glob('*.py'))
    for folder in ('learning/zoom8_average_v2/src','learning/zoom8_mccfr/src'):
        files+=list((live.REPO/folder).rglob('*.rs'))
    files+=list((live.REPO/'experiments/generated/sharingan-runtime-v1/upstream').rglob('*.rs'))
    for folder in ('learning/zoom8_average_v2','learning/zoom8_mccfr'):
        files+=[live.REPO/folder/'Cargo.toml',live.REPO/folder/'Cargo.lock']
    started=time.time();budget=live.resolve_memory_limit(0)
    protocol=dict(format='zoom8-three-seed-learning-campaign-v1',created=started,deadline=started+12*3600,
          training_deadline=started+6*3600,seeds=SEEDS,stages=STAGES,workers=live.resolve_workers(0),
          requested_memory_gib=0,rss_limit_bytes=budget,available_floor_bytes=4*live.GIB,disk_floor_bytes=80*live.GIB,
          development_clusters=DEV_N,development_deck=secrets.randbits(63),final_deck=secrets.randbits(63),
          fields=FIELDS,hero_rotations=8,sources=sources,
          files_sha256={str(p):sha(p) for p in files},
          gates=dict(practical_bb100=25,paired_ci_lower_above_zero=True,positive_seeds=2,
                     adverse_source='no paired95% upper below zero',fold='not reliably below fold/freecheck',
                     tails='existing paired lower-tail influence gate',min_clusters=8192,max_clusters=65536),
          final_stages=[1000000,1400000],final_attempts_per_arm=1,cost_usd=0,
          scope='synthetic independent opponents; no human profitability claim; Teacher practice unchanged')
    if previous:
        for key in ('created','deadline','training_deadline','seeds','stages','workers','requested_memory_gib',
                    'rss_limit_bytes','available_floor_bytes','disk_floor_bytes','development_clusters',
                    'development_deck','final_deck','fields','hero_rotations','gates','final_stages',
                    'final_attempts_per_arm','scope'):
            protocol[key]=previous[key]
        protocol.update(resume_from=str(Path(resume_from).resolve()),reused_models=reused,
            previous_protocol_sha256=sha(Path(resume_from)/'protocol.json'),implementation_refrozen=started,
            equivalence_proof=dict(path=str(Path(validation)/'pipeline-result.json'),
                                   sha256=sha(Path(validation)/'pipeline-result.json')),
            benchmark_proof=dict(path=str(Path(validation)/'snapshots/result.json'),
                                sha256=sha(Path(validation)/'snapshots/result.json')),
            binary_binding=dict(path=str(Path(validation)/'binary-binding.json'),
                                sha256=sha(Path(validation)/'binary-binding.json')))
    if protocol['development_deck']==protocol['final_deck']:raise ValueError('Distinct independent deck seeds required')
    write_new(root/'protocol.json',protocol)
    live.atomic(root/'status.json',dict(state='starting',stage='frozen',started=started))
    if previous:
        write_new(Path(resume_from)/'recovery-successor.json',dict(root=str(root),
            protocol_sha256=sha(root/'protocol.json'),created=started))
    return root


def verify_frozen(p):
    for path,digest in p['files_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Frozen source/executable changed: '+path)
    for source in p['sources'].values():
        if sha(Path(source['path']))!=source['sha256']:raise ValueError('Frozen baseline manifest changed')
        if sha(Path(source['path']).parent/'config.json')!=source['config_sha256']:raise ValueError('Frozen baseline config changed')
    for item in p.get('reused_models',{}).values():
        if sha(Path(item['path']))!=item['sha256']:raise ValueError('Reused checkpoint changed')
    proof=p.get('equivalence_proof')
    if proof and sha(Path(proof['path']))!=proof['sha256']:raise ValueError('Equivalence proof changed')
    binding=p.get('binary_binding')
    if binding and sha(Path(binding['path']))!=binding['sha256']:raise ValueError('Binary proof changed')
    benchmark=p.get('benchmark_proof')
    if benchmark and sha(Path(benchmark['path']))!=benchmark['sha256']:raise ValueError('Benchmark proof changed')


def run(root):
    root=Path(root).resolve();p=live.read(root/'protocol.json')
    write_new(root/'run-started.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),epoch=time.time()))
    manifests={};dev={};jobs={};result=dict(conclusion='INCONCLUSIVE')
    # Preserve previous seed11 continuation for the default GUI; only newer
    # campaign seed11 checkpoints may replace it as the default resume source.
    resume=live.source_manifest();resume_n=live.read(resume)['completed_boundary']
    status=live.read(root/'status.json');status.update(state='loading',stage='verifying_inputs',campaign=True,
        seed=11,requested_workers=p['workers'],requested_memory_gib=0,rss_limit_bytes=p['rss_limit_bytes'],
        iteration=1000000,initial_iteration=1000000,last_saved_iteration=1000000,
        last_saved_manifest=p['sources']['11']['path'],resume_seed11_manifest=str(resume),resume_seed11_iteration=resume_n)
    current=None
    try:
        verify_frozen(p)
        with live.controller_lock():
            live.atomic(root/'status.json',status)
            live.atomic(live.CURRENT,dict(root=str(root),pid=os.getpid(),created=psutil.Process().create_time()))
        for seed in SEEDS:
            if stop_requested(root):raise RuntimeError('user_stop')
            if time.time()>=p['training_deadline']-300:raise RuntimeError('training_budget_exhausted')
            status.update(stage='verifying_inputs',seed=seed);live.atomic(root/'status.json',status)
            if current:
                s=live.read(current/'status.json');s.update(state='loading',stage='verifying_inputs',
                    campaign_phase=f'准备种子{seed}；下方为上一段已保存进度')
                live.atomic(current/'status.json',s)
            reused=p.get('reused_models',{})
            if f'{seed}-1000000' in reused:
                base=Path(reused[f'{seed}-1000000']['path']).parent
            else:
                base=root/f'baseline-{seed}';base.mkdir()
                with live.controller_lock():
                    guarded(root,f'import-{seed}',[root/'release/history_audit.exe','import',p['sources'][str(seed)]['path'],base],
                            p['rss_limit_bytes'],p['training_deadline'])
            source=base/'manifest.json';manifests[(seed,1000000)]=source
            available={live.read(item['path'])['completed_boundary']:Path(item['path'])
                       for key,item in reused.items() if key.startswith(f'{seed}-')}
            for target in STAGES[1:]:
                if stop_requested(root):raise RuntimeError('user_stop')
                if target in available:
                    manifests[(seed,target)]=available[target];source=available[target]
                    if seed==11 and target>resume_n:resume,resume_n=source,target
                    status.setdefault('reused_stages',[]).append(dict(seed=seed,target=target,path=str(source)))
                    live.atomic(root/'status.json',status)
                    continue
                lower=[n for n in available if live.read(source)['completed_boundary']<n<target]
                if lower:source=available[max(lower)]
                current=live.OUTPUTS/f'zoom8-live-training-campaign-{root.name}-{seed}-{target}'
                current.mkdir()
                source_model=live.read(source)
                from .capacity import plan_from_manifest
                capacity=plan_from_manifest(source_model,p['workers'],p['rss_limit_bytes'],276806192)
                live.atomic(current/'source.json',dict(manifest=str(source),seed=seed,target_iteration=target,
                    deadline=p['training_deadline'],workers=p['workers'],requested_threads=0,requested_memory_gib=0,
                    rss_limit_bytes=p['rss_limit_bytes'],capacity_plan=capacity,
                    executable=str(root/'release/train_growth.exe'),
                    executable_sha256=p['files_sha256'][str(root/'release/train_growth.exe')]))
                live.atomic(current/'status.json',dict(state='starting',stage='starting',seed=seed,campaign=True,
                    campaign_root=str(root),started=time.time(),initial_iteration=source_model['completed_boundary'],
                    iteration=source_model['completed_boundary'],last_saved_iteration=source_model['completed_boundary'],
                    last_saved_manifest=str(source),requested_workers=p['workers'],
                    resume_seed11_manifest=str(resume),resume_seed11_iteration=resume_n))
                status.update(stage='training',seed=seed,target=target,live_root=str(current));live.atomic(root/'status.json',status)
                live.run(current)
                saved=live.read(current/'status.json');source=Path(saved['last_saved_manifest'])
                status.setdefault('training',[]).append(dict(seed=seed,target=target,root=str(current),
                    saved=saved['last_saved_iteration'],peak=saved.get('rss_peak_bytes'),stop=saved.get('stop_reason')))
                live.atomic(root/'status.json',status)
                if seed==11 and saved['last_saved_iteration']>resume_n:resume,resume_n=source,saved['last_saved_iteration']
                if saved['state']!='completed' or saved['last_saved_iteration']!=target:
                    raise RuntimeError(f'training stopped seed{seed}: {saved.get("stop_reason")}')
                stable=source.with_name(f'manifest-{target}.json')
                if live.read(stable)!=live.read(source):raise ValueError('Durable target manifest disagrees')
                manifests[(seed,target)]=stable
                old=live.read(base/'manifest.json');new=live.read(stable)
                for key in ('profile','game','sizing','bucket_sha256','native_config_sha256'):
                    if old[key]!=new[key]:raise ValueError('Frozen learning configuration changed')
                if new['snapshots'][:len(old['snapshots'])]!=old['snapshots']:raise ValueError('Original snapshot metadata changed')
                if any(new['raw_proofs'].get(k)!=v for k,v in old['raw_proofs'].items()):raise ValueError('Original raw lineage changed')
        write_new(root/'models.json',{f'{s}-{k}':dict(path=str(v),sha256=sha(v)) for (s,k),v in manifests.items()})

        def evaluate(name,seed,stage,n,deck,expected=None):
            path=manifests[(seed,stage)];digest=sha(path);out=root/f'{name}.jsonl'
            if expected is not None and digest!=expected:raise ValueError('Final frozen manifest changed')
            receipt=guarded(root,name,[root/'release/evaluate_growth.exe',path,live.BUCKETS,n,deck,out,'--live-checkpoint'],
                            p['rss_limit_bytes'],p['deadline'])
            values,protocol,summary=load_arm(out,n)
            validate_evaluation(live.read(path),protocol,digest,seed,stage,n,deck)
            if summary['illegal_count'] or summary['conservation_failures']:raise ValueError('Illegal action/settlement error')
            if sha(path)!=digest:raise ValueError('Model changed while evaluating')
            jobs[name]=dict(wall=receipt['wall_seconds'],loop=summary['seconds'],summary=summary)
            return values

        with live.controller_lock():
            status.update(stage='development_evaluation');live.atomic(root/'status.json',status)
            if current:
                s=live.read(current/'status.json');s.update(state='loading',stage='development_evaluation');live.atomic(current/'status.json',s)
            for stage in STAGES:
                dev[stage]=np.stack([evaluate(f'dev-{seed}-{stage}',seed,stage,DEV_N,p['development_deck']) for seed in SEEDS])
            development={str(stage):dict(overall=interval(v.mean(axis=(0,1,3))),tails=tails(v),
                by_source={f:interval(v[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)}) for stage,v in dev.items()}
            write_new(root/'development.json',dict(policies=development,
                stages=STAGES,jobs=jobs,delta_1p4m_minus1m=interval((dev[1400000]-dev[1000000]).mean(axis=(0,1,3)))))
            sd=float((dev[1400000]-dev[1000000]).mean(axis=(0,1,3)).std(ddof=1))*100
            cost=projected_seconds([jobs[f'dev-{s}-{k}'] for s in SEEDS for k in (1000000,1400000)],DEV_N,8192)
            config={k:live.read(manifests[(11,1000000)])[k] for k in ('game','sizing')};write_new(root/'eval-config.json',config)
            control_dev=guarded(root,'dev-controls',[root/'release/evaluate.exe',root/'eval-config.json',live.BUCKETS,
                DEV_N,p['development_deck'],root/'dev-controls.jsonl'],p['rss_limit_bytes'],p['deadline'])
            control_cost=control_dev['wall_seconds']*8192/DEV_N*1.3
            decision=admission(sd,cost,p['deadline']-time.time(),control_cost)
            decision.update(final_deck=p['final_deck'],models={str(manifests[(s,k)]):sha(manifests[(s,k)])
                for s in SEEDS for k in (1000000,1400000)})
            write_new(root/'final-freeze.json',decision)
            if not decision['admitted']:raise RuntimeError('required_blind_sample_or_cost_exceeds_frozen_budget; no final started')
            status.update(stage='final_evaluation',clusters=decision['clusters']);live.atomic(root/'status.json',status)
            if current:
                s=live.read(current/'status.json');s.update(state='loading',stage='final_evaluation',
                    campaign_phase=f"冻结盲测：{decision['clusters']:,}个独立牌序簇，每组仅运行一次")
                live.atomic(current/'status.json',s)
            n=decision['clusters'];arrays={}
            for stage in (1000000,1400000):
                arrays[stage]=np.stack([evaluate(f'final-{s}-{stage}',s,stage,n,p['final_deck'],
                    decision['models'][str(manifests[(s,stage)])]) for s in SEEDS])
            guarded(root,'controls',[root/'release/evaluate.exe',root/'eval-config.json',live.BUCKETS,n,p['final_deck'],root/'controls.jsonl'],
                    p['rss_limit_bytes'],p['deadline'])
            with (root/'controls.jsonl').open() as f:
                control_protocol=json.loads(next(f))
                if (control_protocol.get('configuration')!=config or control_protocol.get('deck_seed')!=p['final_deck']
                    or control_protocol.get('clusters_per_field')!=n or control_protocol.get('models')!=[]
                    or control_protocol.get('unknown_policy')!='uniform'):raise ValueError('Control protocol mismatch')
                controls=collect(map(json.loads,f),n,['uniform','fold_free_check'])
            result=score(arrays[1000000],arrays[1400000],controls['fold_free_check'])
            result['policies']={str(k):dict(overall=interval(v.mean(axis=(0,1,3))),tails=tails(v),
                by_source={f:interval(v[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)}) for k,v in arrays.items()}
            result['control_tails']=tails(controls['fold_free_check'])
            result['evaluation_summaries']=jobs
        verify_frozen(p)
        write_new(root/'source-integrity.json',dict(passed=True))
    except BaseException as exc:
        result=dict(conclusion='INCONCLUSIVE',reason=f'{type(exc).__name__}: {exc}',
                    completed_models={f'{s}-{k}':str(v) for (s,k),v in manifests.items()})
    finally:
        result.update(campaign=str(root),elapsed_seconds=time.time()-p['created'],cost_usd=0,
                      scope=p['scope'],training=status.get('training',[]))
        live.atomic(root/'result.json',result)
        status.update(state='completed',stage='campaign_complete',result=result['conclusion'],updated=time.time())
        live.atomic(root/'status.json',status)
        if current:
            s=live.read(current/'status.json');s.update(state='completed',stage='campaign_complete',
                stop_reason=result.get('reason',result['conclusion']),updated=time.time(),
                resume_seed11_manifest=str(resume),resume_seed11_iteration=resume_n)
            live.atomic(current/'status.json',s)
        print(json.dumps(result,ensure_ascii=False),flush=True)


def main():
    if sys.argv[1] in ('start','resume'):
        root=freeze() if sys.argv[1]=='start' else freeze(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
        with (root/'controller.log').open('xb') as log:
            proc=subprocess.Popen([sys.executable,'-X','utf8','-u','-m',__spec__.name,'run',str(root)],cwd=live.REPO,
                stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        print(json.dumps(dict(root=str(root),pid=proc.pid)))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]))
    else:raise ValueError('start|run OUTPUT_ROOT')


if __name__=='__main__':main()
