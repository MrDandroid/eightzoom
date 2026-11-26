"""Audit the original500k executions; no new final deals or candidate selection."""
import json,time,math
from pathlib import Path
import numpy as np
from .growth500k import ROOT,OLD,ANCHOR,PRIOR,BUILD,DEADLINE,AUTHORIZATION,REFERENCE,RESUME,TARGET,STAGES,SEEDS,FINAL,DEV
from .audit_growth300k import learned,tick_row,paired_ci,verify_reference,verify_completion,verify_resources,verify_verdict,incomplete_result
from .growth_adjudication import audit_formal_arm
from .growth_watchdog import stop_verdict
from .growth_disk import allocated_tree,allocation_bytes
from .readiness_calibration import sha,write_new,unique_bytes

def combined(primary,marginal):
    return 'FAIL' if 'FAIL' in [primary,marginal] else 'PASS' if primary==marginal=='PASS' else 'INCONCLUSIVE'

def required_charge(*,prior_roots,current,current_build,earliest_build_baseline):return prior_roots+current+max(0,current_build-earliest_build_baseline)

def verify_freeze(frozen,expected_n,first_final_epoch,freeze_mtime):
    if frozen.get('clusters')!=expected_n or expected_n<8192 or expected_n>65536:raise ValueError('final sample count differs from locked development rule')
    if frozen.get('stages')!=list(STAGES) or frozen.get('seeds')!=list(SEEDS) or frozen.get('final_deck_seed')!=FINAL:raise ValueError('final stage/seed/deck freeze changed')
    if freeze_mtime>=first_final_epoch:raise ValueError('final freeze published after returns started')

def verify_disk_samples(samples,budget):
    if not samples:raise ValueError('missing disk samples')
    if any(s['added_bytes']>budget['new_bytes_max'] or s['free_disk']<budget['disk_min'] or s.get('disk_sample_age_seconds',0)>60 for s in samples):raise ValueError('physical disk protection breached or stale')

def verify_lineage(old,new,seed):
    if old['seed']!=new['seed'] or new['seed']!=seed or old['completed_boundary']!=RESUME or new['completed_boundary']!=TARGET:raise ValueError('seed/boundary mismatch')
    if any(old[k]!=new[k] for k in ['profile','game','sizing','native_config_sha256']):raise ValueError('changed training identity')
    if len(old['snapshots'])!=300 or len(new['snapshots'])!=500 or new['snapshots'][:300]!=old['snapshots']:raise ValueError('snapshot lineage changed')
    if [s['boundary'] for s in new['snapshots']]!=list(range(1000,500001,1000)):raise ValueError('snapshot boundaries changed')
    if any(new['raw_proofs'].get(k)!=v for k,v in old['raw_proofs'].items()):raise ValueError('frozen raw proof replaced')
    session=new['last_session']
    if session['resume_from']!=300000 or session['additional_iterations']!=200000:raise ValueError('not the agreed continuation')
    if new['runtime_allocation_slots']!=1<<28 or new['storage_archive']['verified_snapshots']!=500:raise ValueError('geometry/archive count changed')

def run():
    b=json.loads((ROOT/'budget.json').read_bytes())
    result=json.loads((ROOT/'result.json').read_bytes()) if (ROOT/'result.json').exists() else {}
    w=json.loads((ROOT/'parent-watchdog-result.json').read_bytes()) if (ROOT/'parent-watchdog-result.json').exists() else {}
    if not w and (ROOT/'safety-watchdog-result.json').exists():w=json.loads((ROOT/'safety-watchdog-result.json').read_bytes())
    if b['deadline']!=DEADLINE or b['authorization']!=AUTHORIZATION:raise ValueError('not the user approved17:00 budget')
    completed=[s for s in SEEDS if (ROOT/f'lineage-{s}.json').exists()]
    stops=[p for p in [ROOT/'guard-stop.json',ROOT/'safety-guard-stop.json',ROOT/'sentinel-guard-stop.json'] if p.exists()]
    if w.get('stop') or stops:
        verdict=stop_verdict(w.get('stop') or json.loads(stops[0].read_bytes()).get('reason','guard-stop'),completed,result,stage=TARGET)
        logs=[p for p in [ROOT/'parent-watchdog.jsonl',ROOT/'safety-watchdog.jsonl'] if p.exists()]
        rows=[json.loads(line) for p in logs for line in p.read_text().splitlines()]
        verdict['resource_samples_available']=len(rows)
        verdict['observed_peak_rss']=max((v['tree_rss_including_controller'] for v in rows),default=None)
        verdict['observed_peak_charge']=max((v.get('added_bytes',0) for v in rows),default=None)
        verdict['full_formal_data_validated']=False
        write_new(ROOT/'independent-result.json',verdict);return
    if not (ROOT/'completion.json').exists():
        write_new(ROOT/'independent-result.json',dict(conclusion='INCONCLUSIVE',reason='controller completion missing',full_formal_data_validated=False));return
    done=json.loads((ROOT/'completion.json').read_bytes())
    try:verify_completion(b,done)
    except ValueError as e:
        write_new(ROOT/'independent-result.json',stop_verdict(str(e),completed,result,stage=TARGET));return
    # Recompute prior charge rather than trusting a new-directory counter.
    first=json.loads((PRIOR[0]/'budget.json').read_bytes())
    current_prior=sum(allocated_tree(p) for p in PRIOR)
    charged=required_charge(prior_roots=current_prior,current=allocated_tree(ROOT),current_build=allocated_tree(BUILD),earliest_build_baseline=first['build_baseline'])
    samples=list(map(json.loads,(ROOT/'parent-watchdog.jsonl').read_text().splitlines()))
    resources=verify_resources(b,done,w,samples,charged)
    # Corrected safety monitor uses actual allocation and covers all500k file
    # creation. Earlier legacy EOF counters only saw small source/log files;
    # charge a conservative64KiB per final file on that prefix.
    safety=list(map(json.loads,(ROOT/'safety-watchdog.jsonl').read_text().splitlines())) if (ROOT/'safety-watchdog.jsonl').exists() else []
    if safety:
        safety_receipt=json.loads((ROOT/'safety-watchdog-result.json').read_bytes())
        verify_resources(b,done,safety_receipt,safety,charged);verify_disk_samples(safety,b)
        correction=json.loads((ROOT/'physical-accounting-v2.json').read_bytes())
        if correction['original_budget_sha256']!=sha(ROOT/'budget.json'):raise ValueError('accounting correction not bound to original budget')
        file_count=sum(len(files) for _,_,files in __import__('os').walk(ROOT))
        prefix=[row|{'added_bytes':row['added_bytes']+file_count*65536} for row in samples if row['epoch']<safety[0]['epoch']]
        verify_disk_samples(prefix,b)
    else:verify_disk_samples(samples,b)
    resources.update(peak_charged_allocated_bytes=max(s['added_bytes'] for s in samples+safety),logical500k_root_bytes=unique_bytes(ROOT),
        prior_allocated_bytes=current_prior,actual500k_root_bytes=allocated_tree(ROOT),
        accounting='FileStandardInfo for ordinary files,compressed allocation for compressed files;earliest build baseline;prior attempts included')
    if 'primary' not in result:
        write_new(ROOT/'independent-result.json',incomplete_result(result)|{'resources':resources});return
    if set(completed)!=set(SEEDS):raise ValueError('all three500k seeds are required')
    frozen=json.loads((ROOT/'final-freeze.json').read_bytes());n=frozen['clusters'];inputs=json.loads((ROOT/'inputs-freeze.json').read_bytes())
    originals={REFERENCE:json.loads((ANCHOR/'final-freeze.json').read_bytes())['model_hashes'],RESUME:json.loads((OLD/'final-freeze.json').read_bytes())['model_hashes']}
    for s in SEEDS:
        for k in [REFERENCE,RESUME]:
            copied=ROOT/f'seed-{s}/manifest-{k}.json';original=(ANCHOR if k==REFERENCE else OLD)/f'seed-{s}/manifest-{k}.json'
            verify_reference(copied.read_bytes(),original.read_bytes(),inputs[str(copied)],originals[k][str(original)])
        start=json.loads((ROOT/f'seed-{s}/manifest-{RESUME}.json').read_bytes());new=json.loads((ROOT/f'seed-{s}/manifest-{TARGET}.json').read_bytes())
        verify_lineage(start,new,s)
        lineage=json.loads((ROOT/f'lineage-{s}.json').read_bytes())
        if lineage.get('adopted_from'):
            original=Path(lineage['adopted_from']);copied=ROOT/f'seed-{s}/manifest-{TARGET}.json'
            if inputs[str(original)]!=lineage['source_sha256']:raise ValueError('adopted source differs from input freeze')
            verify_reference(copied.read_bytes(),original.read_bytes(),frozen['model_hashes'][str(copied)],lineage['source_sha256'])
        compression=json.loads((ROOT/f'compress-{s}-500000.json').read_bytes())
        for record in [new['raw_proofs'][str(TARGET)],new['post_model'],new['post_sums'],new['storage_archive']]:
            p=Path(record['path'])
            if safety and getattr(p.stat(),'st_birthtime',p.stat().st_ctime)<safety[0]['epoch']:raise ValueError('large checkpoint predates corrected physical monitor')
            if sha(p)!=record['sha256'] or compression['full_sha256'][str(p)]!=record['sha256']:raise ValueError('compression bytes changed')
            if allocation_bytes(p)!=compression['after'][str(p)]['allocated']:raise ValueError('compressed allocation changed after freeze')
    # Recompute both power estimates from the original development deal rows.
    development={}
    for k in STAGES:
        members=[]
        for s in SEEDS:
            path=ROOT/f'seed-{s}/manifest-{k}.json';m=json.loads(path.read_bytes())
            raw,protocol=learned(ROOT/f'dev-{s}-{k}.jsonl',str(path),256)
            audit_formal_arm(m,protocol,seed=s,stage=k,digest=sha(path),frozen_digest=frozen['model_hashes'][str(path)],clusters=256,deck=DEV)
            members.append(raw)
        development[k]=np.stack(members)
    needs={str(k):math.ceil(((1.95996398454+.84162123357)*float(((development[TARGET]-development[k]).astype(float)/200).mean(axis=(0,1,3)).std(ddof=1)*100)/25)**2) for k in [REFERENCE,RESUME]}
    expected=min(65536,max(8192,math.ceil(max(needs.values())/1024)*1024))
    first_final=min(json.loads((ROOT/f'jobs/final-{s}-{k}.started.json').read_bytes())['epoch'] for s in SEEDS for k in STAGES)
    verify_freeze(frozen,expected,first_final,(ROOT/'final-freeze.json').stat().st_mtime)
    if frozen['required_clusters_for80pct_zero_test_true25']!=needs:raise ValueError('development power estimate changed')
    arms={}
    for k in STAGES:
        members=[]
        for s in SEEDS:
            manifest=ROOT/f'seed-{s}/manifest-{k}.json';m=json.loads(manifest.read_bytes());a,p=learned(ROOT/f'final-{s}-{k}.jsonl',str(manifest),n)
            audit_formal_arm(m,p,seed=s,stage=k,digest=sha(manifest),frozen_digest=frozen['model_hashes'][str(manifest)],clusters=n,deck=FINAL)
            members.append(a)
        arms[k]=np.stack(members)
    fold=np.zeros((3,n,8),dtype=np.int64);seen=set();summaries={}
    config=json.loads((ROOT/'eval-config.json').read_bytes())
    with (ROOT/'controls.jsonl').open()as stream:
        p=json.loads(next(stream))
        if p.get('configuration')!=config or p.get('deck_seed')!=FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[] or p.get('original_bb_ticks')!=200:raise ValueError('control protocol changed')
        for line in stream:
            r=json.loads(line)
            if r.get('type')=='cluster':
                f,c,t=tick_row(r,n);key=(r['arm'],f,c)
                if r['arm'] not in ['uniform','fold_free_check'] or key in seen:raise ValueError('duplicate/unknown control')
                seen.add(key)
                if r['arm']=='fold_free_check':fold[f,c]=t
            elif r.get('type')=='summary':
                if r['arm'] in summaries:raise ValueError('duplicate control summary')
                summaries[r['arm']]=r
    if len(seen)!=6*n or set(summaries)!={'uniform','fold_free_check'} or any(r['complete_hands']!=24*n or r['illegal_count'] or r['conservation_failures'] for r in summaries.values()):raise ValueError('incomplete controls')
    checked={}
    for label,stage,practical in [('primary',REFERENCE,25),('marginal',RESUME,0)]:
        delta=paired_ci(arms[TARGET]-arms[stage]);reported=result[label][f'delta_500k_minus{stage//1000}k']
        if abs(delta['net_bb100']-reported['net_bb100'])>1e-9 or any(abs(a-b)>1e-9 for a,b in zip(delta['ci95'],reported['ci95'])):raise ValueError('raw tick pairedCI mismatch')
        checked[label]=verify_verdict(arms[stage],arms[TARGET],fold,result[label],practical=practical)|dict(independent_delta=delta)
    verdict=combined(checked['primary']['conclusion'],checked['marginal']['conclusion'])
    if verdict!=result['conclusion']:raise ValueError('combined verdict hides marginal result')
    if time.time()>=DEADLINE:raise RuntimeError('independent audit reached approved deadline')
    write_new(ROOT/'independent-result.json',dict(conclusion=verdict,contrasts=checked,all9learnedarms_and2controls_strictly_validated=True,
        resources=resources,completion_before_authorized_deadline=True,final_profit_reruns=0,
        independent_audit_finished_epoch=time.time(),development_power_and_freeze_order_verified=True,
        freeze_sha256=sha(ROOT/'final-freeze.json'),scope='original synthetic fixed3seed execution audit;not humanstrength'))

if __name__=='__main__':run()
