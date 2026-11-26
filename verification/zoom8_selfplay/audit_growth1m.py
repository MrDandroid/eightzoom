"""Independent integer-tick audit of existing outputs only; no new profit deals."""
import json,math,time
from pathlib import Path
import numpy as np
from . import growth1m as g
from .audit_growth300k import learned,tick_row,paired_ci,verify_completion,verify_resources,verify_verdict
from .growth_adjudication import audit_formal_arm
from .growth_disk import allocated_tree
from .readiness_calibration import write_new,sha

def read(p):return json.loads(p.read_bytes())
def run():
    root=g.ROOT;b=read(root/'budget.json');outcome=read(root/'result.json')
    if b['deadline']!=g.DEADLINE or b['authorization']!=g.AUTHORIZATION or b['new_bytes_max']!=40*g.jobs.GIB:raise ValueError('authorized budget changed')
    receipts=[read(root/p)for p in ['parent-watchdog-result.json','sentinel-watchdog-result.json']]
    if any(r['stop']for r in receipts)or any((root/p).exists()for p in ['guard-stop.json','sentinel-guard-stop.json']):
        write_new(root/'independent-result.json',dict(conclusion='INCONCLUSIVE',reason='resource/deadline guard stop',full_formal_data_validated=False));return
    completion=read(root/'completion.json');verify_completion(b,completion)
    samples=list(map(json.loads,(root/'parent-watchdog.jsonl').read_text().splitlines()))
    resource=verify_resources(b,completion,receipts[0],samples,g.added())
    if any(s['added_bytes']>40*g.jobs.GIB or s['free_disk']<80*g.jobs.GIB or s['disk_sample_age_seconds']>60 for s in samples):raise ValueError('disk guard evidence invalid')
    if 'delta_1m_minus500k'not in outcome:
        if outcome.get('conclusion')!='INCONCLUSIVE':raise ValueError('incomplete study cannot pass')
        write_new(root/'independent-result.json',outcome|dict(full_formal_data_validated=False,resources=resource));return
    frozen=read(root/'final-freeze.json');n=frozen['clusters'];inputs=read(root/'inputs-freeze.json');arms={};dev={}
    for s in g.SEEDS:
        original=g.SOURCE/f'seed-{s}/manifest-500000.json';copied=g.manifest(s,500000)
        if sha(original)!=inputs[str(original)]or read(original)!=read(copied):raise ValueError('frozen500k reference changed')
        g.verify_lineage(read(copied),read(g.manifest(s,g.TARGET)),s)
        for r in [read(g.manifest(s,g.TARGET))['raw_proofs'][str(g.TARGET)],read(g.manifest(s,g.TARGET))['post_model'],read(g.manifest(s,g.TARGET))['post_sums'],read(g.manifest(s,g.TARGET))['storage_archive']]:
            if sha(Path(r['path']))!=r['sha256']:raise ValueError('1M checkpoint changed')
    for stage in g.STAGES:
        formal=[];development=[]
        for seed in g.SEEDS:
            path=g.manifest(seed,stage);m=read(path)
            for name,count,deck,target in [('dev',256,g.DEV,development),('final',n,g.FINAL,formal)]:
                v,p=learned(root/f'{name}-{seed}-{stage}.jsonl',str(path),count)
                audit_formal_arm(m,p,seed=seed,stage=stage,digest=sha(path),frozen_digest=frozen['model_hashes'][str(path)],clusters=count,deck=deck)
                target.append(v)
        arms[stage]=np.stack(formal);dev[stage]=np.stack(development)
    sd=float(((dev[g.TARGET]-dev[500000]).astype(float)/200).mean(axis=(0,1,3)).std(ddof=1))*100
    needed=math.ceil(((1.95996398454+.84162123357)*sd/25)**2)
    first_final=min(read(root/f'jobs/final-{s}-{k}.started.json')['epoch']for s in g.SEEDS for k in g.STAGES)
    if n!=g.required_clusters(needed)or needed!=frozen['required_clusters_for80pct_zero_test_true25']or(root/'final-freeze.json').stat().st_mtime>=first_final:raise ValueError('power/freeze not independent of formal returns')
    if frozen['final_deck_seed']!=g.FINAL or frozen['stages']!=list(g.STAGES)or frozen['seeds']!=list(g.SEEDS):raise ValueError('final protocol changed')
    fold=np.zeros((3,n,8),dtype=np.int64);seen=set();summaries={}
    with(root/'controls.jsonl').open()as stream:
        p=json.loads(next(stream))
        if p.get('configuration')!=read(root/'eval-config.json')or p.get('deck_seed')!=g.FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[]or p.get('original_bb_ticks')!=200:raise ValueError('control protocol')
        for line in stream:
            r=json.loads(line)
            if r.get('type')=='cluster':
                f,c,t=tick_row(r,n);key=(r['arm'],f,c)
                if r['arm']not in ['uniform','fold_free_check']or key in seen:raise ValueError('duplicate/unknown control')
                seen.add(key)
                if r['arm']=='fold_free_check':fold[f,c]=t
            elif r.get('type')=='summary':
                if r['arm']in summaries:raise ValueError('duplicate control summary')
                summaries[r['arm']]=r
    if len(seen)!=6*n or set(summaries)!={'uniform','fold_free_check'}or any(r['complete_hands']!=24*n or r['illegal_count']or r['conservation_failures']for r in summaries.values()):raise ValueError('incomplete controls')
    checked=verify_verdict(arms[500000],arms[g.TARGET],fold,outcome,25);delta=paired_ci(arms[g.TARGET]-arms[500000]);reported=outcome['delta_1m_minus500k']
    if abs(delta['net_bb100']-reported['net_bb100'])>1e-9 or any(abs(a-b)>1e-9 for a,b in zip(delta['ci95'],reported['ci95'])):raise ValueError('independent rawtick contrast mismatch')
    if any(sha(Path(p))!=h for p,h in inputs.items()):raise ValueError('original inputs changed')
    if time.time()>=g.DEADLINE:raise RuntimeError('audit hard deadline')
    write_new(root/'independent-result.json',checked|dict(delta_1m_minus500k=delta,resources=resource,full_formal_data_validated=True,
        final_profit_reruns=0,final_once=True,independent_audit_finished_epoch=time.time(),scope='synthetic fixedthree-seed study;not human strength'))
if __name__=='__main__':run()
