"""Three-seed developmental campaign on one frozen target-rule profile."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from .jobs import ROOT, LOGS, EXE, job, save

STAGES = (10_000, 50_000, 200_000, 1_000_000)
SEEDS = (11, 22, 33)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def latest(run):
    candidates = []
    for path in Path(run).glob('checkpoint-*'):
        if (path/'complete.json').exists():
            candidates.append((int(path.name.split('-')[1]),path))
    return max(candidates, default=(0,None))

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    LOGS.mkdir(parents=True,exist_ok=True)
    freeze = ROOT/'campaign-freeze.json'
    if not freeze.exists():
        sources = [dict(path=str(p),sha256=sha(p))for p in sorted(Path('learning/zoom8_mccfr').rglob('*.rs')) if 'target'not in p.parts]
        save(freeze,dict(version='zoom8-development-campaign-v1',created_utc=datetime.now(timezone.utc).isoformat(),
            seeds=SEEDS,stages=STAGES,planned_iterations_per_seed=1_000_000,player_traversals_per_iteration=8,
            source_files=sources,executable_sha256=sha(EXE),profile='8seats,200BB,1/2/4,500bps rake cap5BB,preflop no rake',
            development_deck_seed=6060707,unused_final_deck_seed=9080199,
            acceptance='Developmental learning signal first. Before any final blind run, estimate cluster variance/power and freeze its sample count. Old problem sets are regression only.',
            stop='Resource guard, Store headroom halt, invalid update/action/settlement; preserves last committed state. No extra API/server fees.',
            no_teacher_labels=True))
    for seed in SEEDS:
        config=ROOT/f'seed-{seed}-config.json'
        if not config.exists():
            subprocess.run([str(EXE),'init',str(config),str(seed)],check=True)
        run=ROOT/f'seed-{seed}'
        for stage in STAGES:
            attempt=0
            while latest(run)[0]<stage:
                attempt+=1
                while (LOGS/f'train-{seed}-{stage}-attempt{attempt}.result.json').exists():
                    attempt+=1
                if attempt>6:
                    raise RuntimeError(f'No progress after3 bounded attempts: seed{seed} target{stage}')
                name=f'train-{seed}-{stage}-attempt{attempt}'
                assert not (LOGS/(name+'.result.json')).exists(), 'Existing campaign log must be reviewed before retry'
                result=job(name,[EXE,'train',config,run,str(stage),'500'],seconds=560,
                    environment={'ZOOM8_STORE_GB':'5.5','ZOOM8_THREADS':'8'})
                if result['exit_code']!=0 or result['stop_reason']:
                    raise RuntimeError('Bounded job stopped; inspect preserved checkpoint and resource data')
                lines=(LOGS/(name+'.stdout.log')).read_text().splitlines()
                terminal=json.loads(lines[-1])
                if terminal.get('resource_halt')or terminal.get('store_full'):
                    save(ROOT/f'seed-{seed}-resource-stop.json',terminal)
                    break
            completed,path=latest(run)
            if completed<stage:
                break
            policy=run/f'policy-{stage}.bin'
            if not policy.exists():
                result=job(f'export-{seed}-{stage}',[EXE,'export',run,policy],seconds=240)
                if result['exit_code']!=0:raise RuntimeError('export failed')
            save(ROOT/f'seed-{seed}-progress.json',dict(latest_committed_iteration=completed,export_iteration=stage,checkpoint=str(run/f'checkpoint-{stage}'),policy=str(policy),policy_sha256=sha(policy)))
        completed,path=latest(run)
        if path is not None:
            policy=run/f'policy-{completed}.bin'
            if not policy.exists():
                result=job(f'export-{seed}-resource-end-{completed}',[EXE,'export',run,policy],seconds=240)
                if result['exit_code']!=0:raise RuntimeError('resource end export failed')
            save(ROOT/f'seed-{seed}-end.json',dict(iteration=completed,checkpoint=str(path),policy=str(policy),policy_sha256=sha(policy)))
    save(ROOT/'campaign-completed.json',dict(seeds={str(s):latest(ROOT/f'seed-{s}')[0]for s in SEEDS},completed_utc=datetime.now(timezone.utc).isoformat(),
        note='Training counts do not establish playing strength; independent development evaluation follows.'))

if __name__=='__main__':main()
