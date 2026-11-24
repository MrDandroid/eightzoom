"""Finish the frozen training campaign, then run bounded, read-only development checks.

No final-deck evaluation, policy promotion, training extension, or paid service.
Run from the repository root after starting campaign.py. Existing outputs are immutable.
"""
import json
from pathlib import Path
import shutil
import sys
import time
from .jobs import ROOT,LOGS,EXE,job,save
from .campaign import sha

N=2048
TAG='development-2048-v1'
BUCKETS=Path('E:/eightzoom-real-v1-20261124/buckets-200')
TARGET=EXE.parent.parent


def execute(name,command,seconds,environment=None):
    marker=LOGS/(name+'.result.json')
    if marker.exists():
        result=json.loads(marker.read_text())
        assert result['exit_code']==0 and not result['stop_reason'],f'Inspect stopped job before retry: {name}'
        assert result['command']==list(map(str,command)), 'Previously executed command changed'
        return result
    result=job(name,command,seconds,environment)
    assert result['exit_code']==0 and not result['stop_reason'],f'Inspect preserved output before retry: {name}'
    return result


def main():
    deadline=time.monotonic()+7200
    while not (ROOT/'campaign-completed.json').exists():
        assert time.monotonic()<deadline,'Training wait exceeded bounded campaign observation window'
        time.sleep(5)
    complete=json.loads((ROOT/'campaign-completed.json').read_text())
    assert complete['seeds']=={'11':1000000,'22':1000000,'33':1000000},'All frozen seed targets required'
    archive=ROOT/'binaries';archive.mkdir(exist_ok=True)
    old=archive/f'train-{sha(EXE)}.exe'
    if not old.exists():shutil.copyfile(EXE,old)
    cargo=shutil.which('cargo');assert cargo
    execute(TAG+'-build',[cargo,'build','--release','--locked','--offline','--manifest-path','learning/zoom8_mccfr/Cargo.toml','--bins'],600,
        {'CARGO_TARGET_DIR':str(TARGET)})
    execute(TAG+'-tests',[cargo,'test','--locked','--offline','--manifest-path','learning/zoom8_mccfr/Cargo.toml','--lib','--bins','--test','resume','--quiet'],300,
        {'CARGO_TARGET_DIR':str(TARGET)})
    models=[]
    for seed in (11,22,33):
        run=ROOT/f'seed-{seed}'
        models.extend(run/f'policy-{i}.bin'for i in (10000,50000,200000,1000000))
        for iteration in (50000,1000000):
            policy=run/f'average-{iteration}.bin'
            execute(f'{TAG}-average-{seed}-{iteration}',[EXE,'export-average',run/f'checkpoint-{iteration}',policy],240)
            assert policy.exists()and Path(str(policy)+'.export.json').exists()
            models.append(policy)
    output=ROOT/f'{TAG}-native.jsonl'
    freeze=ROOT/f'{TAG}-freeze.json'
    if not freeze.exists():
        save(freeze,dict(phase='development_only',clusters=N,deck_seed=6060707,
            reserved_final_deck_seed=9080199,reserved_final_deck_used=False,
            config_sha256=sha(ROOT/'seed-11-config.json'),native_executable_sha256=sha(EXE.parent/'evaluate.exe'),
            models=[str(p)for p in models],
            interpretations=['Original exports use average-or-current; average exports use average-or-uniform.',
                'Seed averages are expected per-hand Hero policy selection, not three independent copies of a deal.',
                'No human or off-menu robustness conclusion; no policy promotion from this development set.'],
            unchanged_product_gates=dict(min_teacher_gain_bb100=3,paired_ci95_lower_above=0,
                source_style_ci95_floor_bb100=-15,cvar10_max_degradation_bb=2,worst_hand_max_degradation_bb=25,
                max_decision_ms=3000,illegal_actions=0,accounting_errors=0)))
    execute(TAG+'-native',[EXE.parent/'evaluate.exe',ROOT/'seed-11-config.json',BUCKETS,str(N),'6060707',output,*models],1200)
    teacher=ROOT/f'{TAG}-teacher.jsonl'
    execute(TAG+'-teacher',['experiments/generated/zoom8-teacher-bridge-target/release/pluribus.exe','zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','mccfr-eval',
        '--models',ROOT/'seed-11/policy-50000.bin','--config',ROOT/'seed-11-config.json','--buckets',BUCKETS,'--output',teacher,
        '--clusters',str(N),'--seed','6060707','--max-seconds','600'],660)
    execute(TAG+'-native-score',[sys.executable,'-m','verification.zoom8_selfplay.score',output,ROOT/f'{TAG}-native-results.json'],900)
    execute(TAG+'-teacher-score',[sys.executable,'-m','verification.zoom8_selfplay.score_teacher',ROOT/f'{TAG}-teacher-results.json',teacher],180)
    execute(TAG+'-cross-score',[sys.executable,'-m','verification.zoom8_selfplay.score_cross_teacher',ROOT/f'{TAG}-cross-results.json',teacher,output],300)
    save(ROOT/f'{TAG}-completed.json',dict(native=str(output),teacher=str(teacher),models=[str(p)for p in models],
        phase='development_only',deck_seed=6060707,clusters=N,reserved_final_deck_used=False))


if __name__=='__main__':main()
