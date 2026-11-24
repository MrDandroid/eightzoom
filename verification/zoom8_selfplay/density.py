"""Frozen serial averaging-density A/B. Existing trained models remain untouched."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
from . import jobs
from .campaign import latest,sha

BASE=jobs.ROOT
ROOT=BASE/'averaging-density-v1'
LOGS=Path('experiments/generated/zoom8-averaging-density-v1')
EXE=jobs.EXE
STAGES=(10000,50000,200000)
SEEDS=(11,22,33)
MAX_TRAIN_SECONDS=1200
MAX_NEW_BYTES=40_000_000_000
OUTSIDE_RESERVE=5_000_000_000
DECK_SEED=6060727
CLUSTERS=4096


def directory_bytes(path):
    return sum(p.stat().st_size for p in path.rglob('*')if p.is_file())if path.exists()else 0


def space(reserve=0):
    baseline=json.loads((ROOT/'outside-disk-baseline.json').read_bytes())
    growth=sum(max(0,directory_bytes(Path(p))-n)for p,n in baseline.items())
    used=directory_bytes(ROOT)
    # Reserve5GB for build/cache/log/binary growth before any model writes. The next
    # staged train call can create at most three bounded Store checkpoint bundles.
    if used+max(OUTSIDE_RESERVE,growth)+reserve>MAX_NEW_BYTES:
        raise RuntimeError('A/B40GB combined cap: preserve outputs and stop')
    return used+growth


def train_seconds():
    return sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('train-*.result.json'))


def execute(name,command,seconds=240,environment=None):
    marker=LOGS/(name+'.result.json')
    if marker.exists():
        result=json.loads(marker.read_bytes())
        assert result['command']==list(map(str,command))
    else:result=jobs.job(name,command,seconds,environment)
    assert result['exit_code']==0 and not result['stop_reason'],f'Stopped: {name}; inspect immutable logs before retry'
    space()
    return result


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True)
    baseline=ROOT/'outside-disk-baseline.json'
    if not baseline.exists():
        jobs.save(baseline,{str(p):directory_bytes(p)for p in (LOGS,BASE/'binaries',EXE.parent.parent)})
    template=json.loads((BASE/'seed-11-config.json').read_bytes())
    configs={}
    for arm in ('base','dense'):
        for seed in SEEDS:
            config=json.loads(json.dumps(template))
            config.update(seed=seed,threads=1,memory_gb=1.5,planned_iterations=200000,
                snapshot_every=50000,checkpoint_every=50000)
            if arm=='dense':config.update(format='zoom8-selfplay-config-v3',extra_average_interval=10)
            path=ROOT/arm/f'seed-{seed}-config.json';path.parent.mkdir(exist_ok=True)
            if path.exists():assert json.loads(path.read_bytes())==config
            else:jobs.save(path,config)
            configs[(arm,seed)]=path
    frozen=dict(format='zoom8-averaging-density-frozen-v1',seeds=SEEDS,stages=STAGES,
        algorithm_source_sha256={str(p):sha(p)for p in map(Path,(
            'learning/zoom8_mccfr/src/trainer.rs','learning/zoom8_mccfr/src/main.rs',
            'learning/zoom8_mccfr/src/game.rs','learning/zoom8_mccfr/src/snapshot.rs'))},
        config_sha256={str(p):sha(p)for p in configs.values()},
        comparison='Only dense arm adds independent-domain preflop phi samples every10 iterations; original averaging events and primary RNG remain intact.',
        common_changes_from_original_campaign='Both new arms use one worker,1.5GB Store,50k postflop snapshot/checkpoint intervals,200k target. This isolates density within this pair, not all changes versus the original1M runs.',
        verification='Complete serial raw index and all non-phi regret bytes identical; postflop snapshot SHA identical; extra phi componentwise nondecreasing.',
        development_deck_seed=DECK_SEED,development_clusters=CLUSTERS,reserved_final_deck_used=False,
        limits=dict(training_process_wall_seconds=MAX_TRAIN_SECONDS,new_logical_file_bytes=MAX_NEW_BYTES,
            peripheral_disk_reserve_bytes=OUTSIDE_RESERVE,model_artifact_tree_cap_bytes=MAX_NEW_BYTES-OUTSIDE_RESERVE,
            available_ram_min_bytes=4*1024**3,E_free_min_bytes=500*1024**3,extra_api_dollars=0),
        mechanism_screen=dict(min_pooled_gain_bb100=25,paired_ci95_lower_above=0,min_improving_seeds=2,
            root_phi_median_at_least=30,root_phi_zero_buckets=0,max_cvar10_degradation_vs_base_bb=2),
        product_gates_unchanged=dict(min_teacher_gain_bb100=3,paired_ci95_lower_above=0,
            source_style_ci95_floor_bb100=-15,cvar10_max_degradation_bb=2,worst_hand_max_degradation_bb=25,
            max_decision_ms=3000,illegal_actions=0,accounting_errors=0),
        interpretation='Mechanism evidence and product promotion are separate; no human-strength or off-menu claim. No automatic1M extension.')
    # JSON normalization keeps tuple/list identities stable on restart.
    frozen=json.loads(json.dumps(frozen))
    path=ROOT/'freeze.json'
    if path.exists():
        old=json.loads(path.read_bytes());old.pop('created_utc',None);assert old==frozen,'Frozen experiment changed'
    else:jobs.save(path,dict(created_utc=datetime.now(timezone.utc).isoformat(),**frozen))
    return configs


def main():
    jobs.LOGS=LOGS
    configs=prepare()
    archive=BASE/'binaries';archive.mkdir(exist_ok=True)
    for binary in (EXE,EXE.parent/'evaluate.exe'):
        target=archive/f'{binary.stem}-{sha(binary)}.exe'
        if not target.exists():shutil.copyfile(binary,target)
        assert sha(target)==sha(binary)
    cargo=shutil.which('cargo');assert cargo
    env={'CARGO_TARGET_DIR':str(EXE.parent.parent),'CARGO_BUILD_JOBS':'2'}
    execute('build',[cargo,'build','--release','--locked','--offline','--manifest-path','learning/zoom8_mccfr/Cargo.toml','--bins'],600,env)
    execute('tests',[cargo,'test','--locked','--offline','--manifest-path','learning/zoom8_mccfr/Cargo.toml',
        '--lib','--bins','--test','resume','--test','averaging_density','--quiet'],300,env)
    for seed in SEEDS:
        arms=('dense','base')if seed==22 else('base','dense')
        for stage in STAGES:
            for arm in arms:
                run=ROOT/arm/f'seed-{seed}';attempt=0
                while latest(run)[0]<stage:
                    attempt+=1
                    if attempt>3:raise RuntimeError('No bounded progress; inspect retained checkpoint')
                    remaining=MAX_TRAIN_SECONDS-train_seconds()
                    if remaining<15:raise RuntimeError('A/B20minute training cap reached')
                    space(6_000_000_000) # Worst next staged save: at most three bounded Store checkpoints.
                    execute(f'train-{arm}-{seed}-{stage}-attempt{attempt}',
                        [EXE,'train',configs[(arm,seed)],run,str(stage),str(min(150,int(remaining)-5))],min(180,remaining),
                        {'ZOOM8_STORE_GB':'1.5','ZOOM8_THREADS':'1','RAYON_NUM_THREADS':'1'})
                    lines=(LOGS/f'train-{arm}-{seed}-{stage}-attempt{attempt}.stdout.log').read_text().splitlines()
                    terminal=json.loads(lines[-1])
                    if terminal.get('resource_halt')or terminal.get('store_full'):raise RuntimeError('Store headroom stop; preserve committed state')
            if stage>=50000:
                proof=ROOT/f'identity-{seed}-{stage}.json'
                execute(f'identity-{seed}-{stage}',[sys.executable,'-m','verification.zoom8_selfplay.verify_density',
                    ROOT/'base'/f'seed-{seed}'/f'checkpoint-{stage}',ROOT/'dense'/f'seed-{seed}'/f'checkpoint-{stage}','--output',proof],180)
                verified=json.loads(proof.read_bytes())
                assert verified['passed']and verified['phi_slotwise_b_ge_a'],'Average-only isolation failed'
                for arm in arms:
                    run=ROOT/arm/f'seed-{seed}';policy=run/f'average-{arm}-{stage}.bin'
                    space(3_000_000_000)
                    execute(f'export-{arm}-{seed}-{stage}',[EXE,'export-average',run/f'checkpoint-{stage}',policy],240,{'RAYON_NUM_THREADS':'4'})
    models=[BASE/'seed-11/policy-50000.bin']
    models.extend(ROOT/arm/f'seed-{seed}'/f'average-{arm}-{i}.bin'for arm in ('base','dense')for seed in SEEDS for i in (50000,200000))
    space(2_000_000_000)
    native=ROOT/'development-native.jsonl';teacher=ROOT/'development-teacher.jsonl'
    cfg=configs[('base',11)];buckets=Path(json.loads(cfg.read_bytes())['buckets'])
    execute('evaluate-native',[EXE.parent/'evaluate.exe',cfg,buckets,str(CLUSTERS),str(DECK_SEED),native,*models],600)
    execute('evaluate-teacher',['experiments/generated/zoom8-teacher-bridge-target/release/pluribus.exe','zoom8-fit','--anchor','zoom8-mix-trained.nrm','fast','mccfr-eval',
        '--models',models[0],'--config',cfg,'--buckets',buckets,'--output',teacher,'--clusters',str(CLUSTERS),'--seed',str(DECK_SEED),'--max-seconds','600'],660)
    execute('score-cross',[sys.executable,'-m','verification.zoom8_selfplay.score_cross_teacher',ROOT/'cross-results.json',teacher,native],300)
    execute('score-provenance',[sys.executable,'-m','verification.zoom8_selfplay.score',native,ROOT/'native-results.json'],600)
    jobs.save(ROOT/'completed.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        phase='development_averaging_density_only',training_process_wall_seconds=train_seconds(),
        combined_incremental_logical_file_bytes=space(),reserved_final_deck_used=False))


if __name__=='__main__':main()
