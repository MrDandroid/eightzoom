"""One bounded, inference-only pressure test against old learned policies."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
from . import jobs
from .campaign import sha
from . import maturation

ROOT=jobs.ROOT/'historical-judge-v1'
LOGS=Path('experiments/generated/zoom8-historical-judge-v1')
EXE=jobs.EXE.parent/'league.exe'
CLUSTERS=4096
SEED=6060827
CAP_SECONDS=900
CAP_BYTES=1_000_000_000


def bytes_in(path):return sum(p.stat().st_size for p in path.rglob('*')if p.is_file())if path.exists()else 0


def wall():return sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('*.result.json'))


def guard():
    return 'historical_1GB_result_cap'if bytes_in(ROOT)+bytes_in(LOGS)>CAP_BYTES else None


def execute(name,command,seconds=300,environment=None):
    marker=LOGS/(name+'.result.json')
    if marker.exists():
        result=json.loads(marker.read_bytes());assert result['command']==list(map(str,command))
    else:
        remaining=CAP_SECONDS-wall();assert remaining>5
        result=jobs.job(name,command,min(seconds,remaining),environment,resource_guard=guard)
    assert result['exit_code']==0 and not result['stop_reason'],'Historical judge bounded stop; retain artifacts'
    assert guard()is None
    return result


def main():
    ROOT.mkdir(exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True);jobs.LOGS=LOGS
    assert (maturation.ROOT/'completed-partial.json').exists(),'Finish primary experiment first'
    models=[maturation.SOURCE/'dense'/f'seed-{s}'/'average-dense-200000.bin'for s in (11,22,33)]
    models.extend(maturation.ROOT/f'seed-{s}'/'average-dense-750000.bin'for s in (11,22,33))
    for policy in models:
        stage=int(policy.stem.rsplit('-',1)[1])
        maturation.verify_export(policy,policy.parent/f'checkpoint-{stage}')
    config=maturation.ROOT/'seed-11-config.json';profile=json.loads(config.read_bytes());buckets=Path(profile['buckets'])
    for name,digest in profile['bucket_hashes'].items():assert sha(buckets/name)==digest
    frozen=dict(format='zoom8-historical-policy-judge-frozen-v1',hero_models=[str(p)for p in models],
        reference_models=[str(p)for p in models[:3]],model_sha256={str(p):sha(p)for p in models},
        config_sha256=sha(config),bucket_sha256=profile['bucket_hashes'],league_binary_sha256=sha(EXE),
        league_source_sha256=sha(Path('learning/zoom8_mccfr/src/bin/league.rs')),
        scorer_sha256=sha(Path('verification/zoom8_selfplay/score_league.py')),
        clusters=CLUSTERS,development_deck_seed=SEED,reserved_final_deck_used=False,
        teacher_used=False,new_training=0,new_models=0,
        budget=dict(combined_job_wall_seconds=CAP_SECONDS,new_result_bytes=CAP_BYTES,
                    available_ram_min_bytes=4*1024**3,E_free_min_bytes=500*1024**3,api_dollars=0),
        design='Seven opponents share one frozen200k reference per field; Hero200k/750k policies and two controls evaluated on the same4096jointdecks and8Hero positions. Three references are different seeds of the same architecture, not independent player sources.',
        evidence_rule='At least2seedspoint gains and pooled late-minus-early gain>=25BB/100 with nominal95%lower>0 supports transferable improvement against old learned policies. Source/risk failures remain explicit; no promotion follows.',
        integrity_rule='WhenHero==reference,8rotations replayidentically:allrakes equal andsumHeroreturns=-onehandrake. Strictscorer checks this independently ofrunner counters.',
        limits='Development pressure test; no humanstrength,equilibrium oroffmenuclaim. This does not replace the separate synthetic fields or oldnegative findings.')
    path=ROOT/'freeze.json'
    if path.exists():
        old=json.loads(path.read_bytes());old.pop('created_utc');assert old==frozen
    else:jobs.save(path,dict(created_utc=datetime.now(timezone.utc).isoformat(),**frozen))
    archive=jobs.ROOT/'binaries';binary=archive/f'league-{sha(EXE)}.exe'
    if not binary.exists():shutil.copyfile(EXE,binary)
    raw=ROOT/'development-native.jsonl'
    execute('evaluate',[EXE,config,buckets,str(CLUSTERS),str(SEED),raw,*models[:3],'--',*models],600)
    execute('score',[sys.executable,'-m','verification.zoom8_selfplay.score_league',raw,ROOT/'results.json'],180)
    jobs.save(ROOT/'completed.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        process_wall_seconds=wall(),result_and_log_bytes=bytes_in(ROOT)+bytes_in(LOGS),teacher_used=False,
        new_training=0,new_models=0,reserved_final_deck_used=False))


if __name__=='__main__':main()
