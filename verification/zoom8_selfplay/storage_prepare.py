"""Bounded transparent compression of an explicit set of old immutable raw checkpoints."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import time
from . import jobs,ntfs_storage
from .campaign import sha

ROOT=jobs.ROOT/'resource-io-v2'
LOGS=Path('experiments/generated/zoom8-resource-io-v2')
TARGET_FREE=570_000_000_000
MAX_OLD_LOGICAL=40_000_000_000
MAX_SECONDS=360


def candidates():
    files=[]
    for stage in (1000000,750000,500000,250000,100000,50000):
        for seed in (11,22,33):
            checkpoint=jobs.ROOT/f'seed-{seed}'/f'checkpoint-{stage}'
            metadata=json.loads((checkpoint/'complete.json').read_bytes())
            assert metadata['iteration']==stage and metadata['seed']==seed
            for name,key in (('blueprint.bin','checkpoint_sha256'),('snapshots.sum','snapshot_sha256')):
                path=checkpoint/name
                if metadata.get(key):
                    assert path.is_file()and not path.is_symlink()
                    files.append(dict(path=str(path),sha256=metadata[key],logical_bytes=path.stat().st_size,
                        source_marker_sha256=sha(checkpoint/'complete.json'),seed=seed,iteration=stage,name=name))
    return files


def main():
    ROOT.mkdir(exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True);jobs.LOGS=LOGS
    fixture=ROOT/'ntfs-fixture-report.json';proof=json.loads(fixture.read_bytes())
    assert proof['actual_native_export_byte_identical']and proof['source_model_untouched']
    files=candidates()
    frozen=dict(format='zoom8-transparent-old-checkpoint-storage-v1',candidate_files=files,
        fixture_report_sha256=sha(fixture),helper_sha256=sha(Path('verification/zoom8_selfplay/ntfs_storage.py')),
        controller_sha256=sha(Path(__file__)),compact_executable_sha256=sha(ntfs_storage.compact_executable()),
        target_E_free_bytes=TARGET_FREE,max_old_logical_bytes_processed=MAX_OLD_LOGICAL,max_operation_seconds=MAX_SECONDS,
        rationale='Prepare room for same-trajectory1M continuation under existing500GiB free-space protection. Old models keep their paths, logical bytes, file identity, checkpoint metadata and SHA256. No model/algorithm/format deletion or changes.',
        forbidden='No recursive operation, directory compression, CompactOS, WOF /EXE, pagefile/cache/system configuration change, or overwrite of model contents.',
        api_dollars=0)
    path=ROOT/'storage-preparation-freeze.json'
    if path.exists():
        old=json.loads(path.read_bytes());created=old.pop('created_utc');assert old==frozen
    else:
        created=datetime.now(timezone.utc).isoformat();jobs.save(path,dict(created_utc=created,**frozen))
    assert not (ROOT/'storage-preparation-completed.json').exists(),'Completed preparation is immutable'
    # A restart never resets the360s window or processed-byte budget.
    started=time.monotonic()-max(0,time.time()-datetime.fromisoformat(created).timestamp())
    processed=0;completed=[]
    for index,item in enumerate(files):
        report=ROOT/f'compression-{index:03d}.json'
        if report.exists():
            source=Path(item['path']);result=json.loads(report.read_bytes())
            assert Path(result['path']).resolve()==source.resolve()
            assert result['sha256_after']==sha(source)==item['sha256']
            assert sha(source.parent/'complete.json')==item['source_marker_sha256']
            processed+=item['logical_bytes'];completed.append(result)
    assert processed<=MAX_OLD_LOGICAL
    for index,item in enumerate(files):
        report=ROOT/f'compression-{index:03d}.json'
        if report.exists():continue
        if shutil.disk_usage(jobs.ROOT.anchor).free>=TARGET_FREE:break
        if processed+item['logical_bytes']>MAX_OLD_LOGICAL or time.monotonic()-started>MAX_SECONDS-20:break
        source=Path(item['path']);assert source.resolve().is_relative_to(jobs.ROOT.resolve())
        if not report.exists():
            name=f'compress-{index:03d}-seed{item["seed"]}-{item["iteration"]}-{item["name"]}'
            def execute(command):
                remaining=MAX_SECONDS-(time.monotonic()-started)-15
                assert remaining>5
                return jobs.job(name,command,min(90,remaining),resource_guard=lambda:
                    'storage_preparation_time_cap'if time.monotonic()-started>MAX_SECONDS-15 else None)
            result=ntfs_storage.compress_preserving(source,item['sha256'],jobs.ROOT,execute)
            jobs.save(report,result)
        assert sha(source.parent/'complete.json')==item['source_marker_sha256']
        processed+=item['logical_bytes'];completed.append(result)
    free=shutil.disk_usage(jobs.ROOT.anchor).free
    report=dict(completed_utc=datetime.now(timezone.utc).isoformat(),operation_seconds=time.monotonic()-started,
        verified_files=len(completed),processed_old_logical_bytes=processed,
        per_file_reported_data_bytes_saved=sum(r['allocated_data_bytes_saved']for r in completed),
        observed_E_free_bytes=free,target_E_free_bytes=TARGET_FREE,ready_for_new_phase=free>=TARGET_FREE,
        original_logical_bytes_and_hashes_unchanged=True,old_models_deleted=0,system_configuration_changes=0,
        scope='Per-file GetCompressedFileSizeW differences, not a claim to attribute all system disk activity. No new training was started by this tool.')
    out=ROOT/'storage-preparation-completed.json';assert not out.exists();jobs.save(out,report)
    print(json.dumps(report))
    assert report['ready_for_new_phase'],'Insufficient safe disk headroom: do not start new training'


if __name__=='__main__':main()
