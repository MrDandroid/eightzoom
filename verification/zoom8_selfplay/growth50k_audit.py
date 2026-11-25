"""Read-only independent file/probe audit; never changes training or evaluation."""
import collections, json, struct, shutil, time
from pathlib import Path
import numpy as np
from .growth50k import ROOT, RUN, REPO, BUCKETS, EXE, sources, sha, write_new
from .score import read_state, mix_keys

def wide_header(path):
    with Path(path).open('rb') as stream:
        magic,count=struct.unpack('<8sQ',stream.read(16))
        if magic!=b'PLSA2\0\0\0':raise ValueError('wrong wide snapshot format')
        if count>(Path(path).stat().st_size-24)//8:raise ValueError('invalid snapshot count')
        coverages=list(struct.unpack('<'+'Q'*count,stream.read(8*count)))
        slots=struct.unpack('<Q',stream.read(8))[0]
    if not coverages or sorted(coverages)!=coverages or coverages[-1]!=slots or Path(path).stat().st_size!=24+8*count+8*slots:raise ValueError('invalid wide snapshot layout')
    return count,coverages,slots

def correct_snapshot_header():
    report=json.loads((ROOT/'independent-audit.json').read_bytes())
    for row in report['checkpoints']:
        folder=RUN/f"checkpoint-{row['iteration']}"
        manifest=json.loads((folder/'complete.json').read_bytes())
        if sha(folder/'snapshots.sum')!=manifest['files']['snapshots.sum']:raise ValueError('snapshot changed')
        count,coverages,slots=wide_header(folder/'snapshots.sum')
        row.update(snapshots=count,snapshot_coverages=coverages,snapshot_slots=slots)
    report['correction_scope']='Original auxiliary auditor reported first coverage as payload length when count>1. Corrected PLSA2 header parsing only; no change to model, native exporter, probes or game outcomes. Original report retained.'
    write_new(ROOT/'independent-audit-v2.json',report)
    print(json.dumps(report),flush=True)

def audit():
    frozen=json.loads((ROOT/'freeze.json').read_bytes())
    if sources()!=frozen['sources'] or sha(EXE)!=frozen['exe_sha256']:raise ValueError('executed source changed')
    if {n:sha(BUCKETS/n) for n in frozen['buckets']}!=frozen['buckets']:raise ValueError('frozen buckets changed')
    config=json.loads((ROOT/'evaluation-config.json').read_bytes())
    if sha(ROOT/'evaluation-config.json')!=frozen['evaluation_config_sha256']:raise ValueError('frozen config changed')
    with (ROOT/'evaluation.jsonl').open() as stream:protocol=json.loads(next(stream))
    if protocol['configuration']!=config or protocol['deck_seed']!=frozen['eval_deck_seed'] or protocol['clusters_per_field']!=frozen['eval_clusters'] or protocol['unknown_policy']!='uniform':raise ValueError('evaluation protocol drift')
    for target in [10000,50000]:
        payload=json.loads((ROOT/'jobs'/f'train-{target}.stdout.log').read_bytes())
        if payload['bucket_sha256']!=frozen['buckets']:raise ValueError('training consumed other buckets')
    for name,digest in frozen['sources'].items():
        dest=ROOT/'executed-sources'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as out:out.write((REPO/name).read_bytes())
        if sha(dest)!=digest:raise ValueError('source archive mismatch')
    # Added dependency receipt is deliberately labelled post-run, not retroactively frozen.
    deps=list((REPO/'verification/zoom8_selfplay').glob('*.py'))
    for directory in ['learning/zoom8_mccfr','learning/zoom8_average_v2','experiments/generated/sharingan-runtime-v1/upstream']:
        for pattern in ['Cargo.toml','Cargo.lock','*.rs']:deps+=list((REPO/directory).rglob(pattern))
    write_new(ROOT/'postrun-input-audit.json',dict(status='PASS',frozen_data_and_configuration_match=True,
        training_payload_and_evaluation_protocol_match=True,executed_source_archive_matches_freeze=True,
        dependency_hashes_after_run={str(p.relative_to(REPO)):sha(p) for p in sorted(set(deps))},
        dependency_receipt_scope='Post-run only; original campaign did not freeze every imported helper/Cargo input. Reproducer fixed separately; no counterfactual claim of pre-run dependency enforcement.',epoch=time.time()))
    probe=Path('E:/eightzoom/outputs/zoom8-training-readiness-v1/state-rake10-trace.json')
    queries=json.loads(probe.read_bytes());keys=mix_keys([q['history_key'] for q in queries],[q['bucket'] for q in queries])
    order=np.argsort(keys);wanted=keys[order];reports=[]
    for boundary in [10000,50000]:
        folder=RUN/f'checkpoint-{boundary}';manifest=json.loads((folder/'complete.json').read_bytes())
        for name,expected in manifest['files'].items():
            if sha(folder/name)!=expected:raise ValueError('checkpoint file hash mismatch: '+name)
        path=folder/'average.bin';records,arena=read_state(path);found=np.full(len(queries),-1,dtype='i8')
        for start in range(0,len(records),250000):
            block=records[start:start+250000];positions=np.searchsorted(wanted,block['key'])
            valid=(positions<len(wanted))&(wanted[np.minimum(positions,len(wanted)-1)]==block['key'])
            for row,pos in zip(np.flatnonzero(valid),positions[valid]):
                end=np.searchsorted(wanted,wanted[pos],side='right');found[order[pos:end]]=start+row
        counters=[collections.Counter() for _ in range(4)]
        for q,index in zip(queries,found):
            c=counters[q['street']];c['queries']+=1
            if index<0:c['missing_uniform']+=1;continue
            row=records[index];n=int(row['n']);off=int(row['offset'])
            if n!=len(q['exported_weights_reference']):raise ValueError('action shape mismatch')
            weights=arena[off:off+n].copy()
            if row['avg']:
                phi=arena[off+n:off+2*n]
                if phi.sum(dtype='i8')>0:weights=phi.copy()
            if (weights<0).any():raise ValueError('negative exported probability')
            c['positive_hit' if weights.sum(dtype='i8')>0 else 'empty_uniform']+=1
        # PLSA2 is u64; do not use legacy PLSA1/u16 reader.
        count,coverages,slots=wide_header(folder/'snapshots.sum')
        reports.append(dict(iteration=boundary,complete_sha256=sha(folder/'complete.json'),
            files_verified=len(manifest['files']),average_infosets=len(records),average_slots=len(arena),
            snapshots=count,snapshot_slots=slots,snapshot_coverages=coverages,corrected_rows=manifest['corrected_rows'],
            probe_coverage=list(map(dict,counters))))
        del arena,records
    write_new(ROOT/'independent-audit.json',dict(checkpoints=reports,probe_sha256=sha(probe),
        probe_count=len(queries),scope='Same279 diagnostic probes as previous milestone, not new strength evidence. Independent full PLBP4 row bounds and checkpoint SHA checks; native inference is separately exercised in frozen game evaluation.'))
    print(json.dumps(reports),flush=True)

if __name__=='__main__':
    import sys
    (correct_snapshot_header if '--correct-snapshot-header' in sys.argv else audit)()
