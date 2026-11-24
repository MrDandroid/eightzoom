"""Publish actual runtime observations, retaining large synthetic files locally."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
from .analyze import read,save,ROOT,DATA

DEST=Path('experiments/sharingan-runtime-v1')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    if DEST.exists():raise RuntimeError('Prior result publication must not be overwritten')
    DEST.mkdir(parents=True);(DEST/'logs').mkdir()
    runs=[read(ROOT/f'logs/native-1g-bench-r{i}.stdout.txt') for i in range(1,4)]
    rows=[]
    for run,d in enumerate(runs,1):
        assert d['file_bytes']==1<<30 and d['lookup_status']=='executed'
        for stage in {x['stage'] for x in d['stages']}:
            pair=[x for x in d['stages'] if x['stage']==stage]
            assert len(pair)==2 and pair[0]['checksum']==pair[1]['checksum'],stage
        for row in d['stages']:rows.append({'run':run,**row})
    with (DEST/'measurements.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    ranges=[]
    for stage in dict.fromkeys(x['stage'] for x in rows):
        for pass_id in [0,1]:
            group=[x for x in rows if x['stage']==stage and x['pass']==pass_id]
            ranges.append({'stage':stage,'pass':pass_id,'same_workload_process_runs':3,
              'p50_us_range':[min(x['p50_ns'] for x in group)/1000,max(x['p50_ns'] for x in group)/1000],
              'p95_us_range':[min(x['p95_ns'] for x in group)/1000,max(x['p95_ns'] for x in group)/1000],
              'p99_us_range':[min(x['p99_ns'] for x in group)/1000,max(x['p99_ns'] for x in group)/1000],
              'maximum_us':max(x['max_ns'] for x in group)/1000,
              'operations_per_run':group[0]['operations'],'actual_bytes_consumed_per_run':group[0]['actual_bytes_consumed']})
    original=Path('C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main')
    evidence=read('experiments/progressive-pluribus-phase0/source-cache-verification.json')
    for f in evidence['files']:
        b=(original/f['path']).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==f['expected']
    small=read(ROOT/'query-verification.json');assert small['contexts_verified']==96
    local=[]
    for p in sorted(DATA.rglob('*')):
        if p.is_file():local.append({'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p),'synthetic':True,'uploaded_to_git':False})
    metadata=['preparation.json','generation.json','small-fixture.json','query-verification.json','environment.json','file-allocation.json','os-only.patch']
    for name in metadata:shutil.copyfile(ROOT/name,DEST/name)
    for path in (ROOT/'logs').glob('*.txt'):
        # Current publishing stdout/stderr remain mutable until its metered parent completes.
        if not path.name.startswith('publish-runtime-results.'):shutil.copyfile(path,DEST/'logs'/path.name)
    summary={'format':'sharingan-runtime-compatibility-pilot-v1','verdict':'INCONCLUSIVE',
      'native_controlled_small_file_subtest':'PASS','cross_runtime_comparison':'NOT_MEASURED_WSL_NOT_INSTALLED',
      'full_weight_download_recommended_now':False,'needs_separate_user_authorization_for_install_or_download':True,
      'no_training_or_search':True,'production_source_unchanged':True,'source_blobs_reverified':422,
      'scope':'Synthetic fixtures plus unchanged upstream library lookup after isolated OS shim; not real SHARINGAN-2 play or complete service certification',
      'windows_port':read(ROOT/'preparation.json'),'query_correctness':small,'performance_ranges':ranges,
      'memory_snapshots_representative':runs[0]['memory'],'cache':'Sequential full-file reads precede random probes; host disk cache is uncontrolled/warm. No true cold-cache measurement.',
      'statistical_scope':'Three processes repeat one deterministic offset trace; ranges are descriptive, not confidence intervals or independent workload evidence',
      'native_upstream_serve_build':'NOT_COMPLETE; offline build missing cached async-trait0.1.92; no package downloaded',
      'local_test_files':local,'executable':{'path':str(ROOT/'target/release/sharingan-runtime-pilot.exe'),'sha256':digest(ROOT/'target/release/sharingan-runtime-pilot.exe')},
      'fault_limits':{'windows_total_faults_measured':True,'major_faults':None,'minor_faults':None,'per_process_actual_swap_io':None,'wsl_faults':None},
      'remaining_evidence':['Approved WSL2 comparison if desired','working set larger than available RAM and representative non-prewarmed query traces','real PLCP1/bucket payload integrity after separately authorized download','full production inference service dependency/build validation','true hard-fault/IO attribution; no system cache purge currently authorized']}
    save(DEST/'result.json',summary)
    save(DEST/'artifact-manifest.json',{'format':'runtime-pilot-artifact-manifest-v1','artifacts':[
        {'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='artifact-manifest.json'],
        'local_large_synthetic_files':local,'ledger_note':'resource-ledger.json added after the final metered publisher finishes'})
    print(json.dumps({'verdict':summary['verdict'],'native_subtest':'PASS','synthetic_file_bytes':sum(x['bytes'] for x in local),'output':str(DEST)}))

if __name__=='__main__':main()
