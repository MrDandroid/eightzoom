"""Independent reconstruction of sampled traces/histograms and honest evidence gates."""
import hashlib
import json
from pathlib import Path
from . import layout
from .orchestrate import recompute_histogram

BASE=Path('experiments/generated/sharingan-large-v2')
ROOT=BASE/'repair1'
MASK=(1<<64)-1
def read(p):return json.loads(Path(p).read_bytes())
def save(p,v):Path(p).write_bytes((json.dumps(v,indent=2,ensure_ascii=False)+'\n').encode())
def mix(x):
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&MASK
    x=((x^(x>>27))*0x94d049bb133111eb)&MASK
    return x^(x>>31)
def independent_trace(groups,seed,count):
    bits=max(2,(groups-1).bit_length());bits+=bits%2
    half=bits//2;small=(1<<half)-1;bitmap=bytearray((groups+7)//8);checksum=0;accepted=0
    stride=max(1,(count+1023)//1024)
    for v in range(1<<bits):
        a,b=v>>half,v&small
        for round_id in range(6):a,b=b,a^(mix(b^seed^((round_id*0x9e3779b97f4a7c15)&MASK))&small)
        group=(a<<half)|b
        if group>=groups:continue
        bitmap[group//8]|=1<<(group%8)
        row=group*64+mix(group^seed)%64
        q=layout.expected_q(row);consumed=sum(int.from_bytes(q[i:i+8],'little') for i in range(0,64,8))&MASK
        checksum=(checksum+row+consumed*(2 if accepted%stride==0 else 1))&MASK
        accepted+=1
        if accepted==count:break
    if accepted!=count:raise ValueError('trace domain exhausted')
    return bytes(bitmap),checksum

def main():
    p=read(ROOT/'dense-plan.json');native=read(ROOT/'dense-pilot.stdout.log')
    stages=native['stages'];proof=[]
    expected,checksum=independent_trace(p['groups'],p['seed'],65536)
    for stage in stages:
        for name in ['compact','positioned','query_end_to_end']:recompute_histogram(stage[name])
        if stage['stage'].startswith('pressure_traversal'):
            bits=Path(stage['bitmap_path']).read_bytes()
            if bits!=expected or stage['checksum']!=checksum:raise ValueError('independent trace/row checksum mismatch')
            coverage=layout.verify_trace_bitmap(stage['bitmap_path'],p['groups'])
            if coverage['distinct_groups']!=65536 or stage['full_traversal']:raise ValueError('pilot mislabeled full')
            proof.append(coverage)
    sparse=read(ROOT/'sparse-independent.json');dense=read(ROOT/'dense-independent.json')
    if sparse['verified_rows']!=1024 or dense['verified_rows']!=1039:raise ValueError('independent row count changed')
    if not read(ROOT/'cleanup.json')['complete'] or Path('E:/eightzoom-large-v2-20261124').exists():raise ValueError('cleanup incomplete')
    jobs=[];samples=[]
    for root in [BASE,ROOT]:
        jobs.extend(x for x in (json.loads(line) for line in (root/'ledger.jsonl').read_text(encoding='utf-8').splitlines()) if x['event']=='end')
        for path in root.glob('*.metrics.jsonl'):
            for line in path.read_text(encoding='utf-8').splitlines():
                row=json.loads(line)
                if row.get('event')=='sample':samples.append({'file':str(path),**row})
    primary_job=next(j for j in jobs if j['name']=='dense-pilot')
    disk={}
    for name,before in primary_job['disk_io_before'].items():
        after=primary_job['disk_io_after'][name]
        disk[name]={k:after[k]-before[k] for k in ['read_bytes','write_bytes','read_count','write_count']}
    counters={}
    for name in ['page_reads','pages_input','pages_output','page_writes','pagefile_usage','cpu_percent']:
        values=[s['counters'][name] for s in samples if s['counters'].get(name) is not None]
        counters[name]={'min':min(values),'max':max(values),'samples':len(values)}
    end=read(ROOT/'outcome.json')
    if end['verdict']!='INCONCLUSIVE':raise ValueError('unexpected outcome')
    result={'format':'sharingan-large-file-memory-pilot-v2','verdict':'INCONCLUSIVE',
      'reason':'Required >RAM access coverage was not completed; frozen conservative throughput forecast exceeded remaining budget',
      'addressing_169906172488_bytes':'PASS','sparse_independent_rows':1024,'sparse_native_markers':sparse['native_markers_verified'],
      'dense_complete_write_bytes':p['file_bytes'],'dense_actual_allocation_bytes':dense['physical_bytes'],
      'dense_independent_sample_rows':1039,'dense_sparse_or_compressed':False,
      'planned_unique_probability_page_bytes':p['blob_len'],'actual_proven_probability_page_bytes':65536*4096,
      'required_greater_than_ram_access_test':'NOT_COMPLETED','full_repeat_latency_gate':'NOT_EVALUATED',
      'sampled_trace_and_histograms_independently_verified':True,'pilot_coverage':proof,
      'pilot_stages':[{k:v for k,v in s.items() if k not in ['compact','positioned','query_end_to_end']}|
                       {name:{k:v for k,v in s[name].items() if k!='bins_counts'} for name in ['compact','positioned','query_end_to_end']} for s in stages],
      'pilot_disk_window_global_per_device':disk,'pilot_child_cpu_seconds':primary_job['child_cpu_seconds'],
      'pilot_job_wall_seconds':primary_job['elapsed_seconds'],
      'resources':{'jobs':len(jobs),'measured_guarded_wall_seconds':sum(j['elapsed_seconds'] for j in jobs),
        'child_cpu_seconds':sum(j['child_cpu_seconds'] for j in jobs),
        'sampled_peak_child_tree_rss_bytes':max(j['peak_child_tree_rss_bytes'] for j in jobs),
        'minimum_available_ram_bytes':min(j['min_available_ram_bytes'] for j in jobs if j['min_available_ram_bytes'] is not None),
        'maximum_new_allocation_bytes':max(j['final_sizes']['allocated_bytes'] for j in jobs),
        'maximum_ram_poll_gap_seconds':max(j['max_ram_poll_gap_seconds'] for j in jobs),
        'minimum_sampled_e_free_bytes':min(s['e_free_bytes'] for s in samples),
        'observed_pdh_ranges':counters,'scope':'includes assistant-prevented pre-data sparse-creator attempt; no hard resource stop observed'},
      'forecast':read(ROOT/'forecast.json'),'initial_harness_interruption':read(ROOT/'harness-resolution.json'),
      'cleanup_complete':True,'actual_windows_major_fault_event_count':None,
      'hard_fault_evidence':'System Page Reads/sec hard-fault read IO operations and PagesInput/sec; not per-process event counts',
      'pagefile_io_scope':'PagesOutput/PageWrites and occupancy are system proxies; per-pagefile IO not attributed',
      'cold_cache_proven':False,'second_pass_fully_hot_proven':False,'wsl_needed_evidence':False,
      'full_weight_download_gate_passed':False,'full_weight_download_started':False,'no_training_search_or_system_install':True}
    save(BASE/'result.json',result)
    print(json.dumps({'verdict':result['verdict'],'actual_distinct_payload_page_bytes':result['actual_proven_probability_page_bytes'],
        'full_working_set_test':'NOT_COMPLETED','cleanup':'COMPLETE','pilot_disk':disk}))
if __name__=='__main__':main()
