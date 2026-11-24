"""Independent post-run checks and scope-preserving I/O accounting."""
from datetime import datetime
import json
from pathlib import Path
from .control import ROOT
from . import independent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def records(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)


def epoch(row):
    return row.get('epoch',datetime.fromisoformat(row['utc'].replace('Z','+00:00')).timestamp() if 'utc' in row else None)


def process_disk_read(counts):
    return counts.get('disk.read.target_process.bytes')


def counter_interval(rows,start,end,key):
    """Conservative delivery-window brackets; never fake exact phase timing."""
    rows=sorted(rows,key=lambda r:r['epoch'])
    if start>end or not any(key in r['counts'] for r in rows):return None
    before_start=[r for r in rows if r['epoch']<=start]
    after_start=[r for r in rows if r['epoch']>=start]
    before_end=[r for r in rows if r['epoch']<=end]
    after_end=[r for r in rows if r['epoch']>=end]
    if not all((before_start,after_start,before_end,after_end)):return None
    lo_a,hi_a=before_start[-1],after_start[0]
    lo_b,hi_b=before_end[-1],after_end[0]
    get=lambda r:r['counts'].get(key,0)
    values=[get(r) for r in rows]
    if any(b<a for a,b in zip(values,values[1:])):return None
    return dict(lower=max(0,get(lo_b)-get(hi_a)),upper=max(0,get(hi_b)-get(lo_a)),
        exact=lo_a['epoch']==hi_a['epoch'] and lo_b['epoch']==hi_b['epoch'],
        boundary_epochs=[lo_a['epoch'],hi_a['epoch'],lo_b['epoch'],hi_b['epoch']],
        semantics='ETW cumulative consumer-delivery-time brackets, not exact event-time phase counts')


def retrospective_file_windows(rows):
    """Join final unambiguous FileObject names to earlier cumulative snapshots.

    This is an observed-object subset, not proof that unknown objects were other
    files. Unobserved pointer reuse remains impossible to exclude from ETW names.
    """
    fields=('disk_read_events','disk_read_bytes','disk_write_events','disk_write_bytes',
            'hardfault_events','hardfault_bytes')
    caveat=('Final FileRundown name join assumes no unobserved FileObject reuse; '
            'unknown, conflicting and ambiguous objects are excluded. Counters cover '
            'only recorded target-process objects, not all possible file traffic; '
            'disk and hardfault bytes are separate overlapping layers.')
    final=next((row for row in reversed(rows) if row.get('kind')=='final'
                and 'target_objects' in row),None)
    if final is None:
        return dict(windows=[],target_object_ids=[],name_join_caveat=caveat,
                    available=False,reason='No final object/name snapshot')
    def object_id(value):
        if not isinstance(value,str) or not value.lower().startswith('0x'):return None
        try:result=int(value,16)
        except ValueError:return None
        return result if 0<result<2**64 else None
    def name(value):
        return value.replace('/','\\').rstrip('\0').casefold() if isinstance(value,str) else None
    aggregate=final.get('aggregate',{})
    target_name=name(aggregate.get('target_nt_path',final.get('target_nt_path')))
    if not target_name:
        return dict(windows=[],target_object_ids=[],available=False,
                    reason='Final target NT path unavailable',name_join_caveat=caveat)
    candidates={};excluded=set();invalid=0
    for obj in final.get('target_objects',[]):
        identity=object_id(obj.get('file_object'))
        if identity is None:
            invalid+=1;continue
        observed=name((obj.get('observed_name') or {}).get('name'))
        if (obj.get('category')!='target_file' or not observed
                or target_name is not None and observed!=target_name):
            excluded.add(identity);continue
        if identity in candidates:
            excluded.add(identity)  # duplicate final identity is not trusted
        candidates[identity]=observed
    # A final category must not erase a contradictory earlier observation.
    for row in rows:
        for obj in row.get('target_objects',[]):
            identity=object_id(obj.get('file_object'))
            if identity not in candidates:continue
            observed=name((obj.get('observed_name') or {}).get('name'))
            if (obj.get('category') in ('ambiguous_reused_object','other_file','pagefile')
                    or observed is not None and observed!=candidates[identity]):
                excluded.add(identity)
    accepted=set(candidates)-excluded
    windows=[]
    if accepted:
        for row in rows:
            if 'target_objects' not in row:continue
            counts={field:0 for field in fields};identities=set()
            for obj in row['target_objects']:
                identity=object_id(obj.get('file_object'))
                if identity not in accepted:continue
                if identity in identities:
                    return dict(windows=[],target_object_ids=[],available=False,
                                reason='Duplicate identity in cumulative object snapshot',name_join_caveat=caveat)
                identities.add(identity)
                for field in fields:
                    amount=obj.get('counts',{}).get(field,0)
                    if type(amount) is not int or amount<0:
                        return dict(windows=[],target_object_ids=[],available=False,
                                    reason='Invalid cumulative object counter',name_join_caveat=caveat)
                    counts[field]+=amount
            windows.append(dict(epoch=epoch(row),counts=counts))
    return dict(windows=windows,target_object_ids=[hex(value) for value in sorted(accepted)],
                available=bool(accepted),excluded_object_ids=[hex(value) for value in sorted(excluded)],
                invalid_final_object_ids=invalid,name_join_caveat=caveat)


def analyze(root=ROOT):
    root=Path(root)
    if not (root/'execution.json').exists():raise RuntimeError('experiment still active; no final verdict')
    execution=read(root/'execution.json');plan=read(root/'dense-plan.json')
    native=read(root/'full-trace.summary.json') if (root/'full-trace.summary.json').exists() else {}
    etw_raw=list(records(root/'etw.jsonl')) if (root/'etw.jsonl').exists() else []
    etw=[{**r,**r['aggregate']} if 'aggregate'in r else r for r in etw_raw]
    windows=[dict(epoch=epoch(r),counts=dict(r['counts'])) for r in etw if 'counts'in r]
    for row in windows:
        counts=row['counts']
        for suffix in ('events','bytes'):
            key='derived.process_hardfault.'+suffix
            counts[key]=sum(v for k,v in counts.items() if k.startswith('hardfault.target_process.') and k.endswith('.'+suffix))
    final=next((r for r in reversed(etw) if r['kind']=='final'),None)
    file_join=retrospective_file_windows(etw_raw)
    proofs=[];phases=[];evidence_errors=[]
    for stage in native.get('stages',[]):
        try:
            portable=dict(stage,bitmap_path=str(root/Path(stage['bitmap_path']).name))
            proof=independent.verify_stage(portable,plan['groups'])
            if stage.get('bitmap_write_error') or stage.get('order_write_error'):
                raise ValueError('native evidence persistence failed')
            if stage.get('pass')==1:
                order=root/Path(stage['ordered_pages_u32le_path']).name
                proof['order_stream']=independent.verify_order_stream(order,plan['groups'],
                    portable['bitmap_path'],stage,require_complete=stage['status']=='complete')
        except (KeyError,TypeError,ValueError,OSError) as exc:
            proof={'verified':False,'error':str(exc),'pass_number':stage.get('pass')}
            evidence_errors.append(proof)
        proofs.append(proof)
        start,end=stage.get('stage_start_unix_ms'),stage.get('stage_end_unix_ms')
        interval=lambda key:counter_interval(windows,start/1000,end/1000,key) if start is not None and end is not None else None
        file_interval=lambda key:counter_interval(file_join['windows'],start/1000,end/1000,key) if start is not None and end is not None else None
        phases.append(dict(pass_number=stage.get('pass'),status=stage.get('status'),
            queries=stage.get('queries'),unique_pages=stage.get('unique_pages'),
            elapsed_seconds=stage.get('elapsed_seconds'),qps=stage.get('total_query_throughput_per_second'),
            latency=stage.get('query_end_to_end'),
            process_device_read_bytes_interval=interval('disk.read.target_process.bytes'),
            global_device_read_bytes_interval=interval('disk.read.all.bytes'),
            process_hardfault_events_interval=interval('derived.process_hardfault.events'),
            process_hardfault_bytes_interval=interval('derived.process_hardfault.bytes'),
            named_target_file_process_disk_read_bytes_interval=file_interval('disk_read_bytes'),
            named_target_file_process_disk_read_events_interval=file_interval('disk_read_events'),
            named_target_file_process_hardfault_bytes_interval=file_interval('hardfault_bytes'),
            named_target_file_process_hardfault_events_interval=file_interval('hardfault_events'),
            named_target_file_join_caveat=file_join['name_join_caveat'],
            cache_hit_rate=None,cache_hit_rate_reason='No per-query hard-fault correlation; aggregate hard faults include metadata/prefetch and cannot be subtracted from queries'))
    metrics=list(records(root/'full-workload.metrics.jsonl')) if (root/'full-workload.metrics.jsonl').exists() else []
    samples=[r for r in metrics if r.get('event')=='sample']
    full=execution.get('guard_result') or {}
    post_cleanup=read(root/'postrun-cleanup.json') if (root/'postrun-cleanup.json').exists() else None
    cleanup_ok=(execution.get('cleanup',{}).get('removed') is True or
        bool(post_cleanup and post_cleanup.get('cleaned') is True
             and post_cleanup.get('execution_record_unchanged') is True
             and post_cleanup.get('explicit_cleanup_result',{}).get('removed') is True))
    engineering=(native.get('status')=='complete' and len(phases)==2 and not evidence_errors
        and [p['pass_number'] for p in phases]==[1,2]
        and all(p['status']=='complete' for p in phases)
        and all(not s.get('error') for s in native.get('stages',[]))
        and phases[0]['unique_pages']==plan['groups'] and phases[0]['queries']==plan['groups']
        and phases[1]['elapsed_seconds']>=1800 and not full.get('stop_reason')
        and full.get('returncode')==0 and not execution.get('failure')
        and execution.get('collector_returncode')==0
        and all(p['latency']['p95_ns_upper_bound']<=1_000_000_000
                and p['latency']['p99_ns_upper_bound']<=3_000_000_000 for p in phases)
        and cleanup_ok)
    trace_ok=bool(final and all(final.get('trace',{}).get(k)==0 for k in
        ('events_lost','log_buffers_lost','realtime_buffers_lost','callback_errors'))
        and final.get('trace',{}).get('process_trace_status')==0
        and all(final.get('counts',{}).get(k,0)==0 for k in
                ('decode_error.events','decode_unsupported.events','schema_overflow.events'))
        and not any(r.get('kind')=='error' for r in etw))
    engineering=engineering and trace_ok
    counts=final['counts'] if final else {}
    objects_final=None
    for row in etw_raw:
        if row.get('kind')=='final' and 'target_objects'in row:objects_final=row
    if (root/'etw-objects.jsonl').exists():
        for row in records(root/'etw-objects.jsonl'):
            if row['kind']=='final':objects_final=row
    hard_error=bool(execution.get('failure') or native.get('status')=='error'
        or any(s.get('status')=='error' or s.get('error') for s in native.get('stages',[]))
        or execution.get('collector_returncode') not in (None,0)
        or full.get('stop_reason')=='child_nonzero_exit')
    latency_failed=any(p['latency'] and p['latency'].get('operations',0)>0
        and (p['latency'].get('p95_ns_upper_bound',0)>1_000_000_000
             or p['latency'].get('p99_ns_upper_bound',0)>3_000_000_000) for p in phases)
    engineering_verdict='PASS' if engineering else ('FAIL' if hard_error or latency_failed else 'INCONCLUSIVE')
    return dict(verdict='FAIL' if engineering_verdict=='FAIL' else 'INCONCLUSIVE',
        engineering_workload_verdict=engineering_verdict,
        engineering_workload_pass=engineering,download_gate_pass=False,download_gate_verdict='INCONCLUSIVE',
        original_controller_cleanup=execution.get('cleanup'),postrun_cleanup=post_cleanup,
        reason='Real-model active-query representativeness NOT_ESTABLISHED; no complete-weight download authorized' if engineering else 'See actual incomplete/error/gate evidence',
        phases=phases,independent_proofs=proofs,evidence_errors=evidence_errors,etw_integrity_verified=trace_ok,
        etw_final=final,object_collector_final=objects_final,
        retrospective_target_file_join={key:value for key,value in file_join.items() if key!='windows'},
        full_process_device_read_bytes=process_disk_read(counts),
        full_process_mapped_hardfault_events=(sum(v for k,v in counts.items()
            if k.startswith('hardfault.target_process.') and k.endswith('.events')) if final else None),
        full_process_mapped_hardfault_bytes=(sum(v for k,v in counts.items()
            if k.startswith('hardfault.target_process.') and k.endswith('.bytes')) if final else None),
        guard=full,
        max_sampled_new_allocation_bytes=max((r['sizes'].get('measured_allocated_bytes',r['sizes']['allocated_bytes']) for r in samples),default=None),
        max_guard_allocation_upper_bound_bytes=max((r['sizes']['allocated_bytes'] for r in samples),default=None),
        global_page_output_max=max((r['counters']['pages_output'] or 0 for r in samples),default=None),
        global_page_writes_max=max((r['counters']['page_writes'] or 0 for r in samples),default=None),
        no_cold_or_all_hot_claim=True,no_cache_hit_rate_claim=True,
        explicit_scope='Process device bytes, global physical device bytes, process ReadTransferCount and hardfault bytes are different scopes; never add overlapping scopes or hardfault+disk byte counts')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--save',type=Path);a=p.parse_args();result=analyze(a.root)
    if a.save:
        if a.save.exists():raise RuntimeError('analysis output already exists')
        a.save.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    compact={k:result[k] for k in ['verdict','engineering_workload_pass','download_gate_pass','reason','full_process_device_read_bytes','full_process_mapped_hardfault_events']}
    compact['phases']=[{k:v for k,v in x.items() if k!='latency'} for x in result['phases']]
    print(json.dumps(compact,ensure_ascii=False))
