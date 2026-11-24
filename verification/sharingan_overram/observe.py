"""Read-only, bounded live progress view; never touches the dense data file."""
import json
from pathlib import Path
from .control import ROOT


def last_record(path, limit=65536):
    path=Path(path)
    if not path.exists() or not path.stat().st_size:
        return None
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-limit))
        lines=f.read().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (ValueError,UnicodeError):pass
    return None


def snapshot():
    p=last_record(ROOT/'full-workload.stderr.log') or {}
    e=last_record(ROOT/'etw.jsonl') or {}
    if 'aggregate' in e:e={**e,**e['aggregate']}
    m=last_record(ROOT/'full-workload.metrics.jsonl') or {}
    c=e.get('counts',{})
    queries=p.get('queries',0)
    seconds=p.get('elapsed_ns',0)/1e9
    return dict(pass_number=p.get('pass'),queries=queries,unique_pages=p.get('unique_pages'),
        coverage_percent=(p.get('unique_pages',0)/p.get('global_pages',1)*100),
        phase_seconds=seconds,queries_per_second=queries/seconds if seconds else None,
        native_progress_utc_ms=p.get('utc_unix_ms'),
        native_rss_bytes=p.get('memory',{}).get('rss_bytes'),
        ram_available_bytes=m.get('available_ram_bytes'),
        new_allocation_bytes=m.get('sizes',{}).get('measured_allocated_bytes',m.get('sizes',{}).get('allocated_bytes')),
        new_allocation_guard_upper_bound_bytes=m.get('sizes',{}).get('allocated_bytes'),
        etw_utc=e.get('utc'),etw_trace=e.get('trace'),
        target_process_disk_read_bytes=c.get('disk.read.target_process.bytes',0),
        target_process_hardfaults=sum(v for k,v in c.items() if k.startswith('hardfault.target_process.') and k.endswith('.events')),
        target_process_hardfault_bytes=sum(v for k,v in c.items() if k.startswith('hardfault.target_process.') and k.endswith('.bytes')),
        target_file_device_read_bytes=c.get('disk.read.target_file.bytes',0),
        etw_unknown_file_process_bytes=c.get('disk.read.target_process.unknown_file.bytes',0),
        execution=json.loads((ROOT/'execution.json').read_text(encoding='utf-8')) if (ROOT/'execution.json').exists() else None)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT)
    ROOT=parser.parse_args().root
    print(json.dumps(snapshot(),ensure_ascii=False))
