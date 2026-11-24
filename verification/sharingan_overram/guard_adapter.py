"""Bounded complete rescans tolerate atomic log-name replacement, not I/O failure."""
import json
from pathlib import Path
import time
import traceback

RESERVE=16*1024*1024


def scan_retry(scan, roots, log=None, attempts=5, max_seconds=1, delay=.01):
    started=time.monotonic()
    for attempt in range(attempts):
        try:
            value=scan(*roots)
            actual=value['allocated_bytes']
            return dict(value,measured_allocated_bytes=actual,
                        allocated_bytes=actual+RESERVE,
                        atomic_temporary_allocation_reserve_bytes=RESERVE,
                        complete_scan_attempt=attempt+1,
                        allocation_semantics='complete sampled allocation plus conservative16MiB allowance for in-flight atomic telemetry files; measured_allocated_bytes remains separate')
        except FileNotFoundError as exc:
            if getattr(exc,'winerror',None) not in (None,2,3) or exc.errno not in (None,2):raise
            if log:
                with Path(log).open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(epoch=time.time(),attempt=attempt+1,
                        error=repr(exc),traceback=traceback.format_exc(),roots=[str(r) for r in roots]))+'\n')
            if attempt+1>=attempts or time.monotonic()-started>=max_seconds:raise
            time.sleep(delay)


def install(guard, root):
    if getattr(guard.tree_sizes,'_overram_adapter',False):return
    original=guard.tree_sizes
    def wrapped(*roots):return scan_retry(original,roots,Path(root)/'allocation-rescans.jsonl')
    wrapped._overram_adapter=True
    guard.tree_sizes=wrapped
