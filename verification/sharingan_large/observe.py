"""Read-only stage-label observer; does not launch workloads or alter guard policy.

Stage timestamps use the last completed progress record, so phase-split disk IO
is approximate (one-second sampling/label lag). Guard supplies exact whole-job
raw disk windows. These counters include unrelated system activity.
"""
import datetime as dt
import json
from pathlib import Path
import time
import psutil

ROOT=Path('experiments/generated/sharingan-large-v2/repair1')
def latest(path):
    if not path.exists():return None
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-16384));chunk=f.read()
    for line in reversed(chunk.splitlines()):
        try:return json.loads(line)
        except (ValueError,UnicodeDecodeError):continue
    return None
def main():
    deadline=dt.datetime.fromisoformat(json.loads((ROOT/'session.json').read_bytes())['deadline_utc']).timestamp()
    with (ROOT/'phase-observer.jsonl').open('x',encoding='utf-8') as out:
        while time.time()<deadline and not (ROOT/'outcome.json').exists():
            job=latest(ROOT/'ledger.jsonl');name=job.get('name') if job else None
            progress=latest(ROOT/(str(name)+'.stderr.log')) if name else None
            record={'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'monotonic':time.monotonic(),
                'job':name,'job_event':job.get('event') if job else None,
                'last_completed_progress_stage':progress.get('stage') if isinstance(progress,dict) else None,
                'last_completed_progress_count':progress.get('compact_operations') if isinstance(progress,dict) else None,
                'disk_io_raw':{k:v._asdict() for k,v in psutil.disk_io_counters(perdisk=True,nowrap=True).items()},
                'available_ram_bytes':psutil.virtual_memory().available,'scope':'global IO; stage labels sampled, not exact phase boundaries'}
            out.write(json.dumps(record)+'\n');out.flush();time.sleep(1)
if __name__=='__main__':main()
