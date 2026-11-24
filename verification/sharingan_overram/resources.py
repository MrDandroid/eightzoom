"""Read-only process-tree accounting for trace collectors (not workload I/O)."""
import argparse
import json
from pathlib import Path
import time
import psutil
from .control import ROOT, authorized_deadline


def main():
    parser=argparse.ArgumentParser();parser.add_argument('pid',type=int)
    parser.add_argument('--name',default='collector-resources')
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();path=args.root/(args.name+'.jsonl')
    if path.exists():raise RuntimeError('resource evidence already exists')
    parent=psutil.Process(args.pid);known={}
    while time.time()<authorized_deadline():
        try:processes=[parent]+parent.children(recursive=True)
        except psutil.NoSuchProcess:break
        for p in processes:
            try:
                known[(p.pid,p.create_time())]=dict(pid=p.pid,created=p.create_time(),
                    cpu=p.cpu_times()._asdict(),memory=p.memory_info()._asdict(),
                    process_io=p.io_counters()._asdict())
            except psutil.NoSuchProcess:pass
        with path.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(epoch=time.time(),processes=list(known.values()),
                ram_available_bytes=psutil.virtual_memory().available))+'\n')
        if not parent.is_running():break
        time.sleep(5)


if __name__=='__main__':main()
