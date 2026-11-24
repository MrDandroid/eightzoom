"""Repair attempt shares the originally approved deadline and resource accounting."""
import json
from pathlib import Path
import sys
from . import control,guard_adapter

BASE=control.ROOT
ROOT=BASE/'attempt2'
DATA=Path('E:/eightzoom-overram-v1-20261124-attempt2')


def configure():
    control.ROOT=ROOT
    control.DATA=DATA
    guard_adapter.install(control.guard,ROOT)
    return control


def initialize():
    c=configure();session=c.initialize()
    session.update(resource_accounting_root=str(BASE),repair_of=str(BASE),
        prior_stop='telemetry FileNotFoundError during atomic log replacement; no observed resource/data breach',
        budget_reset=False,guard_scan_retry='at most5 complete scans/1second, missing-name only; persistent and othererrors fail closed',
        temporary_allocation_reserve_bytes=guard_adapter.RESERVE)
    c.save(ROOT/'session.json',session)
    return session


if __name__=='__main__':
    c=configure()
    if len(sys.argv)==5 and sys.argv[1]=='launch-traced':
        raise SystemExit(c.launch_traced(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4])))
    raise SystemExit('Use launch-traced EXE PLAN COLLECTOR_PID')
